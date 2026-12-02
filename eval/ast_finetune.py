"""Fine-tune AST's last layers on public sound datasets made to sound in-car, then score on test-v1 like every system.

    python eval/ast_finetune.py prep  --sound SOUND_DATA --sonyc-scores SONYC_AST_DIR --out FT
    python eval/ast_finetune.py train --sound SOUND_DATA --out FT [--layers 4 --epochs 2]
    python eval/ast_finetune.py infer --data TEST_V1 --zs AST_RAW_DIR --out FT [--ckpt FT/ckpt_ep2.pt]

No test-v1 audio is used for training. Training data (whatever is on disk):
  ESC-50, UrbanSound8K, FSD50K (eval split clips on disk), SONYC-UST (eval/sonyc_audio.py output).
Labels are clip-level and mapped to the 21 test-v1 categories; a category a dataset says nothing about is -1 (masked).
crash_impact, tire_skid, debris, incident and hum are never trained (no usable public labels): at test time those
keep zero-shot AST + Karan's hand mapping, exactly as in the zero-shot baseline.

prep: one 3 s excerpt per clip (16 kHz), centred on the loudest 2 s (SONYC: on the window where zero-shot AST scored
      its labelled sound highest) -> FT/excerpts.npz. Training takes a random 2 s crop inside it.
train: in-car augmentation per sample (CAVEMOVE, CC BY 4.0): random cabin impulse response (car-radio responses for
       music), optional low-pass for sound heard through the car body, real cabin noise at -3..20 dB SNR, random gain,
       30% mixing of two clips. Model = trimmed 2 s AST (eval/run_ast.py); the last --layers encoder blocks, final
       norm and a new 21-way head are trained; the head starts as the mean of AST's own output rows for each
       category's mapped classes, so training starts near the zero-shot mapping.
infer: 2 s windows every 0.5 s over coverage (same as eval/run_ast.py) -> FT/cats_ft/*.npz, plus FT/cats_ftmax/
       (per category max of fine-tuned and zero-shot score), each decoded/tuned/scored by eval/tune_twofold.py.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly, butter, sosfilt

sys.path.insert(0, str(Path(__file__).parent))
import run_ast  # noqa: E402
from sonyc_ast import CATS  # noqa: E402

SR = run_ast.SR
EX = 3 * SR                     # excerpt length
WIN = 2 * SR
C = len(CATS); CI = {c: i for i, c in enumerate(CATS)}
NEVER = {"crash_impact", "tire_skid", "debris", "incident", "hum"}
KARAN = json.loads((Path(__file__).parent / "audioset_map_karan.json").read_text())

ESC_MAP = {"glass_breaking": ["glass_break"], "door_wood_knock": ["door"], "door_wood_creaks": ["door"],
           "thunderstorm": ["thunder", "wind_rain"], "rain": ["wind_rain"], "wind": ["wind_rain"],
           "water_drops": ["water"], "pouring_water": ["water"], "train": ["train"], "clock_tick": ["click_mech"],
           "mouse_click": ["click_mech"], "dog": ["dog"], "siren": ["siren"], "car_horn": ["horn"],
           "engine": ["engine"], "clock_alarm": ["alarm_beep"]}
US8K_MAP = {"dog_bark": ["dog"], "car_horn": ["horn"], "siren": ["siren"], "engine_idling": ["engine"],
            "street_music": ["music"]}
US8K_UNSURE = ["traffic", "vehicle_pass", "engine", "scream_shout"]   # street recordings: background unknown


def label(pos, unsure=()):
    y = np.zeros(C, np.int8)
    for c in unsure:
        y[CI[c]] = -1
    for c in pos:
        y[CI[c]] = 1
    for c in NEVER:
        y[CI[c]] = -1
    return y


def to16k(x, sr):
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def excerpt(x, centre=None):
    """3 s excerpt centred on `centre` (s) or on the loudest 2 s"""
    if centre is None:
        if len(x) <= WIN:
            centre = len(x) / 2 / SR
        else:
            e = np.convolve(x.astype(np.float64) ** 2, np.ones(WIN), "valid")[:: SR // 10]
            centre = (np.argmax(e) * (SR // 10) + WIN / 2) / SR
    c = int(centre * SR); out = np.zeros(EX, np.float32)
    s = c - EX // 2; a, b = max(s, 0), min(s + EX, len(x))
    if b > a:
        out[a - s: b - s] = x[a:b]
    return out


# ---------------------------------------------------------------------------------------------------- prep
def iter_esc(root):
    d = root / "ESC-50-master"
    for r in csv.DictReader(open(d / "meta" / "esc50.csv")):
        yield "esc50", d / "audio" / r["filename"], label(ESC_MAP.get(r["category"], []), ["vehicle_pass", "traffic"]), None


def iter_us8k(root):
    d = root / "urbansound8k" / "UrbanSound8K"
    for r in csv.DictReader(open(d / "metadata" / "UrbanSound8K.csv")):
        pos = US8K_MAP.get(r["class"], [])
        yield "us8k", d / "audio" / f"fold{r['fold']}" / r["slice_file_name"], label(pos, [c for c in US8K_UNSURE if c not in pos] + (["scream_shout"] if r["class"] == "children_playing" else [])), None


def iter_fsd(root):
    d = root / "fsd50k"
    norm = lambda s: s.replace(", ", "_and_").replace(" ", "_")
    fmap = {c: {norm(n) for n in ns} for c, ns in KARAN.items() if not c.startswith("_") and c not in NEVER}
    for split, adir in (("eval", "FSD50K.eval_audio"), ("dev", "FSD50K.dev_audio")):
        gt = d / "FSD50K.ground_truth" / f"{split}.csv"
        if not gt.exists() or not (d / adir).exists():
            continue
        for r in csv.DictReader(open(gt)):
            p = d / adir / f"{r['fname']}.wav"
            if p.exists():
                ls = set(r["labels"].split(","))
                yield "fsd50k", p, label([c for c, ns in fmap.items() if ls & ns]), None


def iter_sonyc(root, scores):
    import json as _j  # noqa
    from transformers import AutoConfig
    lab = AutoConfig.from_pretrained(run_ast.NAME).id2label; idx = {v: int(k) for k, v in lab.items()}
    zs = {c: [idx[n] for n in KARAN[c]] for c in CATS if KARAN.get(c)}
    for f in sorted((root / "sonyc_ust" / "audio16k").glob("audio-*.npz")):
        z = np.load(f); s = np.load(scores / f.name)
        assert list(z["names"]) == list(s["names"])
        P = s["probs"].astype(np.float32)                       # (N, 5, 527) zero-shot, windows at 1,3,5,7,9 s
        for j in range(len(z["names"])):
            y = z["labels"][j].copy()
            for c in NEVER:
                y[CI[c]] = -1
            pos = [c for c in CATS if y[CI[c]] == 1 and c in zs]
            if pos:   # centre on the window where AST heard the labelled sound most
                w = int(np.argmax(np.max([P[j][:, zs[c]].max(1) for c in pos], 0)))
            else:
                w = int(np.random.default_rng(j).integers(5))
            yield "sonyc", (z["audio"][j].astype(np.float32) / 32767, 1.0 + 2 * w), y, "inline"


def prep(a):
    root = Path(a.sound).expanduser(); out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    gens = [("esc50", iter_esc(root)), ("us8k", iter_us8k(root)), ("fsd50k", iter_fsd(root))]
    if a.sonyc_scores:
        gens.append(("sonyc", iter_sonyc(root, Path(a.sonyc_scores).expanduser())))
    X, Y, S, N = [], [], [], []
    for gname, g in gens:
        n0 = len(X)
        for src, p, y, kind in g:
            if src == "us8k" and not (y == 1).any() and rng.random() > a.us8k_neg:
                continue                                        # US8K: subsample its 5 non-target classes
            if kind == "inline":
                x, centre = p; name = f"sonyc/{len(X)}"
            else:
                x, sr = sf.read(p, dtype="float32", always_2d=True); x = to16k(x, sr); centre = None; name = str(p.relative_to(root))
            X.append((np.clip(excerpt(x, centre), -1, 1) * 32767).astype(np.int16)); Y.append(y); S.append(src); N.append(name)
        print(f"{gname}: {len(X) - n0} clips", flush=True)
    Y = np.stack(Y)
    np.savez(out / "excerpts.npz", audio=np.stack(X), labels=Y, source=np.array(S), names=np.array(N))
    print("positives:", {c: int((Y[:, i] == 1).sum()) for i, c in enumerate(CATS) if (Y[:, i] == 1).any()})


# ---------------------------------------------------------------------------------------------------- augmentation
class InCar:
    def __init__(self, cave, rng, n_noise=1500):
        self.rng = rng
        cars = sorted(p for p in cave.iterdir() if (p / "distributed").is_dir())
        self.irs = [self._ir(f) for c in cars for f in sorted((c / "distributed" / "IRs").glob("*.wav"))]
        self.radio = [self._ir(f) for c in cars for f in sorted((c / "distributed" / "radio_IRs").glob("*.wav"))]
        files = [f for c in cars for f in sorted((c / "distributed" / "noise").glob("*.wav"))]
        self.noise = []
        for _ in range(n_noise):
            f = files[rng.integers(len(files))]; info = sf.info(f)
            s = int(rng.integers(0, max(1, info.frames - WIN)))
            x, sr = sf.read(f, start=s, frames=WIN, dtype="float32", always_2d=True)
            x = x[:, rng.integers(x.shape[1])]
            if len(x) == WIN and sr == SR:
                self.noise.append(x)
        print(f"in-car augmentation: {len(self.irs)} cabin IRs, {len(self.radio)} radio IRs, {len(self.noise)} noise crops")

    @staticmethod
    def _ir(f):
        x, sr = sf.read(f, dtype="float32", always_2d=True); assert sr == SR
        return x / (np.abs(x).max(0, keepdims=True) + 1e-9)    # (len, mics)

    def __call__(self, x, music):
        r = self.rng; rms0 = np.sqrt(np.mean(x ** 2)) + 1e-6
        if r.random() < 0.8:
            bank = self.radio if music and r.random() < 0.6 else self.irs
            ir = bank[r.integers(len(bank))]; ir = ir[:, r.integers(ir.shape[1])]
            x = fftconvolve(x, ir)[: len(x)].astype(np.float32)
            if bank is self.irs and r.random() < 0.5:           # heard through the car body
                x = sosfilt(butter(2, r.uniform(800, 4000), fs=SR, output="sos"), x).astype(np.float32)
            x *= rms0 / (np.sqrt(np.mean(x ** 2)) + 1e-6)
        if r.random() < 0.9:
            n = self.noise[r.integers(len(self.noise))]
            snr = r.uniform(-3, 20)
            x = x + n * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(n ** 2)) + 1e-6)) * 10 ** (-snr / 20)
        x = x * 10 ** (r.uniform(-10, 10) / 20)
        return np.clip(x, -1, 1).astype(np.float32)


def mix_labels(a, b):
    y = np.where((a == 1) | (b == 1), 1, np.where((a == 0) & (b == 0), 0, -1))
    return y.astype(np.int8)


# ---------------------------------------------------------------------------------------------------- model
class FT(torch.nn.Module):
    def __init__(self, device, layers):
        super().__init__()
        m, self.fe = run_ast.load_model("cpu")
        self.ast = m.audio_spectrogram_transformer
        old = m.classifier                                     # ASTMLPHead: layernorm + dense(768 -> 527)
        self.norm = old.layernorm
        self.head = torch.nn.Linear(768, C)
        idx = {v: int(k) for k, v in m.config.id2label.items()}
        with torch.no_grad():
            self.head.weight.zero_(); self.head.bias.fill_(-4.0)
            for c in CATS:
                rows = [idx[n] for n in KARAN.get(c, [])] if not c.startswith("_") else []
                if rows:
                    self.head.weight[CI[c]] = old.dense.weight[rows].mean(0)
                    self.head.bias[CI[c]] = old.dense.bias[rows].mean()
        for p in self.parameters():
            p.requires_grad = False
        train = list(self.ast.encoder.layer[-layers:]) + [self.ast.layernorm, self.norm, self.head]
        for mod in train:
            for p in mod.parameters():
                p.requires_grad = True
        self.to(device); self.device = device

    def forward(self, wavs):
        x = self.fe(list(wavs), sampling_rate=SR, return_tensors="pt")["input_values"].to(self.device)
        return self.head(self.norm(self.ast(x).pooler_output))


# ---------------------------------------------------------------------------------------------------- train
def train(a):
    out = Path(a.out).expanduser(); rng = np.random.default_rng(0); torch.manual_seed(0)
    z = np.load(out / "excerpts.npz")
    X, Y, src = z["audio"], z["labels"], z["source"]
    music = Y[:, CI["music"]] == 1
    n = len(X); perm = rng.permutation(n); nv = max(200, n // 25)
    val, tr = perm[:nv], perm[nv:]
    aug = InCar(Path(a.sound).expanduser() / "cavemove" / "cavemove_dataset", rng)
    model = FT(a.device, a.layers)
    Yt = Y[tr]; M = Yt >= 0
    pos = ((Yt == 1) & M).sum(0); neg = ((Yt == 0) & M).sum(0)
    pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 10), dtype=torch.float32, device=a.device)
    trained = [c for c in CATS if pos[CI[c]] > 0]
    print(f"{len(tr)} train / {len(val)} val clips; trained categories: {trained}", flush=True)
    head_p = list(model.head.parameters()) + list(model.norm.parameters())
    body_p = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in head_p)]
    opt = torch.optim.AdamW([{"params": head_p, "lr": a.lr_head}, {"params": body_p, "lr": a.lr_body}], weight_decay=0.01)
    steps = a.epochs * (len(tr) // a.batch); warm = min(300, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / steps))))

    def batch(ids, augment):
        wavs, ys = [], []
        for i in ids:
            off = int(rng.integers(0, EX - WIN + 1)) if augment else (EX - WIN) // 2
            x = X[i, off:off + WIN].astype(np.float32) / 32767; y = Y[i]
            if augment and rng.random() < 0.3:
                j = tr[rng.integers(len(tr))]; o2 = int(rng.integers(0, EX - WIN + 1))
                x2 = X[j, o2:o2 + WIN].astype(np.float32) / 32767
                x = x + x2 * 10 ** (rng.uniform(-5, 5) / 20); y = mix_labels(y, Y[j])
            if augment:
                x = aug(x, music[i])
            wavs.append(x); ys.append(y)
        y = torch.tensor(np.stack(ys).astype(np.float32), device=a.device)
        return wavs, y.clamp_min(0), (y >= 0).float()

    def loss_fn(logit, y, m):
        l = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=pw, reduction="none")
        return (l * m).sum() / m.sum().clamp_min(1)

    def validate():
        model.eval(); L, P = [], []
        with torch.no_grad():
            for b in np.array_split(val, max(1, len(val) // a.batch)):
                w, y, m = batch(b, False); lg = model(w); L.append(loss_fn(lg, y, m).item()); P.append(torch.sigmoid(lg).cpu().numpy())
        P = np.concatenate(P); Yv = Y[val]; aps = {}
        for c in trained:
            k = Yv[:, CI[c]] >= 0; yy, pp = Yv[k, CI[c]], P[k, CI[c]]
            if yy.sum() >= 3:
                o = np.argsort(-pp); hits = yy[o] == 1
                aps[c] = round(float((np.cumsum(hits)[hits] / (np.flatnonzero(hits) + 1)).mean()), 3)
        model.train()
        return float(np.mean(L)), aps

    vl, aps = validate(); print(f"before training: val loss {vl:.4f}  mean AP {np.mean(list(aps.values())):.3f}", flush=True)
    step, t0 = 0, time.time()
    model.train()
    for ep in range(1, a.epochs + 1):
        order = rng.permutation(tr)
        for k in range(0, len(order) - a.batch + 1, a.batch):
            w, y, m = batch(order[k:k + a.batch], True)
            loss = loss_fn(model(w), y, m)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{steps}  loss {loss.item():.4f}  {step * a.batch / (time.time() - t0):.1f} clips/s", flush=True)
        vl, aps = validate()
        print(f"epoch {ep}: val loss {vl:.4f}  mean AP {np.mean(list(aps.values())):.3f}  {aps}", flush=True)
        torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "layers": a.layers, "trained": trained},
                   out / f"ckpt_ep{ep}.pt")


# ---------------------------------------------------------------------------------------------------- infer
def infer(a):
    out = Path(a.out).expanduser(); ck = torch.load(a.ckpt or sorted(out.glob("ckpt_ep*.pt"))[-1], weights_only=False)
    model = FT(a.device, ck["layers"]); model.load_state_dict(ck["state"]); model.eval(); trained = ck["trained"]
    from transformers import AutoConfig
    lab = AutoConfig.from_pretrained(run_ast.NAME).id2label; idx = {v: int(k) for k, v in lab.items()}
    for d in ("cats_ft", "cats_ftmax"):
        (out / d).mkdir(exist_ok=True)
    anns = [json.loads(l) for l in (Path(a.data) / "annotations.jsonl").read_text().splitlines() if l.strip()]
    for ann in anns:
        cid = ann["clip_id"]; dst = out / "cats_ft" / f"{cid}.npz"
        zz = np.load(Path(a.zs) / f"{cid}.npz"); ts = zz["times"]; p = zz["probs"].astype(np.float32)
        ZS = np.stack([p[:, [idx[n] for n in KARAN[c]]].max(1) if KARAN.get(c) else np.zeros(len(ts), np.float32) for c in CATS], 1)
        if dst.exists():
            P = np.load(dst)["P"]
        else:
            pcm, sr = sf.read(Path(a.data) / "audio" / f"{cid}.flac", dtype="float32"); assert sr == SR
            pad = np.pad(pcm, (SR, SR)); P = []
            assert np.allclose(ts, run_ast.centres(ann, 0.5))
            with torch.no_grad():
                for i in range(0, len(ts), 64):
                    w = [pad[int(round(t * SR)):int(round(t * SR)) + WIN] for t in ts[i:i + 64]]
                    P.append(torch.sigmoid(model(w)).cpu().numpy())
            P = np.concatenate(P)
            for c in CATS:
                if c not in trained:
                    P[:, CI[c]] = ZS[:, CI[c]]
            np.savez(dst, times=ts, P=P)
        np.savez(out / "cats_ftmax" / f"{cid}.npz", times=ts, P=np.maximum(P, ZS))
        print(f"{cid}: {len(ts)} windows", flush=True)
    for d in ("cats_ft", "cats_ftmax"):
        print(f"== {d}", flush=True)
        subprocess.run([sys.executable, "-I", str(Path(__file__).parent / "tune_twofold.py"), "cats", "--data", a.data,
                        "--probs", str(out / d), "--out", str(out / f"score_{d}"), "--ast-decoder", "raw"], check=True)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("--sound", required=True); p.add_argument("--out", required=True)
    p.add_argument("--sonyc-scores"); p.add_argument("--us8k-neg", type=float, default=0.3)
    p = sp.add_parser("train"); p.add_argument("--sound", required=True); p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, default=4); p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32); p.add_argument("--lr-head", type=float, default=5e-4)
    p.add_argument("--lr-body", type=float, default=2e-5); p.add_argument("--device", default="mps")
    p = sp.add_parser("infer"); p.add_argument("--data", required=True); p.add_argument("--zs", required=True)
    p.add_argument("--out", required=True); p.add_argument("--ckpt"); p.add_argument("--device", default="mps")
    a = ap.parse_args()
    {"prep": prep, "train": train, "infer": infer}[a.cmd](a)


if __name__ == "__main__":
    main()
