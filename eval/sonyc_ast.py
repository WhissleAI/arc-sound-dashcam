"""AST scores for SONYC-UST v2.3 (Zenodo 3966543, CC BY 4.0) as probe training data, one archive at a time.

    python eval/sonyc_ast.py --root SOUND_DATA/sonyc_ust --out OUT_DIR [--neg-frac 0.3]

Per archive (audio-0 ... audio-18): download -> unpack into its own empty folder -> keep the clips that have one of
our labels plus a random share of the rest as negatives -> AST on 2 s windows centred at 1, 3, 5, 7, 9 s (the same
2 s, trimmed-position AST as eval/run_ast.py) -> save OUT_DIR/audio-K.npz -> delete the archive and the audio.
Resumable: archives with an existing .npz are skipped.

Labels (SONYC clip-level presence -> test-v1 categories). Where the SONYC team verified a clip (annotator_id 0) that
verdict is used, otherwise the majority of the crowd annotators. SONYC labels say nothing about the other test-v1
categories, so those are stored as -1 (unknown, masked in training).
"""
import argparse
import csv
import shutil
import subprocess
import tarfile
from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

import sys
sys.path.insert(0, str(Path(__file__).parent))
import run_ast  # noqa: E402  same model set-up as the dashcam run

CATS = ["crash_impact", "glass_break", "tire_skid", "debris", "horn", "siren", "alarm_beep", "train", "scream_shout",
        "dog", "door", "click_mech", "engine", "vehicle_pass", "traffic", "thunder", "water", "wind_rain", "music",
        "hum", "incident"]
MAP = {  # SONYC presence column -> test-v1 category (several columns may feed one category: any = present)
    "5-1_car-horn_presence": "horn",
    "5-3_siren_presence": "siren",
    "5-4_reverse-beeper_presence": "alarm_beep",
    "5-2_car-alarm_presence": "alarm_beep",
    "7-2_person-or-small-group-shouting_presence": "scream_shout",
    "8-1_dog-barking-whining_presence": "dog",
    "6_music_presence": "music",
    "1_engine_presence": "engine",
}
TARGET = {"horn", "siren", "alarm_beep", "scream_shout", "dog", "music"}   # clips kept in full
CENTRES = [1.0, 3.0, 5.0, 7.0, 9.0]
URL = "https://zenodo.org/api/records/3966543/files/{}/content"


def zenodo_md5():
    import json
    import urllib.request
    rec = json.load(urllib.request.urlopen("https://zenodo.org/api/records/3966543"))
    return {f["key"]: f["checksum"].split(":", 1)[1] for f in rec["files"]}


def download(url, dst, md5, attempts=20):
    """resumable download (Zenodo drops long transfers), verified against Zenodo's MD5"""
    import hashlib
    import time
    for i in range(attempts):
        r = subprocess.run(["curl", "-s", "-L", "-C", "-", "--retry", "5", "--retry-all-errors", "-o", str(dst), url])
        if r.returncode == 0:
            h = hashlib.md5()
            with open(dst, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() == md5:
                return
            dst.unlink()                                       # corrupt: start over
        time.sleep(min(60, 5 * (i + 1)))
    raise RuntimeError(f"download failed after {attempts} attempts: {url}")


def clip_labels(ann_csv):
    rows = defaultdict(list)
    for r in csv.DictReader(open(ann_csv)):
        rows[r["audio_filename"]].append(r)
    out = {}
    for fn, rs in rows.items():
        ver = [r for r in rs if r["annotator_id"] == "0"]
        use = ver if ver else rs
        y = np.full(len(CATS), -1, np.int8)
        for col, cat in MAP.items():
            vals = [int(r[col]) for r in use if r.get(col, "-1") not in ("-1", "")]
            if not vals:
                continue
            pres = (np.mean(vals) >= 0.5) if not ver else (max(vals) == 1)
            j = CATS.index(cat); y[j] = max(y[j], int(pres))
        out[fn] = y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--neg-frac", type=float, default=0.3); ap.add_argument("--device", default="mps")
    ap.add_argument("--parallel", type=int, default=3, help="archives downloaded ahead in parallel")
    a = ap.parse_args()
    root, out = Path(a.root).expanduser(), Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    labels = clip_labels(root / "annotations.csv")
    md5 = zenodo_md5()
    rng = np.random.default_rng(0)
    m, fe = run_ast.load_model(a.device)
    SR = run_ast.SR
    from concurrent.futures import ThreadPoolExecutor
    todo = [f"audio-{k}" for k in range(19) if not (out / f"audio-{k}.npz").exists()]
    dl = root / "_dl"; dl.mkdir(exist_ok=True)
    pool, fut = ThreadPoolExecutor(max_workers=a.parallel), {}

    def fetch(name):
        tgz = dl / f"{name}.tar.gz"
        download(URL.format(f"{name}.tar.gz"), tgz, md5[f"{name}.tar.gz"])
        return tgz

    for i, name in enumerate(todo):
        for nxt in todo[i:i + a.parallel]:                      # keep at most `parallel` archives in flight
            work_n = root / f"_work_{nxt}"
            if nxt not in fut and not any((work_n / "unpacked").rglob("*.wav")):
                fut[nxt] = pool.submit(fetch, nxt)
        work = root / f"_work_{name}"; unpack = work / "unpacked"
        if not any(unpack.rglob("*.wav")) if unpack.exists() else True:   # reuse audio unpacked by an earlier run
            shutil.rmtree(work, ignore_errors=True); unpack.mkdir(parents=True)
            tgz = fut.pop(name).result()
            with tarfile.open(tgz) as t:
                t.extractall(unpack, filter="data")
            tgz.unlink()
        wavs = sorted(unpack.rglob("*.wav"))
        keep = []
        for w in wavs:
            y = labels.get(w.name)
            if y is None:
                continue
            pos = any(y[CATS.index(c)] == 1 for c in TARGET)
            if pos or rng.random() < a.neg_frac:
                keep.append((w, y))
        names, P, Y = [], [], []
        for w, y in keep:
            x, sr = sf.read(w, dtype="float32", always_2d=True); x = x.mean(1)
            if sr != SR:
                g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
            x = np.pad(x, (SR, SR + 10 * SR))[: 12 * SR]               # 1 s pad each side, length 10 s
            wins = [x[int(c * SR): int(c * SR) + 2 * SR] for c in CENTRES]
            inp = fe(wins, sampling_rate=SR, return_tensors="pt")["input_values"].to(a.device)
            with torch.no_grad():
                P.append(m(inp).logits.sigmoid().float().cpu().numpy().astype(np.float16))
            names.append(w.name); Y.append(y)
        np.savez(out / f"{name}.npz", names=np.array(names), probs=np.stack(P), labels=np.stack(Y))
        shutil.rmtree(work)
        print(f"{name}: {len(wavs)} clips, kept {len(keep)}", flush=True)


if __name__ == "__main__":
    main()
