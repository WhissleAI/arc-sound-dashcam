"""AST + probe trained on EXTERNAL data only (no test-v1 audio in the weights), scored on all of test-v1.

    python eval/ast_probe_external.py --train DIR_OF_SONYC_NPZ --data DATA --probs AST_NPZ_DIR --out OUT

Training data: eval/sonyc_ast.py output (per clip: AST scores for five 2 s windows, clip-level labels, -1 = unknown).
Model: one linear layer on AST's 527 logits per 2 s window -> 21 categories. A clip is scored by its highest window
(multiple-instance learning), so clip-level labels still train a per-window detector. Categories the training data
never labels keep AST's hand mapping (eval/audioset_map_karan.json).

On test-v1 the probe runs on every 0.5 s window (same AST scores as the zero-shot run) and is decoded and scored
exactly like every other system: raw decoder, thresholds tuned two-fold on test-v1 (eval/folds.json), eval/score.py.
Writes OUT/cats/<clip>.npz (times, P[T, 21]) plus the usual preds.jsonl / thresholds.json / score.json.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from sonyc_ast import CATS  # noqa: E402


def logits(p):
    p = p.astype(np.float32).clip(1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def train_mil(X, Y, epochs=30, wd=1e-2, seed=0):
    """X: (N, W, 527) window logits, Y: (N, C) in {1, 0, -1}. Returns window-level predictor."""
    torch.manual_seed(seed)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-3
    Xt = torch.tensor((X - mu) / sd); Yt = torch.tensor(Y.astype(np.float32))
    M = (Yt >= 0).float(); Yt = Yt.clamp_min(0)
    pos = (Yt * M).sum(0); neg = ((1 - Yt) * M).sum(0)
    pw = (neg / pos.clamp_min(1)).clamp(1, 20)                 # rebalance rare positives
    lin = torch.nn.Linear(X.shape[-1], Y.shape[1])
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=wd)
    for _ in range(epochs):
        for b in torch.randperm(len(Xt)).split(256):
            clip_logit = lin(Xt[b]).max(1).values               # (B, C): best window
            l = torch.nn.functional.binary_cross_entropy_with_logits(clip_logit, Yt[b], pos_weight=pw, reduction="none")
            loss = (l * M[b]).sum() / M[b].sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
    lin.eval()
    return lambda Z: torch.sigmoid(lin(torch.tensor((Z - mu) / sd))).detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--probs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--map", default=str(Path(__file__).parent / "audioset_map_karan.json"))
    a = ap.parse_args()
    files = sorted(Path(a.train).glob("audio-*.npz"))
    Z = [np.load(f) for f in files]
    X = logits(np.concatenate([z["probs"] for z in Z])); Y = np.concatenate([z["labels"] for z in Z])
    trained = [c for j, c in enumerate(CATS) if (Y[:, j] == 1).any()]
    print(f"training clips: {len(X)} from {len(files)} archives; trained categories:",
          {c: int((Y[:, CATS.index(c)] == 1).sum()) for c in trained}, flush=True)
    model = train_mil(X, Y)

    from transformers import AutoConfig
    lab = AutoConfig.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").id2label
    idx = {v: int(k) for k, v in lab.items()}; mp = json.loads(Path(a.map).read_text())
    out = Path(a.out); (out / "cats").mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.probs).glob("tv1_*.npz")):
        z = np.load(f); p = z["probs"].astype(np.float32)
        P = np.stack([p[:, [idx[n] for n in mp[c]]].max(1) if mp.get(c) else np.zeros(len(p), np.float32) for c in CATS], 1)
        pr = model(logits(p))
        for c in trained:
            P[:, CATS.index(c)] = pr[:, CATS.index(c)]
        np.savez(out / "cats" / f.name, times=z["times"], P=P)
    # decode + two-fold thresholds + score, same as every other system
    subprocess.run([sys.executable, "-I", str(Path(__file__).parent / "tune_twofold.py"), "cats", "--data", a.data,
                    "--probs", str(out / "cats"), "--out", str(out), "--ast-decoder", "raw"], check=True)


if __name__ == "__main__":
    main()
