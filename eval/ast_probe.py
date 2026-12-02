"""AST + probe on test-v1: a linear layer on AST's 527 AudioSet scores (with +-1 s of context) that outputs the 21
test-set categories every hop (0.5 s), scored with the same decoder / scorer as everything else.

    python eval/ast_probe.py --data DATA --probs AST_NPZ_DIR --out OUT [--context 2]

PREVIEW ONLY: there is no training split, so this trains on test-v1 itself, two-fold (eval/folds.json):
  outer: train the probe on fold A, score fold B, and swap;
  inner: thresholds for the scored fold are tuned on out-of-fold predictions *inside the training fold*
         (training fold split in two by clip), so the scored fold is never used for weights or thresholds.
Rare categories have few training events per fold, so per-category numbers are noisy.

Frame targets: a frame (window centre t) is positive for a category if a reference event of that category spans
[start - hop/2, max(end, start + hop/2) + hop/2] around t. Frames outside coverage, or inside an ignore span of that
category, are masked out of the loss.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import score as S  # noqa: E402
from tune_twofold import GRID, decode_cat  # noqa: E402


def load_clip(npz, ann, cats, ctx, zs_idx):
    z = np.load(npz); t = z["times"]; p = z["probs"].astype(np.float32).clip(1e-4, 1 - 1e-4)
    ZS = np.stack([p[:, ix].max(1) if ix else np.zeros(len(t), np.float32) for ix in zs_idx], 1)
    x = np.log(p / (1 - p))                                   # logits
    hop = float(np.round(np.min(np.diff(t)), 3))
    # neighbours by time (frames are a sparse grid over coverage; missing neighbours -> the frame itself)
    k = np.round(t / hop).astype(int); pos = {v: i for i, v in enumerate(k)}
    feats = []
    for d in range(-ctx, ctx + 1):
        idx = np.array([pos.get(v + d, i) for i, v in enumerate(k)])
        feats.append(x[idx])
    X = np.concatenate(feats, 1)
    Y = np.zeros((len(t), len(cats)), np.float32); M = np.zeros_like(Y)
    cov = ann["coverage"]; h = hop / 2
    inside = np.array([any(s <= tt < e for s, e in cov) for tt in t])
    M[inside] = 1
    for e in ann["events"]:
        if e["category"] not in cats:
            continue
        j = cats.index(e["category"])
        Y[(t >= e["start"] - h) & (t <= max(e["end"], e["start"] + h) + h), j] = 1
    for g in ann["ignore"]:
        if g["category"] in cats:
            M[(t >= g["start"]) & (t <= g["end"]), cats.index(g["category"])] = 0
    return t, hop, X, Y, M, ZS


def train(X, Y, M, epochs=40, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    Xt = torch.tensor((X - mu) / sd); Yt = torch.tensor(Y); Mt = torch.tensor(M)
    lin = torch.nn.Linear(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=wd)
    n = len(Xt)
    for _ in range(epochs):
        for b in torch.randperm(n).split(1024):
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(lin(Xt[b]), Yt[b], reduction="none") * Mt[b]).sum() / Mt[b].sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
    lin.eval()
    return lambda Z: torch.sigmoid(lin(torch.tensor((Z - mu) / sd))).detach().numpy()


def to_dense(t, hop, p, dur):
    fps = 1 / hop; T = int(np.ceil(dur * fps)) + 1
    d = np.zeros((T, p.shape[1]), np.float32); d[np.round(t * fps).astype(int).clip(0, T - 1)] = p
    return fps, d


def decode_all(pred, ids, cats, on):
    return {cid: [{**e, "category": c} for j, c in enumerate(cats)
                  for e in decode_cat(pred[cid][1][:, j], pred[cid][0], on[c], gap=0.0, min_dur=0.0, smooth=1)]
            for cid in ids}


def tune_thresholds(pred, ids, ctype, clips, cats, return_f1=False):
    on, f1s = {}, {}
    for j, c in enumerate(cats):
        best = (-1.0, GRID[-1])
        for th in GRID:
            ev = {cid: [{**e, "category": c} for e in decode_cat(pred[cid][1][:, j], pred[cid][0], th, gap=0.0, min_dur=0.0, smooth=1)] for cid in ids}
            tp = fp = fn = 0
            for cid in ids:
                v = S.score_clip(clips[cid], ev[cid], {c: ctype[c]})[c]; tp += v[0]; fp += v[1]; fn += v[2]
            f = S.f1(tp, fp, fn); f = 0.0 if np.isnan(f) else f
            if f >= best[0]:
                best = (f, th)
        on[c] = best[1]; f1s[c] = best[0]
    return (on, f1s) if return_f1 else on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--probs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--context", type=int, default=2, help="neighbouring frames on each side (2 x 0.5 s = 1 s)")
    ap.add_argument("--folds", default=str(Path(__file__).parent / "folds.json"))
    ap.add_argument("--map", default=str(Path(__file__).parent / "audioset_map_karan.json"))
    ap.add_argument("--hybrid", action="store_true",
                    help="per category, keep the zero-shot mapping unless the probe beats it on the training fold")
    a = ap.parse_args()
    ctype, clips = S.load_data(a.data); cats = list(ctype)
    folds = json.loads(Path(a.folds).read_text())
    from transformers import AutoConfig
    lab = AutoConfig.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").id2label
    idx = {v: int(k) for k, v in lab.items()}; mp = json.loads(Path(a.map).read_text())
    zs_idx = [[idx[n] for n in mp.get(c, [])] for c in cats]
    D = {cid: load_clip(Path(a.probs) / f"{cid}.npz", clips[cid], cats, a.context, zs_idx) for cid in clips}

    def fit(ids):
        return train(np.concatenate([D[c][2] for c in ids]), np.concatenate([D[c][3] for c in ids]), np.concatenate([D[c][4] for c in ids]))

    def predict(model, ids):
        return {c: to_dense(D[c][0], D[c][1], model(D[c][2]), clips[c]["duration_s"]) for c in ids}

    preds, chosen = {}, {}
    for tr, te in (("A", "B"), ("B", "A")):
        ids = sorted(folds[tr]); inner = (ids[0::2], ids[1::2])
        oof = {}
        for k in (0, 1):                                      # out-of-fold predictions inside the training fold
            oof.update(predict(fit(inner[1 - k]), inner[k]))
        on, f_probe = tune_thresholds(oof, ids, ctype, clips, cats, True)
        test_pred = predict(fit(ids), folds[te])
        use = {c: "probe" for c in cats}
        if a.hybrid:
            zs = {c: to_dense(D[c][0], D[c][1], D[c][5], clips[c]["duration_s"]) for c in clips}
            on_zs, f_zs = tune_thresholds({c: zs[c] for c in ids}, ids, ctype, clips, cats, True)
            for j, c in enumerate(cats):
                if f_zs[c] > f_probe[c]:
                    use[c] = "zero-shot"; on[c] = on_zs[c]
                    for cid in folds[te]:
                        test_pred[cid][1][:, j] = zs[cid][1][:, j]
        chosen[f"for_{te}"] = {c: {"source": use[c], "on": on[c]} for c in cats}
        preds.update(decode_all(test_pred, folds[te], cats, on))
        print(f"trained on {tr} ({len(ids)} clips), scored {te}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "preds.jsonl", "w") as f:
        for cid in sorted(preds):
            f.write(json.dumps({"clip_id": cid, "events": sorted(preds[cid], key=lambda e: e["start"])}) + "\n")
    (out / "thresholds.json").write_text(json.dumps(chosen, indent=1))
    res = {n: S.score(ctype, clips, preds, sorted(c for c in clips if fn(clips[c]))) for n, fn in S.SUBSETS.items()}
    (out / "score.json").write_text(json.dumps(res, indent=1))
    for n, r in res.items():
        print(f"{n:16s} clips={r['n_clips']:3d}  headline F1={r['headline']:.3f}")


if __name__ == "__main__":
    main()
