"""Two-fold threshold tuning + scoring on test-v1 (dataset card: tune on one half, score the other, swap).

    python eval/tune_twofold.py arcsound --data DATA --probs DIR_OF_F32 --model model --out OUT
    python eval/tune_twofold.py ast      --data DATA --probs DIR_OF_NPZ [--map eval/audioset_map.json] --out OUT
        [--shift SHIFTS.json | --tune-shift]

Both systems go through the same decoder (Arc Sound's: 3-frame smoothing, hysteresis with off = 0.6 x on, gap merge,
minimum duration). Arc Sound uses its own per-category decoder settings from arcsound_meta.json (decode.per_cat:
off_ratio, smooth, gap, min_dur, refine), with only `on` tuned. For an Arc Sound 2.0 model the references are
folded to its 19 categories (score.FOLD_V06). Per category, the presence threshold `on` is picked on one fold and applied to the other.
Arc Sound keeps its onset/offset refinement for impulsive categories; AST has no boundary outputs.

--tune-shift (AST only): also learn a per-category onset shift on the tuning fold (median signed onset error of
loosely matched events), applied to the other fold. Tests whether AST's timing error is a fixable bias.
Writes OUT/preds.jsonl, OUT/thresholds.json, OUT/score.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import score as S  # noqa: E402

GRID = [0.02, 0.03, 0.05, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
SHIFT_COLLAR = 3.0


# ------------------------------------------------------------------ decoding (mirrors python/arcsound/model.py decode)
def decode_cat(p, fps, on, off_ratio=0.6, gap=0.5, min_dur=0.3, O=None, F=None, smooth=3):
    if smooth > 1:
        p = np.convolve(p, np.ones(smooth) / smooth, "same")
    off = off_ratio * on
    above_on, above_off = p >= on, p >= off
    segs, t, T = [], 0, len(p)
    starts = np.flatnonzero(above_on)
    i = 0
    while i < len(starts):
        t0 = starts[i]
        rest = np.flatnonzero(~above_off[t0:])
        t1 = t0 + (rest[0] if len(rest) else T - t0)
        segs.append([t0, t1])
        i = np.searchsorted(starts, t1)
    merged = []
    for s in segs:
        if merged and (s[0] - merged[-1][1]) / fps <= gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    ev = []
    for a, b in merged:
        if (b - a) / fps < min_dur:
            continue
        s, e = a / fps, b / fps
        if O is not None:
            lo, hi = max(a - fps, 0), min(a + fps, T)
            if O[lo:hi].max() > 0.3:
                s = (lo + int(O[lo:hi].argmax())) / fps
            lo, hi = max(b - int(1.5 * fps), 0), min(b + int(1.5 * fps), T)
            if F[lo:hi].max() > 0.3:
                e = max((lo + int(F[lo:hi].argmax())) / fps, s + 0.3)
        ev.append({"start": round(s, 2), "end": round(e, 2), "score": float(p[a:b].max())})
    return ev


def decode_peaks(p, fps, on, length=0.5):
    """one event per local maximum of the raw score above `on`, timed at the peak. For a window centred on each
    moment the score peaks when the sound sits in the window's centre, so the peak marks when the sound happened,
    and two separate peaks are two separate sounds."""
    q = np.concatenate([[-1.0], p, [-1.0]])
    pk = np.flatnonzero((q[1:-1] >= on) & (q[1:-1] > q[:-2]) & (q[1:-1] >= q[2:]))
    return [{"start": round(t / fps, 2), "end": round(t / fps + length, 2), "score": float(p[t])} for t in pk]


# ------------------------------------------------------------------ per-system frame sources
class ArcSource:
    def __init__(self, probs_dir, model_dir, fold=None):
        self.meta = json.loads((Path(model_dir) / "arcsound_meta.json").read_text())
        self.cats = self.meta["categories"]; self.dir = Path(probs_dir); self.fps = 10
        self.imp = set(self.meta["impulsive"]); self.cache = {}
        # a model that still has a folded category's head (1.x under --fold): it joins the new category by max
        self.fold = [(self.cats.index(o), self.cats.index(n)) for o, n in (fold or {}).items() if o in self.cats and n in self.cats]

    def frames(self, cid):
        if cid not in self.cache:
            x = np.fromfile(self.dir / f"{cid}.f32", dtype="<f4").reshape(-1, 3, len(self.cats))
            for o, n in self.fold:
                x[:, :, n] = np.maximum(x[:, :, n], x[:, :, o])
            self.cache[cid] = x
        return self.cache[cid]

    def events(self, cid, cat, on):
        j = self.cats.index(cat); x = self.frames(cid); dc = self.meta["decode"]
        pc = (dc.get("per_cat") or {}).get(cat) or {}
        refine = pc.get("refine", cat in self.imp)
        return decode_cat(x[:, 0, j], 10, on, pc.get("off_ratio", dc["off_ratio"]), pc.get("gap", dc["gap"]),
                          pc.get("min_dur", dc["min_dur"]), x[:, 1, j] if refine else None, x[:, 2, j] if refine else None,
                          smooth=pc.get("smooth", dc.get("smooth", 3)))

    def shipped(self, cat):
        return self.meta["decode"]["on"][cat]


class ASTSource:
    """decoder: 'arc' = Arc Sound's decoder unchanged (3-frame smoothing, gap merge, minimum length);
    'raw' = same hysteresis without smoothing, gap merge or minimum length;
    'peaks' = event categories decoded as score peaks (decode_peaks), segment categories as 'raw'."""
    def __init__(self, probs_dir, map_path, durations, ctype=None, decoder="arc", fold=None):
        self.ctype, self.decoder, self.fold = ctype or {}, decoder, fold or {}
        mp = json.loads(Path(map_path).read_text())
        from transformers import AutoConfig
        lab = AutoConfig.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").id2label
        idx = {v: int(k) for k, v in lab.items()}
        self.cls = {c: [idx[n] for n in names] for c, names in mp.items() if not c.startswith("_")}
        self.derived = mp.get("_derived", {})
        self.dir = Path(probs_dir); self.dur = durations; self.cache = {}

    def frames(self, cid):
        if cid not in self.cache:
            z = np.load(self.dir / f"{cid}.npz"); t, p = z["times"], z["probs"].astype(np.float32)
            hop = float(np.round(np.min(np.diff(t)), 3)) if len(t) > 1 else 0.5
            fps = 1 / hop; T = int(np.ceil(self.dur[cid] * fps)) + 1
            out = {}
            for c, ids in self.cls.items():
                d = np.zeros(T, np.float32); d[np.round(t * fps).astype(int).clip(0, T - 1)] = p[:, ids].max(1); out[c] = d
            for c, parts in self.derived.items():
                out[c] = np.max([out[q] for q in parts], 0)
            for o, n in self.fold.items():          # --fold: a folded category's score joins the new one by max
                if o in out:
                    q = out.pop(o); out[n] = np.maximum(out[n], q) if n in out else q
            self.cache[cid] = (fps, out)
        return self.cache[cid]

    def events(self, cid, cat, on):
        fps, out = self.frames(cid)
        if cat not in out:          # no AudioSet classes mapped (e.g. 'incident' in audioset_map.json): never detected
            return []
        # same decoder settings as Arc Sound's defaults; the 3-frame smoothing spans 1.5 s at 2 fps
        if self.decoder == "arc":
            return decode_cat(out[cat], fps, on)
        if self.decoder == "peaks" and self.ctype.get(cat) == "event":
            return decode_peaks(out[cat], fps, on)
        return decode_cat(out[cat], fps, on, gap=0.0, min_dur=0.0, smooth=1)


class CatSource:
    """precomputed per-category scores: DIR/<clip>.npz with times (T,) and P (T, 21) in categories.json order"""
    def __init__(self, probs_dir, cats, durations, decoder="raw"):
        self.dir, self.cats, self.dur, self.decoder, self.cache = Path(probs_dir), cats, durations, decoder, {}

    def events(self, cid, cat, on):
        if cid not in self.cache:
            z = np.load(self.dir / f"{cid}.npz"); t, P = z["times"], z["P"].astype(np.float32)
            hop = float(np.round(np.min(np.diff(t)), 3)); fps = 1 / hop; T = int(np.ceil(self.dur[cid] * fps)) + 1
            d = np.zeros((T, P.shape[1]), np.float32); d[np.round(t * fps).astype(int).clip(0, T - 1)] = P
            self.cache[cid] = (fps, d)
        fps, d = self.cache[cid]; p = d[:, self.cats.index(cat)]
        if self.decoder == "arc":
            return decode_cat(p, fps, on)
        return decode_cat(p, fps, on, gap=0.0, min_dur=0.0, smooth=1)


# ------------------------------------------------------------------ tuning
def cat_f1(ctype, clips, cat, preds_by_clip, ids):
    tp = fp = fn = 0
    for cid in ids:
        v = S.score_clip(clips[cid], preds_by_clip.get(cid, []), {cat: ctype[cat]})[cat]
        tp += v[0]; fp += v[1]; fn += v[2]
    return S.f1(tp, fp, fn)


def onset_errors(clips, cat, preds_by_clip, ids, collar=SHIFT_COLLAR):
    """signed (pred - ref) onset errors of one-to-one matches within a loose collar, nearest first"""
    errs = []
    for cid in ids:
        ref = [e["start"] for e in clips[cid]["events"] if e["category"] == cat]
        hyp = [e["start"] for e in preds_by_clip.get(cid, [])]
        pairs = sorted((abs(h - r), i, j) for i, r in enumerate(ref) for j, h in enumerate(hyp) if abs(h - r) <= collar)
        ur, uh = set(), set()
        for _, i, j in pairs:
            if i not in ur and j not in uh:
                ur.add(i); uh.add(j); errs.append(hyp[j] - ref[i])
    return errs


def shifted(evs, d):
    return [{**e, "start": round(e["start"] - d, 2), "end": round(e["end"] - d, 2)} for e in evs]


def tune_one(args):
    src, ctype, clips, cat, tune_ids, tune_shift = args
    best = (-1, None, 0.0)
    for on in GRID:
        preds = {cid: [{**e, "category": cat} for e in src.events(cid, cat, on)] for cid in tune_ids}
        d = 0.0
        if tune_shift and ctype[cat] == "event":
            errs = onset_errors(clips, cat, preds, tune_ids)
            d = float(np.median(errs)) if len(errs) >= 3 else 0.0
            preds = {k: shifted(v, d) for k, v in preds.items()}
        f = cat_f1(ctype, clips, cat, preds, tune_ids)
        f = 0.0 if np.isnan(f) else f
        # ties (incl. a category absent from the tuning fold, where every threshold scores 0) go to the higher
        # threshold: with no evidence, stay conservative rather than flood the other fold with false alarms
        if f >= best[0]:
            best = (f, on, d)
    return cat, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=["arcsound", "ast", "cats"]); ap.add_argument("--data", required=True)
    ap.add_argument("--probs", required=True); ap.add_argument("--model", default="model")
    ap.add_argument("--map", default=str(Path(__file__).parent / "audioset_map.json")); ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default=str(Path(__file__).parent / "folds.json"))
    ap.add_argument("--shipped", action="store_true", help="arcsound: decode with the shipped thresholds, no tuning")
    ap.add_argument("--tune-shift", action="store_true")
    ap.add_argument("--ast-decoder", choices=["arc", "raw", "peaks"], default="arc")
    ap.add_argument("--fold", action="store_true", help="score on Arc Sound 2.0's 19 categories (debris -> crash_impact, "
                    "vehicle_pass -> traffic); automatic for a 2.0 model")
    a = ap.parse_args()
    fold = S.FOLD_V06 if a.fold else None
    if a.system == "arcsound" and fold is None:
        fold = S.fold_for(json.loads((Path(a.model) / "arcsound_meta.json").read_text())["categories"], a.data)
    ctype, clips = S.load_data(a.data, fold)
    folds = json.loads(Path(a.folds).read_text())
    dur = {c: clips[c]["duration_s"] for c in clips}
    if a.system == "arcsound":
        src = ArcSource(a.probs, a.model, fold)
    elif a.system == "cats":
        src = CatSource(a.probs, list(ctype), dur, a.ast_decoder)
    else:
        src = ASTSource(a.probs, a.map, dur, ctype, a.ast_decoder, fold)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    preds, chosen = {c: [] for c in clips}, {}
    for tune, test in (("A", "B"), ("B", "A")):
        if a.shipped:
            res = {cat: (None, src.shipped(cat), 0.0) for cat in ctype}
        else:
            with Pool(8) as pool:
                res = dict(pool.map(tune_one, [(src, ctype, clips, cat, folds[tune], a.tune_shift) for cat in ctype]))
        chosen[f"tuned_on_{tune}"] = {c: {"on": v[1], "shift_s": round(v[2], 3), "tune_f1": v[0]} for c, v in res.items()}
        for cid in folds[test]:
            for cat, (_, on, d) in res.items():
                preds[cid] += [{**e, "category": cat} for e in shifted(src.events(cid, cat, on), d)]
    with open(out / "preds.jsonl", "w") as f:
        for cid, ev in preds.items():
            f.write(json.dumps({"clip_id": cid, "events": sorted(ev, key=lambda e: e["start"])}) + "\n")
    (out / "thresholds.json").write_text(json.dumps(chosen, indent=1))
    res = {n: S.score(ctype, clips, preds, sorted(c for c in clips if f(clips[c]))) for n, f in S.SUBSETS.items()}
    (out / "score.json").write_text(json.dumps(res, indent=1))
    for n, r in res.items():
        print(f"{n:16s} clips={r['n_clips']:3d}  headline F1={r['headline']:.3f}")


if __name__ == "__main__":
    main()
