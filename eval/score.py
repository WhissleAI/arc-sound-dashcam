"""Score sound-event predictions on WhissleAI/arc-sound-dashcam-test-v1, following the metric on the dataset card.

    python eval/score.py --data DATA_DIR --pred preds.jsonl [--clips tv1_000,tv1_001,...] [--json out.json]

preds.jsonl: one line per clip, {"clip_id": "tv1_000", "events": [{"category": ..., "start": s, "end": s}, ...]}.
A clip missing from preds.jsonl is scored as "predicted nothing".

Metric (dataset card, "Metric"):
  - only inside `coverage`;
  - event categories: one-to-one matching on onset within a 1 s collar, nearest onset first; predictions whose onset
    is outside coverage are dropped;
  - segment categories: F1 over 1 s segments; a second is positive if any event of that category overlaps it;
  - `ignore` spans: a prediction of that category inside one counts as neither hit nor false alarm;
  - headline: mean F1 over categories with >= 5 reference events, on all clips / non-crash-compilation clips /
    held-out-channel clips.

Choices the card leaves open (kept explicit so they can be checked against the reference numbers):
  - a 1 s segment [k, k+1) is "covered" if at least half of it lies inside coverage;
  - for segment categories, a covered second that overlaps an ignore span of that category is skipped entirely;
  - for event categories, a prediction whose onset falls in an ignore span of its category is removed before matching;
  - reference events whose onset lies outside coverage (3 in test-v1) are not counted.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

COLLAR = 1.0
MIN_REF = 5


def load_data(data_dir):
    d = Path(data_dir)
    cats = json.loads((d / "categories.json").read_text())
    ctype = {c["id"]: c["type"] for c in cats}
    clips = {}
    for line in (d / "annotations.jsonl").read_text().splitlines():
        if line.strip():
            a = json.loads(line)
            clips[a["clip_id"]] = a
    return ctype, clips


def load_preds(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["clip_id"]] = r["events"]
    return out


def _inside(t, spans):
    return any(s <= t < e for s, e in spans)


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def match_onsets(ref, hyp, collar=COLLAR):
    """number of one-to-one matches between onset lists, nearest pairs first."""
    pairs = sorted((abs(r - h), i, j) for i, r in enumerate(ref) for j, h in enumerate(hyp) if abs(r - h) <= collar)
    used_r, used_h, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_r and j not in used_h:
            used_r.add(i); used_h.add(j); n += 1
    return n


def score_clip(ann, hyp_events, ctype):
    """returns {category: [tp, fp, fn, n_ref]}"""
    cov = ann["coverage"]
    ign = defaultdict(list)
    for g in ann["ignore"]:
        ign[g["category"]].append((g["start"], g["end"]))
    ref_by = defaultdict(list)
    for e in ann["events"]:
        ref_by[e["category"]].append(e)
    hyp_by = defaultdict(list)
    for e in hyp_events:
        hyp_by[e["category"]].append(e)

    n_sec = int(math.ceil(ann["duration_s"]))
    covered = [sum(_overlap(k, k + 1, s, e) for s, e in cov) >= 0.5 for k in range(n_sec)]

    out = {}
    for cat, typ in ctype.items():
        ref, hyp = ref_by.get(cat, []), hyp_by.get(cat, [])
        if typ == "event":
            r_on = [e["start"] for e in ref if _inside(e["start"], cov)]
            h_on = [e["start"] for e in hyp if _inside(e["start"], cov) and not _inside(e["start"], ign[cat])]
            m = match_onsets(r_on, h_on)
            out[cat] = [m, len(h_on) - m, len(r_on) - m, len(r_on)]
        else:
            tp = fp = fn = 0
            for k in range(n_sec):
                if not covered[k] or any(_overlap(k, k + 1, s, e) > 0 for s, e in ign[cat]):
                    continue
                r = any(_overlap(k, k + 1, e["start"], e["end"]) > 0 for e in ref)
                h = any(_overlap(k, k + 1, e["start"], e["end"]) > 0 for e in hyp)
                tp += r and h; fp += h and not r; fn += r and not h
            out[cat] = [tp, fp, fn, len([e for e in ref if _inside(e["start"], cov)])]
    return out


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def score(ctype, clips, preds, clip_ids):
    tot = {c: [0, 0, 0, 0] for c in ctype}
    for cid in clip_ids:
        for c, v in score_clip(clips[cid], preds.get(cid, []), ctype).items():
            tot[c] = [a + b for a, b in zip(tot[c], v)]
    per = {c: {"f1": f1(*v[:3]), "tp": v[0], "fp": v[1], "fn": v[2], "n_ref": v[3]} for c, v in tot.items()}
    scored = [c for c in ctype if per[c]["n_ref"] >= MIN_REF]
    head = sum(per[c]["f1"] for c in scored) / len(scored)
    return {"headline": head, "n_clips": len(clip_ids), "scored_categories": scored, "per_category": per}


SUBSETS = {
    "all": lambda a: True,
    "non_compilation": lambda a: not a["crash_compilation_channel"],
    "held_out": lambda a: a["held_out_channel"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--pred", required=True)
    ap.add_argument("--clips", help="comma-separated clip ids to restrict to"); ap.add_argument("--json")
    a = ap.parse_args()
    ctype, clips = load_data(a.data)
    preds = load_preds(a.pred)
    keep = set(a.clips.split(",")) if a.clips else set(clips)
    res = {}
    for name, f in SUBSETS.items():
        ids = sorted(c for c in clips if c in keep and f(clips[c]))
        if ids:
            res[name] = score(ctype, clips, preds, ids)
    for name, r in res.items():
        print(f"{name:16s} clips={r['n_clips']:3d}  headline F1={r['headline']:.3f}  ({len(r['scored_categories'])} categories)")
    print()
    per = res["all"]["per_category"] if "all" in res else next(iter(res.values()))["per_category"]
    print(f"{'category':14s} {'type':8s} {'n_ref':>5s} {'F1':>6s} {'tp':>5s} {'fp':>5s} {'fn':>5s}")
    for c, v in per.items():
        print(f"{c:14s} {ctype[c]:8s} {v['n_ref']:5d} {v['f1']:6.3f} {v['tp']:5d} {v['fp']:5d} {v['fn']:5d}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
