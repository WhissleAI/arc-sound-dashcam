"""Side-by-side comparison of scored systems (each a dir with score.json + preds.jsonl from tune_twofold / ast_probe*).

    python eval/compare_runs.py --data TEST_V1 --out compare.md name=DIR [name=DIR ...]

Tables: headline F1 (official: categories with >= 5 events; and without crash/skid/debris/incident, which no public
training data covers), per-category F1 on all clips, and a timing check for event categories: how many real sounds are
found at all within 3 s, and the median |onset error| of those.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import score as S  # noqa: E402
from tune_twofold import onset_errors  # noqa: E402

SKIP = {"crash_impact", "tire_skid", "debris", "incident"}


def f1_of(v):
    return v["f1"] if isinstance(v, dict) else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--fold", action="store_true", help="the runs were scored with --fold (Arc Sound 2.0 categories)")
    a = ap.parse_args()
    ctype, clips = S.load_data(a.data, S.FOLD_V06 if a.fold else None)
    sy = {}
    for s in a.systems:
        n, d = s.split("=", 1); d = Path(d).expanduser()
        if not (d / "score.json").exists():
            print(f"skip {n}: no score.json in {d}"); continue
        sc = json.loads((d / "score.json").read_text())
        pr = {}
        for l in (d / "preds.jsonl").read_text().splitlines():
            r = json.loads(l); pr[r["clip_id"]] = r["events"]
        sy[n] = (sc, pr)
    L = ["## Headline F1", "", "| System | All 37 | Non-compilation 31 | Held-out 11 | All 37, no crash/skid/debris/incident | Held-out 11, same |",
         "|---|---|---|---|---|---|"]
    for n, (sc, _) in sy.items():
        ex = []
        for sub in ("all", "held_out"):
            r = sc[sub]; cs = [c for c in r["scored_categories"] if c not in SKIP]
            ex.append(np.nanmean([f1_of(r["per_category"][c]) for c in cs]))
        L.append(f"| {n} | {sc['all']['headline']:.3f} | {sc['non_compilation']['headline']:.3f} | {sc['held_out']['headline']:.3f} | {ex[0]:.3f} | {ex[1]:.3f} |")
    cats = sy[next(iter(sy))][0]["all"]["scored_categories"]
    L += ["", "## Per-category F1 (all 37 clips)", "", "| Category | " + " | ".join(sy) + " |", "|---|" + "---|" * len(sy)]
    for c in cats:
        vals = [f1_of(sc["all"]["per_category"][c]) for sc, _ in sy.values()]
        best = np.nanmax(vals)
        L.append(f"| {c} | " + " | ".join(f"**{v:.2f}**" if v == best and v > 0 else f"{v:.2f}" for v in vals) + " |")
    ids = sorted(clips)
    L += ["", "## Timing (event categories, all clips): real sounds found within 3 s / median onset error", "",
          "| Category | real sounds | " + " | ".join(sy) + " |", "|---|---|" + "---|" * len(sy)]
    tot = {n: [0, []] for n in sy}
    for c in cats:
        if ctype[c] != "event":
            continue
        nref = sum(1 for cid in ids for e in clips[cid]["events"] if e["category"] == c)
        row = []
        for n, (_, pr) in sy.items():
            byc = {cid: [e for e in pr.get(cid, []) if e["category"] == c] for cid in ids}
            er = onset_errors(clips, c, byc, ids, collar=3.0)
            tot[n][0] += len(er); tot[n][1] += [abs(x) for x in er]
            row.append(f"{len(er)} / {np.median(np.abs(er)):.2f} s" if er else "0 / –")
        L.append(f"| {c} | {nref} | " + " | ".join(row) + " |")
    L.append("| **total** | | " + " | ".join(f"**{t[0]}** / {np.median(t[1]):.2f} s" for t in tot.values()) + " |")
    Path(a.out).expanduser().write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
