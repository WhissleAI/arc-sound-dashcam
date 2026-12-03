"""Run Arc Sound (the C library, through python/arcsound/capi.py) over arc-sound-dashcam-test-v1 and score it.

    hf download WhissleAI/arc-sound-dashcam-test-v1 --repo-type dataset --local-dir DATA
    cmake -S . -B build-shared -DCMAKE_BUILD_TYPE=Release -DARCSOUND_SHARED=ON && cmake --build build-shared -j
    pip install numpy soundfile
    python eval/run_arcsound.py --data DATA --model model --out OUT

Each clip is streamed through the library in 0.1 s chunks, exactly as live audio would be (the test set is audio
only, so this is the audio-only mode). Writes:
  OUT/probs/<clip>.f32   every 10 Hz frame's presence / onset / offset (frames x 3 x C, float32), for tune_twofold.py
  OUT/preds.jsonl        the events the library reports with the decoder settings it ships with
  OUT/score.json         those events scored with the dataset card's metric (eval/score.py)
For an Arc Sound 2.0 model (19 categories) the references are folded to its categories (score.FOLD_V06).
Two-fold tuned thresholds, as the dataset card asks for comparisons: eval/tune_twofold.py arcsound --probs OUT/probs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "python"))
import score as S  # noqa: E402
from arcsound.capi import Model, Stream  # noqa: E402

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--model", default="model"); ap.add_argument("--out", required=True)
    ap.add_argument("--lib", help="path to libarcsound (default: $ARCSOUND_LIB, build-shared/, build/)")
    a = ap.parse_args()
    m = Model(a.model, lib=a.lib)
    fold = S.fold_for(m.cats, a.data)
    ctype, clips = S.load_data(a.data, fold)
    out = Path(a.out); (out / "probs").mkdir(parents=True, exist_ok=True)
    preds, t0, audio_s = {}, time.time(), 0.0
    for cid, ann in sorted(clips.items()):
        x, sr = sf.read(Path(a.data) / "audio" / f"{cid}.flac", dtype="float32", always_2d=True)
        if sr != SR:
            raise SystemExit(f"{cid}: {sr} Hz, expected {SR}")
        x = x.mean(1); audio_s += len(x) / SR
        s = Stream(m); ev = []
        for i in range(0, len(x), 1600):
            s.push(x[i:i + 1600]); ev += s.poll()
        s.flush(); ev += s.poll()
        s.probs().astype("<f4").tofile(out / "probs" / f"{cid}.f32")
        preds[cid] = sorted(ev, key=lambda e: e["start"])
        print(f"{cid}  {len(x) / SR:7.1f} s  {len(ev):4d} events", flush=True)
    with open(out / "preds.jsonl", "w") as f:
        for cid, ev in preds.items():
            f.write(json.dumps({"clip_id": cid, "events": ev}) + "\n")
    res = {n: S.score(ctype, clips, preds, sorted(c for c in clips if fn(clips[c]))) for n, fn in S.SUBSETS.items()}
    (out / "score.json").write_text(json.dumps(res, indent=1))
    print(f"\n{audio_s / 3600:.1f} h of audio in {time.time() - t0:.0f} s; shipped decoder settings"
          + (", references folded to the model's categories" if fold else ""))
    for n, r in res.items():
        print(f"{n:16s} clips={r['n_clips']:3d}  headline F1={r['headline']:.3f}  ({len(r['scored_categories'])} categories)")


if __name__ == "__main__":
    main()
