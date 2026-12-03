# Evaluation on arc-sound-dashcam-test-v1

Scripts that score Arc Sound, and an off-the-shelf AudioSet model for comparison, on
[WhissleAI/arc-sound-dashcam-test-v1](https://huggingface.co/datasets/WhissleAI/arc-sound-dashcam-test-v1)
with the metric on its dataset card. Every system goes through the same decoder, threshold tuning and scorer.

## Run the released model

```bash
hf download WhissleAI/arc-sound-dashcam-test-v1 --repo-type dataset --local-dir DATA
cmake -S . -B build-shared -DCMAKE_BUILD_TYPE=Release -DARCSOUND_SHARED=ON && cmake --build build-shared -j
pip install numpy soundfile

# stream every clip through the C library; score the events it reports with its shipped decoder settings
python eval/run_arcsound.py --data DATA --model model --out OUT_ARC
# thresholds tuned two-fold (tune on one half of the clips, score the other, swap), as the dataset card asks
python eval/tune_twofold.py arcsound --data DATA --probs OUT_ARC/probs --model model --out OUT_ARC/twofold
```

The test set is audio only, so this measures the audio-only mode.

**Categories.** Arc Sound 2.0 has 19 categories: test-v1's `debris` is folded into `crash_impact` and `vehicle_pass`
into `traffic`. For a 2.0 model the scripts fold the reference labels the same way at score time (the dataset is
never edited): the label is renamed, and spans that the renaming makes overlap are joined. `--fold` does the same
for any other system, so that every system is scored on the same 19 categories; a model that still has the folded
outputs (1.x, AudioSet models) joins them to the new category by max.

## Compare with an AudioSet model

```bash
pip install torch transformers
# AST (MIT/ast-finetuned-audioset-10-10-0.4593): 2 s windows every 0.5 s, all 527 AudioSet scores saved per clip
python eval/run_ast.py --data DATA --out AST_RAW --device cuda      # or mps / cpu
# map AudioSet -> the test categories, tune thresholds two-fold, decode, score
python eval/tune_twofold.py ast --data DATA --probs AST_RAW --fold --out OUT_AST
# side-by-side tables: headline F1, per category, onset timing
python eval/compare_runs.py --data DATA --fold --out compare.md ast=OUT_AST arc=OUT_ARC/twofold
# any predictions file (one JSON line per clip: {"clip_id", "events": [{"category", "start", "end"}]})
python eval/score.py --data DATA --pred preds.jsonl [--fold] --json score.json
```

| File | What it does |
|---|---|
| `score.py` | The dataset-card metric: event categories matched one-to-one on onset within a 1 s collar, segment categories as 1 s segment F1, only inside `coverage`; `--fold` for the 2.0 categories |
| `run_arcsound.py` | Streams each clip through libarcsound; writes per-frame outputs, events and scores |
| `tune_twofold.py` | Shared decoder + two-fold threshold tuning, for Arc Sound and AST |
| `run_ast.py` | Runs `MIT/ast-finetuned-audioset-10-10-0.4593` as a sliding 2 s window |
| `audioset_map.json`, `audioset_map_derived.json` | Two AudioSet → test-category mappings (the second derives `incident` from the crash sounds) |
| `folds.json` | The two clip folds used for threshold tuning |
| `compare_runs.py` | Comparison tables across runs |

## Results

Arc Sound 2.0 (audio only: the test set has no video), 1.4 and AST on all 37 clips of test-v1, scored on 2.0's 19
categories (`--fold`), with these scripts (3 Dec 2026). Mean F1 over categories with at least 5 reference events; in
brackets, 95% paired bootstrap intervals over clips (2,000 resamples) for the difference to 2.0.

| System | Thresholds tuned two-fold | Shipped decoder settings |
|---|---|---|
| Arc Sound 2.0 | **0.349** | 0.385 |
| Arc Sound 1.4 | 0.337 (2.0 − 1.4: +0.011 [−0.014, +0.031]) | 0.407 (2.0 − 1.4: −0.022 [−0.050, +0.008]) |
| AST, AudioSet mapped (`audioset_map.json`) | 0.211 (2.0 − AST: +0.138 [+0.084, +0.171]) | – |

- On test-v1, audio only, 2.0 and 1.4 are level: neither difference is outside its interval. 2.0's gains are on the
  larger test-v2 set and with the camera (main README, Accuracy). 2.0's shipped settings were tuned on a development
  split with no test clips; 1.4's shipped thresholds come from its training run.
- Two-fold tuning gives 0 to `train`, `water` and `dog` for every system: one fold has too few of them to tune on,
  and the tuner then keeps the highest threshold.
- On the original 21 categories (no `--fold`), two-fold: 1.4 0.322, AST 0.195. These match the numbers this harness
  gave before 2.0, so the fold is the only change.
- Median onset error on matched events: 0.1 s for Arc Sound (crash, horn), 0.6–0.7 s for AST (2 s windows every 0.5 s).
- Run time: 9.1 h of audio in 19 minutes on one CPU core (Threadripper 3960X), through the C library.

Per category (two-fold, all 37 clips):

| Category | Arc Sound 2.0 | Arc Sound 1.4 | AST |
|---|---|---|---|
| crash_impact | 0.52 | **0.54** | 0.22 |
| glass_break | 0.17 | 0.20 | **0.21** |
| tire_skid | 0.30 | **0.43** | 0.25 |
| horn | **0.64** | 0.57 | 0.33 |
| siren | **0.43** | 0.29 | 0.41 |
| alarm_beep | **0.51** | 0.49 | 0.30 |
| train | 0.00 | 0.00 | **0.03** |
| scream_shout | 0.34 | **0.35** | 0.00 |
| dog | 0.00 | 0.00 | 0.00 |
| door | **0.17** | 0.09 | 0.09 |
| click_mech | **0.29** | 0.24 | 0.09 |
| engine | **0.30** | 0.18 | 0.19 |
| traffic | **0.60** | 0.59 | 0.44 |
| water | 0.00 | 0.00 | **0.02** |
| wind_rain | 0.65 | **0.68** | 0.51 |
| music | **0.74** | 0.73 | 0.67 |
| hum | 0.08 | **0.20** | 0.05 |
| incident | **0.56** | 0.49 | 0.00 |
