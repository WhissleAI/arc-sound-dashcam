# Evaluation on arc-sound-dashcam-test-v1

Scripts that score Arc Sound and off-the-shelf AST on
[WhissleAI/arc-sound-dashcam-test-v1](https://huggingface.co/datasets/WhissleAI/arc-sound-dashcam-test-v1),
using the metric on the dataset card. Both systems go through the same decoder, threshold tuning and scorer.

## Core evaluation

```bash
# 0. Test set
huggingface-cli download WhissleAI/arc-sound-dashcam-test-v1 --repo-type dataset --local-dir DATA

# 1. Off-the-shelf AST: 2 s windows every 0.5 s, all 527 AudioSet scores saved per clip
python eval/run_ast.py --data DATA --out AST_RAW [--device mps]

# 2. Map AudioSet -> the 21 test categories, tune thresholds two-fold (eval/folds.json), decode, score
python eval/tune_twofold.py ast      --data DATA --probs AST_RAW --map eval/audioset_map_karan.json --out OUT_AST
python eval/tune_twofold.py arcsound --data DATA --probs ARC_F32 --model model --out OUT_ARC

# 3. Score any predictions file directly
python eval/score.py --data DATA --pred OUT_AST/preds.jsonl --json score.json

# 4. Side-by-side tables (headline F1, per category, onset timing)
python eval/compare_runs.py --data DATA --out compare.md ast=OUT_AST arc=OUT_ARC
```

| File | What it does |
|---|---|
| `score.py` | The dataset-card metric: event categories matched one-to-one on onset within a 1 s collar, only inside `coverage` |
| `run_ast.py` | Runs `MIT/ast-finetuned-audioset-10-10-0.4593` as a sliding 2 s window |
| `tune_twofold.py` | Shared decoder + two-fold threshold tuning for Arc Sound and AST |
| `audioset_map_karan.json`, `audioset_map_ours.json` | Two AudioSet → test-category mappings |
| `folds.json` | The two clip folds used for threshold tuning |
| `compare_runs.py` | Comparison tables across runs |

## Experiments: can AST catch up when trained on public data?

No test-set audio is used for training in these. Public clips (ESC-50, UrbanSound8K, FSD50K, SONYC-UST) are made
to sound in-car with CAVEMOVE cabin impulse responses and noise.

| File | What it does |
|---|---|
| `sonyc_ast.py`, `sonyc_audio.py` | Download SONYC-UST archive by archive, keep labelled clips, compute AST scores / 16 kHz audio |
| `ast_probe_external.py` | Linear probe on AST's 527 scores, trained on SONYC only |
| `ast_finetune.py` | Fine-tune AST's last 4 layers + a 21-category head on all public data |
| `ast_probe.py` | **Preview only:** probe trained two-fold on test-v1 itself (no separate training split exists) |

### Results (mean F1, 37 clips, this harness, 27 Nov 2026)

| System | All 37 | All 37, without crash / skid / debris / incident |
|---|---|---|
| AST, off the shelf | 0.199 | 0.214 |
| AST + probe (SONYC) | 0.219 | 0.239 |
| AST fine-tuned (public data, run 3) | 0.229 | 0.251 |
| Arc Sound | **0.322** | **0.290** |

- Training on public data closes about half the gap without crash/skid/debris (0.214 → 0.251 vs 0.290).
  No public dataset labels crash, skid or debris, which is where most of Arc Sound's lead comes from.
- AST + training beats Arc Sound on siren (0.48 vs 0.29) and matches it on wind/rain.
- Timing: Arc Sound's median onset error is 0.1 s; AST's is 0.6–0.7 s, trained or not (2 s windows every 0.5 s).

These numbers come from this harness on test-v1's 37 clips and aren't directly comparable to tables from
other scorers or splits (e.g. test-v2).
