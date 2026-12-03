# arc-sound-dashcam: Arc Sound 2.0 for dashcams and car cabins (audio + road camera)

**Arc Sound** marks when sounds start and end in dashcam and in-cabin audio, and what they are: crashes, horns, sirens,
skids, glass, shouts and more, as a live timeline. **Version 2.0 is audio-visual**: give it the road camera too and
the same model hears better (mean event F1 0.340 → 0.372 on 63 held-out dashcam videos). Without a camera it runs as
an audio model, as before. This repository has the inference code:

- **`libarcsound`**: a native C library (C99 + libm, no other dependencies; OpenMP optional) with a streaming API.
  You push PCM in any chunk size, and camera frames if you have them, and get events back.
- **`arcsound_cli`**: a command-line tool for WAV files, ffmpeg pipes, live microphones and raw camera frames.
- **`python/arcsound`**: a small numpy reference implementation that the C library is tested against, and a ctypes
  binding for the C library (`arcsound.capi`).
- **`demo/`**: a browser demo that runs audio-only and audio + camera side by side on the C library.

The sound model is small (2.0 M parameters, 8 MB in float32) and causal: it never looks ahead. Audio-only, it runs on
small boards such as the Raspberry Pi. The audio-visual mode adds an image encoder (DINOv2-small, 22 M parameters,
43 MB in float16) that runs 5 times per second; that needs a desktop-class CPU or a fast ARM board
(see [Performance](#performance)).

## What's new in 2.0

| test-v2: 63 held-out dashcam videos, 2,913 verified events | mean event F1 |
|---|---|
| 1.4 (audio) | 0.315 |
| 2.0, audio only | 0.340 |
| **2.0, audio + road camera** | **0.372** |

Every model scored the same way, with thresholds tuned two-fold on the scored videos; confidence intervals and the
public test set are in [Accuracy](#accuracy).

- **Audio-visual mode.** Push camera frames (any size; 10 frames/s is enough) next to the audio. The library measures
  motion and shot cuts and, 5 times per second, runs an image encoder (DINOv2-small, in plain C) on the frame; a learned
  gate adds what it sees to the sound features. A stalled or covered camera never stalls the sound timeline.
- **What the camera helps** (test-v2, audio only → with camera): water 0.07 → 0.35, thunder 0.06 → 0.20, glass
  breaking 0.12 → 0.20, wind/rain 0.49 → 0.57, tyre skids 0.37 → 0.43. **What it costs:** crashes, 0.55 → 0.43
  (fewer false alarms but more misses), and the whole-incident span, 0.54 → 0.49.
- **One model file, two modes.** Audio-only streams run exactly as an audio model (Raspberry Pi class); camera streams
  add the image encoder. `demo/` runs both side by side in the browser.
- **19 categories:** `debris` is folded into `crash_impact` and `vehicle_pass` into `traffic`.
- Per-category decoder settings, a Python binding for the C library (`arcsound.capi`), and [`eval/`](eval/README.md)
  to score any model on the public test set.

## Categories

| group | categories |
|---|---|
| incident | `crash_impact` (includes debris), `glass_break`, `tire_skid`, `incident` (the whole crash sequence) |
| alerts | `horn`, `siren`, `alarm_beep`, `train` |
| people and animals | `scream_shout`, `dog` |
| vehicle | `door`, `click_mech`, `engine` |
| scene | `traffic` (includes passing vehicles), `thunder`, `water`, `wind_rain`, `music`, `hum` |

2.0 folds 1.x's `debris` into `crash_impact` and `vehicle_pass` into `traffic` (19 categories).

Each event has a start and end in seconds, a category, and a score: the peak presence probability inside the event.
Sounds can overlap, so a horn during traffic noise is reported as two events.

## Quickstart

```bash
git clone git@github.com:WhissleAI/arc-sound-dashcam.git && cd arc-sound-dashcam
./scripts/fetch_model.sh                  # -> ./model (sound model, meta, image encoder), SHA-256 checked
                                          #    model files are private: needs read access (see below)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure

# a video or any audio file, through ffmpeg
ffmpeg -loglevel error -i drive.mp4 -f s16le -ac 1 -ar 16000 - | ./build/arcsound_cli -
# a 16 kHz mono 16-bit WAV file, one JSON object per event
./build/arcsound_cli --json clip.wav
# live from a microphone (Linux / Raspberry Pi): on/off changes as they happen, events as they finish
arecord -q -f S16_LE -r 16000 -c 1 -t raw | ./build/arcsound_cli --live -

# audio + road camera: raw RGB frames at 10 frames/s (any size; 160x120 is enough) next to the 16 kHz audio
ffmpeg -loglevel error -i drive.mp4 -ac 1 -ar 16000 -c:a pcm_s16le drive.wav \
       -vf fps=10,scale=160:120 -pix_fmt rgb24 -f rawvideo drive.rgb
./build/arcsound_cli --video drive.rgb 160x120 10 drive.wav
```

Example output on the first 60 s of clip `tv1_000` of the public test set
[WhissleAI/arc-sound-dashcam-test-v1](https://huggingface.co/datasets/WhissleAI/arc-sound-dashcam-test-v1)
(`start end category score`; music and traffic rows left out):

```
    9.60    10.90  crash_impact  0.79
    9.60    12.30  incident      0.59
   11.50    11.80  scream_shout  0.52
   13.00    13.30  alarm_beep    0.33
   14.20    15.10  scream_shout  0.35
```

Reference labels in the same 60 s: crash_impact 9.5–9.7, incident 9.5–12.0, debris (now part of crash_impact)
9.6–12.0, scream_shout 14.1–15.0, click_mech 57.9–58.0. The public test set is audio only, so this example runs
audio-only.

The model files are distributed separately from this code, as release assets of a private repository. Ask Whissle Inc.
(ksingla@whissle.ai) for read access, then log in with `gh auth login` (or set `GITHUB_TOKEN`) before running
`scripts/fetch_model.sh`.

Options:

- `-m DIR`: the model directory (default `model`).
- `--threshold CAT=P`: change a category's presence threshold (repeatable). Lower finds more, higher is stricter.
- `--probs F`: write every frame's probabilities as float32 `frames x 3C`.
- `--video FRAMES.rgb WxH FPS`: audio-visual mode with packed rgb24 frames of size WxH at FPS frames/s, frame 0 at
  audio time 0.
- `--vis F.f32`: audio-visual mode with your own visual features (advanced, see `arcsound_push_vis`).
- `--threads N`: image-encoder threads (0 = all cores).

Python (numpy, plus ffmpeg on the PATH):

```bash
PYTHONPATH=python python -m arcsound drive.mp4 --json drive.events.json --srt drive.srt
```

The `.srt` file can be loaded as subtitles on top of the video to review the timeline.

Python with the C library (audio-visual mode included), after building it with `-DARCSOUND_SHARED=ON`:

```python
from arcsound.capi import Model, Stream
m = Model("model", vision=True)
s = Stream(m, video=True)
s.push_frame(t, rgb)          # (H, W, 3) uint8, t = seconds on the audio clock
s.push(pcm)                   # float32, 16 kHz mono
print(s.poll())               # finished events
```

## Demo

`demo/` runs two copies of the model on the same input, one audio-only and one with the camera, and draws both
timelines live in the browser, marking events that only the camera-assisted copy found. Sources: a video file played in
the browser (nothing is uploaded), a camera and microphone, or a shared browser tab.

```bash
pip install aiohttp numpy pillow
cmake -S . -B build-shared -DARCSOUND_SHARED=ON && cmake --build build-shared -j
python demo/server.py -m model          # then open http://127.0.0.1:8781
```

The server binds to 127.0.0.1 only. `--audio-only` skips the image encoder; `--threads N` limits its threads.

## C API

```c
#include "arcsound.h"

char err[512];
arcsound_model *m = arcsound_load("model", err, sizeof err);   /* one model, many streams */
arcsound_stream *s = arcsound_stream_new(m);

while (read_pcm(buf, &n)) {                        /* 16 kHz mono; float [-1, 1] or int16 */
    arcsound_push_s16(s, buf, n);

    int act[ARCSOUND_MAX_CATS];                    /* what is sounding right now (0.1-0.2 s latency) */
    int na = arcsound_active(s, act, ARCSOUND_MAX_CATS);

    arcsound_event ev[64];                         /* finished events, with refined start / end */
    int k = arcsound_poll(s, ev, 64);
    for (int i = 0; i < k; i++)
        printf("%.2f-%.2f %s %.2f\n", ev[i].start, ev[i].end, arcsound_category_name(m, ev[i].category), ev[i].score);
}
arcsound_flush(s);                                  /* end of input: finish the last events, then poll again */
arcsound_stream_free(s);
arcsound_free(m);
```

See [include/arcsound.h](include/arcsound.h) for the full API: thresholds, per-frame probabilities, reset.

### Audio-visual mode

```c
arcsound_model *m = arcsound_load("model", err, sizeof err);
arcsound_load_vision(m, err, sizeof err);          /* image encoder: arcsound_vision.safetensors */
arcsound_set_vision_threads(m, 4);                 /* OpenMP builds; 0 = all cores */
arcsound_stream *s = arcsound_stream_new(m);
arcsound_stream_set_video(s, 1);                   /* before the first push */

/* camera frames (packed RGB, any size) with their time on the audio clock; 10 frames/s is enough */
arcsound_push_frame(s, t_seconds, rgb, width, height, width * 3);
arcsound_push_s16(s, pcm, n);                      /* audio as before; poll / active as before */
```

In video mode a 0.1 s frame is computed once the camera frame for its time has arrived. If none arrives within 1 s
(`arcsound_set_video_wait`), the frame runs without the camera, so a stalled or covered camera never stalls the
sound timeline. `arcsound_frame_has_video(s, t)` tells you which frames had camera input. Frames pushed after their
time has been computed are ignored. Cameras that already run an image model can pass their own features instead
(`arcsound_push_vis`).

**Timing.** The model makes a decision every 0.1 s from the audio so far. `arcsound_active()` follows presence with
0.1-0.2 s of delay (sirens, which are smoothed over 1.5 s, about 0.8 s). A finished event (`arcsound_poll`) is reported once later audio can no longer change it, about 1.5 s
after it ends. That is when its start and end have been refined from the boundary outputs. Streaming results do not
depend on chunk size: pushing one sample at a time or a whole file gives bit-identical output, in both modes
(`tests/test_stream.c`).

**Threads.** A loaded model (and its image encoder) is read-only and can be shared. Each stream must be used by one
thread at a time.

## How it works

1. 16 kHz mono audio becomes 64-band log-mel features, 100 frames per second.
2. A small causal convolution stem reduces these to 10 frames per second.
   - Audio-visual mode: each camera frame is shrunk to 160x120. Its motion (change from the previous frame) and shot
     cuts are measured, and 5 times per second a frozen image encoder (DINOv2-small) describes the scene in 384
     numbers. A small network turns these into an adjustment that is added to the audio features of the same 0.1 s,
     through a learned gate. Audio-only streams skip this step and run exactly as an audio model.
3. A streaming encoder carries its state forward through the whole recording, so earlier context (a skid, a scene of
   heavy traffic) informs later decisions. A causal local attention layer looks back over the last 6.4 s.
4. Three outputs per category every 0.1 s: presence, onset and offset probabilities.
5. The event decoder:
   - smooths presence over 3 frames (sirens: 15);
   - applies per-category on / off thresholds (off = 0.6 x on unless a category sets its own);
   - merges gaps of 0.5 s or less and drops events shorter than 0.3 s;
   - for impulsive sounds, moves the start and end to the peaks of the onset and offset outputs.

   Categories that need different settings carry them in `arcsound_meta.json` (`decode.per_cat`: `off_ratio`,
   `smooth`, `min_dur`, `gap`, `refine`). The settings were tuned on a development split that shares no videos with
   the test sets.

   Stretches of digital silence (muted or cut audio) never produce events.

## Accuracy

### Held-out dashcam videos (test-v2)

Mean event F1 over the 19 categories on **test-v2**: 63 dashcam videos (2,913 human-verified events) that no model
saw in training or tuning. Every model is scored the same way: per-category thresholds tuned two-fold on the scored
videos. 95% intervals are paired bootstrap over videos (2,000 replicates).

| model | mean event F1 |
|---|---|
| 1.4 (audio) | 0.315 |
| **2.0, audio only** | **0.340** (+0.025 vs 1.4, 95% CI −0.006 to +0.047) |
| **2.0, audio + camera** | **0.372** (+0.032 vs audio only, 95% CI +0.003 to +0.044) |

With the decoder settings that ship in `model/arcsound_meta.json` (tuned on a development split, used for both modes):
0.384 with the camera, 0.338 without.

Per category, 2.0 (F1; event categories: 1 s onset collar; continuous ones: 1 s segments):

| category | reference events / seconds | audio only | audio + camera |
|---|---|---|---|
| `crash_impact` | 200 | 0.55 | 0.43 |
| `glass_break` | 21 | 0.12 | **0.20** |
| `tire_skid` | 19 | 0.37 | **0.43** |
| `horn` | 218 | 0.62 | **0.64** |
| `siren` | 43 | 0.33 | **0.34** |
| `alarm_beep` | 159 | 0.50 | 0.47 |
| `train` | 76 | 0.29 | **0.33** |
| `scream_shout` | 171 | 0.32 | **0.36** |
| `dog` | 59 | 0.12 | 0.09 |
| `door` | 44 | 0.28 | **0.29** |
| `click_mech` | 209 | 0.27 | **0.29** |
| `engine` | 567 | 0.25 | 0.24 |
| `traffic` | 11,302 | 0.62 | 0.61 |
| `thunder` | 22 | 0.06 | **0.20** |
| `water` | 45 | 0.07 | **0.35** |
| `wind_rain` | 4,477 | 0.49 | **0.57** |
| `music` | 4,876 | 0.52 | **0.53** |
| `hum` | 108 | 0.14 | **0.19** |
| `incident` | 146 | 0.54 | 0.49 |

In loud music or cabin noise (0 dB) scores roughly halve, and false alerts double.

### Public test set (test-v1, audio only)

[WhissleAI/arc-sound-dashcam-test-v1](https://huggingface.co/datasets/WhissleAI/arc-sound-dashcam-test-v1): 37 real
dashcam recordings (9.1 h, 5.3 h reviewed). It has no video, so this measures the audio-only mode. Scored with the
dataset card's metric by the scripts in [`eval/`](eval/README.md), on 2.0's 19 categories; anyone can reproduce it.

| system | thresholds tuned two-fold | shipped settings |
|---|---|---|
| **Arc Sound 2.0** | **0.349** | 0.385 |
| Arc Sound 1.4 | 0.337 (2.0 − 1.4: +0.011, CI −0.014 to +0.031) | 0.407 (−0.022, CI −0.050 to +0.008) |
| [AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) (AudioSet, mapped) | 0.211 (2.0 − AST: +0.138, CI +0.084 to +0.171) | – |

On test-v1 without the camera, 2.0 and 1.4 are level; 2.0's gains are on the larger test-v2 set and with the camera.
Arc Sound's median onset error is 0.1 s, AST's 0.6-0.7 s. (Our training scorer, which also has the source videos,
gives test-v1 0.367 for 1.4, 0.376 for 2.0 audio only and 0.399 with the camera.)

<details>
<summary>Earlier comparison with eight open sound models (version 1.4, 21 categories)</summary>

Run with 1.4 on the test set's original 21 categories (before `debris` and `vehicle_pass` were folded in); not rerun
for 2.0. On the public scripts above, 2.0 and 1.4 are level on this set.

Evaluated on [WhissleAI/arc-sound-dashcam-test-v1](https://huggingface.co/datasets/WhissleAI/arc-sound-dashcam-test-v1):
37 real dashcam recordings (9.1 h, 5.3 h reviewed), annotated by category with start and end times. The scores follow
the dataset card's protocol: event F1 with a 1 s onset collar for event categories, 1 s segment F1 for continuous ones,
mean over categories with at least 5 reference events, scored only inside the reviewed spans.

We ran openly available sound models through exactly the same scoring. Their AudioSet classes were mapped to the 21
categories (for example `Vehicle horn, car horn, honking` -> `horn`; AudioSet Strong's renamed classes such as
`Tire squeal, skidding` and `Glass shatter` included), every system went through the same event decoder, and every
system's per-category thresholds were chosen by two-fold cross-validation on the test clips (tune on one half, score
the other, swap), as the dataset card asks. The audio language model gives no scores, so its answers are used as-is.

| Model | Params | How it was run | All 37 clips | 31 clips (no crash-compilation channel) | 11 clips (held-out channel) | Clip tagging F1 | Median onset error |
|---|---|---|---|---|---|---|---|
| **Arc Sound Dashcam 1.4** | 1.9 M | streaming, causal, on-device | **0.358** | **0.301** | **0.375** | **0.625** | **0.1 s** |
| [ATST-Frame, PretrainedSED](https://github.com/fschmid56/PretrainedSED) | 86 M | frame-level, AudioSet Strong, 10 s chunks | 0.259 | 0.265 | 0.307 | 0.621 | 0.2 s |
| [BEATs, PretrainedSED](https://github.com/fschmid56/PretrainedSED) | 91 M | frame-level, AudioSet Strong, 10 s chunks | 0.224 | 0.242 | 0.266 | 0.588 | 0.2 s |
| [frame_mn10, PretrainedSED](https://github.com/fschmid56/PretrainedSED) | 3.8 M | frame-level, AudioSet Strong, 10 s chunks | 0.220 | 0.235 | 0.312 | 0.606 | 0.2 s |
| [frame_mn06, PretrainedSED](https://github.com/fschmid56/PretrainedSED) | 1.6 M | frame-level, AudioSet Strong, 10 s chunks | 0.219 | 0.221 | 0.298 | 0.592 | 0.2 s |
| [AST (AudioSet)](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | 87 M | clip tagger, 2 s window centred on each 0.1 s | 0.218 | 0.229 | 0.310 | 0.576 | 0.8 s |
| [PANNs CNN14](https://github.com/qiuqiangkong/audioset_tagging_cnn) | 81 M | frame-wise output (Cnn14_DecisionLevelMax) | 0.214 | 0.209 | 0.303 | 0.564 | 0.4 s |
| [EfficientAT mn04](https://github.com/fschmid56/EfficientAT) | 1.0 M | clip tagger, 2 s window centred on each 0.1 s | 0.199 | 0.193 | 0.312 | 0.546 | 0.8 s |
| [Qwen2.5-Omni-7B (audio language model)](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | 7 B | prompted with the 21 categories, one answer per 5 s window | 0.130 | 0.147 | 0.175 | 0.551 | 5 s windows |

- Arc Sound Dashcam scores **0.358**, 0.10 above the strongest other model
  (ATST-Frame, 0.259), with a fraction of the parameters and while running causally on one CPU core.
- AudioSet has no class for a whole crash sequence, so the other models score 0 on `incident`. Leaving `incident` out,
  Arc Sound Dashcam scores 0.351 against 0.272 for the best other model.
- *Clip tagging F1*: does the category occur anywhere in the reviewed audio of a clip. Most models are close here;
  the difference is in finding road events at the moment they happen.
- *Median onset error*: for matched events, how far the detected start is from the reference start.
- Two independent human reviews of the same audio agree at roughly 0.55 to 0.8 F1 per category, which bounds the score
  any system can be expected to reach on this set.

Per category on all 37 clips (F1; categories with at least 5 reference events):

| Category | Reference events | Arc Sound Dashcam | ATST-Frame | BEATs |
|---|---|---|---|---|
| `crash_impact` | 192 | **0.56** | 0.23 | 0.18 |
| `glass_break` | 14 | 0.22 | 0.26 | **0.31** |
| `tire_skid` | 18 | **0.43** | 0.42 | 0.39 |
| `debris` | 43 | **0.36** | 0.06 | 0.00 |
| `horn` | 213 | **0.59** | 0.56 | 0.50 |
| `siren` | 41 | 0.30 | 0.35 | **0.41** |
| `alarm_beep` | 133 | 0.44 | **0.58** | 0.47 |
| `train` | 60 | **0.28** | 0.24 | 0.18 |
| `scream_shout` | 155 | **0.34** | 0.28 | 0.29 |
| `dog` | 13 | 0.18 | **0.29** | 0.17 |
| `door` | 40 | **0.17** | 0.08 | 0.07 |
| `click_mech` | 168 | **0.25** | 0.04 | 0.05 |
| `engine` | 253 | **0.23** | 0.11 | 0.10 |
| `vehicle_pass` | 59 | **0.15** | 0.04 | 0.01 |
| `traffic` | 3790 | **0.64** | 0.23 | 0.17 |
| `water` | 45 | **0.13** | 0.10 | 0.05 |
| `wind_rain` | 2014 | 0.55 | **0.55** | 0.40 |
| `music` | 3316 | **0.69** | 0.64 | 0.60 |
| `hum` | 349 | **0.16** | 0.12 | 0.14 |
| `incident` | 143 | **0.48** | 0.00 | 0.00 |

</details>

## Performance

- **Sound model, x86-64:** one core runs about 30x faster than real time (plain C, `-O3`, no SIMD).
- **Image encoder** (audio-visual mode, 5 frames/s needed), AMD Threadripper 2970WX, default build:

  | threads | ms per frame | frames/s |
  |---|---|---|
  | 1 | 377 | 2.7 |
  | 4 | 116 | 8.6 |
  | 8 | 71 | 14 |
  | 16 | 54 | 18.5 |

  Apple M3 Pro, one core (Apple clang, no OpenMP): 188 ms per frame, 5.3 frames/s, so audio-visual mode runs in
  real time on a single core. A Raspberry Pi 5 is estimated at 250-300 ms per frame on 4 cores (not yet measured):
  audio-visual mode at 5 frames/s does not fit there yet; audio-only does.
- **Raspberry Pi Zero:** per 0.1 s frame the sound model does about 3 M multiply-adds, plus a 512-point FFT every
  10 ms. A Pi Zero 2 W should run audio-only in real time; not yet measured.
- **Memory:** the sound model takes 8 MB, the image encoder 43 MB on disk and 87 MB loaded (float32). Each stream
  keeps about 0.5 MB plus 2.5 KB per second of audio (the per-frame probabilities; about 9 MB per hour); a video
  stream adds about 0.3 MB.

## Tests

- `ctest`: streaming invariance (`tests/test_stream.c`, synthetic audio). The same audio pushed in chunks of 1 to 16000
  samples must give bit-identical probabilities and events, audio-only and in video mode (with synthetic camera
  features and a stretch without camera); a video stream that never gets camera input must equal one told "no camera".
- `python tests/parity.py AUDIO.wav [--vis VIS.f32]`: the C library against the Python reference, audio-only or with
  visual features. Requires numpy and soundfile. On 4 test-v1 recordings (31 minutes): maximum probability
  difference 1e-4 in both modes, all events identical. Against the training framework the C library agrees to 1e-4
  as well.
- `python tests/vision_parity.py`: the C image encoder against the transformers DINOv2-small, on real dashcam frames:
  cosine similarity 0.99999.

## Licence

Code and model weights: CC BY-NC 4.0 plus the Whissle terms in [LICENSE](LICENSE). Non-commercial use only. For
commercial licences contact Whissle Inc. (ksingla@whissle.ai). Third-party components (cJSON; the DINOv2 image-encoder weights, Apache 2.0) are listed in [NOTICE](NOTICE).
