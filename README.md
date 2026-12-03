# arc-sound-dashcam: Arc Sound for dashcams and car cabins

**Arc Sound** marks when sounds start and end in dashcam and in-cabin audio, and what they are: crashes, horns, sirens,
skids, glass, shouts and more, as a live timeline. Since 2.0 it can also **watch the road camera**: the same model,
given camera frames, hears better (see [Accuracy](#accuracy)). This repository has the inference code:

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

Mean event F1 over the 19 categories on **test-v2** (63 dashcam videos, 2,913 human-verified events) and **test-v1**
(the public set above), scored the same way for every model: per-category thresholds tuned two-fold on the scored
videos. 95% intervals are paired bootstrap over videos (2,000 replicates).

| model | test-v2 | test-v1 |
|---|---|---|
| 1.4 (audio) | 0.315 | 0.367 |
| **2.0, audio only** | **0.340** (+0.025, 95% CI −0.006 to +0.047 vs 1.4) | **0.376** |
| **2.0, audio + camera** | **0.372** (+0.032, 95% CI +0.003 to +0.044 vs audio only) | **0.399** |

With the decoder settings that ship in `arcsound_meta.json` (tuned on the development split, used for both modes):
test-v2 0.384 with the camera and 0.338 without; test-v1 0.422 and 0.371.

The test-v1 column above comes from our training scorer, which also has the source videos (for the camera rows).
**Reproducible from the public dataset alone** (audio only, the dataset card's metric, [`eval/`](eval/README.md)):
2.0 scores 0.349 and 1.4 0.337 with thresholds tuned two-fold (difference +0.011, 95% CI −0.014 to +0.031: level),
and 0.385 vs 0.407 with each model's shipped settings (−0.022, CI −0.050 to +0.008). AST, an AudioSet model, scores
0.211 under the same scoring. On test-v1 without the camera, 2.0 and 1.4 are therefore level; 2.0's gains show on
test-v2 and with the camera.

Strongest categories with the camera (test-v2): horn 0.64, traffic 0.61, wind/rain 0.57, music 0.53, incident 0.49.
Weakest: dog 0.09, hum 0.19, glass_break 0.20, thunder 0.20. In loud music or cabin noise (0 dB) scores roughly halve,
and false alerts double.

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
