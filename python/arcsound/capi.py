"""ctypes binding for the C library (libarcsound), for Python programs that want the native speed and the
audio-visual mode. Build the shared library first:

  cmake -B build-shared -DARCSOUND_SHARED=ON && cmake --build build-shared -j

  from arcsound.capi import Model, Stream
  m = Model("model", vision=True)            # vision=True loads the image encoder (audio-visual mode)
  s = Stream(m, video=True)
  s.push_frame(t_seconds, rgb_uint8_hxwx3)   # road camera, on the audio clock
  s.push(pcm_float32)                        # 16 kHz mono
  for e in s.poll(): print(e)                # {'start', 'end', 'category', 'score'}

The library is looked up in $ARCSOUND_LIB, then build-shared/ and build/ next to the repository root.
"""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_NAMES = ["libarcsound.so", "libarcsound.dylib", "arcsound.dll"]


class _Event(C.Structure):
    _fields_ = [("start", C.c_double), ("end", C.c_double), ("category", C.c_int), ("score", C.c_float)]


def _lib(path=None):
    cands = [path, os.environ.get("ARCSOUND_LIB")] + [str(_ROOT / d / n) for d in ("build-shared", "build") for n in _NAMES]
    for p in cands:
        if p and Path(p).exists():
            L = C.CDLL(p)
            break
    else:
        raise OSError("libarcsound not found: build it with -DARCSOUND_SHARED=ON or set ARCSOUND_LIB")
    P, I, F, D, S = C.c_void_p, C.c_int, C.c_float, C.c_double, C.c_size_t
    sig = {
        "arcsound_load": (P, [C.c_char_p, C.c_char_p, S]), "arcsound_free": (None, [P]),
        "arcsound_num_categories": (I, [P]), "arcsound_category_name": (C.c_char_p, [P, I]),
        "arcsound_threshold": (F, [P, I]), "arcsound_set_threshold": (None, [P, I, F]),
        "arcsound_has_video": (I, [P]), "arcsound_load_vision": (I, [P, C.c_char_p, S]),
        "arcsound_set_vision_threads": (None, [P, I]), "arcsound_video_dim": (I, [P]),
        "arcsound_stream_new": (P, [P]), "arcsound_stream_free": (None, [P]), "arcsound_stream_reset": (None, [P]),
        "arcsound_stream_set_video": (I, [P, I]), "arcsound_set_video_wait": (None, [P, I]),
        "arcsound_push": (I, [P, C.POINTER(F), S]), "arcsound_flush": (I, [P]),
        "arcsound_push_frame": (I, [P, D, C.POINTER(C.c_ubyte), I, I, I]),
        "arcsound_push_vis": (I, [P, I, C.POINTER(F)]),
        "arcsound_num_frames": (I, [P]), "arcsound_frame_probs": (I, [P, I, C.POINTER(F)]),
        "arcsound_frame_has_video": (I, [P, I]),
        "arcsound_poll": (I, [P, C.POINTER(_Event), I]), "arcsound_active": (I, [P, C.POINTER(I), I]),
    }
    for n, (r, a) in sig.items():
        f = getattr(L, n); f.restype = r; f.argtypes = a
    return L


class Model:
    def __init__(self, model_dir="model", vision=False, threads=0, lib=None):
        self.L = _lib(lib); err = C.create_string_buffer(512)
        self.h = self.L.arcsound_load(str(model_dir).encode(), err, 512)
        if not self.h:
            raise RuntimeError(err.value.decode())
        self.C = self.L.arcsound_num_categories(self.h)
        self.cats = [self.L.arcsound_category_name(self.h, i).decode() for i in range(self.C)]
        self.has_video = bool(self.L.arcsound_has_video(self.h)); self.vision = False
        if vision:
            self.load_vision(threads)

    def load_vision(self, threads=0):
        """load the image encoder (arcsound_vision.safetensors next to the model) for Stream.push_frame"""
        err = C.create_string_buffer(512)
        if self.L.arcsound_load_vision(self.h, err, 512):
            raise RuntimeError(err.value.decode())
        self.L.arcsound_set_vision_threads(self.h, int(threads)); self.vision = True

    def threshold(self, cat):
        return self.L.arcsound_threshold(self.h, self.cats.index(cat))

    def __del__(self):
        if getattr(self, "h", None):
            self.L.arcsound_free(self.h); self.h = None


class Stream:
    """One audio stream (one thread at a time). video=True: audio-visual mode (push camera frames too)."""

    def __init__(self, model: Model, video=False, wait_frames=None):
        self.m, self.L = model, model.L
        self.h = self.L.arcsound_stream_new(model.h)
        if video and self.L.arcsound_stream_set_video(self.h, 1):
            raise RuntimeError("this model has no video input")
        if wait_frames is not None:
            self.L.arcsound_set_video_wait(self.h, int(wait_frames))
        self.video = bool(video); self._row = (C.c_float * (3 * model.C))(); self._ev = (_Event * 256)()

    def push(self, pcm):
        x = np.ascontiguousarray(pcm, np.float32)
        return self.L.arcsound_push(self.h, x.ctypes.data_as(C.POINTER(C.c_float)), x.size)

    def push_frame(self, t, rgb):
        """rgb: (H, W, 3) uint8 array; t: seconds on the audio clock. Returns new frames, -1 error, -2 late."""
        a = np.ascontiguousarray(rgb, np.uint8); h, w = a.shape[:2]
        return self.L.arcsound_push_frame(self.h, float(t), a.ctypes.data_as(C.POINTER(C.c_ubyte)), w, h, w * 3)

    def flush(self):
        return self.L.arcsound_flush(self.h)

    @property
    def num_frames(self):
        return self.L.arcsound_num_frames(self.h)

    def probs(self, t0=0, t1=None):
        """(n, 3C) presence / onset / offset of frames [t0, t1)"""
        t1 = self.num_frames if t1 is None else t1; out = np.zeros((max(0, t1 - t0), 3 * self.m.C), np.float32)
        for i, t in enumerate(range(t0, t1)):
            self.L.arcsound_frame_probs(self.h, t, self._row); out[i] = np.frombuffer(self._row, np.float32)
        return out

    def has_video(self, t):
        return bool(self.L.arcsound_frame_has_video(self.h, t))

    def poll(self):
        out = []
        while True:
            k = self.L.arcsound_poll(self.h, self._ev, 256)
            out += [dict(start=round(e.start, 2), end=round(e.end, 2), category=self.m.cats[e.category], score=round(e.score, 3))
                    for e in self._ev[:k]]
            if k < 256:
                return out

    def active(self):
        buf = (C.c_int * 64)(); k = self.L.arcsound_active(self.h, buf, 64)
        return [self.m.cats[i] for i in buf[:k]]

    def __del__(self):
        if getattr(self, "h", None):
            self.L.arcsound_stream_free(self.h); self.h = None
