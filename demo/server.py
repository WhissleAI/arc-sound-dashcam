"""Arc Sound live demo: audio-only and audio + camera, side by side, on the C library.

  pip install aiohttp numpy pillow
  cmake -B build-shared -DARCSOUND_SHARED=ON && cmake --build build-shared -j
  python demo/server.py [-m model] [--port 8781] [--threads 0]     then open http://127.0.0.1:8781

The page streams audio (16 kHz float32) and JPEG camera frames over a WebSocket, from a video file played in the
browser, a camera + microphone, or a shared tab. Every session runs two libarcsound streams on the same audio: one
audio-only, one in audio-visual mode (if the model has a video input). Binds 127.0.0.1 only.

Protocol (binary client messages, little endian): u8 type, f64 t (seconds, client audio clock), payload
  type 1: float32 PCM, 16 kHz mono          type 2: JPEG frame
Server JSON: hello {cats, thr, video}, p {k0, a, v, cam} (presence per new 10 Hz frame, per stream),
  ev {mode, category, start, end, score}, on {a, v} (categories currently on), stat {...}.
"""
import argparse
import asyncio
import io
import logging
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from arcsound.capi import Model, Stream  # noqa: E402

SR = 16000


class Session:
    """two streams (audio-only, audio + camera) on one input; all calls from one worker thread"""

    def __init__(self, m: Model, video: bool):
        self.m = m
        self.sa = Stream(m)
        self.sv = Stream(m, video=True) if video else None
        self.a0 = None; self.n = 0; self.sent = 0; self.enc_ms = []; self.late = 0

    def audio(self, t, pcm):
        if self.a0 is None:
            self.a0 = t
        gap = t - (self.a0 + self.n / SR)
        if gap > 0.25:                       # dropped audio: pad silence so both clocks stay aligned
            z = np.zeros(int(gap * SR), np.float32); self._push(z)
        self._push(pcm)

    def _push(self, x):
        self.sa.push(x)
        if self.sv:
            self.sv.push(x)
        self.n += len(x)

    def frame(self, t, jpeg):
        if self.sv is None or self.a0 is None:
            return
        rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        t0 = time.perf_counter()
        r = self.sv.push_frame(t - self.a0, rgb)
        if r == -2:
            self.late += 1
        else:
            self.enc_ms.append((time.perf_counter() - t0) * 1000); self.enc_ms = self.enc_ms[-20:]

    def updates(self):
        """new frames' presence for both streams (up to the frames both have), events, active categories"""
        C = self.m.C; out = []
        na = self.sa.num_frames; nv = self.sv.num_frames if self.sv else na
        k1 = min(na, nv)
        if k1 > self.sent:
            k0 = self.sent
            pa = self.sa.probs(k0, k1)[:, :C]
            pv = self.sv.probs(k0, k1)[:, :C] if self.sv else None
            out.append(dict(type="p", k0=k0, a=np.round(pa, 3).tolist(),
                            v=None if pv is None else np.round(pv, 3).tolist(),
                            cam=[int(self.sv.has_video(k)) for k in range(k0, k1)] if self.sv else None))
            self.sent = k1
        for mode, s in (("a", self.sa), ("v", self.sv)):
            if s is not None:
                out += [dict(type="ev", mode=mode, **e) for e in s.poll()]
        out.append(dict(type="on", a=self.sa.active(), v=self.sv.active() if self.sv else []))
        return out


async def ws_handler(req):
    ws = web.WebSocketResponse(max_msg_size=8 << 20, heartbeat=20); await ws.prepare(req)
    m: Model = req.app["model"]; video = m.vision
    s = Session(m, video); loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1)        # a stream is used by one thread at a time
    stop = asyncio.Event(); frames = asyncio.Queue(maxsize=3)
    await ws.send_json(dict(type="hello", cats=m.cats, thr={c: round(m.threshold(c), 3) for c in m.cats}, video=video))

    async def ticker():
        while not stop.is_set():
            t0 = time.time()
            try:
                for msg in await loop.run_in_executor(pool, s.updates):
                    await ws.send_json(msg)
                enc = float(np.mean(s.enc_ms)) if s.enc_ms else 0.0
                await ws.send_json(dict(type="stat", audio_s=round(s.n / SR, 1), frames=s.sent, enc_ms=round(enc),
                                        late=s.late, lag_frames=(s.sa.num_frames - s.sv.num_frames) if s.sv else 0))
            except (ConnectionResetError, ConnectionError):
                break
            except Exception:
                logging.exception("update failed"); break
            await asyncio.sleep(max(0.05, 0.25 - (time.time() - t0)))

    async def framer():
        while not stop.is_set():
            t, b = await frames.get()
            try:
                await loop.run_in_executor(pool, s.frame, t, b)
            except Exception:
                logging.exception("camera frame failed")

    tasks = [asyncio.create_task(ticker()), asyncio.create_task(framer())]
    try:
        async for msg in ws:
            if msg.type != WSMsgType.BINARY or len(msg.data) < 9:
                continue
            typ = msg.data[0]; t = struct.unpack("<d", msg.data[1:9])[0]
            if typ == 1:
                pcm = np.frombuffer(msg.data[9:], np.float32).copy()
                await loop.run_in_executor(pool, s.audio, t, pcm)
            elif typ == 2 and video:
                if frames.full():
                    frames.get_nowait()                   # keep up: drop the oldest waiting frame
                frames.put_nowait((t, bytes(msg.data[9:])))
    finally:
        stop.set()
        for tk in tasks:
            tk.cancel()
        pool.shutdown(wait=False)
    return ws


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("-m", "--model", default="model")
    ap.add_argument("--port", type=int, default=8781); ap.add_argument("--threads", type=int, default=0,
                                                                      help="image-encoder threads (0 = all cores)")
    ap.add_argument("--audio-only", action="store_true", help="do not load the image encoder")
    a = ap.parse_args(); site = Path(__file__).resolve().parent / "site"
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    m = Model(a.model)
    if m.has_video and not a.audio_only:
        m.load_vision(a.threads)
    app = web.Application(client_max_size=8 << 20); app["model"] = m
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/", lambda r: web.FileResponse(site / "index.html"))
    app.router.add_static("/", site, show_index=False)
    print(f"model {a.model}: {m.C} categories, video {'on' if m.vision else 'off'}; http://127.0.0.1:{a.port}", flush=True)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
