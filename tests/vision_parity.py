"""Parity of the C DINOv2-small encoder (arcsound_vision) with transformers, on real video frames.

  python tests/vision_parity.py VIDEO --weights arcsound_vision.safetensors [--cli build/arcsound_vision_cli]
         [--frames 20] [--ref ref.npy] [--threads N]

Frames are decoded like the training features: every 2nd frame of a 10 fps video (5 fps), scaled to 280 x 154 with
ffmpeg's bilinear filter, rgb24. Compares the C output with transformers' Dinov2Model pooler_output in float32 and,
with --ref, with stored reference features (n, 384) for the same 5 fps frames (e.g. features computed on GPU in fp16).
Passes (prints PARITY OK) when every frame has cosine > 0.9999 with the float32 reference.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

W, H = 280, 154


def decode(video, n_max):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video), "-vf",
           f"select=not(mod(n\\,2)),scale={W}:{H}:flags=bilinear", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    fr = np.frombuffer(raw[: len(raw) // (W * H * 3) * W * H * 3], np.uint8).reshape(-1, H, W, 3)
    idx = np.linspace(0, len(fr) - 1, min(n_max, len(fr))).round().astype(int)
    return fr, idx


def cos(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--weights", required=True)
    ap.add_argument("--cli", default="build/arcsound_vision_cli"); ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--ref"); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--model", default="facebook/dinov2-small")
    a = ap.parse_args()
    fr, idx = decode(a.video, a.frames); x = np.ascontiguousarray(fr[idx])
    with tempfile.TemporaryDirectory() as td:
        fi, fo = Path(td) / "f.rgb", Path(td) / "e.f32"
        x.tofile(fi)
        r = subprocess.run([a.cli, a.weights, str(fi), str(fo), str(a.threads)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        print("C:", r.stderr.strip())
        c = np.fromfile(fo, np.float32).reshape(-1, 384)
    import torch
    from transformers import AutoModel
    m = AutoModel.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        px = torch.from_numpy(x.copy()).permute(0, 3, 1, 2).float().div(255)
        t = m(pixel_values=(px - mean) / std).pooler_output.numpy()
    cs = cos(c, t)
    print(f"vs torch fp32 ({len(idx)} frames): max |diff| {np.abs(c - t).max():.2e}, cosine min {cs.min():.7f} mean {cs.mean():.7f}")
    ok = cs.min() > 0.9999
    if a.ref:
        ref = np.load(a.ref).astype(np.float32)
        k = idx[idx < len(ref)]
        if len(k):
            cr, tr = cos(c[: len(k)], ref[k]), cos(t[: len(k)], ref[k])
            print(f"vs reference features ({len(k)} frames): C max |diff| {np.abs(c[: len(k)] - ref[k]).max():.2e}, "
                  f"cosine min {cr.min():.5f} mean {cr.mean():.5f} | torch fp32 vs reference: cosine min {tr.min():.5f} "
                  f"mean {tr.mean():.5f}")
    print("PARITY OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
