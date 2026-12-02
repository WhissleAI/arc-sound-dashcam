"""Run off-the-shelf AST (MIT/ast-finetuned-audioset-10-10-0.4593) over test-v1 as a sliding 2 s window.

    python eval/run_ast.py --data DATA_DIR --out OUT_DIR [--hop 0.5] [--device mps]

For each clip, windows of 2 s are centred every `hop` seconds inside the annotated coverage (plus 1 s margin), and all
527 AudioSet probabilities are saved to OUT_DIR/<clip_id>.npz (times, probs float16). Mapping to the test-set
categories happens later (eval/tune_twofold.py --map), so the mapping can change without re-running the model.

Speed: the stock model pads every input to 10.24 s. For a 2 s window we instead cut AST's time position embeddings to
the centre 2 s, as the original AST code does for short inputs (input_tdim=200). On a test clip this kept the
527-class scores at 0.95 correlation with the padded model, at ~10x the speed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
TDIM = 200          # 2 s of 10 ms frames
SR = 16000


def load_model(device):
    m = ASTForAudioClassification.from_pretrained(NAME).eval()
    emb = m.audio_spectrogram_transformer.embeddings
    pe = emb.position_embeddings.data                     # (1, 2 + 12*101, 768)
    t_out = (TDIM - 16) // 10 + 1                          # 19 time patches
    s = 50 - t_out // 2
    grid = pe[:, 2:].reshape(1, 12, 101, -1)[:, :, s:s + t_out].reshape(1, 12 * t_out, -1)
    emb.position_embeddings = torch.nn.Parameter(torch.cat([pe[:, :2], grid], 1))
    m.config.max_length = TDIM
    fe = ASTFeatureExtractor.from_pretrained(NAME)
    fe.max_length = TDIM
    return m.to(device), fe


def centres(ann, hop):
    ts = set()
    for s, e in ann["coverage"]:
        k0, k1 = int(np.floor((s - 1) / hop)), int(np.ceil((e + 1) / hop))
        ts.update(k for k in range(max(k0, 0), k1 + 1) if k * hop <= ann["duration_s"])
    return np.array(sorted(ts)) * hop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hop", type=float, default=0.5); ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m, fe = load_model(a.device)
    anns = [json.loads(l) for l in (Path(a.data) / "annotations.jsonl").read_text().splitlines() if l.strip()]
    for ann in anns:
        dst = out / f"{ann['clip_id']}.npz"
        if dst.exists():
            continue
        pcm, sr = sf.read(Path(a.data) / "audio" / f"{ann['clip_id']}.flac", dtype="float32")
        assert sr == SR
        pad = np.pad(pcm, (SR, SR))
        ts = centres(ann, a.hop)
        probs = []
        for i in range(0, len(ts), a.batch):
            wins = [pad[int(round(t * SR)):int(round(t * SR)) + 2 * SR] for t in ts[i:i + a.batch]]
            x = fe(wins, sampling_rate=SR, return_tensors="pt")["input_values"].to(a.device)
            with torch.no_grad():
                probs.append(m(x).logits.sigmoid().float().cpu().numpy().astype(np.float16))
        np.savez(dst, times=ts, probs=np.concatenate(probs))
        print(f"{ann['clip_id']}: {len(ts)} windows", flush=True)


if __name__ == "__main__":
    main()
