"""Keep the 16 kHz audio of the SONYC-UST clips used by eval/sonyc_ast.py, for fine-tuning AST.

    python eval/sonyc_audio.py --root SOUND_DATA/sonyc_ust --scores AST_NPZ_DIR --out OUT_DIR

The clip list per archive is taken from sonyc_ast.py's output (AST_NPZ_DIR/audio-K.npz: names, labels), so it is
the exact same set. Per archive: download (resumable, MD5-checked) -> unpack -> resample the kept clips to 16 kHz ->
OUT_DIR/audio-K.npz (names, audio int16 (N, 160000), labels (N, 21)) -> delete archive and unpacked audio.
Resumable: archives with an existing output are skipped.
"""
import argparse
import shutil
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
from sonyc_ast import URL, download, zenodo_md5  # noqa: E402

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--parallel", type=int, default=5)
    a = ap.parse_args()
    root, scores, out = (Path(p).expanduser() for p in (a.root, a.scores, a.out)); out.mkdir(parents=True, exist_ok=True)
    md5 = zenodo_md5()
    todo = [f"audio-{k}" for k in range(19) if not (out / f"audio-{k}.npz").exists()]
    dl = root / "_dl"; dl.mkdir(exist_ok=True)
    pool, fut = ThreadPoolExecutor(max_workers=a.parallel), {}

    def fetch(name):
        tgz = dl / f"{name}.tar.gz"
        download(URL.format(f"{name}.tar.gz"), tgz, md5[f"{name}.tar.gz"])
        return tgz

    for i, name in enumerate(todo):
        for nxt in todo[i:i + a.parallel]:
            if nxt not in fut:
                fut[nxt] = pool.submit(fetch, nxt)
        ref = np.load(scores / f"{name}.npz")
        names, labels = list(ref["names"]), ref["labels"]
        work = root / f"_work_{name}"; shutil.rmtree(work, ignore_errors=True); work.mkdir()
        tgz = fut.pop(name).result()
        with tarfile.open(tgz) as t:
            t.extractall(work, filter="data")
        tgz.unlink()
        where = {w.name: w for w in work.rglob("*.wav")}
        X = np.zeros((len(names), 10 * SR), np.int16)
        for j, n in enumerate(names):
            x, sr = sf.read(where[n], dtype="float32", always_2d=True); x = x.mean(1)
            if sr != SR:
                g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g)
            x = x[: 10 * SR]; X[j, : len(x)] = (np.clip(x, -1, 1) * 32767).astype(np.int16)
        np.savez(out / f"{name}.npz", names=np.array(names), audio=X, labels=labels)
        shutil.rmtree(work)
        print(f"{name}: saved {len(names)} clips", flush=True)


if __name__ == "__main__":
    main()
