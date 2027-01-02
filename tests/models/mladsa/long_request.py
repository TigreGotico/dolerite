"""The prompt path, which only a prompt of 64 tokens or more takes, against the same tokens decoded one at a time, over
a tiny pack: a prompt of 600 (two prompt chunks), one read in pieces of 17 and 300, and, over a plain pack and a
looping one, a prompt 40 tokens longer than a span, whose short last piece stays on the prompt path. A prompt of 600
over quantized matrices runs the prompt path's integer products: Q8_0 for the plain pack, and the mixed types for the
looping one, which need llama.cpp's libggml-base to pack them (without it that pack has Q8_0 matrices too).

The span packs' experts write zeros, as do the quantized ones, and their indexers select as many cells as they can: the
quantized packs every cell. With the default 12 cells, a difference of the size of a rounding changes which cells a later
layer reads, and the random model amplifies it.

    python3 long_request.py BUILD/mladsa_logits [--ggml-lib libggml-base.so]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tools" / "convert"), str(ROOT / "tools")]
try:
    import numpy as np

    import mladsa_tiny_gguf as tiny
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

TOKENS = 600
SPANS = (("span border", "deepseek32", 8192), ("span border, loop", "glm-loop", 4096))   # the model's span
TAIL = 40   # fewer than the prompt path's shortest read
NEAR_SPAN = 0.15   # a read at a wrong position is near 1
NEAR = 0.1   # a row's distance from the decoded row: the two paths round apart
NEAR_QUANTIZED = 0.2   # a prompt path that multiplies the wrong rows is over 0.7
QUANTIZED = (("Q8_0 matrices", "deepseek32", "Q8_0"), ("mixed matrices, loop", "glm-loop", "mixed"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--ggml-lib")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    ids = np.random.default_rng(5).integers(3, 900, TOKENS)
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        gguf, pack = d / "m.gguf", d / "m.basalt"
        tiny.build(gguf)
        subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                       check=True, env=env, stdout=subprocess.DEVNULL)
        (d / "ids").write_text(" ".join(map(str, ids)))

        def engine(mode, *more):
            done = subprocess.run([a.logits, str(pack), str(d / "ids"), str(d / "o.f32"), mode, *more], check=True,
                                  timeout=a.seconds, capture_output=True, text=True)
            log.clear()
            log.append(done.stdout + done.stderr)
            pieces[:] = [int(x.split()[-1]) for x in done.stdout.splitlines() if x.startswith("read to ")]
            return np.fromfile(d / "o.f32", np.float32).reshape(-1, tiny.VOCAB)

        pieces: list[int] = []
        log: list[str] = []

        decoded = engine("tokens")
        # `chunks` writes the row after each read
        ends, at = [], 0
        while at < TOKENS:
            at += min(300 if len(ends) % 2 else 17, TOKENS - at)
            ends.append(at - 1)
        for name, rows, where in (("one prompt", engine("whole"), [TOKENS - 1]), ("pieces", engine("chunks"), ends)):
            want = decoded[where]
            near = np.linalg.norm(rows - want, axis=1) / np.linalg.norm(want, axis=1)
            # a row of another position is the control: the distance of two unrelated rows
            other = np.linalg.norm(decoded[[p - 1 for p in where]] - want, axis=1) / np.linalg.norm(want, axis=1)
            ok = near.max() < NEAR and other.min() > 3 * near.max()
            failed += not ok
            print(f"{name}: {len(where)} rows, farthest from decode {near.max():.4f}, nearest other row {other.min():.4f}  "
                  f"{'ok' if ok else 'FAIL'}", flush=True)
        for name, arch, weights in QUANTIZED:
            tiny.TOPK_IDX = 1024   # every cell: a rounding cannot change which cells a later layer reads
            if weights == "mixed" and not a.ggml_lib:
                weights, name = "Q8_0", "Q8_0 matrices, loop (no --ggml-lib for the mixed types)"
            pack = d / f"{arch}-quantized.basalt"
            tiny.build(gguf, weights=weights, arch=arch, ggml_lib=a.ggml_lib, expert_outputs=False)
            subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out",
                            str(pack)], check=True, env=env, stdout=subprocess.DEVNULL)
            (d / "ids").write_text(" ".join(map(str, ids)))
            decoded = engine("tokens")
            row, want, other = engine("whole")[0], decoded[-1], decoded[-2]
            near = np.linalg.norm(row - want) / np.linalg.norm(want)
            far = np.linalg.norm(other - want) / np.linalg.norm(want)
            ok = near < NEAR_QUANTIZED and far > 2 * near and "prompt path off" not in log[0]
            failed += not ok
            print(f"{name}: from decode {near:.4f}, the row before {far:.4f}  {'ok' if ok else 'FAIL'}", flush=True)
        for name, arch, span in SPANS:
            pack = d / f"{arch}-span.basalt"
            tiny.TOPK_IDX = 2048   # the most the kernels select
            tiny.build(gguf, arch=arch, expert_outputs=False)
            subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out",
                            str(pack)], check=True, env=env, stdout=subprocess.DEVNULL)
            long = np.random.default_rng(6).integers(3, 900, span + TAIL)
            (d / "ids").write_text(" ".join(map(str, long)))
            wide = ("--context", str(span + 512))
            decoded = engine("tokens", *wide)
            row, want, other = engine("whole", *wide)[0], decoded[-1], decoded[-2]
            # one piece a span: the short tail of a long read is not cut into windows
            if pieces != [span, len(long)]:
                failed += 1
                print(f"{name}: the read's pieces end at {pieces[:8]}, not at {[span, len(long)]}  FAIL", flush=True)
            near = np.linalg.norm(row - want) / np.linalg.norm(want)
            far = np.linalg.norm(other - want) / np.linalg.norm(want)
            ok = near < NEAR_SPAN and far > 2 * near
            failed += not ok
            print(f"{name}: {len(long)} tokens, from decode {near:.4f}, the row before {far:.4f}  {'ok' if ok else 'FAIL'}",
                  flush=True)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
