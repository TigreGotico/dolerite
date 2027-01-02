"""A mistral5 pack of Mistral 5 Flash (flash_node_pack.py) with every MXFP8 matrix as Q5_K, for a card with little room:

  flash_dense_q5k.py IN.basalt OUT.basalt --ggml libggml-base.so [--workers N]

The matrices are made again from the release's BF16 values (read over HTTP ranges from the checkpoint the pack names),
by ggml's own quantizer without an importance matrix. The experts and the other tensors are copied byte for byte.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import flash_node_pack as F  # noqa: E402
import model_file as mf  # noqa: E402

Q5_K, BLOCK_VALUES, BLOCK_BYTES = 13, 256, 176
ROWS_PER_JOB = 1024
LIB = None


def open_ggml(path: str) -> None:
    global LIB
    LIB = ctypes.CDLL(path)
    LIB.ggml_quantize_chunk.restype = ctypes.c_size_t
    LIB.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_void_p]
    LIB.ggml_quantize_init.argtypes = [ctypes.c_int]
    LIB.ggml_quantize_init(Q5_K)


def rows_q5k(job) -> bytes:
    (url, off, *_), r0, r1, cols = job
    raw = F.http_pread(url, off + r0 * cols * 2, (r1 - r0) * cols * 2)
    w = np.ascontiguousarray(F.M5.bf16_to_f32(raw, [r1 - r0, cols]), dtype=np.float32)
    n = (r1 - r0) * cols // BLOCK_VALUES * BLOCK_BYTES
    out = ctypes.create_string_buffer(n)
    if LIB.ggml_quantize_chunk(Q5_K, w.ctypes.data, out, 0, r1 - r0, cols, None) != n:
        raise F.S.ConvertError(f"{url}: ggml wrote another size than {n}")
    return out.raw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--ggml", required=True)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/basalt-flash"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if os.path.exists(a.out):
        F.die(f"{a.out} exists")
    t0 = time.time()
    old = mf.ModelFile(a.src)
    meta = json.loads(old.read("meta"))
    tensors = meta["tensors"]
    ck = F.RemoteCheckpoint(meta["sources"][0]["checkpoint"], pathlib.Path(a.cache))
    plan = F.M5.Plan(ck, F.M5.Geometry(ck.params), False)
    made = {name: fn for name, kind, _, fn, _ in plan.items if kind == "MXFP8"}
    if set(made) != {n for n, t in tensors.items() if t["type"] == "MXFP8"}:
        F.die(f"{a.src}: its MXFP8 matrices are not the release's")
    open_ggml(a.ggml)
    path, base, _ = old.at("gguf")
    with F.S.worker_pool(a.workers) as pool:
        parts = []
        for name, t in tensors.items():
            if name not in made:
                parts.append((path, base + t["offset"], t["bytes"]))
                continue
            _, srcs, rows, cols, _ = made[name]
            for s in srcs:
                ck.need(s, "BF16")
            if cols % BLOCK_VALUES or [cols, sum(rows)] != list(t["shape"]):
                F.die(f"{name}: shape {t['shape']}")
            jobs = [(ck.t[s], r, min(n, r + ROWS_PER_JOB), cols) for s, n in zip(srcs, rows) for r in range(0, n, ROWS_PER_JOB)]
            size = sum(rows) * cols // BLOCK_VALUES * BLOCK_BYTES
            parts.append(mf.Stream(size, F.S.bounded_imap(pool, rows_q5k, iter(jobs), 2 * a.workers)))
        part_file = a.out + ".part"   # OUT exists only when it is whole; the next run writes over a part
        w = mf.ModelWriter(part_file)
        for name in old.names():
            if name not in ("gguf", "meta"):
                w.add_file(name, *old.at(name))
        offsets = w.add_parts("gguf", parts, mf.TENSOR_ALIGN)
        for (name, t), part, off in zip(tensors.items(), parts, offsets):
            t["offset"] = off
            if name in made:
                t.update(type="Q5_K", type_id=Q5_K, bytes=part.size, how="q5_k_from_bf16")
        meta["name"] = f"{meta.get('name', '')}, Q5_K dense"
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
        os.rename(part_file, a.out)
    print(f"done: {len(made)} matrices as Q5_K, {os.path.getsize(a.out) / 2**30:.2f} GiB in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
