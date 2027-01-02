"""A mistral5 pack of Mistral 5 Flash with the routed experts of a GGUF, read over HTTP ranges from two repositories, with no local
copy of either:

  flash_node_pack.py --checkpoint URL --experts-gguf URL --out OUT.basalt [--plan]

  --checkpoint URL   the consolidated release (its resolve/<rev>/ base URL): every tensor but the trunk's routed experts, converted
                     as checkpoint_mistral5.py converts them, and the MTP block's MXFP4 experts repacked bit-exact
  --experts-gguf URL a GGUF of the same model (its first shard, ...-00001-of-0000N.gguf): the trunk's routed experts as its
                     quantizer left them, each expert's blob [up rows | down rows] cut from its layer's two tensors

  --plan             print the layers' expert types and the pack's bytes, write nothing
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import sys
import tempfile
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint_mistral5 as M5  # noqa: E402
import model_sections as S  # noqa: E402
from convert_job import Job, die  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

UA = {"User-Agent": "basalt-convert"}
# the ggml types the experts may have: (values a block, bytes a block)
GGML_BLOCK = {16: (256, 66), 17: (256, 74), 18: (256, 98), 39: (32, 17)}


def row_bytes(t: int, cols: int) -> int:
    if t not in GGML_BLOCK:
        raise S.ConvertError(f"experts of ggml type {t}: only {', '.join(map(str, sorted(GGML_BLOCK)))} are taken")
    qk, b = GGML_BLOCK[t]
    if cols % qk:
        raise S.ConvertError(f"type {t}: {cols} columns are not whole blocks of {qk}")
    return cols // qk * b


# ---- ranges

def http_pread(url: str, off: int, n: int, to_end: bool = False) -> bytes:
    """The `n` bytes at `off`; `to_end`: fewer when the file ends before them."""
    if n == 0:
        return b""
    last = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers=dict(UA, Range=f"bytes={off}-{off + n - 1}"))
            with urllib.request.urlopen(req, timeout=120) as r:
                b = r.read()
            if len(b) == n or (to_end and b):
                return b
            last = f"{len(b)} of {n} bytes"
        except Exception as e:  # noqa: BLE001 - a dropped connection is retried
            last = str(e)
        time.sleep(min(30, 2 ** attempt))
    raise S.ConvertError(f"{url} [{off}+{n}]: {last}")


_local_pread = M5._pread


def any_pread(path: str, off: int, n: int) -> bytes:
    return http_pread(path, off, n) if path.startswith(("http://", "https://")) else _local_pread(path, off, n)


M5._pread = any_pread   # before the pool forks: its workers read the same way


def fetch(url: str, dest: pathlib.Path) -> pathlib.Path:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    return dest


# ---- the release, read remotely

class RemoteCheckpoint(M5.Checkpoint):
    def __init__(self, base: str, cache: pathlib.Path):
        self.base = base.rstrip("/") + "/"
        self.dir = cache
        for f in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
            if not (cache / f).is_file():
                fetch(self.base + f, cache / f)
        self.params = json.loads((cache / "params.json").read_text(encoding="utf-8"))
        index = json.loads((cache / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
        shards = sorted(set(index["weight_map"].values()))
        self.files = [self.base + s for s in shards]
        self.t = {}
        for url in self.files:
            n = struct.unpack("<Q", http_pread(url, 0, 8))[0]
            head = json.loads(http_pread(url, 8, n))
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.t[k] = (url, 8 + n + a, v["dtype"], list(v["shape"]), b - a)
                size = M5.ITEM_BYTES.get(v["dtype"])
                if size and math.prod(v["shape"]) * size != b - a:
                    raise S.ConvertError(f"{k}: {b - a} bytes for {v['dtype']} {v['shape']}")


# ---- the experts' GGUF, read remotely

class Gguf:
    """The tensors of a split GGUF: name -> (url, absolute offset, type, dims)."""

    def __init__(self, first: str):
        if "-00001-of-" not in first:
            raise S.ConvertError("--experts-gguf names the first shard (...-00001-of-0000N.gguf)")
        n = int(first.rsplit("-of-", 1)[1].split(".")[0])
        self.t = {}
        self.kv = {}
        for i in range(1, n + 1):
            url = first.replace("-00001-of-", f"-{i:05d}-of-")
            self._read(url, i == 1)

    def _read(self, url: str, keep_kv: bool):
        size = 1 << 22
        while True:
            b = http_pread(url, 0, size, to_end=True)
            try:
                self._parse(url, b, keep_kv)
                return
            except (struct.error, IndexError, UnicodeDecodeError):
                size *= 4
                if size > 1 << 30:
                    raise S.ConvertError(f"{url}: a GGUF header larger than 1 GiB")

    def _parse(self, url: str, b: bytes, keep_kv: bool):
        o = 0

        def rd(fmt):
            nonlocal o
            v = struct.unpack_from("<" + fmt, b, o)
            o += struct.calcsize("<" + fmt)
            return v[0]

        def rs():
            nonlocal o
            n = rd("Q")
            s = b[o:o + n].decode("utf-8")
            if len(s.encode()) != n:
                raise IndexError
            o += n
            return s
        size = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def val(t):
            if t == 8:
                return rs()
            if t == 9:
                at, n = rd("I"), rd("Q")
                return [val(at) for _ in range(n)]
            return rd(size[t])
        if b[:4] != b"GGUF":
            raise S.ConvertError(f"{url}: not a GGUF")
        o = 4
        _, nt, nkv = rd("I"), rd("Q"), rd("Q")
        kv = {}
        for _ in range(nkv):
            k = rs()
            kv[k] = val(rd("I"))
        infos = []
        for _ in range(nt):
            name = rs()
            nd = rd("I")
            dims = [rd("Q") for _ in range(nd)]
            infos.append((name, dims, rd("I"), rd("Q")))
        align = int(kv.get("general.alignment", 32))
        data = (o + align - 1) // align * align
        if keep_kv:
            self.kv = {k: v for k, v in kv.items() if not k.startswith("tokenizer.")}
        for name, dims, t, off in infos:
            self.t[name] = (url, data + off, t, dims)


class GgufExperts:
    """The experts section: the MoE layers' blobs from the GGUF, then the MTP block's MXFP4 from the release."""

    def __init__(self, gg: Gguf, ck, g):
        self.gg, self.ck, self.g = gg, ck, g
        # the GGUF's blocks are the pattern's mixers in order; those that carry experts are the MoE layers
        self.blocks = sorted({int(k.split(".")[1]) for k in gg.t if k.startswith("blk.") and k.endswith("ffn_up_exps.weight")})
        if self.blocks != [i for i, m in enumerate(g.mixers) if m in g.moe]:
            raise S.ConvertError(f"the GGUF's blocks with experts ({self.blocks}) are not the release's MoE layers")
        self.layers = []   # (up type, down type, up bytes, down bytes, offset)
        off = 0
        for b in self.blocks:
            _, _, tu, du = gg.t[f"blk.{b}.ffn_up_exps.weight"]
            _, _, td, dd = gg.t[f"blk.{b}.ffn_down_exps.weight"]
            if du != [g.latent, g.ff_exp, g.n_expert] or dd != [g.ff_exp, g.latent, g.n_expert]:
                raise S.ConvertError(f"GGUF block {b}: expert shapes {du} / {dd}")
            up, down = g.ff_exp * row_bytes(tu, g.latent), g.latent * row_bytes(td, g.ff_exp)
            self.layers.append((tu, td, up, down, off))
            off += (up + down) * g.n_expert
        if g.mtp:
            up, down = g.ff_exp * row_bytes(M5.MXFP4, g.latent), g.latent * row_bytes(M5.MXFP4, g.ff_exp)
            self.layers.append((M5.MXFP4, M5.MXFP4, up, down, off))
            off += (up + down) * g.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.g.n_expert}, total {self.total}; "
                f"blob [up | down], no gate)\n")
        return (head + "".join(f"{l} {tu} {td} {off} {up + down}\n" for l, (tu, td, up, down, off) in enumerate(self.layers))).encode()

    def jobs(self):
        g = self.g
        for b, (_, _, up, down, _) in zip(self.blocks, self.layers):
            uu, uo, _, _ = self.gg.t[f"blk.{b}.ffn_up_exps.weight"]
            du, do, _, _ = self.gg.t[f"blk.{b}.ffn_down_exps.weight"]
            for e0 in range(0, g.n_expert, M5.EXPERTS_PER_JOB):
                n = min(g.n_expert, e0 + M5.EXPERTS_PER_JOB) - e0
                yield ("gguf_experts", (uu, uo + e0 * up, up), (du, do + e0 * down, down), n)
        if g.mtp:
            p = "mtp_layers.0."
            for e0 in range(0, g.n_expert, M5.EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(g.n_expert, e0 + M5.EXPERTS_PER_JOB)):
                    spec = []
                    for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                        wp, woff, *_ = self.ck.need(f"{p}experts.{e}.{role}.weight", "U8", [rows, cols // 2])
                        sp, soff, *_ = self.ck.need(f"{p}experts.{e}.{role}.weight_scale", "U8", [rows, cols // 32])
                        spec.append(((wp, woff), (sp, soff), rows, cols))
                    batch.append((f"{p}expert {e}", spec))
                yield ("experts", batch)


def _job(args):
    if args[0] == "gguf_experts":
        _, (uu, uo, up), (du, do, down), n = args
        ub = http_pread(uu, uo, up * n)
        db = http_pread(du, do, down * n)
        return b"".join(ub[i * up:(i + 1) * up] + db[i * down:(i + 1) * down] for i in range(n))
    return M5._job(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--experts-gguf", required=True)
    ap.add_argument("--out")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/basalt-flash"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--name", default="Mistral-5-Flash-422B, GGUF experts")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.out and not a.plan:
        ap.error("--out or --plan")
    cache = pathlib.Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    vision = not a.no_vision
    try:
        t0 = time.time()
        ck = RemoteCheckpoint(a.checkpoint, cache)
        g = M5.Geometry(ck.params)
        gg = Gguf(a.experts_gguf)
        print(f"headers read in {time.time() - t0:.1f} s: release {len(ck.t)} tensors, GGUF {len(gg.t)}", flush=True)
        plan = M5.Plan(ck, g, vision)
        experts = GgufExperts(gg, ck, g)
        gbytes = sum(M5.Plan.type_bytes(t, s) for _, t, s, _, _ in plan.items)
        types = {}
        for li, (tu, td, *_) in enumerate(experts.layers):
            types.setdefault((tu, td), []).append(li)
        for (tu, td), ls in sorted(types.items()):
            print(f"  experts up {tu} down {td}: layers {ls}")
        print(f"  experts {experts.total / 2**30:.2f} GiB, other tensors {gbytes / 2**30:.2f} GiB ({len(plan.items)})", flush=True)
        if a.plan:
            return
        kv = M5.model_kv(ck, g, a.name, vision)
    except S.ConvertError as e:
        die(str(e))
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force)")
    import tokenizer
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, M5.drain_on_convert_error(S.worker_pool(a.workers)) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                done, t1 = 0, time.time()
                for blob in S.bounded_imap(pool, _job, experts.jobs(), 2 * a.workers):
                    if isinstance(blob, str):
                        raise S.ConvertError(blob)
                    done += len(blob)
                    if done // (4 << 30) != (done - len(blob)) // (4 << 30):
                        print(f"  experts {done / 2**30:.1f} of {experts.total / 2**30:.1f} GiB, "
                              f"{done / 2**20 / (time.time() - t1):.0f} MiB/s", flush=True)
                    yield blob
            job.chunks("experts", expert_chunks())
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts, tens = [], {}
            for name_, type_name, shape, fn, how in plan.items:
                nbytes = M5.Plan.type_bytes(type_name, shape)
                if isinstance(fn, tuple):
                    def mx_chunks(spec=fn, nm=name_):
                        for blob in S.bounded_imap(pool, _job, plan.mx_jobs(spec), 2 * a.workers):
                            if isinstance(blob, str):
                                raise S.ConvertError(f"{nm}: {blob}")
                            yield blob
                    parts.append(Stream(nbytes, mx_chunks()))
                else:
                    data = fn()
                    if len(data) != nbytes:
                        raise S.ConvertError(f"{name_}: {len(data)} bytes, expected {nbytes}")
                    parts.append(data)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for (name_, type_name, shape, _, how), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": M5.TYPE_ID[type_name], "shape": list(reversed(shape)),
                               "bytes": M5.Plan.type_bytes(type_name, shape), "offset": off, "how": how}
            meta = {
                "format": "basalt", "version": 2, "name": a.name, "arch": M5.ARCH,
                "converter": {"tool": "tools/convert/flash_node_pack.py"},
                "sources": [{"checkpoint": a.checkpoint, "experts_gguf": a.experts_gguf}],
                "gguf_kv": kv, "tensors": tens,
                "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
                "params": ck.params,
                "experts_gguf_kv": gg.kv,
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {out.stat().st_size / (1 << 30):.2f} GiB in {time.time() - job.t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
