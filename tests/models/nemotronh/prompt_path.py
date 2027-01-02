"""A prompt longer than one chunk (1,024 rows), read through the prompt path, gives the logits of the same prompt read one
token at a time through the decode path, within the attention's tensor-core error. Over a tiny pack; also with head counts
that the prompt's attention kernel does not take (6 heads over 2), which keep the decode's. The prompt's first tokens
differ from the rest and the attention is sharp, so that cache cells written at the wrong place move the logits. Every
expert of the pack is selected, so that no difference between the paths can change the routing.

    python3 prompt_path.py BUILD/bin/basalt
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
    import tiny_gguf
except ImportError as e:
    print(f"skipped: {e}")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[3]
TOKENS = 1100   # past one chunk of 1,024 rows
TOL = 0.25      # largest logit difference over the logits' standard deviation; the two paths' rounding gives up to 0.09


def main() -> int:
    basalt = sys.argv[1]
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT}/tools:{ROOT}/tools/convert")
    ids = ",".join(str(t % 20 + (100 if t < 80 else 0)) for t in range(TOKENS))
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        for heads in (tiny_gguf.NH, 6):
            gguf, pack = Path(d, f"m{heads}.gguf"), Path(d, f"m{heads}.basalt")
            tiny_gguf.build(gguf, experts_n=tiny_gguf.USED, heads=heads, attn_gain=4.0)
            subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), "--gguf", str(gguf), "--out", str(pack)],
                           check=True, env=env, stdout=subprocess.DEVNULL)
            rows = {}
            for name, flags in (("prompt", []), ("decode", ["--diag-serial-prompt"])):
                out = Path(d, f"{name}{heads}.f32")
                cmd = [basalt, "--model", str(pack), "--tokens", ids, "--max-new", "1", "--greedy", "--diag-logits", str(out)]
                r = subprocess.run(cmd + flags, capture_output=True, text=True, timeout=300)
                if r.returncode:
                    sys.exit(f"FAILED: exit {r.returncode} ({name})\n{(r.stdout + r.stderr)[-1500:]}")
                if "prompt chunk=1024" not in r.stdout + r.stderr:
                    sys.exit(f"FAILED: the prompt path did not open with 1,024-row chunks\n{(r.stdout + r.stderr)[-1500:]}")
                # the last row: the prompt's last token
                rows[name] = np.fromfile(out, dtype="<f4").reshape(-1, tiny_gguf.V)[-1]
            err = float(np.abs(rows["prompt"] - rows["decode"]).max() / rows["decode"].std())
            ok = np.isfinite(err) and err < TOL
            print(f"{heads} heads, {TOKENS} tokens: max logit difference {err:.2e} of the logits' std  {'ok' if ok else 'FAIL'}")
            failed += not ok
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
