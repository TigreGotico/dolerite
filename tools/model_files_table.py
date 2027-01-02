#!/usr/bin/env python3
"""Writes the file table of each model guide from docs/models/files.json, between the `files` markers."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import BLOCK_GEOMETRY  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "docs" / "models"
DATA = MODELS / "files.json"
BEGIN, END = "<!-- files:begin -->", "<!-- files:end -->"


def bits(types: str) -> str:
    """`NVFP4 / MXFP8` -> each known GGUF type with its bits per weight (block bytes x 8 / values)."""
    def one(t: str) -> str:
        if t not in BLOCK_GEOMETRY:
            return t
        values, size = BLOCK_GEOMETRY[t]
        return f"{t} ({round(size * 8 / values, 2):g})"

    return " / ".join(one(t) for t in types.split(" / "))


def measured(row: dict, key: str, field: str, fmt: str) -> str:
    m = row.get(key)
    if m is None or field not in m:
        return ""
    engine = f" ({m['engine']})" if m["engine"] == "llama.cpp" else ""
    return format(m[field], fmt) + engine


def table(guide: dict) -> str:
    rows = guide["rows"]
    # "Other weights" is a column only when most rows have it; else the few known values join the row's text
    wide = sum("rest" in r for r in rows) * 2 > len(rows)
    if not wide:
        rows = [{**r, "use": f"{r['use']} Other weights: {bits(r['rest'])}."} if "rest" in r else r for r in rows]
    kld = guide.get("kld_head", "KLD (its maker)")
    columns = [
        ("File", lambda r: f"[{r['file']}]({r['url']})" if "url" in r else r["file"]),
        (f"{guide.get('main', 'Experts')} (bits per weight)", lambda r: bits(r.get("type", ""))),
        ("Other weights", lambda r: bits(r.get("rest", "")) if wide else ""),
        ("Size", lambda r: f"{r['gb']} GB" if "gb" in r else ""),
        ("Card memory", lambda r: measured(r, "card", "mib", ",") + (" MiB" if "card" in r else "")),
        ("Write, tokens/s", lambda r: measured(r, "speed", "write", ",.0f")),
        ("Read, tokens/s", lambda r: measured(r, "speed", "read", ",")),
        ("Quality", lambda r: measured(r, "quality", "score", ".1f")),
        (kld, lambda r: f"{r['kld']:.3f}" if "kld" in r else ""),
        ("Use it when", lambda r: r["use"]),
    ]
    cells = [[get(r) for _, get in columns] for r in rows]
    keep = [i for i in range(len(columns)) if any(c[i] for c in cells)]
    lines = ["| " + " | ".join(columns[i][0] for i in keep) + " |", "| " + " | ".join(["---"] * len(keep)) + " |"]
    # a value nobody measured, and a fact about the file that the repository does not have
    empty = ["not measured" if columns[i][0] in ("Card memory", "Write, tokens/s", "Read, tokens/s", "Quality", kld) else "not recorded"
             for i in range(len(columns))]
    lines += ["| " + " | ".join(c[i] or empty[i] for i in keep) + " |" for c in cells]

    notes = []
    if any(k in r for r in rows for k in ("speed", "quality", "card")):
        notes.append("Measured by us on an RTX 5090 with 96 GB of RAM, in Dolerite (or in Basalt, which it is forked "
                     "from) unless the cell names another engine.")
    if any("speed" in r for r in rows):
        notes.append("Write and read speeds are for one request.")
    if any("card" in r for r in rows):
        vision = any(r.get("card", {}).get("vision") for r in rows)
        notes.append("Card memory is at a context of 32K" + (", with `--vision dynamic`." if vision else "."))
    if any("quality" in r for r in rows):
        notes.append("Quality is our test of 448 questions in ten sets, 0 to 100; one or two points are within its noise.")
    if any(r.get("quality", {}).get("engine") == "llama.cpp" for r in rows):
        notes.append("The llama.cpp runs cut off more long answers, so their scores can be a little low.")
    if any("kld" in r for r in rows):
        notes.append(guide.get("kld_note", "KLD is the distance from the original model, from the pack author's own test: lower is closer."))
    text = "\n".join(lines) + ("\n\n" + " ".join(notes) if notes else "")
    return f"**Short answer:** {guide['short']}\n\n{text}"


def render(text: str, guide: dict) -> str:
    return re.sub(f"{BEGIN}.*?{END}", lambda _: f"{BEGIN}\n{table(guide)}\n{END}", text, flags=re.S)


def stale() -> list[str]:
    """The guides whose table differs from files.json, or that lack the markers or an entry."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    bad = []
    for path in sorted(MODELS.glob("*.md")):
        if path.name == "index.md":
            continue
        text = path.read_text(encoding="utf-8")
        guide = data.get(path.stem)
        if guide is None or BEGIN not in text or render(text, guide) != text:
            bad.append(path.name)
    return bad + [f"{name} (no guide)" for name in data if not (MODELS / f"{name}.md").exists()]


def main() -> int:
    if "--check" in sys.argv[1:]:
        bad = stale()
        print("\n".join(bad) or "ok")
        return 1 if bad else 0
    for name, guide in json.loads(DATA.read_text(encoding="utf-8")).items():
        path = MODELS / f"{name}.md"
        path.write_text(render(path.read_text(encoding="utf-8"), guide), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
