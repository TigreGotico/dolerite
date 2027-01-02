"""Writes the speed tables, the notes on the speed rows and the figures' alt texts from the result files.

    python3 docs/img/speed_table.py          write
    python3 docs/img/speed_table.py --check  fail when a page or a figure's JSON differs from a result file
"""
import json
import re
import sys

import plot_long_chat
from plot_speed import RESULT, ROOT, TITLES, figure_data

# each page and the figures it must show
PAGES = {"README.md": ("write",), "docs/index.md": ("write",), "docs/benchmarks.md": ("write", "read")}
TABLE_PAGE = "docs/benchmarks.md"
LONG_CHAT_PAGE = "docs/models/nemotron-3.md"
LONG_CHAT_IMAGE_PAGE = "docs/benchmarks.md"


def faster(rows, metric):
    return sum(r["dolerite"][metric] > r["llama_cpp"][metric] for r in rows)


def by_file_type(rows):
    same = [r for r in rows if r["dolerite"]["file"] == r["llama_cpp"]["file"]]
    other = [r for r in rows if r["dolerite"]["file"] != r["llama_cpp"]["file"]]
    out = ["| Rows | Count | Dolerite writes faster | Dolerite reads faster |", "| :--- | ---: | ---: | ---: |"]
    for name, group in (("Same file type in both columns", same), ("Other rows", other)):
        out.append(f"| {name} | {len(group)} | {faster(group, 'write')} | {faster(group, 'read')} |")
    return out


def table(result):
    rows = result["rows"]
    out = [f"Hardware: {result['hardware']}. Unit: {result['unit']}.", "",
           f"Method: {result['method']}", "", f"Builds: {result['builds']}.", "",
           f"Dolerite writes faster in {faster(rows, 'write')} of {len(rows)} rows and reads faster in "
           f"{faster(rows, 'read')} of {len(rows)} rows. llama.cpp is faster in the others.", "",
           *by_file_type(rows), "",
           "| Model | Bits | Dolerite file | Dolerite write | Dolerite read | llama.cpp file | llama.cpp write | llama.cpp read |",
           "| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |"]
    for r in rows:
        d, l = r["dolerite"], r["llama_cpp"]
        out.append(f"| {r['model']} | {r['bits']} | {d['file']} | {d['write']:,} | {d['read']:,} "
                   f"| {l['file']} | {l['write']:,} | {l['read']:,} |")
    return "\n".join(out)


def limits(result):
    """One list item for each row that has a note, or a value measured with settings that are not the default."""
    out = []
    for r in result["rows"]:
        for key, name in (("dolerite", "Dolerite"), ("llama_cpp", "llama.cpp")):
            e = r[key]
            if "flags" in e:
                d = e["default"]
                out.append(f"- {r['model']}: {name} was measured with `{e['flags']}`. With the default reserve it writes "
                           f"{d['write']:,} and reads {d['read']:,} tokens per second.")
        if "note" in r:
            out.append(f"- {r['model']}: {r['note']}")
    return "\n".join(out)


def long_chat_table():
    nemotron = json.loads(plot_long_chat.RESULT.read_text(encoding="utf-8"))["nemotron"]
    head = [s["label"].replace("DFlash 2 drafter", "[DFlash 2 drafter](#drafter)") for s in nemotron["series"]]
    out = ["| Prompt tokens | " + " | ".join(head) + " |", "| ---: |" + " ---: |" * len(head)]
    for i, x in enumerate(nemotron["prompt_tokens"]):
        out.append(f"| {x:,} | " + " | ".join(f"{s['write'][i]:,}" for s in nemotron["series"]) + " |")
    return "\n".join(out)


def block(text, name, body):
    return re.sub(f"<!-- {name}:begin -->.*?<!-- {name}:end -->",
                  lambda _: f"<!-- {name}:begin -->\n{body}\n<!-- {name}:end -->", text, flags=re.S)


def alt(result, metric):
    rows = result["rows"]
    n = faster(rows, metric)
    return (f"{metric.title()} speed on {result['hardware']}: Dolerite is faster than llama.cpp in {n} of {len(rows)} "
            f"cases, llama.cpp in {len(rows) - n}.")


def render(text, result):
    text = block(text, "speed-table", table(result))
    text = block(text, "speed-limits", limits(result))
    text = block(text, "long-chat", long_chat_table())
    for metric in TITLES:
        text = re.sub(rf"!\[[^\]]*\](\((?:docs/)?img/speed-{metric}\.png\))",
                      lambda m: f"![{alt(result, metric)}]{m[1]}", text)
    return text


def figures():
    """Each figure's path without a suffix, and the data that its JSON must hold."""
    out = {ROOT / f"docs/img/speed-{metric}": figure_data(metric) for metric in TITLES}
    out[plot_long_chat.STEM] = plot_long_chat.figure_data()
    return out


def stale():
    """The files that differ from a result file, and the parts that are missing."""
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    bad = []
    for page in [*PAGES, LONG_CHAT_PAGE]:
        text = (ROOT / page).read_text(encoding="utf-8")
        if render(text, result) != text:
            bad.append(page)
        bad += [f"{page}: no {metric} figure" for metric in PAGES.get(page, ())
                if not re.search(rf"!\[[^\]]*\]\((?:docs/)?img/speed-{metric}\.png\)", text)]
    for page, name in ((TABLE_PAGE, "speed-table"), (TABLE_PAGE, "speed-limits"), (LONG_CHAT_PAGE, "long-chat")):
        if not re.search(f"<!-- {name}:begin -->.*?<!-- {name}:end -->", (ROOT / page).read_text(encoding="utf-8"), re.S):
            bad.append(f"{page}: no {name} markers")
    if "](img/long-chat.png)" not in (ROOT / LONG_CHAT_IMAGE_PAGE).read_text(encoding="utf-8"):
        bad.append(f"{LONG_CHAT_IMAGE_PAGE}: no long-chat figure")
    for stem, figure in figures().items():
        data = stem.with_suffix(".json")
        if not data.is_file() or json.loads(data.read_text(encoding="utf-8")) != figure:
            bad.append(str(data.relative_to(ROOT)))
        if not stem.with_suffix(".png").is_file():
            bad.append(f"no {stem.relative_to(ROOT)}.png")
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = stale()
        if bad:
            sys.exit(f"differs from the result files: {', '.join(bad)}")
    else:
        result = json.loads(RESULT.read_text(encoding="utf-8"))
        for page in [*PAGES, LONG_CHAT_PAGE]:
            path = ROOT / page
            path.write_text(render(path.read_text(encoding="utf-8"), result), encoding="utf-8")
