"""Writes the speed table of docs/benchmarks.md, the notes on its rows and the figures' alt texts from the result file.

    python3 docs/img/speed_table.py          write
    python3 docs/img/speed_table.py --check  fail when a page or a figure's JSON differs from the result file
"""
import json
import re
import sys

from plot_speed import RESULT, ROOT, TITLES, figure_data

# each page and the figures it must show
PAGES = {"README.md": ("write", "read"), "docs/index.md": ("write",), "docs/benchmarks.md": ("write", "read")}
TABLE_PAGE = "docs/benchmarks.md"


def faster(rows, metric):
    return sum(r["dolerite"][metric] > r["llama_cpp"][metric] for r in rows)


def only_with_flags(rows):
    """A sentence for each row where Dolerite writes faster only with settings that are not the default."""
    return "".join(f" {r['model']} writes faster only with `{r['dolerite']['flags']}`." for r in rows
                   if "flags" in r["dolerite"]
                   and r["dolerite"]["default"]["write"] <= r["llama_cpp"]["write"] < r["dolerite"]["write"])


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
           f"{faster(rows, 'read')} of {len(rows)} rows. llama.cpp is faster in the others.{only_with_flags(rows)}", "",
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
    for metric in TITLES:
        text = re.sub(rf"!\[[^\]]*\](\((?:docs/)?img/speed-{metric}\.png\))",
                      lambda m: f"![{alt(result, metric)}]{m[1]}", text)
    return text


def stale():
    """The files that differ from the result file, and the parts that are missing."""
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    bad = []
    for page, metrics in PAGES.items():
        text = (ROOT / page).read_text(encoding="utf-8")
        if render(text, result) != text:
            bad.append(page)
        bad += [f"{page}: no {name} markers" for name in ("speed-table", "speed-limits")
                if page == TABLE_PAGE and not re.search(f"<!-- {name}:begin -->.*?<!-- {name}:end -->", text, re.S)]
        bad += [f"{page}: no {metric} figure" for metric in metrics
                if not re.search(rf"!\[[^\]]*\]\((?:docs/)?img/speed-{metric}\.png\)", text)]
    for metric in TITLES:
        stem = ROOT / f"docs/img/speed-{metric}"
        data = stem.with_suffix(".json")
        if not data.is_file() or json.loads(data.read_text(encoding="utf-8")) != figure_data(metric):
            bad.append(str(data.relative_to(ROOT)))
        if not stem.with_suffix(".png").is_file():
            bad.append(f"no {stem.relative_to(ROOT)}.png")
    return bad


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = stale()
        if bad:
            sys.exit(f"differs from {RESULT.relative_to(ROOT)}: {', '.join(bad)}")
    else:
        result = json.loads(RESULT.read_text(encoding="utf-8"))
        for page in PAGES:
            path = ROOT / page
            path.write_text(render(path.read_text(encoding="utf-8"), result), encoding="utf-8")
