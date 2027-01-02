"""The long-chat figure from benchmarks/results/long-chat-rtx5090.json. Run from the repository root; needs matplotlib.

    python3 docs/img/plot_long_chat.py
"""
import json
from pathlib import Path

from plot_style import save

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "benchmarks/results/long-chat-rtx5090.json"
STEM = ROOT / "docs/img/long-chat"


def figure_data():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    nemotron, others = result["nemotron"], result["others"]
    return {
        "title": f"Write speed after a long prompt, {result['hardware']}",
        "panels": [
            {"title": nemotron["model"],
             "series": [{"label": s["label"], "x": nemotron["prompt_tokens"], "y": s["write"]} for s in nemotron["series"]]},
            {"title": "Other models, Dolerite",
             "series": [{"label": s["label"], "x": s["prompt_tokens"], "y": s["write"]} for s in others["series"]]},
        ],
    }


def draw(fig, theme, data):
    for ax, panel in zip(fig.subplots(1, 2), data["panels"]):
        for series, color, marker in zip(panel["series"], theme["series"], "oDs^"):
            ax.plot(series["x"], series["y"], marker=marker, color=color, linewidth=2, label=series["label"])
        ax.set_title(panel["title"])
        ax.set_ylim(0, 1.08 * max(max(s["y"]) for s in panel["series"]))
        ax.xaxis.set_major_formatter("{x:,g}")
        ax.set_xlabel("prompt tokens")
        ax.legend(loc="lower left")
    fig.axes[0].set_ylabel("output tokens per second")
    fig.suptitle(data["title"], x=0.01, ha="left", fontsize=11, fontweight="bold")


if __name__ == "__main__":
    save(str(STEM), draw, figure_data(), width=10.0, height=4.6)
