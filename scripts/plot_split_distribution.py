"""Plot LocalDoc split sizes and class balance from the aggregate report."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from azlingua.data.loader import PROJECT_ROOT

SPLITS = ("train", "validation", "test")
CLASSES = ("negative", "neutral", "positive")
INK, MUTED, BG = "#132F46", "#435E74", "#F8FAFC"
SPLIT_COLORS = ("#00796F", "#385C89", "#76519B")
CLASS_COLORS = ("#B42333", "#53667F", "#127646")


def load_report(path):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    parts = report["splits"]
    if set(parts) != set(SPLITS):
        raise ValueError("Unexpected split names")
    for name, part in parts.items():
        counts = part["classes"]
        if set(counts) != set(CLASSES) or min(counts.values()) <= 0:
            raise ValueError(f"Invalid class counts in {name}")
        if sum(counts.values()) != part["rows"]:
            raise ValueError(f"Class total mismatch in {name}")
    for field in ("rows", "groups"):
        if sum(part[field] for part in parts.values()) != report[field]:
            raise ValueError(f"Invalid {field} total")
    return report


def plot(report, output):
    parts = report["splits"]
    total = report["rows"]
    fig = Figure(figsize=(12, 7), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def label(x, y, text, size=12, color=INK, bold=False, align="left"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                weight="bold" if bold else "normal")

    def box(x, y, width, height, color):
        ax.add_patch(Rectangle((x, y), width, height, color=color, linewidth=0))

    label(0.05, 0.937, "AZLINGUA   /   LOCALDOC SENTIMENT", 11, "#00796F", True)
    label(0.95, 0.937, f"Seed {report['seed']}", 11, MUTED, align="right")
    label(0.05, 0.856, "Dataset split and class balance", 25, bold=True)
    label(0.05, 0.788, f"{total:,} texts across {report['groups']:,} groups", 13, MUTED)

    x = 0.05
    for i, name in enumerate(SPLITS):
        count = parts[name]["rows"]
        share = count / total
        width = 0.90 * share
        box(x, 0.655, width - 0.002, 0.075, SPLIT_COLORS[i])
        label(x + width / 2, 0.692, f"{share:.1%}", 12, "white", True, "center")
        left = 0.05 + 0.31 * i
        box(left, 0.593, 0.012, 0.021, SPLIT_COLORS[i])
        label(left + 0.021, 0.604, f"{name.title()}   {count:,}", 13, bold=True)
        x += width

    box(0.05, 0.542, 0.90, 0.002, "#D6E2EA")
    label(0.05, 0.478, "Sentiment within each split", 17, bold=True)
    left, span = 0.20, 0.75
    for i, name in enumerate(CLASSES):
        label(left + span * (i + 0.5) / 3, 0.405, name.title(), 12,
              CLASS_COLORS[i], True, "center")

    for i, name in enumerate(SPLITS):
        part = parts[name]
        y = 0.337 - 0.101 * i
        label(0.05, y, name.title(), 13, bold=True)
        x = left
        for j, sentiment in enumerate(CLASSES):
            count = part["classes"][sentiment]
            share = count / part["rows"]
            width = span * share
            box(x, y - 0.039, width - 0.002, 0.078, CLASS_COLORS[j])
            label(x + width / 2, y, f"{count:,}  ·  {share:.2%}",
                  12, "white", True, "center")
            x += width

    note = f"{report['train_only_rows']:,} protected texts are restricted to training."
    label(0.05, 0.046, note, 11, MUTED)
    label(0.95, 0.046, "Percentages rounded independently", 10, MUTED, align="right")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    report = load_report(PROJECT_ROOT / "reports/metrics/localdoc_splits.json")
    output = args.output_root / "reports/figures/localdoc_split_distribution.png"
    plot(report, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
