"""Explore headline event tone and prepare a local, unsplit news snapshot."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from azlingua.data.loader import PROJECT_ROOT
from azlingua.data.news import load_news, snapshot
from azlingua.data.news_audit import LABELS, PER_CLASS, SEED, audit, select_sample
from azlingua.preprocessing.cleaning import clean_text
from azlingua.preprocessing.normalization import comparison_key
from azlingua.training.word_tfidf import tokenize_az


def verified_rows(root):
    spec, _ = snapshot(root)
    stats, rows = audit(load_news(root))
    ids = select_sample(rows).index.tolist()
    identity = {"protocol": "event_then_opinion_v1", "dataset_sha256": spec["sha256"],
                "source_ids": ids}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    metadata = {
        "dataset": spec["dataset_id"], "version": spec["version"],
        "dataset_sha256": spec["sha256"], "sample_sha256": digest,
        "seed": SEED, "per_class": PER_CLASS, "protocol": identity["protocol"],
    }
    metrics = root / "reports/metrics"
    quality = json.loads((metrics / "news_quality_audit.json").read_text(encoding="utf-8-sig"))
    review = json.loads((metrics / "news_manual_review.json").read_text(encoding="utf-8-sig"))
    if quality != {**metadata, **stats}:
        raise ValueError("Quality audit does not match the current snapshot")
    if any(review.get(k) != v for k, v in metadata.items()) or review.get("reviewed") != len(ids):
        raise ValueError("Review sample mismatch or incomplete review")
    return rows, ids, metadata


def prepare(rows, reviewed_ids):
    """Keep original row IDs and raw text. Do not learn features or change labels."""
    if rows.empty or not rows.index.is_unique or not rows["label"].isin(LABELS).all():
        raise ValueError("Invalid audited rows")
    if not set(reviewed_ids).issubset(rows.index) or len(set(reviewed_ids)) != len(reviewed_ids):
        raise ValueError("Invalid review IDs")
    frame = rows[["text", "label"]].rename(columns={"label": "labels"}).copy()
    frame.index.name = "source_id"
    frame = frame.reset_index()
    frame["clean_text"] = frame["text"].map(clean_text)
    frame["key"] = frame["clean_text"].map(comparison_key)
    if frame["key"].eq("").any() or not frame["key"].is_unique:
        raise ValueError("Empty or colliding cleaned keys require review")
    frame["exclude_from_test"] = frame["source_id"].isin(reviewed_ids)
    return frame


def describe(frame):
    tokens = frame["clean_text"].map(tokenize_az)
    lengths = tokens.map(len)
    if lengths.eq(0).any():
        raise ValueError("Empty token sequence")
    frequencies = Counter(token for seq in tokens for token in seq)
    token_keys = tokens.map(tuple)

    def stats(values):
        return {"min": int(values.min()), "median": float(values.median()),
                "mean": round(float(values.mean()), 3),
                "p95": float(values.quantile(0.95)), "max": int(values.max())}

    report = {
        "target": "headline event tone",
        "rows": len(frame),
        "classes": frame["labels"].value_counts().sort_index().to_dict(),
        "protected_rows": int(frame["exclude_from_test"].sum()),
        "cleaning_changed_rows": int(frame["text"].ne(frame["clean_text"]).sum()),
        "characters": stats(frame["clean_text"].str.len()),
        "tokens": stats(lengths),
        "tokens_by_class": {k: stats(lengths[frame["labels"].eq(k)]) for k in LABELS},
        "total_tokens": int(lengths.sum()),
        "distinct_tokens": len(frequencies),
        "repeated_token_sequences": int(token_keys.duplicated().sum()),
        "top_tokens": dict(frequencies.most_common(15)),
    }
    return report, lengths


def plot(report, lengths, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(12, 6.3), facecolor="#f5f7fa")
    fig.text(.05, .92, "Azerbaijani news headlines", fontsize=21, weight="bold", color="#163049")
    fig.text(.05, .86, f"{report['rows']:,} unique headlines   /   Event tone   /   Before splitting",
             fontsize=12, color="#43596a")
    left, middle, right = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1.35, 1.1]})
    fig.subplots_adjust(left=.075, bottom=.14, top=.72, right=.97, wspace=.48)
    for ax, title in zip((left, middle, right),
                         ("Class counts", "Tokens per headline", "Most frequent tokens")):
        ax.set_title(title, loc="left", pad=16, weight="bold", color="#163049")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#405469", labelsize=9)
        ax.set_axisbelow(True)
    counts = [report["classes"][label] for label in LABELS]
    bars = left.bar(["Negative", "Neutral", "Positive"], counts,
                    color=["#bb5346", "#687c99", "#087968"], width=.68)
    left.bar_label(bars, padding=5)
    left.set_ylim(0, max(counts) * 1.16)
    left.grid(axis="y", color="#e5ebf1")
    middle.hist(lengths, bins=[i - .5 for i in range(1, int(lengths.max()) + 2)],
                color="#28628e", rwidth=.86)
    middle.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    middle.grid(axis="y", color="#e5ebf1")
    middle.axvline(report["tokens"]["median"], color="#bb5346", linestyle="--",
                   label=f"Median {report['tokens']['median']:g}")
    middle.legend(frameon=False)
    words = list(report["top_tokens"].items())[:10][::-1]
    bars = right.barh([word for word, _ in words], [n for _, n in words], color="#087968")
    right.bar_label(bars, padding=4, fontsize=9)
    right.set_xlim(0, max(n for _, n in words) * 1.25)
    right.set_xticks([])
    fig.text(.05, .045, "AzLingua    /    Kaggle news v1    /    Token counts include function words and numbers",
             fontsize=10, color="#43596a")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)


def main(root: Path = PROJECT_ROOT):
    rows, reviewed, metadata = verified_rows(root)
    frame = prepare(rows, reviewed)
    stats, lengths = describe(frame)
    report = {**metadata, **stats}
    folder = root / "data/interim/az_news_sentiment" / f"v{metadata['version']}"
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / "headlines.parquet", index=False)
    plot(report, lengths, root / "reports/figures/news_eda.png")
    path = root / "reports/metrics/news_eda.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print("Unique headlines:", report["rows"], "| Protected:", report["protected_rows"])
    print("Classes:", report["classes"])
    print("Tokens per headline:", report["tokens"])
    print("Total tokens:", report["total_tokens"], "| Distinct:", report["distinct_tokens"])
    print("Repeated token sequences:", report["repeated_token_sequences"])
    print("Saved headlines.parquet, news_eda.json and news_eda.png")


if __name__ == "__main__":
    main()
