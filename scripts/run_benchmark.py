"""Reproducible synthetic benchmark for the Pulse AI local engine.

The dataset is generated deterministically from labelled templates:
every example's label is known by construction, which makes the
benchmark a regression test for the engine's *mechanics* (negation,
contrast, intensifiers, neutral factual text), not a claim about
accuracy on real-world reviews.  The README states this plainly.

Run:  python scripts/run_benchmark.py
Writes benchmark/dataset.csv, benchmark/results.csv,
benchmark/results.json and the README figures in assets/.
Metrics are deterministic; only the latency figure depends on the
machine that runs it.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pulse.engine import SentimentEngine  # noqa: E402

POS_ADJ = ["excellent", "wonderful", "fantastic", "great", "lovely",
           "impressive", "delightful", "superb", "pleasant", "brilliant"]
NEG_ADJ = ["terrible", "awful", "horrible", "dreadful", "disappointing",
           "frustrating", "poor", "unpleasant", "mediocre", "annoying"]
# "unpleasant" is absent from the lexicon on purpose: the engine must
# handle it through its general un- prefix rule, not a memorised entry.
SUBJECTS = ["the service", "the food", "the room", "the app",
            "the delivery", "the support team", "the design",
            "the checkout", "the hotel", "the interface"]
NEUTRAL = [
    "The office opens at nine and closes at five.",
    "The package contains a cable, a manual and a warranty card.",
    "Our train leaves from platform four at noon.",
    "The meeting is scheduled for Tuesday afternoon.",
    "The report has twelve pages and three appendices.",
    "She bought two tickets for the evening show.",
    "The building has six floors and a basement garage.",
    "Breakfast is served between seven and ten.",
    "The update changes the settings menu layout.",
    "He parked the car near the station entrance.",
    "The recipe calls for two cups of flour.",
    "Tickets can be collected at the front desk.",
    "The library lends books for three weeks.",
    "Our flight lands in Tunis in the evening.",
    "The form asks for a name, an address and a date.",
    "The shop is on the corner of the main street.",
    "Water boils at one hundred degrees at sea level.",
    "The course runs for eight weeks in the spring.",
    "Please attach the invoice to your message.",
    "The museum is closed on Mondays.",
]
QUESTIONS = [
    "How do I reset my password?",
    "Where is the nearest station?",
    "When does the next session start?",
    "Can I change my booking date?",
    "What time does check-in open?",
    "How long does delivery usually take?",
    "Is parking available near the hotel?",
    "Which documents do I need to bring?",
    "How do I update my email address?",
    "Where can I find the invoice?",
]


def build_dataset() -> list[dict]:
    rows: list[dict] = []

    def add(text: str, label: str, category: str) -> None:
        rows.append({"text": text, "label": label, "category": category})

    for i, subject in enumerate(SUBJECTS):
        for adj in (POS_ADJ[i % len(POS_ADJ)], POS_ADJ[(i + 3) % len(POS_ADJ)]):
            add(f"{subject.capitalize()} was {adj}.", "POSITIVE", "plain")
        for adj in (NEG_ADJ[i % len(NEG_ADJ)], NEG_ADJ[(i + 3) % len(NEG_ADJ)]):
            add(f"{subject.capitalize()} was {adj}.", "NEGATIVE", "plain")

    for text in NEUTRAL:
        add(text, "NEUTRAL", "neutral_factual")
    for text in QUESTIONS:
        add(text, "NEUTRAL", "question")

    # negation: negated positive -> negative, negated negative -> positive
    for i, subject in enumerate(SUBJECTS):
        add(f"{subject.capitalize()} was not {POS_ADJ[i]}.",
            "NEGATIVE", "negation")
        add(f"{subject.capitalize()} was not {NEG_ADJ[i]}.",
            "POSITIVE", "negation")
        add(f"I would not recommend {subject}.", "NEGATIVE", "negation")
        add(f"No complaints about {subject}.", "POSITIVE", "negation")

    # intensifiers / diminishers keep the base label
    for i, subject in enumerate(SUBJECTS):
        add(f"{subject.capitalize()} was absolutely {POS_ADJ[i]}!",
            "POSITIVE", "intensifier")
        add(f"{subject.capitalize()} was extremely {NEG_ADJ[i]}.",
            "NEGATIVE", "intensifier")
        add(f"{subject.capitalize()} was slightly {NEG_ADJ[i]}.",
            "NEGATIVE", "diminisher")
        add(f"{subject.capitalize()} was somewhat {POS_ADJ[i]}.",
            "POSITIVE", "diminisher")

    # contrast: the post-"but" clause carries the verdict
    for i in range(len(SUBJECTS)):
        a, b = SUBJECTS[i], SUBJECTS[(i + 4) % len(SUBJECTS)]
        add(f"{a.capitalize()} was {POS_ADJ[i]}, but {b} was {NEG_ADJ[i]}.",
            "NEGATIVE", "contrast")
        add(f"{a.capitalize()} was {NEG_ADJ[i]}, but {b} was {POS_ADJ[i]}.",
            "POSITIVE", "contrast")
        add(f"Although {a} was {NEG_ADJ[i]}, {b} was {POS_ADJ[i]}.",
            "POSITIVE", "contrast")

    # balanced mixed -> neutral
    for i in range(len(SUBJECTS)):
        add(f"{SUBJECTS[i].capitalize()} was good and "
            f"{SUBJECTS[(i + 5) % len(SUBJECTS)]} was bad.",
            "NEUTRAL", "mixed_balanced")

    # multi-sentence trajectory ending on a clear verdict
    for i in range(len(SUBJECTS)):
        add(f"We arrived in the evening. {SUBJECTS[i].capitalize()} was "
            f"{POS_ADJ[i]} and we left happy.", "POSITIVE", "multi_sentence")
        add(f"We arrived in the evening. {SUBJECTS[i].capitalize()} was "
            f"{NEG_ADJ[i]} and we left disappointed.",
            "NEGATIVE", "multi_sentence")
    # idioms: deliberately hard for a lexicon engine — this category is
    # expected to score lowest, and the README says so.
    idioms = [
        ("The battery died after an hour.", "NEGATIVE"),
        ("It took forever to load.", "NEGATIVE"),
        ("The room was a shoebox.", "NEGATIVE"),
        ("The staff went the extra mile.", "POSITIVE"),
        ("At this price, it was a steal.", "POSITIVE"),
        ("The new app is a breath of fresh air.", "POSITIVE"),
        ("The service left a bad taste.", "NEGATIVE"),
        ("Checkout was a breeze.", "POSITIVE"),
        ("Support left me hanging for days.", "NEGATIVE"),
        ("The food really hit the spot.", "POSITIVE"),
    ]
    for text, label in idioms:
        add(text, label, "idiom_hard")
    return rows


LABELS = ["POSITIVE", "NEUTRAL", "NEGATIVE"]


def evaluate(rows: list[dict]) -> tuple[list[dict], dict]:
    engine = SentimentEngine()
    results, latencies = [], []
    for row in rows:
        start = time.perf_counter()
        analysis = engine.analyze(row["text"])
        latencies.append((time.perf_counter() - start) * 1000)
        results.append({**row, "predicted": analysis.label,
                        "compound": round(analysis.compound, 4),
                        "confidence": analysis.confidence,
                        "correct": analysis.label == row["label"]})

    n = len(results)
    accuracy = sum(r["correct"] for r in results) / n
    confusion = {true: {pred: 0 for pred in LABELS} for true in LABELS}
    for r in results:
        confusion[r["label"]][r["predicted"]] += 1

    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[label] = {"precision": round(precision, 4),
                            "recall": round(recall, 4),
                            "f1": round(f1, 4),
                            "support": sum(confusion[label].values())}
    macro_f1 = statistics.fmean(c["f1"] for c in per_class.values())

    by_category: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r["correct"])
    category_accuracy = {cat: {"accuracy": round(statistics.fmean(v), 4),
                               "n": len(v)}
                         for cat, v in sorted(by_category.items())}

    # calibration: mean confidence vs observed accuracy per bin
    bins = [(0.50, 0.65), (0.65, 0.80), (0.80, 0.90), (0.90, 1.01)]
    calibration = []
    for lo, hi in bins:
        members = [r for r in results if lo <= r["confidence"] < hi]
        if members:
            calibration.append({
                "bin": f"{lo:.2f}-{min(hi, 1.0):.2f}", "n": len(members),
                "mean_confidence": round(
                    statistics.fmean(r["confidence"] for r in members), 4),
                "observed_accuracy": round(
                    statistics.fmean(r["correct"] for r in members), 4)})

    summary = {
        "dataset": "synthetic, template-generated, label known by construction",
        "n_examples": n,
        "label_distribution": dict(Counter(r["label"] for r in rows)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
        "category_accuracy": category_accuracy,
        "calibration": calibration,
        "mean_confidence": round(
            statistics.fmean(r["confidence"] for r in results), 4),
        "environment_dependent": {
            "median_latency_ms_per_text": round(statistics.median(latencies), 3),
            "note": "Latency depends on the machine; all other figures are deterministic.",
        },
    }
    return results, summary


# ---------------------------------------------------------------------------
# Figures (README) — ink / ivory / orange / teal, generated from results
# ---------------------------------------------------------------------------
INK, IVORY, ORANGE, TEAL, MUTED = "#15120F", "#F3EEE4", "#E4572E", "#0E7C7B", "#8A8175"


def _style(ax, title: str) -> None:
    ax.set_facecolor(IVORY)
    ax.figure.patch.set_facecolor(IVORY)
    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", pad=14)
    for spine in ax.spines.values():
        spine.set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)


def make_figures(results: list[dict], summary: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    written = []

    # confusion matrix
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    matrix = [[summary["confusion_matrix"][t][p] for p in LABELS]
              for t in LABELS]
    ax.imshow(matrix, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "pulse", [IVORY, TEAL]), vmin=0)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center",
                    color=IVORY if value > max(map(max, matrix)) * 0.55 else INK,
                    fontsize=13, fontweight="bold")
    ax.set_xticks(range(3), [f"predicted\n{l.lower()}" for l in LABELS])
    ax.set_yticks(range(3), [f"true {l.lower()}" for l in LABELS])
    _style(ax, f"Confusion matrix — {summary['n_examples']} synthetic examples")
    fig.tight_layout()
    path = assets / "benchmark-confusion.png"
    fig.savefig(path); plt.close(fig); written.append(path.name)

    # per-category accuracy
    cats = summary["category_accuracy"]
    names = [c.replace("_", " ") for c in cats]
    values = [cats[c]["accuracy"] * 100 for c in cats]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    bars = ax.barh(names[::-1], values[::-1],
                   color=[TEAL if v >= 90 else ORANGE for v in values[::-1]],
                   height=0.58)
    for bar, v in zip(bars, values[::-1]):
        ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{v:.0f}%", va="center", color=INK, fontsize=9,
                fontweight="bold")
    ax.set_xlim(0, 114); ax.set_xlabel("accuracy (%)", color=INK)
    ax.grid(axis="x", color=MUTED, alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    _style(ax, "Accuracy by construction category")
    fig.tight_layout()
    path = assets / "benchmark-categories.png"
    fig.savefig(path); plt.close(fig); written.append(path.name)

    # calibration
    cal = summary["calibration"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.plot([0.5, 1.0], [0.5, 1.0], color=MUTED, linestyle="--",
            linewidth=1.2, label="perfect calibration")
    ax.plot([c["mean_confidence"] for c in cal],
            [c["observed_accuracy"] for c in cal], color=ORANGE,
            marker="o", markersize=8, linewidth=2.2, label="Pulse AI v2")
    for c in cal:
        ax.annotate(f"n={c['n']}", (c["mean_confidence"],
                                     c["observed_accuracy"]),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=8, color=INK)
    ax.set_xlabel("mean stated confidence", color=INK)
    ax.set_ylabel("observed accuracy", color=INK)
    ax.set_xlim(0.45, 1.02); ax.set_ylim(0.45, 1.02)
    ax.grid(color=MUTED, alpha=0.35, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "Confidence calibration (synthetic benchmark)")
    fig.tight_layout()
    path = assets / "benchmark-calibration.png"
    fig.savefig(path); plt.close(fig); written.append(path.name)

    # compound distribution by true label
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    colours = {"POSITIVE": TEAL, "NEUTRAL": MUTED, "NEGATIVE": ORANGE}
    bins = [round(-1 + 0.1 * i, 2) for i in range(21)]
    for label in LABELS:
        scores = [r["compound"] for r in results if r["label"] == label]
        ax.hist(scores, bins=bins, alpha=0.72, label=label.lower(),
                color=colours[label])
    ax.axvline(0.08, color=INK, linewidth=1, linestyle=":")
    ax.axvline(-0.08, color=INK, linewidth=1, linestyle=":")
    ax.set_xlabel("compound score (-1 to 1); dotted lines are the label thresholds",
                  color=INK)
    ax.set_ylabel("examples", color=INK)
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "Compound score distribution by true label")
    fig.tight_layout()
    path = assets / "benchmark-distribution.png"
    fig.savefig(path); plt.close(fig); written.append(path.name)
    return written


def main() -> None:
    rows = build_dataset()
    results, summary = evaluate(rows)
    bench = ROOT / "benchmark"
    bench.mkdir(exist_ok=True)
    with open(bench / "dataset.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["text", "label", "category"])
        writer.writeheader(); writer.writerows(rows)
    with open(bench / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["text", "label", "category", "predicted",
                            "compound", "confidence", "correct"])
        writer.writeheader(); writer.writerows(results)
    (bench / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figures = make_figures(results, summary)
    print(json.dumps({k: summary[k] for k in
                      ("n_examples", "accuracy", "macro_f1",
                       "category_accuracy", "calibration")}, indent=2))
    print("figures:", ", ".join(figures))
    print("median latency ms/text:",
          summary["environment_dependent"]["median_latency_ms_per_text"])


if __name__ == "__main__":
    main()
