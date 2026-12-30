"""Batch aggregation: from many texts to one honest summary.

Everything here is descriptive statistics over engine outputs — counts,
shares, means, medians, aspect roll-ups, a score distribution, and a
drift-ready first-half vs second-half comparison (meaningful only when
the input order is meaningful, e.g. chronological; the dashboard says
so next to the number).
"""

from __future__ import annotations

import statistics
from collections import Counter

from .engine import Analysis, SentimentEngine
from .security import MAX_ROWS

LABELS = ("POSITIVE", "NEUTRAL", "NEGATIVE")
_HISTOGRAM_EDGES = [round(-1.0 + 0.2 * i, 2) for i in range(11)]


def analyse_batch(engine: SentimentEngine,
                  texts: list[str]) -> tuple[list[Analysis], dict]:
    """Analyse up to MAX_ROWS texts and summarise them."""
    texts = list(texts)[:MAX_ROWS]
    results = [engine.analyze(t if isinstance(t, str) else str(t or ""))
               for t in texts]
    return results, summarise(results)


def summarise(results: list[Analysis]) -> dict:
    n = len(results)
    if n == 0:
        return {"count": 0}
    counts = Counter(r.label for r in results)
    compounds = [r.compound for r in results]
    confidences = [r.confidence for r in results]

    # aspect roll-up: mention-weighted mean compound per aspect
    aspect_acc: dict[str, dict] = {}
    for r in results:
        for a in r.aspects:
            acc = aspect_acc.setdefault(
                a.aspect, {"mentions": 0, "weighted": 0.0, "texts": 0})
            acc["mentions"] += a.mentions
            acc["weighted"] += a.compound * a.mentions
            acc["texts"] += 1
    aspects = [
        {"aspect": name, "mentions": acc["mentions"], "texts": acc["texts"],
         "mean_compound": round(acc["weighted"] / acc["mentions"], 4)
         if acc["mentions"] else 0.0}
        for name, acc in aspect_acc.items()
    ]
    aspects.sort(key=lambda a: -a["mentions"])

    # heuristic emotion roll-up (mean share across texts that have cues)
    emotion_acc: Counter = Counter()
    emotion_texts = 0
    for r in results:
        if r.emotions:
            emotion_texts += 1
            for name, share in r.emotions.items():
                emotion_acc[name] += share
    emotions = ({name: round(total / emotion_texts, 4)
                 for name, total in emotion_acc.most_common()}
                if emotion_texts else {})

    # strongest recurring drivers, by total absolute contribution
    driver_acc: dict[str, dict] = {}
    for r in results:
        for ev in r.evidence:
            key = ev.text.lower()
            acc = driver_acc.setdefault(
                key, {"word": key, "occurrences": 0, "total": 0.0})
            acc["occurrences"] += 1
            acc["total"] += ev.contribution
    drivers = sorted(driver_acc.values(),
                     key=lambda d: -abs(d["total"]))[:12]
    for d in drivers:
        d["total"] = round(d["total"], 3)
        d["direction"] = "positive" if d["total"] > 0 else "negative"

    # distribution histogram over compound in [-1, 1]
    histogram = []
    for lo, hi in zip(_HISTOGRAM_EDGES, _HISTOGRAM_EDGES[1:]):
        last = hi == _HISTOGRAM_EDGES[-1]
        count = sum(1 for c in compounds
                    if lo <= c < hi or (last and c == hi))
        histogram.append({"bin_start": lo, "bin_end": hi, "count": count})

    # drift-ready split: first half vs second half of the input order
    drift = None
    if n >= 4:
        half = n // 2
        first, second = compounds[:half], compounds[half:]
        first_pos = sum(1 for r in results[:half]
                        if r.label == "POSITIVE") / half
        second_pos = sum(1 for r in results[half:]
                         if r.label == "POSITIVE") / (n - half)
        drift = {
            "first_half_mean": round(statistics.fmean(first), 4),
            "second_half_mean": round(statistics.fmean(second), 4),
            "mean_delta": round(statistics.fmean(second)
                                - statistics.fmean(first), 4),
            "positive_share_delta": round(second_pos - first_pos, 4),
            "note": "Order-dependent: meaningful when rows are chronological.",
        }

    flags = Counter(flag for r in results for flag in r.flags)
    return {
        "count": n,
        "label_counts": {label: counts.get(label, 0) for label in LABELS},
        "label_shares": {label: round(counts.get(label, 0) / n, 4)
                         for label in LABELS},
        "mean_compound": round(statistics.fmean(compounds), 4),
        "median_compound": round(statistics.median(compounds), 4),
        "mean_confidence": round(statistics.fmean(confidences), 4),
        "uncertain_share": round(
            sum(1 for r in results if r.confidence < 0.65) / n, 4),
        "mixed_share": round(flags.get("mixed_signals", 0) / n, 4),
        "no_evidence_share": round(
            flags.get("no_sentiment_evidence", 0) / n, 4),
        "aspects": aspects,
        "emotions_heuristic": emotions,
        "top_drivers": drivers,
        "histogram": histogram,
        "drift": drift,
        "flag_counts": dict(flags),
    }
