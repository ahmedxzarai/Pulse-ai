<div align="center">

# Pulse AI

### Sentiment, explained.

A transparent sentiment engine that reads negation, contrast and emphasis —<br>
then shows you the exact words behind every score.

**No model download · No API key · No network calls · Deterministic**

| Accuracy (synthetic) | Macro F1 | Examples | Median latency | Tests |
|:---:|:---:|:---:|:---:|:---:|
| **96.8%** | **0.960** | **220** | **0.17 ms / text** | **65 passing** |

<sub>Benchmark figures are measured on synthetic, template-generated data whose labels are known by construction — a regression test for the engine's mechanics, reported with its weakest category in plain sight below. Latency is machine-dependent; every other figure is deterministic and reproducible.</sub>

</div>

<br>

## The idea

Most sentiment tools hand you a label and a percentage and ask you to trust them. Pulse AI takes the opposite position: **a score you cannot interrogate is a score you cannot use.** Every verdict comes with its evidence — the words that moved it, the modifiers applied to each one, the aspects it touched, and an uncertainty estimate that falls when the text argues with itself.

> *"The design is beautiful and the team was genuinely helpful, but delivery was painfully slow and the price feels hard to justify. Support, to their credit, replied quickly and fixed it."*
>
> **Verdict: Positive (+0.36, confidence 72%)** — and here is the whole argument:

| Word | Contribution | How it was read |
|---|---:|---|
| slow | −4.10 | intensifier *painfully* ×1.35, clause after *but* ×1.6 |
| hard | −1.92 | clause after *but* ×1.6 |
| fixed | +1.90 | as written |
| helpful | +1.86 | intensifier *genuinely* ×1.3, clause before *but* ×0.55 |
| beautiful | +1.71 | clause before *but* ×0.55 |
| quickly | +1.70 | as written |

The sentence trajectory tells the story the single label hides: sentence one scores **−0.63**, sentence two **+0.77**. The aspect view separates what a brand team actually acts on: **service +0.67, design +0.43, support +0.31** against **speed −0.45** and **price −0.84**.

<br>

## How it reads

The engine is a curated lexicon with structure rules — small enough to audit line by line, deliberate enough to handle the constructions that break naive word-counting:

- **Negation scope** — *not bad* reads positive, but milder than *good*; negation stops at punctuation and reaches only three content words.
- **Intensifiers & diminishers** — *absolutely excellent* and *slightly disappointing* are not the same signal at different volumes; they are scaled, and the scaling is shown.
- **Contrast clauses** — in *great food, but the service was slow*, the clause after *but* carries the verdict (×1.6) and what came before is discounted (×0.55). Concessive openers (*although…*) are discounted until the comma.
- **Phrases before words** — *never again*, *waste of money*, *no complaints*, *exceeded expectations* are read as units.
- **Morphology** — the *un-* prefix flips known stems (*unpleasant*, *unhelpful*) without needing every form memorised.
- **Emphasis** — capitalisation and exclamation marks strengthen, modestly and visibly.
- **Aspects** — sentiment is attributed to what it is about (service, support, price, quality, speed, design, reliability, cleanliness, location, communication) by proximity within the same sentence.
- **Emotion cues** — joy, anger, sadness, fear, trust and surprise shares, labelled heuristic everywhere they appear.
- **Uncertainty** — mixed signals, single-word evidence, possible sarcasm and factual text with no sentiment words are flagged, and confidence drops accordingly. A neutral verdict on no evidence is reported at 52% confidence, not dressed up as certainty.

<br>

## The mathematics

Each evidence word $i$ contributes its lexicon valence $v_i$, scaled by its modifiers $m_i$ (intensifier, diminisher, capitalisation, exclamation) and its clause weight $w_i$, with negation flipping the sign at reduced strength:

$$
c_i = \pm\, v_i \cdot m_i \cdot w_i
\qquad
r = \sum_i c_i
\qquad
\text{compound} = \frac{r}{\sqrt{r^2 + 9}} \in (-1,\,1)
$$

The compound is labelled **positive** at $\geq +0.08$, **negative** at $\leq -0.08$, and **neutral** between. Confidence combines compound strength, agreement between positive and negative mass, and evidence count, bounded to $[0.50, 0.97]$ — the engine is never certain, and says so.

<br>

## Architecture

```mermaid
flowchart TD
    A["Text or CSV upload"] --> B["Security guards<br/>size, rows, columns, encoding"]
    B --> C["Phrase matching"]
    C --> D["Token scoring<br/>negation, modifiers, clause weights"]
    D --> E["Compound score<br/>and calibrated confidence"]
    E --> F["Evidence spans<br/>drivers, trajectory, aspects"]
    F --> G["Dashboard<br/>single and batch views"]
    F --> H["Batch summary<br/>distribution, aspects, drift"]
    H --> I["CSV export<br/>formula-injection safe"]
```

```
pulse-ai/
├── app.py                  # Streamlit dashboard (single · batch · methodology)
├── inference.py            # back-compatible SentimentEngine entry point
├── pulse/
│   ├── lexicon.py          # every valence, aspect and cue — auditable
│   ├── engine.py           # negation, contrast, trajectory, aspects, confidence
│   ├── batch.py            # distribution, aspect roll-up, drift-ready summary
│   ├── security.py         # upload limits, CSV parsing, safe export
│   └── sample_data.py      # synthetic demo feedback
├── benchmark/              # dataset, per-example results, summary metrics
├── scripts/run_benchmark.py
├── tests/                  # 65 tests: mechanics, batch, security guards
└── assets/                 # figures generated from benchmark results
```

<br>

## Benchmark — measured, with the weak spot showing

The benchmark is **synthetic by design**: 220 template-generated examples whose labels are known by construction, across ten categories. It verifies that the mechanics work — negation, contrast, intensification, neutral factual text — and it deliberately includes an idiom category (*"the room was a shoebox"*, *"checkout was a breeze"*) where a lexicon engine is expected to struggle. It does, at 30%, and that number is in the chart, not in a footnote.

<div align="center">

<img src="assets/benchmark-categories.png" width="640" alt="Accuracy by construction category: 100% on nine mechanics categories, 30% on idioms">

<br><br>

<img src="assets/benchmark-confusion.png" width="640" alt="Confusion matrix over 220 synthetic examples">

</div>

<br>

Every error is a polarity text read as neutral — never positive read as negative or the reverse. That is the failure mode the design prefers: when the evidence is idiomatic and invisible to the lexicon, the engine abstains toward neutral with low confidence instead of guessing a direction.

<div align="center">

<img src="assets/benchmark-calibration.png" width="640" alt="Confidence calibration: stated confidence against observed accuracy">

<br><br>

<img src="assets/benchmark-distribution.png" width="640" alt="Compound score distribution by true label">

</div>

<br>

Confidence is conservative on this benchmark — observed accuracy sits above stated confidence in every bin. Under-confidence is the honest direction for a tool whose scores people may act on.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Positive | 1.000 | 0.968 | 0.984 | 95 |
| Neutral | 0.851 | 1.000 | 0.920 | 40 |
| Negative | 1.000 | 0.953 | 0.976 | 85 |

Reproduce everything — dataset, results and figures — with one command:

```bash
python scripts/run_benchmark.py
```

<br>

## Batch analysis

Upload a CSV of feedback and the dashboard returns the verdict distribution, the compound-score histogram, mean sentiment per aspect, the words that moved the batch most, low-confidence and mixed-signal shares, and a first-half vs second-half drift view for chronologically ordered data. The export carries label, compound, confidence and flags per row — with every cell neutralised against spreadsheet formula injection.

```python
from pulse import SentimentEngine, analyse_batch

engine = SentimentEngine()
result = engine.analyze("Great food, but the service was painfully slow.")
print(result.label, round(result.compound, 2))        # NEGATIVE -0.63
print([(d.text, round(d.contribution, 2)) for d in result.drivers])

results, summary = analyse_batch(engine, ["Excellent service.", "Terrible."])
print(summary["label_shares"], summary["mean_compound"])
```

The v1 API is preserved: `SentimentEngine().predict(text)` still returns `label` and `confidence` — now with the full evidence attached.

<br>

## Security posture

The app accepts text and files from whoever is looking at it, and hands a CSV back. The guards match that threat model:

| Surface | Guard |
|---|---|
| Upload size | 5 MB ceiling, enforced in the app and in Streamlit config |
| Batch volume | 5,000 rows, 50 columns, 5,000 characters per cell — caps reported, never silent |
| Single text | 10,000-character ceiling, truncation flagged in the result |
| CSV parsing | UTF-8/BOM with Latin-1 fallback, duplicate headers made unique, no formula evaluation |
| CSV export | Formula-injection neutralisation on every cell and header (`=`, `+`, `-`, `@`, tab, CR, `\|`, `%`) |
| Deserialization | None — no pickle, no eval, no exec anywhere; a test enforces this |
| Secrets & network | No API keys, no credentials, no environment secrets, no outbound calls from the engine |
| Determinism | Same text, same result, on any machine — no randomness, no model download |

<br>

## What changed in v2

v1 loaded a DistilBERT pipeline — a several-hundred-megabyte download through PyTorch — and returned a label and a score. v2 replaces it with the transparent local engine above: the dependency tree shrinks to Streamlit, pandas and Plotly (pinned), cold starts are instant, the app runs comfortably on free hosting, and every number can be explained to the person who has to act on it. The trade is stated plainly in the benchmark: idioms and deep sarcasm belong to large models; auditability, determinism and zero-cost deployment belong here.

## Scope

English, customer-feedback-style text is the home ground — reviews, support messages, survey comments, product feedback. Within that ground the engine is at its best exactly where word-counting fails: negation, contrast, mixed verdicts and aspect-level reading. Outside it, the uncertainty flags and conservative confidence are the product working as designed: the engine would rather tell you it is unsure than be confidently wrong in a direction.

<br>

<div align="center">

**Ahmed Zarai** · MIT licence, see `LICENSE.txt`

<sub>the art of looking twice</sub>

</div>
