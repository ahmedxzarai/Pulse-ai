"""Transparent local sentiment engine for Pulse AI v2.

Design contract
---------------
* No model download, no network, no API key, no randomness.  The same
  text always produces the same result, on any machine.
* Every number is explainable: each contributing word is returned as an
  evidence span with the modifiers that were applied to it (negation,
  intensifier/diminisher, contrast-clause weight, capitalisation).
* The engine reads structure, not just words: negation scope,
  intensifiers and diminishers, contrast clauses ("great food, but the
  service was slow"), sentence-by-sentence trajectory, aspect-level
  sentiment, heuristic emotion cues, and a calibrated confidence that
  falls when evidence is thin or contradictory.

Scoring sketch (full derivation in the README)::

    contribution_i = valence_i * modifier_i * clause_weight_i
    raw            = sum(contribution_i)          (negation flips sign)
    compound       = raw / sqrt(raw^2 + 9)        in (-1, 1)
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

from .lexicon import (
    ASPECTS,
    CONCESSIVE,
    CONTRAST_STRONG,
    DIMINISHERS,
    EMOTIONS,
    INTENSIFIERS,
    NEGATORS,
    PHRASES,
    SARCASM_MARKERS,
    VALENCE,
)

MAX_TEXT_CHARS = 10_000
POS_THRESHOLD = 0.08
NEG_THRESHOLD = -0.08
_NEGATION_WINDOW = 3          # content tokens a negator can reach
_NEGATION_DAMPING = 0.85      # "not bad" is milder than "good"
_PRE_CONTRAST_WEIGHT = 0.55   # clause before "but"
_POST_CONTRAST_WEIGHT = 1.6   # clause after "but" carries the verdict
_CONCESSIVE_WEIGHT = 0.6      # "although X, Y" — X is conceded, not the point

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*")
_ELONGATED_RE = re.compile(r"(.)\1{2,}")


def _normalise_word(word: str) -> str:
    """Lower-case and collapse letter elongation ('sooo' -> 'so')."""
    w = word.lower()
    if w in VALENCE or w in INTENSIFIERS or w in NEGATORS:
        return w
    collapsed = _ELONGATED_RE.sub(r"\1\1", w)
    if collapsed in VALENCE or collapsed in INTENSIFIERS:
        return collapsed
    collapsed1 = _ELONGATED_RE.sub(r"\1", w)
    return collapsed1 if collapsed1 in VALENCE or collapsed1 in INTENSIFIERS else w


@dataclass
class Evidence:
    """One word or phrase that moved the score, with its audit trail."""
    text: str
    start: int
    end: int
    base_valence: float
    contribution: float
    sentence_index: int
    modifiers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "text": self.text, "start": self.start, "end": self.end,
            "base_valence": round(self.base_valence, 3),
            "contribution": round(self.contribution, 3),
            "sentence_index": self.sentence_index,
            "modifiers": list(self.modifiers),
        }


@dataclass
class SentenceScore:
    index: int
    text: str
    compound: float
    label: str

    def as_dict(self) -> dict:
        return {"index": self.index, "text": self.text,
                "compound": round(self.compound, 4), "label": self.label}


@dataclass
class AspectScore:
    aspect: str
    mentions: int
    compound: float
    label: str
    keywords: list[str]

    def as_dict(self) -> dict:
        return {"aspect": self.aspect, "mentions": self.mentions,
                "compound": round(self.compound, 4), "label": self.label,
                "keywords": list(self.keywords)}


def _label(compound: float) -> str:
    if compound >= POS_THRESHOLD:
        return "POSITIVE"
    if compound <= NEG_THRESHOLD:
        return "NEGATIVE"
    return "NEUTRAL"


def _compound(raw: float) -> float:
    """Squash an unbounded sum into (-1, 1); alpha=9 keeps single strong
    words decisive without saturating on long texts."""
    return raw / math.sqrt(raw * raw + 9.0)


@dataclass
class Analysis:
    text: str
    label: str
    compound: float
    raw_score: float
    confidence: float
    uncertainty: float
    positive_mass: float
    negative_mass: float
    evidence: list[Evidence]
    sentences: list[SentenceScore]
    aspects: list[AspectScore]
    emotions: dict[str, float]          # heuristic shares, sum to 1 or empty
    flags: list[str]
    word_count: int
    truncated: bool = False

    @property
    def drivers(self) -> list[Evidence]:
        """Strongest evidence first — the words that decided the verdict."""
        return sorted(self.evidence, key=lambda e: abs(e.contribution),
                      reverse=True)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "compound": round(self.compound, 4),
            "raw_score": round(self.raw_score, 4),
            "confidence": round(self.confidence, 4),
            "uncertainty": round(self.uncertainty, 4),
            "positive_mass": round(self.positive_mass, 4),
            "negative_mass": round(self.negative_mass, 4),
            "word_count": self.word_count,
            "truncated": self.truncated,
            "flags": list(self.flags),
            "drivers": [e.as_dict() for e in self.drivers],
            "sentences": [s.as_dict() for s in self.sentences],
            "aspects": [a.as_dict() for a in self.aspects],
            "emotions_heuristic": {k: round(v, 4)
                                   for k, v in self.emotions.items()},
        }


class SentimentEngine:
    """Deterministic, dependency-free sentiment analysis.

    >>> engine = SentimentEngine()
    >>> engine.predict("The service was not bad at all")["label"]
    'POSITIVE'
    >>> engine.predict("Great food, but the service was painfully slow")["label"]
    'NEGATIVE'
    """

    # -- tokenisation ------------------------------------------------------
    @staticmethod
    def _tokens(text: str) -> list[dict]:
        tokens = []
        for m in _TOKEN_RE.finditer(text):
            raw = m.group(0)
            tokens.append({
                "raw": raw, "word": _normalise_word(raw),
                "start": m.start(), "end": m.end(),
                "caps": len(raw) > 2 and raw.isupper(),
            })
        return tokens

    @staticmethod
    def _sentence_spans(text: str) -> list[tuple[int, int, str]]:
        spans = []
        for m in _SENTENCE_RE.finditer(text):
            piece = m.group(0).strip()
            if piece:
                spans.append((m.start(), m.end(), piece))
        return spans or [(0, len(text), text.strip())]

    # -- clause weights ----------------------------------------------------
    @staticmethod
    def _clause_weights(tokens: list[dict], text: str) -> list[float]:
        """Weight each token by its clause role.

        After a strong contrast connective ("but", "however", ...) the
        remainder of the sentence is the verdict (x1.6) and what came
        before is discounted (x0.55).  A concessive opener ("although
        ... ,") discounts its clause until the comma.
        """
        weights = [1.0] * len(tokens)
        # sentence boundaries by character offset of terminal punctuation
        bounds = [m.end() for m in re.finditer(r"[.!?\n]", text)]

        def sentence_of(pos: int) -> int:
            return sum(1 for b in bounds if b <= pos)

        i = 0
        while i < len(tokens):
            word = tokens[i]["word"]
            if word in CONTRAST_STRONG:
                sent = sentence_of(tokens[i]["start"])
                for j, tok in enumerate(tokens):
                    if sentence_of(tok["start"]) != sent:
                        continue
                    weights[j] = (_PRE_CONTRAST_WEIGHT if j < i
                                  else _POST_CONTRAST_WEIGHT)
            elif word in CONCESSIVE:
                # discount until the next comma (or sentence end)
                comma = text.find(",", tokens[i]["end"])
                sent_end = next((b for b in bounds if b > tokens[i]["start"]),
                                len(text))
                limit = comma if 0 <= comma < sent_end else sent_end
                for j, tok in enumerate(tokens):
                    if tokens[i]["start"] <= tok["start"] < limit:
                        weights[j] = min(weights[j], _CONCESSIVE_WEIGHT)
            i += 1
        return weights

    # -- main analysis -----------------------------------------------------
    def analyze(self, text: str) -> Analysis:
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        truncated = len(text) > MAX_TEXT_CHARS
        if truncated:
            text = text[:MAX_TEXT_CHARS]
        text = unicodedata.normalize("NFKC", text)

        tokens = self._tokens(text)
        weights = self._clause_weights(tokens, text)
        spans = self._sentence_spans(text)

        def sentence_index(pos: int) -> int:
            for idx, (s, e, _) in enumerate(spans):
                if s <= pos < e:
                    return idx
            return len(spans) - 1

        lower = text.lower()
        evidence: list[Evidence] = []
        consumed: set[int] = set()   # token indexes eaten by a phrase

        # 1) multi-word phrases first ("never again", "waste of money")
        for phrase, valence in PHRASES.items():
            if valence == 0.0:
                continue
            for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", lower):
                idxs = [j for j, t in enumerate(tokens)
                        if m.start() <= t["start"] < m.end()]
                if any(j in consumed for j in idxs):
                    continue
                consumed.update(idxs)
                w = weights[idxs[0]] if idxs else 1.0
                mods = ["phrase"]
                if w != 1.0:
                    mods.append(f"clause x{w:g}")
                evidence.append(Evidence(
                    text=text[m.start():m.end()], start=m.start(),
                    end=m.end(), base_valence=valence,
                    contribution=valence * w,
                    sentence_index=sentence_index(m.start()),
                    modifiers=mods))

        # 2) single tokens with negation scope + modifiers
        negation_left = 0
        pending_modifier = 1.0
        pending_name: str | None = None
        modifier_left = 0
        for i, tok in enumerate(tokens):
            word = tok["word"]
            # punctuation between tokens ends negation / modifier scope
            if i > 0:
                between = text[tokens[i - 1]["end"]:tok["start"]]
                if any(c in between for c in ",.!?;:"):
                    negation_left = 0
                    modifier_left = 0
                    pending_modifier, pending_name = 1.0, None
            if word in NEGATORS or word.endswith("n't"):
                negation_left = _NEGATION_WINDOW
                continue
            if word in INTENSIFIERS:
                pending_modifier *= INTENSIFIERS[word]
                pending_name = f"intensifier '{word}' x{INTENSIFIERS[word]:g}"
                modifier_left = 2
                if negation_left:
                    negation_left -= 1
                continue
            if word in DIMINISHERS:
                pending_modifier *= DIMINISHERS[word]
                pending_name = f"diminisher '{word}' x{DIMINISHERS[word]:g}"
                modifier_left = 2
                if negation_left:
                    negation_left -= 1
                continue
            base = VALENCE.get(word)
            prefix_note = None
            if base is None and word.startswith("un") and word[2:] in VALENCE:
                # morphological negation: unpleasant, unhelpful, unfair...
                base = -VALENCE[word[2:]] * 0.9
                prefix_note = "un- prefix"
            if i not in consumed and base is not None:
                contribution = base
                mods: list[str] = [prefix_note] if prefix_note else []
                if modifier_left > 0 and pending_modifier != 1.0:
                    contribution *= pending_modifier
                    if pending_name:
                        mods.append(pending_name)
                if tok["caps"]:
                    contribution *= 1.25
                    mods.append("capitalised x1.25")
                if weights[i] != 1.0:
                    contribution *= weights[i]
                    mods.append(f"clause x{weights[i]:g}")
                if negation_left > 0:
                    contribution = -contribution * _NEGATION_DAMPING
                    mods.append("negated")
                evidence.append(Evidence(
                    text=tok["raw"], start=tok["start"], end=tok["end"],
                    base_valence=base, contribution=contribution,
                    sentence_index=sentence_index(tok["start"]),
                    modifiers=mods))
                pending_modifier, pending_name, modifier_left = 1.0, None, 0
            if negation_left > 0:
                negation_left -= 1
            if modifier_left > 0:
                modifier_left -= 1
                if modifier_left == 0:
                    pending_modifier, pending_name = 1.0, None

        # 3) exclamation emphasis, per sentence, applied to that sentence
        exclamations = [min(spans[k][2].count("!"), 3)
                        for k in range(len(spans))]
        for ev in evidence:
            n = exclamations[ev.sentence_index] if spans else 0
            if n:
                ev.contribution *= 1.0 + 0.07 * n
                ev.modifiers.append(f"exclamation x{1.0 + 0.07 * n:.2f}")

        evidence.sort(key=lambda e: e.start)
        raw = sum(e.contribution for e in evidence)
        compound = _compound(raw)
        pos_mass = sum(e.contribution for e in evidence if e.contribution > 0)
        neg_mass = -sum(e.contribution for e in evidence if e.contribution < 0)

        # sentence trajectory
        sentences: list[SentenceScore] = []
        for idx, (_, _, piece) in enumerate(spans):
            s_raw = sum(e.contribution for e in evidence
                        if e.sentence_index == idx)
            s_comp = _compound(s_raw)
            sentences.append(SentenceScore(idx, piece, s_comp, _label(s_comp)))

        for tok in tokens:
            tok["sentence"] = sentence_index(tok["start"])
        aspects = self._aspects(tokens, evidence, weights)
        emotions = self._emotions(tokens)
        flags = self._flags(lower, evidence, pos_mass, neg_mass, tokens)
        if truncated:
            flags.append("input_truncated")
        confidence = self._confidence(compound, evidence, pos_mass, neg_mass,
                                      len(tokens))

        return Analysis(
            text=text, label=_label(compound), compound=compound,
            raw_score=raw, confidence=confidence,
            uncertainty=round(1.0 - confidence, 4),
            positive_mass=pos_mass, negative_mass=neg_mass,
            evidence=evidence, sentences=sentences, aspects=aspects,
            emotions=emotions, flags=flags, word_count=len(tokens),
            truncated=truncated)

    # -- aspects -----------------------------------------------------------
    @staticmethod
    def _aspects(tokens: list[dict], evidence: list[Evidence],
                 weights: list[float]) -> list[AspectScore]:
        """Attribute nearby sentiment to each mentioned aspect.

        A sentiment word counts toward an aspect when it sits within six
        tokens of an aspect keyword; closer words count more.  This is a
        proximity attribution, stated as such in the methodology.
        """
        results: list[AspectScore] = []
        token_index_by_start = {t["start"]: i for i, t in enumerate(tokens)}
        for aspect, keywords in ASPECTS.items():
            kw_set = set(keywords)
            hits = [(i, t) for i, t in enumerate(tokens) if t["word"] in kw_set]
            if not hits:
                continue
            score = 0.0
            for ev in evidence:
                ev_idx = token_index_by_start.get(ev.start)
                if ev_idx is None:  # phrase: find nearest token
                    ev_idx = min(range(len(tokens)),
                                 key=lambda j: abs(tokens[j]["start"] - ev.start),
                                 default=0)
                same = [i for i, t in hits
                        if t.get("sentence") == ev.sentence_index]
                if not same:
                    continue
                dist = min(abs(ev_idx - i) for i in same)
                if dist <= 6:
                    score += ev.contribution * (1.0 - dist / 12.0)
            comp = _compound(score)
            results.append(AspectScore(
                aspect=aspect, mentions=len(hits), compound=comp,
                label=_label(comp),
                keywords=sorted({t["word"] for _, t in hits})))
        results.sort(key=lambda a: (-a.mentions, a.aspect))
        return results

    # -- emotions (heuristic) ----------------------------------------------
    @staticmethod
    def _emotions(tokens: list[dict]) -> dict[str, float]:
        words = [t["word"] for t in tokens]
        counts: dict[str, float] = {}
        for emotion, cues in EMOTIONS.items():
            cue_set = set(cues)
            n = sum(1 for w in words if w in cue_set)
            if n:
                counts[emotion] = float(n)
        total = sum(counts.values())
        if not total:
            return {}
        return {k: v / total for k, v in
                sorted(counts.items(), key=lambda kv: -kv[1])}

    # -- flags & confidence --------------------------------------------------
    @staticmethod
    def _flags(lower: str, evidence: list[Evidence], pos: float,
               neg: float, tokens: list[dict]) -> list[str]:
        flags: list[str] = []
        if not evidence:
            flags.append("no_sentiment_evidence")
        elif len(evidence) == 1:
            flags.append("single_evidence_word")
        total = pos + neg
        if total > 0 and min(pos, neg) / total >= 0.3:
            flags.append("mixed_signals")
        if any(marker in lower for marker in SARCASM_MARKERS):
            flags.append("possible_sarcasm")
        if len(tokens) >= 4 and lower.rstrip().endswith("?"):
            flags.append("question_form")
        if len(tokens) > 120:
            flags.append("long_text")
        return flags

    @staticmethod
    def _confidence(compound: float, evidence: list[Evidence],
                    pos: float, neg: float, word_count: int) -> float:
        """Calibrated confidence in [0.50, 0.97].

        Rises with |compound| and with the amount of agreeing evidence;
        falls when positive and negative mass compete.  A neutral verdict
        backed by no evidence is reported as low-confidence, not certain.
        """
        if not evidence:
            return 0.52
        agreement = abs(pos - neg) / (pos + neg) if (pos + neg) > 0 else 0.0
        evidence_factor = min(len(evidence), 6) / 6.0
        score = (0.52
                 + 0.30 * abs(compound)
                 + 0.10 * agreement
                 + 0.08 * evidence_factor)
        if abs(compound) < POS_THRESHOLD:      # neutral with some evidence
            score = min(score, 0.68)
        return round(max(0.50, min(0.97, score)), 4)

    # -- public API (back-compatible with v1) --------------------------------
    def predict(self, text: str) -> dict:
        """Analyse one string.  Keeps the v1 keys (``label``,
        ``confidence``) and adds the full explainable result."""
        result = self.analyze(text)
        out = result.as_dict()
        out["label"] = result.label
        out["confidence"] = round(result.confidence, 4)
        return out

    def predict_batch(self, texts: list) -> list[dict]:
        return [self.predict(t) for t in texts]
