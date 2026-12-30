"""Engine behaviour: the mechanics the README claims, pinned down."""

import pytest

from pulse.engine import MAX_TEXT_CHARS, SentimentEngine

engine = SentimentEngine()


def label(text):
    return engine.analyze(text).label


# -- plain polarity ----------------------------------------------------------
@pytest.mark.parametrize("text", [
    "The service was excellent.",
    "I loved the food and the friendly staff.",
    "A wonderful, delightful experience.",
])
def test_positive(text):
    assert label(text) == "POSITIVE"


@pytest.mark.parametrize("text", [
    "The service was terrible.",
    "I hated the dirty room and the rude staff.",
    "An awful, frustrating experience.",
])
def test_negative(text):
    assert label(text) == "NEGATIVE"


@pytest.mark.parametrize("text", [
    "The office opens at nine.",
    "How do I reset my password?",
    "",
    "   ",
])
def test_neutral_without_evidence(text):
    result = engine.analyze(text)
    assert result.label == "NEUTRAL"
    assert result.confidence <= 0.55          # honest, not certain
    assert "no_sentiment_evidence" in result.flags


# -- negation ------------------------------------------------------------------
def test_negation_flips_positive():
    assert label("The food was not good.") == "NEGATIVE"


def test_negation_flips_negative_but_milder():
    negated = engine.analyze("The food was not bad.")
    plain = engine.analyze("The food was good.")
    assert negated.label == "POSITIVE"
    assert negated.compound < plain.compound  # "not bad" < "good"


def test_negation_scope_ends_at_punctuation():
    # "not" must not reach across the comma to flip "excellent"
    result = engine.analyze("It was not cheap, the quality was excellent.")
    assert result.label == "POSITIVE"


def test_no_complaints_phrase():
    assert label("No complaints about the service.") == "POSITIVE"


def test_un_prefix_morphology():
    assert label("The room was unpleasant.") == "NEGATIVE"
    assert label("The staff were unhelpful.") == "NEGATIVE"


# -- modifiers -------------------------------------------------------------------
def test_intensifier_strengthens():
    base = engine.analyze("The service was good.")
    strong = engine.analyze("The service was absolutely excellent!")
    assert strong.compound > base.compound


def test_diminisher_weakens():
    base = engine.analyze("The service was disappointing.")
    mild = engine.analyze("The service was slightly disappointing.")
    assert mild.label == "NEGATIVE"
    assert abs(mild.compound) < abs(base.compound)


def test_capitalisation_emphasis():
    quiet = engine.analyze("the service was terrible")
    loud = engine.analyze("the service was TERRIBLE")
    assert abs(loud.compound) > abs(quiet.compound)


def test_elongated_intensifier():
    assert label("The food was sooo good.") == "POSITIVE"


# -- contrast clauses --------------------------------------------------------------
def test_but_clause_carries_verdict_negative():
    assert label("Great food, but the service was painfully slow.") == "NEGATIVE"


def test_but_clause_carries_verdict_positive():
    assert label("The room was small, but the staff were wonderful.") == "POSITIVE"


def test_concessive_clause_discounted():
    assert label("Although the price is high, the quality is superb.") == "POSITIVE"


# -- structure -----------------------------------------------------------------------
def test_sentence_trajectory():
    result = engine.analyze(
        "The start was awful. Then the team fixed everything and "
        "the ending was wonderful.")
    assert len(result.sentences) == 2
    assert result.sentences[0].label == "NEGATIVE"
    assert result.sentences[1].label == "POSITIVE"


def test_aspect_attribution_separates_price_and_service():
    result = engine.analyze(
        "The staff were friendly and helpful. The price was overpriced.")
    aspects = {a.aspect: a for a in result.aspects}
    assert aspects["service"].label == "POSITIVE"
    assert aspects["price"].label == "NEGATIVE"


def test_aspect_does_not_cross_sentence_boundary():
    result = engine.analyze(
        "Delivery was painfully slow. Support replied quickly and fixed it.")
    aspects = {a.aspect: a for a in result.aspects}
    assert aspects["support"].compound > 0


def test_emotion_cues_are_shares():
    result = engine.analyze("I am happy and delighted, I love it.")
    assert result.emotions
    assert sum(result.emotions.values()) == pytest.approx(1.0)
    assert "joy" in result.emotions


def test_mixed_signals_flag_and_lower_confidence():
    mixed = engine.analyze("The food was excellent and the service was awful.")
    pure = engine.analyze("The food was excellent and the service was superb.")
    assert "mixed_signals" in mixed.flags
    assert mixed.confidence < pure.confidence


def test_sarcasm_marker_flagged():
    result = engine.analyze("Yeah right, just great.")
    assert "possible_sarcasm" in result.flags
    assert result.label == "NEGATIVE"


def test_evidence_spans_point_at_source_text():
    text = "The service was absolutely excellent."
    result = engine.analyze(text)
    for ev in result.evidence:
        assert text[ev.start:ev.end].lower() == ev.text.lower()


def test_drivers_sorted_by_absolute_contribution():
    result = engine.analyze("Good food, terrible service, lovely view.")
    magnitudes = [abs(d.contribution) for d in result.drivers]
    assert magnitudes == sorted(magnitudes, reverse=True)


# -- invariants ------------------------------------------------------------------------
def test_compound_bounded_and_confidence_bounded():
    for text in ["excellent " * 200, "terrible " * 200, "good bad " * 100]:
        result = engine.analyze(text)
        assert -1.0 < result.compound < 1.0
        assert 0.50 <= result.confidence <= 0.97


def test_deterministic():
    text = "Great design, but delivery was slow and support was helpful."
    assert engine.analyze(text).as_dict() == engine.analyze(text).as_dict()


def test_input_truncation_flagged():
    result = engine.analyze("good " * (MAX_TEXT_CHARS // 2))
    assert result.truncated
    assert "input_truncated" in result.flags


def test_non_string_input_is_safe():
    assert engine.analyze(None).label == "NEUTRAL"      # type: ignore[arg-type]
    assert engine.analyze(12345).label == "NEUTRAL"     # type: ignore[arg-type]


def test_back_compatible_predict_api():
    out = engine.predict("Excellent service, highly recommend.")
    assert out["label"] == "POSITIVE"
    assert 0.0 <= out["confidence"] <= 1.0
    batch = engine.predict_batch(["Excellent.", "Terrible."])
    assert [b["label"] for b in batch] == ["POSITIVE", "NEGATIVE"]


def test_inference_module_shim():
    from inference import SentimentEngine as ShimEngine
    assert ShimEngine().predict("Wonderful!")["label"] == "POSITIVE"
