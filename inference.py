"""Back-compatible entry point.

v1 loaded a DistilBERT pipeline (a several-hundred-megabyte download)
and returned only a label and a score.  v2 keeps the same class and
method names — ``SentimentEngine.predict`` / ``predict_batch`` — but
runs a transparent local engine: no download, no network, no API key,
and every result carries its evidence.  See ``pulse/engine.py``.
"""

from pulse.engine import SentimentEngine

__all__ = ["SentimentEngine"]
