"""Pulse AI v2 — transparent, local, explainable sentiment analysis."""

from .batch import analyse_batch, summarise
from .engine import Analysis, SentimentEngine

__all__ = ["Analysis", "SentimentEngine", "analyse_batch", "summarise"]
__version__ = "2.0.0"
