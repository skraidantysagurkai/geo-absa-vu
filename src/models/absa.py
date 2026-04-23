from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Sentiment = Literal["Positive", "Negative", "Neutral"]


@dataclass
class AspectSentimentResult:
    aspect_term: str
    sentiment: Sentiment
    confidence: float
    raw_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class BrandABSAResult:
    brand_name: str
    aspect_results: list[AspectSentimentResult]


@dataclass
class DocumentABSAResult:
    doc_id: int
    text: str
    brand_results: list[BrandABSAResult]


@dataclass
class _FlatRecord:
    doc_idx: int
    brand_idx: int
    aspect_idx: int
    sentence: str
    aspect: str
    raw_aspect: str


@dataclass
class ScoredEntry:
    brand: str
    aspect: str
    opinion: str
    sentiment: str
    confidence: float
    raw_scores: dict[str, float]
