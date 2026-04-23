from __future__ import annotations

import os
from pathlib import Path

import orjson

from src.absa.model import DeBERTaABSA
from src.models.absa import ScoredEntry


def run_absa_on_entries(
    grouped_entries: list[list[dict]],
    model_batch_size: int = 32,
    save_path: Path | None = None,
) -> list[list[ScoredEntry]]:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    absa = DeBERTaABSA(batch_size=model_batch_size)

    flat_entries: list[dict] = []
    group_indices: list[int] = []

    for group_idx, entries in enumerate(grouped_entries):
        for entry in entries:
            flat_entries.append(entry)
            group_indices.append(group_idx)

    pairs = [(e["aspect"], e["opinion"]) for e in flat_entries]
    scored = absa.predict_flat_batch(pairs, show_progress=True)

    flat_scored = [
        ScoredEntry(
            brand=entry["brand"],
            aspect=entry["aspect"],
            opinion=entry["opinion"],
            sentiment=result.sentiment,
            confidence=result.confidence,
            raw_scores=result.raw_scores,
        )
        for entry, result in zip(flat_entries, scored, strict=False)
    ]

    n_groups = len(grouped_entries)
    result_groups: list[list[ScoredEntry]] = [[] for _ in range(n_groups)]
    for entry, group_idx in zip(flat_scored, group_indices, strict=False):
        result_groups[group_idx].append(entry)

    if save_path:
        serializable = [
            [
                {
                    "brand": e.brand,
                    "aspect": e.aspect,
                    "opinion": e.opinion,
                    "sentiment": e.sentiment,
                    "confidence": e.confidence,
                    "raw_scores": e.raw_scores,
                }
                for e in group
            ]
            for group in result_groups
        ]
        with open(save_path, "wb") as f:
            f.write(orjson.dumps(serializable))

    return result_groups
