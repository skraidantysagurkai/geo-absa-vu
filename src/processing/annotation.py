from __future__ import annotations

import pandas as pd


def stratified_sample(data: list[dict], stratify_keys: list[str], total_n: int, random_state: int = 42) -> list[dict]:
    df = pd.DataFrame(data)
    total = len(df)

    sampled = df.groupby(stratify_keys, group_keys=False).apply(
        lambda g: g.sample(
            n=max(1, round(total_n * len(g) / total)),
            random_state=random_state,
        )
    )

    if len(sampled) > total_n:
        sampled = sampled.sample(total_n, random_state=random_state)

    return sampled.to_dict(orient="records")


def chunks_to_annotated_text(chunks: list[dict]) -> str:
    lines = []

    for chunk in chunks:
        for line in chunk["lines"]:
            text = line["text"].strip()
            if not text:
                continue

            matches = line.get("brand_matches", [])
            if not matches:
                lines.append(text)
                continue

            annotated = text
            for match in sorted(matches, key=lambda m: m["match_indexes"][0], reverse=True):
                start, end = match["match_indexes"]
                brand = match["brand"]
                annotated = annotated[:start] + f"[BRAND:{brand}]" + annotated[start:end] + "[/BRAND]" + annotated[end:]

            lines.append(annotated)

    return "\n".join(lines)
