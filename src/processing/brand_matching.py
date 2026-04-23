from __future__ import annotations

from collections import Counter

import ahocorasick

from src.models.text import BrandMatch, Chunks, TextLine


def build_automaton(brands: set[str]) -> ahocorasick.Automaton:
    A = ahocorasick.Automaton()
    for brand in brands:
        A.add_word(brand.lower(), brand)
    A.make_automaton()
    return A


def find_all_w_removing_ac(automaton: ahocorasick.Automaton, line: TextLine) -> None:
    text = line.text
    text_lower = text.lower()
    consumed = 0

    while True:
        best = None  # (start, end, brand) — leftmost then longest

        for end_idx, brand in automaton.iter(text_lower):
            start_idx = end_idx - len(brand) + 1
            if best is None or start_idx < best[0] or (start_idx == best[0] and len(brand) > len(best[2])):
                best = (start_idx, end_idx + 1, brand)

        if best is None:
            break

        start, end, brand = best
        original = text[start:end]

        line.add_brand_match(BrandMatch(brand=original, match_indexes=(start + consumed, end + consumed)))

        consumed += end
        text = text[end:]
        text_lower = text_lower[end:]


def add_seen_brands(chunks: list[Chunks], brands: set[str]) -> None:
    automaton = build_automaton(brands)

    for chunk in chunks:
        seen: set[str] = set()
        for line in chunk.lines:
            find_all_w_removing_ac(automaton, line)
            for match in line.brand_matches:
                seen.add(match.brand)
        chunk.seen_brands.update(seen)


def extract_seen_brands_from_analysis_entry(analysis_entry: list[dict]) -> set[str]:
    seen = set()
    for scope in analysis_entry:
        for entry in scope.get("rankings", []):
            brand_name = entry.get("brand_name", "")
            if not brand_name:
                continue
            seen.add(brand_name)
    return seen


def mark_main_brand(chunks: list[Chunks]) -> None:
    for chunk in chunks:
        if not chunk.seen_brands:
            continue

        brand_counter: Counter = Counter()
        main_brand: str | None = None

        for line in chunk.lines:
            matches = line.brand_matches

            for bm in matches:
                brand_counter[bm.brand] += 1

            if main_brand is None and line.header and matches:
                freq: dict[str, int] = {}
                for bm in matches:
                    freq[bm.brand] = freq.get(bm.brand, 0) + 1
                top_brand = max(freq, key=freq.__getitem__)
                if freq[top_brand] / len(matches) > 0.51:
                    main_brand = top_brand

        if main_brand is not None:
            chunk.main_brand = main_brand
            continue

        if not brand_counter:
            continue

        total = brand_counter.total()
        top_brand, top_count = brand_counter.most_common(1)[0]
        if top_count / total > 0.75:
            chunk.main_brand = top_brand
