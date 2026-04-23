from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

Table = dict[str, object]  # {"headers": List[str], "rows": List[List[str]]}

_MD_STRIP = re.compile(r"\*{1,2}([^*]+)\*{1,2}")
_EMOJI_STRIP = re.compile(r"[^\w\s]", re.UNICODE)


def extract_markdown_tables_and_replace(text: str, marker: str = "<table>") -> tuple[list[Table], str]:
    block_iter = re.finditer(r"(?:^\s*\|.*\n)+", text, flags=re.MULTILINE)

    tables: list[Table] = []
    remove_spans: list[tuple[int, int]] = []
    marker_escaped = re.escape(marker)
    sep_re = re.compile(r"[-:]{3,}")

    def split_row(row: str) -> list[str]:
        row = row.strip()
        if row.startswith("|"):
            row = row[1:]
        if row.endswith("|"):
            row = row[:-1]
        return [cell.strip() for cell in row.split("|")]

    for m in block_iter:
        block = m.group(0)
        lines = [ln for ln in block.strip("\n").splitlines() if ln.strip()]
        if len(lines) < 2:
            continue

        header_line, sep_line, *body_lines = lines
        if not sep_re.search(sep_line):
            continue

        headers = split_row(header_line)
        n = len(headers)

        rows = []
        for r in body_lines:
            cells = split_row(r)
            if len(cells) < n:
                cells += [""] * (n - len(cells))
            rows.append(cells[:n])

        tables.append({"headers": headers, "rows": rows})
        remove_spans.append(m.span())

    if not remove_spans:
        return tables, re.sub(r"\n{3,}", "\n\n", text).strip()

    parts = []
    last = 0
    for start, end in remove_spans:
        parts.append(text[last:start])
        parts.append(marker)
        last = end
    parts.append(text[last:])
    cleaned = "".join(parts)

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"(?:\s*" + marker_escaped + r"\s*){2,}", marker, cleaned)

    return tables, cleaned.strip()


def strip_md(text: str) -> str:
    text = _MD_STRIP.sub(r"\1", text)
    text = _EMOJI_STRIP.sub(" ", text)
    return " ".join(text.split()).lower()


class TableLayout(Enum):
    ENTITY_PER_ROW = "entity_per_row"
    FEATURE_PER_ROW = "feature_per_row"
    VALUE_PER_ROW = "value_per_row"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class TableClassification:
    table: dict
    layout: TableLayout
    confidence: float
    reason: str


def _matches_brand(value: str, brands_lower: set[str]) -> bool:
    if value in brands_lower:
        return True
    return any(b in value for b in brands_lower)


def classify_table(table: dict, brands_lower: set[str]) -> TableClassification:
    headers = table.get("headers", [])
    rows = table.get("rows", [])

    if not headers or not rows:
        return TableClassification(
            table=table,
            layout=TableLayout.UNKNOWN,
            confidence=1.0,
            reason="empty headers or rows",
        )

    expected_cols = len(headers)
    consistent_rows = sum(1 for r in rows if len(r) == expected_cols)
    consistency = consistent_rows / len(rows)

    if consistency < 0.5:
        return TableClassification(
            table=table,
            layout=TableLayout.UNKNOWN,
            confidence=1.0 - consistency,
            reason=f"inconsistent row lengths ({consistency:.0%} match header count)",
        )

    col_headers = headers[1:]
    col_header_hits = sum(1 for h in col_headers if _matches_brand(strip_md(h), brands_lower))
    col_header_ratio = col_header_hits / len(col_headers) if col_headers else 0.0

    first_col_values = [strip_md(r[0]) for r in rows if r]
    row_entity_hits = sum(1 for v in first_col_values if _matches_brand(v, brands_lower))
    row_entity_ratio = row_entity_hits / len(first_col_values) if first_col_values else 0.0

    if col_header_ratio >= 0.5 and col_header_ratio > row_entity_ratio:
        return TableClassification(
            table=table,
            layout=TableLayout.FEATURE_PER_ROW,
            confidence=col_header_ratio,
            reason=f"{col_header_hits}/{len(col_headers)} column headers matched brands",
        )

    if row_entity_ratio >= 0.5 and row_entity_ratio >= col_header_ratio:
        return TableClassification(
            table=table,
            layout=TableLayout.ENTITY_PER_ROW,
            confidence=row_entity_ratio,
            reason=f"{row_entity_hits}/{len(first_col_values)} first-column values matched brands",
        )

    if len(headers) >= 2:
        second_col_values = [strip_md(r[1]) for r in rows if len(r) >= 2]
        second_col_hits = sum(1 for v in second_col_values if _matches_brand(v, brands_lower))
        second_col_ratio = second_col_hits / len(second_col_values) if second_col_values else 0.0

        if second_col_ratio >= 0.5:
            if len(headers) == 2:
                return TableClassification(
                    table=table,
                    layout=TableLayout.VALUE_PER_ROW,
                    confidence=second_col_ratio,
                    reason=f"{second_col_hits}/{len(second_col_values)} second-column values matched brands",
                )
            else:
                return TableClassification(
                    table=table,
                    layout=TableLayout.ENTITY_PER_ROW,
                    confidence=second_col_ratio,
                    reason=f"{second_col_hits}/{len(second_col_values)} second-column values matched brands (rank/type table)",
                )

    entity_label_hints = {"service", "product", "brand", "name", "tool", "platform", "app"}
    if strip_md(headers[0]) in entity_label_hints:
        return TableClassification(
            table=table,
            layout=TableLayout.ENTITY_PER_ROW,
            confidence=0.5,
            reason=f"first header '{headers[0]}' suggests entity column",
        )

    feature_label_hints = {"feature", "attribute", "aspect", "property", "spec", "criteria"}
    if strip_md(headers[0]) in feature_label_hints:
        return TableClassification(
            table=table,
            layout=TableLayout.FEATURE_PER_ROW,
            confidence=0.5,
            reason=f"first header '{headers[0]}' suggests feature column",
        )

    return TableClassification(
        table=table,
        layout=TableLayout.UNKNOWN,
        confidence=0.0,
        reason="no brand matches in headers or first column, no label hints matched",
    )


@dataclass
class ClassificationResult:
    entity_per_row: list[TableClassification] = field(default_factory=list)
    feature_per_row: list[TableClassification] = field(default_factory=list)
    value_per_row: list[TableClassification] = field(default_factory=list)
    unknown: list[TableClassification] = field(default_factory=list)


def classify_tables(tables: list[dict], brands: set[str]) -> ClassificationResult:
    result = ClassificationResult()
    brands_lower = {b.lower() for b in brands}

    for table in tables:
        classification = classify_table(table, brands_lower)
        if classification.layout == TableLayout.ENTITY_PER_ROW:
            result.entity_per_row.append(classification)
        elif classification.layout == TableLayout.FEATURE_PER_ROW:
            result.feature_per_row.append(classification)
        elif classification.layout == TableLayout.VALUE_PER_ROW:
            result.value_per_row.append(classification)
        else:
            result.unknown.append(classification)

    return result
