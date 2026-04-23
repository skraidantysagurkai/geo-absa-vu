from __future__ import annotations

import re

from src.models.text import BrandMatch, Chunks, TextLine  # noqa: F401 — re-exported for convenience

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_LIST_NUM_RE = re.compile(r"^\d+[\.)]")
_LIST_BULLET = "* "
_HEADER_PREFIX = "###"


def text_has_markdown(text: str) -> bool:
    markdown_indicators = ["#", "*", "-", "_", "[", "]", "(", ")", "`", ">"]
    return any(indicator in text for indicator in markdown_indicators)


def remove_urls(text: str) -> str:
    return _URL_RE.sub("", text)


def chunk_text_by_headers(text: str) -> list[TextLine]:
    text = remove_urls(text)
    chunks: list[TextLine] = []

    for line in text.splitlines():
        if len(line) < 2:
            continue
        if line.startswith(_HEADER_PREFIX):
            chunks.append(TextLine(text=line, header=True))
        elif line.startswith(_LIST_BULLET) or _LIST_NUM_RE.match(line):
            chunks.append(TextLine(text=line, part_of_list=True))
        else:
            chunks.append(TextLine(text=line))

    return chunks


def create_text_chunks(lines: list[TextLine | str]) -> list[Chunks]:
    all_chunks: list[Chunks] = []
    current_chunk: list[TextLine] = []

    def flush() -> None:
        if current_chunk:
            all_chunks.append(Chunks(lines=current_chunk.copy()))
            current_chunk.clear()

    for line in lines:
        if isinstance(line, str):  # table marker
            flush()
            continue

        if line.header:
            flush()
            current_chunk.append(line)
        elif line.part_of_list:
            current_chunk.append(line)
        else:
            if current_chunk:
                current_chunk.append(line)
            else:
                all_chunks.append(Chunks(lines=[line]))

    flush()
    return all_chunks
