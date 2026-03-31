"""Document chunking strategies."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single text chunk with metadata."""

    text: str
    source: str
    chunk_index: int
    page: int | None = None

    def __repr__(self) -> str:
        page_info = f", page={self.page}" if self.page else ""
        return f"Chunk(source={self.source!r}{page_info}, index={self.chunk_index}, len={len(self.text)})"


def recursive_character_split(
    text: str,
    source: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """Split *text* into overlapping chunks using recursive character splitting.

    Tries each separator in order, falling back to the next when chunks are too large.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    chunks = _split_recursive(text, chunk_size=chunk_size, separators=separators)
    # Apply overlap
    overlapping = _apply_overlap(chunks, chunk_overlap=chunk_overlap)

    result = [
        Chunk(text=c, source=source, chunk_index=i)
        for i, c in enumerate(overlapping)
        if c.strip()
    ]
    logger.debug("Split %r into %d chunks", source, len(result))
    return result


# ------------------------------------------------------------------ #
# Internal helpers                                                     #
# ------------------------------------------------------------------ #


def _split_recursive(text: str, *, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split text, trying separators from coarsest to finest."""
    if not separators:
        return _fixed_size_split(text, chunk_size)

    sep = separators[0]
    remaining = separators[1:]

    parts = text.split(sep) if sep else list(text)
    if sep:
        # Re-attach separator for context (except last part)
        parts = [p + sep for p in parts[:-1]] + [parts[-1]]

    final: list[str] = []
    current = ""

    for part in parts:
        if len(current) + len(part) <= chunk_size:
            current += part
        else:
            if current:
                if len(current) > chunk_size:
                    # Current chunk is too large; recurse
                    final.extend(_split_recursive(current, chunk_size=chunk_size, separators=remaining))
                else:
                    final.append(current)
            current = part

    if current.strip():
        if len(current) > chunk_size:
            final.extend(_split_recursive(current, chunk_size=chunk_size, separators=remaining))
        else:
            final.append(current)

    return final


def _fixed_size_split(text: str, chunk_size: int) -> list[str]:
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _apply_overlap(chunks: list[str], *, chunk_overlap: int) -> list[str]:
    """Prepend the tail of the previous chunk to each chunk for context continuity."""
    if chunk_overlap <= 0 or len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        overlap_text = chunks[i - 1][-chunk_overlap:]
        result.append(overlap_text + chunks[i])
    return result
