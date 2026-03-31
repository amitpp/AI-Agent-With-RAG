"""File ingestion — TXT, Markdown, PDF."""

from __future__ import annotations

import logging
from pathlib import Path

from ..exceptions import DocumentError
from .chunking import Chunk, recursive_character_split

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}


def load_document(path: Path, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Chunk]:
    """Load a document from *path* and return a list of chunks.

    Supports TXT, Markdown, and PDF files.
    """
    if not path.exists():
        raise DocumentError(f"File not found: {path}")
    if not path.is_file():
        raise DocumentError(f"Path is not a file: {path}")

    ext = path.suffix.lower()
    if ext not in _SUPPORTED_EXTENSIONS:
        raise DocumentError(
            f"Unsupported file type: {ext!r}. Supported: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
        )

    logger.info("Loading document: %s", path)
    if ext == ".pdf":
        return _load_pdf(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return _load_text(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _load_text(path: Path, *, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DocumentError(f"Could not read {path}: {exc}") from exc
    return recursive_character_split(text, source=str(path), chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _load_pdf(path: Path, *, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    try:
        from pypdf import PdfReader  # lazy import — pypdf may not be installed
    except ImportError as exc:
        raise DocumentError(
            "pypdf is required to load PDF files. Install it with: pip install pypdf"
        ) from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentError(f"Could not parse PDF {path}: {exc}") from exc

    all_chunks: list[Chunk] = []
    global_index = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        page_chunks = recursive_character_split(
            text,
            source=str(path),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk in page_chunks:
            chunk.page = page_num
            chunk.chunk_index = global_index
            global_index += 1
        all_chunks.extend(page_chunks)

    logger.info("Loaded %d chunks from PDF (%d pages)", len(all_chunks), len(reader.pages))
    return all_chunks
