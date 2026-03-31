"""FAISS-backed vector store with disk persistence."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..exceptions import VectorStoreError
from .chunking import Chunk

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_INDEX_FILE = "index.faiss"
_META_FILE = "meta.pkl"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, 0-1 (higher = more relevant)


class VectorStore:
    """Stores document chunk embeddings in FAISS and supports similarity search."""

    def __init__(self, store_dir: Path) -> None:
        self._store_dir = store_dir
        self._chunks: list[Chunk] = []
        self._index = None  # faiss.IndexFlatIP — loaded lazily
        self._dimension: int | None = None

    # ------------------------------------------------------------------ #
    # Ingestion                                                            #
    # ------------------------------------------------------------------ #

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add *chunks* and their *embeddings* to the store."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError("chunks and embeddings must have the same length")
        if not chunks:
            return

        try:
            import faiss  # lazy import
        except ImportError as exc:
            raise VectorStoreError(
                "faiss-cpu is required. Install it with: pip install faiss-cpu"
            ) from exc

        vectors = np.array(embeddings, dtype=np.float32)
        # L2-normalise for cosine similarity via inner-product
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        vectors = vectors / norms

        if self._index is None:
            self._dimension = vectors.shape[1]
            self._index = faiss.IndexFlatIP(self._dimension)

        self._index.add(vectors)
        self._chunks.extend(chunks)
        logger.info("Added %d chunks; total: %d", len(chunks), len(self._chunks))

    def remove_source(self, source: str) -> int:
        """Remove all chunks originating from *source*. Returns number removed."""
        before = len(self._chunks)
        remaining = [c for c in self._chunks if c.source != source]
        removed = before - len(remaining)
        if removed:
            # Rebuild index without the removed entries
            self._chunks = []
            self._index = None
            logger.info("Removed %d chunks from %r — index rebuild required", removed, source)
            # Note: caller is responsible for re-adding embeddings for remaining chunks
        return removed

    # ------------------------------------------------------------------ #
    # Search                                                               #
    # ------------------------------------------------------------------ #

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        """Return the top-k most relevant chunks for *query_embedding*."""
        if self._index is None or len(self._chunks) == 0:
            return []

        vector = np.array([query_embedding], dtype=np.float32)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(vector, k)

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(SearchResult(chunk=self._chunks[idx], score=float(score)))
        return results

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self) -> None:
        """Persist the index and metadata to disk."""
        try:
            import faiss
        except ImportError as exc:
            raise VectorStoreError("faiss-cpu required for persistence") from exc

        self._store_dir.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            faiss.write_index(self._index, str(self._store_dir / _INDEX_FILE))
        with open(self._store_dir / _META_FILE, "wb") as f:
            pickle.dump({"chunks": self._chunks, "dimension": self._dimension}, f)
        logger.info("Vector store saved to %s", self._store_dir)

    def load(self) -> bool:
        """Load index from disk. Returns True if successful."""
        index_path = self._store_dir / _INDEX_FILE
        meta_path = self._store_dir / _META_FILE
        if not index_path.exists() or not meta_path.exists():
            return False
        try:
            import faiss

            self._index = faiss.read_index(str(index_path))
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self._chunks = meta["chunks"]
            self._dimension = meta["dimension"]
            logger.info("Loaded vector store: %d chunks from %s", len(self._chunks), self._store_dir)
            return True
        except Exception as exc:
            logger.warning("Failed to load vector store: %s", exc)
            return False

    @property
    def document_count(self) -> int:
        return len({c.source for c in self._chunks})

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)
