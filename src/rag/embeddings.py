"""Embedding generation via the OpenAI embeddings API."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.openai_service import OpenAIService

logger = logging.getLogger(__name__)


def embed_texts(texts: list[str], service: "OpenAIService") -> list[list[float]]:
    """Return embedding vectors for each text in *texts* using the local model."""
    embeddings: list[list[float]] = []
    batch_size = 64

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.debug("Embedding batch %d-%d of %d", i, i + len(batch), len(texts))
        for text in batch:
            embeddings.append(service.get_embedding(text))

    return embeddings
