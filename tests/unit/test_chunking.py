"""Unit tests for chunking.py."""

from src.rag.chunking import Chunk, recursive_character_split


def test_basic_split():
    text = "A" * 500 + "\n\n" + "B" * 500
    chunks = recursive_character_split(text, source="test.txt", chunk_size=600, chunk_overlap=0)
    assert len(chunks) >= 2
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.source == "test.txt"


def test_overlap_applied():
    text = "Hello world. " * 200
    chunks = recursive_character_split(text, source="x.txt", chunk_size=200, chunk_overlap=50)
    if len(chunks) > 1:
        # Second chunk should contain tail of first
        assert chunks[0].text[-50:] in chunks[1].text


def test_empty_text_returns_no_chunks():
    chunks = recursive_character_split("   ", source="empty.txt")
    assert chunks == []


def test_chunk_indices_are_sequential():
    text = "word " * 1000
    chunks = recursive_character_split(text, source="seq.txt", chunk_size=100, chunk_overlap=0)
    for i, c in enumerate(chunks):
        assert c.chunk_index == i
