# Architecture and Design Decisions

## Overview

`my-ai-cli` is a modular Python CLI that talks to OpenAI's API and optionally augments
responses with locally-indexed documents (RAG).

## Layers

| Layer | Module | Responsibility |
|-------|--------|----------------|
| CLI   | `src/cli/` | Parse arguments, format output, user I/O |
| Core  | `src/core/` | OpenAI client, conversation state |
| RAG   | `src/rag/` | Document loading, chunking, embeddings, FAISS |
| Config| `src/config.py` | Environment + file-based configuration |

## Key Decisions

### Typer over Click or argparse
Typer provides automatic `--help` generation, type-safe parameters, and a clean decorator
API with minimal boilerplate.

### FAISS for vector storage
FAISS runs entirely in-process (no server required), is fast for CPU-only workloads, and
persists to disk as a binary file. The trade-off is that it lacks built-in metadata
filtering; we work around this by maintaining a parallel `meta.pkl` with chunk metadata.

### Cosine similarity via inner product on normalised vectors
FAISS's `IndexFlatIP` computes inner products. Pre-normalising vectors to unit length
makes the inner product equivalent to cosine similarity, which is standard for semantic
search.

### Tenacity for retry logic
`tenacity` provides declarative retry policies with exponential back-off and logging
hooks, keeping the retry logic out of the core service code.

### Streaming by default
Streaming responses (`stream=True`) dramatically improve perceived latency and are
enabled by default. Users can opt out with `--no-stream`.

### Token usage logging
Token counts are logged at INFO level after every API call, enabling easy monitoring
without cluttering the console output.
