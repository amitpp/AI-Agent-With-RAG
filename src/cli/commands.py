"""CLI command definitions using Typer."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.prompt import Prompt

from ..config import Config
from ..core.conversation import Conversation
from ..core.openai_service import OpenAIService
from ..exceptions import MyAIError
from .formatters import (
    console,
    end_streaming,
    error_console,
    print_error,
    print_info,
    print_rag_context,
    print_separator,
    print_streaming_chunk,
    print_welcome,
)

app = typer.Typer(
    name="myai",
    help="AI-powered CLI — ask questions and chat with OpenAI models, with optional RAG support.",
    add_completion=False,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Shared state helpers                                                  #
# ------------------------------------------------------------------ #


def _load_config_and_service(model: Optional[str]) -> tuple[Config, OpenAIService]:
    """Load and validate config, return (Config, OpenAIService)."""
    config = Config.load()
    config.setup_logging()
    try:
        config.validate()
    except MyAIError as exc:
        print_error(str(exc))
        raise typer.Exit(1)

    if model:
        config.model = model

    return config, OpenAIService(config)


def _build_rag_context(
    query: str,
    service: OpenAIService,
    store_dir: Path,
    top_k: int = 5,
    verbose: bool = False,
) -> Optional[str]:
    """Return a formatted context string from the vector store, or None."""
    try:
        from ..rag.vector_store import VectorStore

        store = VectorStore(store_dir)
        if not store.load():
            return None

        query_embedding = service.get_embedding(query)
        results = store.search(query_embedding, top_k=top_k)
        if not results:
            return None

        print_rag_context(results, verbose=verbose)

        context_parts = []
        for r in results:
            page_info = f" (page {r.chunk.page})" if r.chunk.page else ""
            context_parts.append(f"[Source: {r.chunk.source}{page_info}]\n{r.chunk.text}")
        return "\n\n".join(context_parts)
    except Exception as exc:
        logger.warning("RAG retrieval failed: %s", exc)
        return None


# ------------------------------------------------------------------ #
# Commands                                                             #
# ------------------------------------------------------------------ #


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question to ask"),
    file: Optional[Path] = typer.Option(
        None, "--file", "-f", help="Path to a file whose contents are appended to the question"
    ),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="OpenAI model to use"),
    no_stream: bool = typer.Option(False, "--no-stream", help="Disable streaming output"),
    rag: bool = typer.Option(False, "--rag", help="Use local RAG vector store for context"),
    rag_dir: Path = typer.Option(
        Path.home() / ".myai" / "store",
        "--rag-dir",
        help="Directory containing the FAISS vector store",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show retrieved RAG context"),
) -> None:
    """Ask a single question and print the answer.

    Examples:\n
      myai ask "What is Python?"\n
      myai ask --model gpt-4o "Explain async/await"\n
      myai ask --file notes.txt "Summarise this"\n
      myai ask --rag "What did the document say about X?"
    """
    config, service = _load_config_and_service(model)

    # Optionally append file contents
    full_question = question
    if file:
        if not file.exists():
            print_error(f"File not found: {file}")
            raise typer.Exit(1)
        file_text = file.read_text(encoding="utf-8", errors="replace")
        full_question = f"{question}\n\n--- File: {file.name} ---\n{file_text}"
        print_info(f"Loaded {len(file_text):,} chars from {file}")

    # Optionally retrieve RAG context
    context: Optional[str] = None
    if rag:
        context = _build_rag_context(
            full_question, service, store_dir=rag_dir, verbose=verbose
        )
        if context:
            print_info("Augmenting with retrieved context.")
        else:
            print_info("No relevant context found in vector store.")

    conv = Conversation()
    conv.add_user(full_question)

    try:
        response_parts: list[str] = []
        for chunk in service.ask(
            conv.to_openai_format(),
            stream=not no_stream,
            context=context,
        ):
            print_streaming_chunk(chunk)
            response_parts.append(chunk)
        end_streaming()
    except MyAIError as exc:
        print_error(str(exc))
        raise typer.Exit(1)


@app.command()
def chat(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="OpenAI model to use"),
    rag: bool = typer.Option(False, "--rag", help="Use local RAG vector store for context"),
    rag_dir: Path = typer.Option(
        Path.home() / ".myai" / "store",
        "--rag-dir",
        help="Directory containing the FAISS vector store",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show retrieved RAG context"),
) -> None:
    """Start an interactive multi-turn chat session.

    Special commands:\n
      /quit or /exit — end the session\n
      /clear          — clear conversation history\n
      /help           — show this help
    """
    config, service = _load_config_and_service(model)
    print_welcome()

    conv = Conversation()

    while True:
        try:
            user_input = Prompt.ask("[bold cyan]You[/bold cyan]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        stripped = user_input.strip()
        if not stripped:
            continue

        # Handle special commands
        if stripped.lower() in ("/quit", "/exit"):
            console.print("[dim]Goodbye![/dim]")
            break
        if stripped.lower() == "/clear":
            conv.clear()
            print_info("Conversation cleared.")
            continue
        if stripped.lower() == "/help":
            console.print(
                "[dim]/quit | /exit — end session\n"
                "/clear           — clear history\n"
                "/help            — this message[/dim]"
            )
            continue

        # Retrieve RAG context if enabled
        context: Optional[str] = None
        if rag:
            context = _build_rag_context(stripped, service, store_dir=rag_dir, verbose=verbose)

        conv.add_user(stripped)

        try:
            console.print("[bold green]Assistant[/bold green]: ", end="")
            response_parts: list[str] = []
            for chunk in service.ask(conv.to_openai_format(), context=context):
                print_streaming_chunk(chunk)
                response_parts.append(chunk)
            end_streaming()
            print_separator()
            full_response = "".join(response_parts)
            conv.add_assistant(full_response)
        except MyAIError as exc:
            print_error(str(exc))


@app.command()
def ingest(
    paths: list[Path] = typer.Argument(..., help="Files to ingest into the vector store"),
    store_dir: Path = typer.Option(
        Path.home() / ".myai" / "store",
        "--store-dir",
        help="Directory where the FAISS index will be saved",
    ),
    chunk_size: int = typer.Option(1000, "--chunk-size", help="Characters per chunk"),
    chunk_overlap: int = typer.Option(200, "--overlap", help="Overlap characters between chunks"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="OpenAI model (unused for ingest)"),
) -> None:
    """Ingest documents into the local RAG vector store.

    Example:\n
      myai ingest report.pdf notes.txt
    """
    config, service = _load_config_and_service(model)

    try:
        from ..rag.document_loader import load_document
        from ..rag.embeddings import embed_texts
        from ..rag.vector_store import VectorStore
    except ImportError as exc:
        print_error(f"RAG dependencies missing: {exc}")
        raise typer.Exit(1)

    store = VectorStore(store_dir)
    store.load()  # Load existing index if present

    total_chunks = 0
    for path in paths:
        try:
            print_info(f"Processing {path} …")
            chunks = load_document(path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            texts = [c.text for c in chunks]
            print_info(f"  Generating embeddings for {len(chunks)} chunks …")
            embeddings = embed_texts(texts, service)
            store.add(chunks, embeddings)
            total_chunks += len(chunks)
            console.print(f"[green]✓[/green] {path} — {len(chunks)} chunks ingested")
        except MyAIError as exc:
            print_error(str(exc))

    store.save()
    console.print(
        f"\n[bold green]Done.[/bold green] "
        f"{total_chunks} chunks across {store.document_count} document(s) stored in {store_dir}"
    )


if __name__ == "__main__":
    app()
