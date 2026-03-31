"""Rich-based output formatting."""

from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

console = Console()
error_console = Console(stderr=True, style="bold red")


def print_response(text: str, *, render_markdown: bool = True) -> None:
    """Print an assistant response, optionally rendering Markdown."""
    if render_markdown:
        console.print(Markdown(text))
    else:
        console.print(text)


def print_streaming_chunk(chunk: str) -> None:
    """Print a streaming token without a newline."""
    console.print(chunk, end="", markup=False)


def end_streaming() -> None:
    """Print a final newline after streaming completes."""
    console.print()


def print_error(message: str) -> None:
    """Print an error message to stderr."""
    error_console.print(f"Error: {message}")


def print_info(message: str) -> None:
    """Print an informational message."""
    console.print(f"[dim]{message}[/dim]")


def print_success(message: str) -> None:
    """Print a success message."""
    console.print(f"[green]{message}[/green]")


def print_welcome() -> None:
    """Print the interactive chat welcome banner."""
    console.print(
        Panel(
            Text("my-ai-cli  •  Interactive Chat", justify="center"),
            subtitle="Type [bold]/quit[/bold] or [bold]/exit[/bold] to stop, [bold]/clear[/bold] to reset",
            style="blue",
        )
    )


def print_separator() -> None:
    console.print(Rule(style="dim"))


def print_rag_context(chunks, *, verbose: bool) -> None:
    """Print retrieved RAG context in verbose mode."""
    if not verbose or not chunks:
        return
    console.print(Rule("Retrieved Context", style="yellow"))
    for result in chunks:
        source = result.chunk.source
        page = f" (page {result.chunk.page})" if result.chunk.page else ""
        score = f"{result.score:.2f}"
        console.print(f"[yellow]▸ {source}{page}  score={score}[/yellow]")
        console.print(f"[dim]{result.chunk.text[:300]}{'...' if len(result.chunk.text) > 300 else ''}[/dim]")
        console.print()
    console.print(Rule(style="yellow"))
