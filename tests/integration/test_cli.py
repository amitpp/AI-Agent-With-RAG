"""Integration tests for CLI commands (no real API calls)."""

from unittest.mock import patch, MagicMock
from typer.testing import CliRunner

from src.cli.commands import app

runner = CliRunner()


def test_ask_command_fails_without_api_key():
    with patch.dict("os.environ", {}, clear=True), patch("src.config.load_dotenv"):
        result = runner.invoke(app, ["ask", "Hello?"])
    assert result.exit_code == 1
    combined = result.output + (result.stderr or "")
    assert "OPENAI_API_KEY" in combined


def test_ask_file_not_found(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    result = runner.invoke(app, ["ask", "--file", "nonexistent.txt", "Summarise"])
    assert result.exit_code == 1
    assert "not found" in result.output.lower() or "not found" in (result.stderr or "").lower()
