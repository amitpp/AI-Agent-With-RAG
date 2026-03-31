"""Unit tests for OpenAIService (OpenAI client mocked)."""

from unittest.mock import MagicMock, patch

import openai
import pytest

from src.config import Config
from src.core.openai_service import OpenAIService
from src.exceptions import AuthenticationError, RateLimitError


@pytest.fixture
def config():
    return Config(api_key="sk-test", model="gpt-4o-mini")


@pytest.fixture
def service(config):
    with patch("src.core.openai_service.openai.OpenAI"):
        return OpenAIService(config)


def test_ask_yields_content(service):
    mock_chunk = MagicMock()
    mock_chunk.choices = [MagicMock()]
    mock_chunk.choices[0].delta.content = "Hello"

    service._client.chat.completions.create.return_value = iter([mock_chunk])

    messages = [{"role": "user", "content": "Hi"}]
    result = list(service.ask(messages, stream=True))
    assert "Hello" in result


def test_ask_missing_api_key():
    config = Config(api_key=None, model="gpt-4o-mini")
    with patch("src.core.openai_service.openai.OpenAI"):
        service = OpenAIService(config)
        service._client.chat.completions.create.side_effect = openai.AuthenticationError(
            message="invalid key", response=MagicMock(status_code=401), body={}
        )
        with pytest.raises(AuthenticationError):
            list(service.ask([{"role": "user", "content": "Hi"}]))


def test_get_embedding_returns_vector(service):
    mock_response = MagicMock()
    mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
    mock_response.usage.total_tokens = 5
    service._client.embeddings.create.return_value = mock_response

    result = service.get_embedding("test text")
    assert result == [0.1, 0.2, 0.3]
