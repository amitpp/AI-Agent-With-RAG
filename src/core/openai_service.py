"""OpenAI API service with retry logic and streaming support."""

from __future__ import annotations

import logging
from typing import Generator, Optional

import openai
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ..config import Config
from ..exceptions import APIError, AuthenticationError, RateLimitError

logger = logging.getLogger(__name__)


class OpenAIService:
    """Wraps the OpenAI client with retry logic, streaming, and error normalisation."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = openai.OpenAI(api_key=config.api_key)

    def ask(
        self,
        messages: list[dict],
        *,
        model: Optional[str] = None,
        stream: bool = True,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        context: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Send a conversation to OpenAI and yield response tokens."""
        resolved_model = model or self._config.model
        resolved_max_tokens = max_tokens or self._config.max_tokens
        resolved_temperature = temperature if temperature is not None else self._config.temperature

        full_messages = list(messages)
        if context:
            full_messages.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        "Use the following retrieved context to answer the user's question. "
                        "Cite the source when relevant.\n\n"
                        f"--- CONTEXT ---\n{context}\n--- END CONTEXT ---"
                    ),
                },
            )

        logger.debug(
            "Sending %d messages to %s (stream=%s)", len(full_messages), resolved_model, stream
        )

        try:
            yield from self._call_with_retry(
                full_messages,
                model=resolved_model,
                stream=stream,
                max_tokens=resolved_max_tokens,
                temperature=resolved_temperature,
            )
        except openai.AuthenticationError as exc:
            raise AuthenticationError(
                "Invalid or missing OPENAI_API_KEY. Check your credentials."
            ) from exc
        except openai.RateLimitError as exc:
            raise RateLimitError(
                "OpenAI rate limit exceeded. Please wait a moment and try again."
            ) from exc
        except openai.APIStatusError as exc:
            raise APIError(f"OpenAI API error ({exc.status_code}): {exc.message}") from exc
        except openai.APIConnectionError as exc:
            raise APIError(
                "Could not reach OpenAI API. Check your internet connection."
            ) from exc

    def get_embedding(self, text: str, model: Optional[str] = None) -> list[float]:
        """Return the embedding vector for *text*."""
        resolved_model = model or self._config.embedding_model
        try:
            response = self._client.embeddings.create(input=text, model=resolved_model)
            logger.debug("Embedding generated, usage: %s tokens", response.usage.total_tokens)
            return response.data[0].embedding
        except openai.AuthenticationError as exc:
            raise AuthenticationError("Invalid OPENAI_API_KEY.") from exc
        except openai.RateLimitError as exc:
            raise RateLimitError("Rate limit exceeded while creating embedding.") from exc
        except openai.APIStatusError as exc:
            raise APIError(f"Embedding API error ({exc.status_code}): {exc.message}") from exc

    @retry(
        retry=retry_if_exception_type(openai.RateLimitError),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(5),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_with_retry(
        self,
        messages: list[dict],
        *,
        model: str,
        stream: bool,
        max_tokens: int,
        temperature: float,
    ) -> Generator[str, None, None]:
        if stream:
            yield from self._stream_response(
                messages, model=model, max_tokens=max_tokens, temperature=temperature
            )
        else:
            response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
            )
            usage = response.usage
            if usage:
                logger.info(
                    "Token usage — prompt: %d, completion: %d, total: %d",
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.total_tokens,
                )
            yield response.choices[0].message.content or ""

    def _stream_response(
        self,
        messages: list[dict],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> Generator[str, None, None]:
        stream = self._client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if chunk.usage:
                logger.info(
                    "Token usage — prompt: %d, completion: %d, total: %d",
                    chunk.usage.prompt_tokens,
                    chunk.usage.completion_tokens,
                    chunk.usage.total_tokens,
                )
