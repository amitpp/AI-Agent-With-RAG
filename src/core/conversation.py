"""Conversation state management."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str


@dataclass
class Conversation:
    """Manages the message history for a chat session."""

    system_prompt: str = (
        "You are a helpful, concise, and accurate AI assistant. "
        "Answer questions clearly and directly. "
        "If you are unsure about something, say so."
    )
    messages: list[Message] = field(default_factory=list)

    def add_user(self, content: str) -> None:
        """Append a user message."""
        self.messages.append(Message(role="user", content=content))
        logger.debug("Added user message (%d chars)", len(content))

    def add_assistant(self, content: str) -> None:
        """Append an assistant message."""
        self.messages.append(Message(role="assistant", content=content))
        logger.debug("Added assistant message (%d chars)", len(content))

    def to_openai_format(self) -> list[dict]:
        """Return the conversation in the format expected by the OpenAI API."""
        result: list[dict] = [{"role": "system", "content": self.system_prompt}]
        result.extend({"role": m.role, "content": m.content} for m in self.messages)
        return result

    def clear(self) -> None:
        """Clear all messages (keeps system prompt)."""
        self.messages.clear()
        logger.debug("Conversation cleared")

    @property
    def turn_count(self) -> int:
        """Number of user turns in this conversation."""
        return sum(1 for m in self.messages if m.role == "user")
