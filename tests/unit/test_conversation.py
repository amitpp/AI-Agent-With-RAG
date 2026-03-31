"""Unit tests for conversation.py."""

from src.core.conversation import Conversation


def test_add_user_and_assistant():
    conv = Conversation()
    conv.add_user("Hello")
    conv.add_assistant("Hi there!")
    assert conv.turn_count == 1
    msgs = conv.to_openai_format()
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": "Hello"}
    assert msgs[2] == {"role": "assistant", "content": "Hi there!"}


def test_clear_resets_messages():
    conv = Conversation()
    conv.add_user("test")
    conv.clear()
    assert conv.turn_count == 0
    assert len(conv.to_openai_format()) == 1  # only system


def test_turn_count():
    conv = Conversation()
    conv.add_user("q1")
    conv.add_assistant("a1")
    conv.add_user("q2")
    assert conv.turn_count == 2
