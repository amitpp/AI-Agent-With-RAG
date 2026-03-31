"""Unit tests for config.py."""

import os
from unittest.mock import patch

import pytest

from src.config import Config
from src.exceptions import ConfigurationError


def test_validate_raises_without_api_key():
    config = Config(api_key=None)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        config.validate()


def test_validate_passes_with_api_key():
    config = Config(api_key="sk-test")
    config.validate()  # Should not raise


def test_validate_raises_invalid_temperature():
    config = Config(api_key="sk-test", temperature=3.0)
    with pytest.raises(ConfigurationError, match="temperature"):
        config.validate()


def test_validate_raises_invalid_max_tokens():
    config = Config(api_key="sk-test", max_tokens=0)
    with pytest.raises(ConfigurationError, match="max_tokens"):
        config.validate()


def test_load_reads_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
    config = Config.load()
    assert config.api_key == "sk-from-env"
    assert config.model == "gpt-4o"
