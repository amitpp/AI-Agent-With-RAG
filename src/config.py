"""Configuration management for my-ai-cli."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from .exceptions import ConfigurationError

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_DIR = Path.home() / ".myai"
_DEFAULT_CONFIG_FILE = _DEFAULT_CONFIG_DIR / "config.yaml"


class Config:
    """Application configuration loaded from environment and config file."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        log_level: str = "INFO",
        config_file: Optional[Path] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.embedding_model = embedding_model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.log_level = log_level
        self.config_file = config_file or _DEFAULT_CONFIG_FILE

    @classmethod
    def load(cls, env_file: Optional[Path] = None) -> "Config":
        """Load configuration from environment variables and config file.

        Priority (highest to lowest):
        1. Environment variables
        2. ~/.myai/config.yaml
        3. Defaults
        """
        load_dotenv(env_file)

        # Start with file-based config if it exists
        file_config: dict = {}
        config_path = _DEFAULT_CONFIG_FILE
        if config_path.exists():
            try:
                with config_path.open() as f:
                    file_config = yaml.safe_load(f) or {}
                logger.debug("Loaded config from %s", config_path)
            except yaml.YAMLError as e:
                logger.warning("Failed to parse config file %s: %s", config_path, e)

        def _get(env_var: str, file_key: str, default):
            return os.environ.get(env_var) or file_config.get(file_key, default)

        api_key = os.environ.get("OPENAI_API_KEY") or file_config.get("api_key")
        model = _get("OPENAI_MODEL", "model", "gpt-4o-mini")
        embedding_model = _get("OPENAI_EMBEDDING_MODEL", "embedding_model", "text-embedding-3-small")
        max_tokens = int(_get("OPENAI_MAX_TOKENS", "max_tokens", 2048))
        temperature = float(_get("OPENAI_TEMPERATURE", "temperature", 0.7))
        log_level = _get("LOG_LEVEL", "log_level", "INFO")

        return cls(
            api_key=api_key,
            model=model,
            embedding_model=embedding_model,
            max_tokens=max_tokens,
            temperature=temperature,
            log_level=log_level,
        )

    def validate(self) -> None:
        """Validate configuration, raising ConfigurationError on failure."""
        if not self.api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. "
                "Export it as an environment variable or add it to .env / ~/.myai/config.yaml."
            )
        if self.temperature < 0.0 or self.temperature > 2.0:
            raise ConfigurationError("temperature must be between 0.0 and 2.0")
        if self.max_tokens < 1:
            raise ConfigurationError("max_tokens must be >= 1")

    def setup_logging(self) -> None:
        """Configure root logging to stderr and a rotating log file at ~/.myai/logs/myai.log."""
        numeric_level = getattr(logging, self.log_level.upper(), logging.INFO)
        log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        date_format = "%Y-%m-%dT%H:%M:%S"

        root_logger = logging.getLogger()
        root_logger.setLevel(numeric_level)

        # Console handler (stderr)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
        root_logger.addHandler(console_handler)

        # Rotating file handler — keeps last 5 files of 1 MB each
        log_dir = _DEFAULT_CONFIG_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "myai.log"

        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            log_file, maxBytes=1 * 1024 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
        root_logger.addHandler(file_handler)

        logger.debug("Log file: %s", log_file)
