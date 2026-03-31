"""Custom exceptions for my-ai-cli."""


class MyAIError(Exception):
    """Base exception for all my-ai-cli errors."""


class ConfigurationError(MyAIError):
    """Raised when configuration is invalid or missing."""


class APIError(MyAIError):
    """Raised when the OpenAI API returns an error."""


class RateLimitError(APIError):
    """Raised when the API rate limit is exceeded."""


class AuthenticationError(APIError):
    """Raised when the API key is invalid or missing."""


class DocumentError(MyAIError):
    """Raised when document processing fails."""


class VectorStoreError(MyAIError):
    """Raised when vector store operations fail."""
