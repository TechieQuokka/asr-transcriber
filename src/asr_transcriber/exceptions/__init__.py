"""
Custom exception hierarchy for ASR Transcriber.

Provides granular error handling with specific exception types
for different failure scenarios.
"""

from typing import Optional, Dict, Any


class ASRTranscriberError(Exception):
    """Base exception for all ASR Transcriber errors."""

    def __init__(
        self,
        message: str,
        context: Optional[Dict[str, Any]] = None
    ):
        self.message = message
        self.context = context or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.context:
            ctx_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{self.message} (Context: {ctx_str})"
        return self.message


class ConfigurationError(ASRTranscriberError):
    """Configuration validation or loading errors."""
    pass


class ModelLoadError(ASRTranscriberError):
    """Model loading or initialization errors."""
    pass


class AudioProcessingError(ASRTranscriberError):
    """Audio loading, processing, or validation errors."""
    pass


class TranscriptionError(ASRTranscriberError):
    """Transcription execution errors."""
    pass


class ValidationError(ASRTranscriberError):
    """Result validation or quality check errors."""
    pass


class ChunkProcessingError(ASRTranscriberError):
    """Chunk splitting or processing errors."""
    pass


class ResourceError(ASRTranscriberError):
    """Resource allocation or management errors (GPU, memory, etc.)."""
    pass


__all__ = [
    "ASRTranscriberError",
    "ConfigurationError",
    "ModelLoadError",
    "AudioProcessingError",
    "TranscriptionError",
    "ValidationError",
    "ChunkProcessingError",
    "ResourceError",
]
