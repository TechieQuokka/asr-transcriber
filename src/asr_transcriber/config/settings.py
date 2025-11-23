"""
Configuration management with validation and environment variable support.

Provides type-safe configuration with validation and defaults.
"""

import os
from dataclasses import dataclass, field, asdict
from typing import Literal, Optional, Dict, Any
from pathlib import Path

from ..exceptions import ConfigurationError


@dataclass(frozen=True)
class ModelConfig:
    """Faster-Whisper model configuration."""

    model_size: str = "/home/beethoven/workspace/deeplearning/project/autokr2/audio-transcription-pipeline/models/faster-whisper-large-v3"
    device: Literal["cuda", "cpu", "auto"] = "auto"
    compute_type: Literal["int8", "int8_float16", "int16", "float16", "float32"] = "float16"
    num_workers: int = 4
    download_root: Optional[Path] = Path("/home/beethoven/workspace/deeplearning/project/autokr2/audio-transcription-pipeline/models")
    local_files_only: bool = True

    def __post_init__(self):
        """Validate configuration."""
        if self.num_workers < 1:
            raise ConfigurationError(
                "num_workers must be >= 1",
                {"num_workers": self.num_workers}
            )

        if self.device == "cuda" and self.compute_type == "float32":
            raise ConfigurationError(
                "float32 on CUDA is inefficient, use float16 or int8",
                {"device": self.device, "compute_type": self.compute_type}
            )

    @classmethod
    def from_env(cls) -> "ModelConfig":
        """Create configuration from environment variables."""
        return cls(
            model_size=os.getenv("ASR_MODEL_SIZE", "large-v3"),
            device=os.getenv("ASR_DEVICE", "auto"),
            compute_type=os.getenv("ASR_COMPUTE_TYPE", "float16"),
            num_workers=int(os.getenv("ASR_NUM_WORKERS", "4")),
            download_root=Path(os.getenv("ASR_DOWNLOAD_ROOT")) if os.getenv("ASR_DOWNLOAD_ROOT") else None,
            local_files_only=os.getenv("ASR_LOCAL_FILES_ONLY", "false").lower() == "true"
        )


@dataclass(frozen=True)
class ProcessingConfig:
    """Audio processing configuration."""

    chunk_size_seconds: int = 600
    overlap_seconds: int = 30
    sample_rate: int = 16000
    channels: int = 1
    vad_filter: bool = True
    vad_threshold: float = 0.5
    min_speech_duration_ms: int = 250
    max_speech_duration_s: float = 30.0
    batch_size: int = 8

    def __post_init__(self):
        """Validate configuration."""
        if self.chunk_size_seconds <= 0:
            raise ConfigurationError(
                "chunk_size_seconds must be positive",
                {"chunk_size_seconds": self.chunk_size_seconds}
            )

        if self.overlap_seconds < 0 or self.overlap_seconds >= self.chunk_size_seconds:
            raise ConfigurationError(
                "overlap_seconds must be >= 0 and < chunk_size_seconds",
                {"overlap_seconds": self.overlap_seconds, "chunk_size_seconds": self.chunk_size_seconds}
            )

        if self.sample_rate not in [8000, 16000, 22050, 44100, 48000]:
            raise ConfigurationError(
                "sample_rate must be standard rate",
                {"sample_rate": self.sample_rate}
            )

        if self.vad_threshold < 0.0 or self.vad_threshold > 1.0:
            raise ConfigurationError(
                "vad_threshold must be between 0.0 and 1.0",
                {"vad_threshold": self.vad_threshold}
            )

    @classmethod
    def from_env(cls) -> "ProcessingConfig":
        """Create configuration from environment variables."""
        return cls(
            chunk_size_seconds=int(os.getenv("ASR_CHUNK_SIZE", "600")),
            overlap_seconds=int(os.getenv("ASR_OVERLAP", "30")),
            sample_rate=int(os.getenv("ASR_SAMPLE_RATE", "16000")),
            channels=int(os.getenv("ASR_CHANNELS", "1")),
            vad_filter=os.getenv("ASR_VAD_FILTER", "true").lower() == "true",
            vad_threshold=float(os.getenv("ASR_VAD_THRESHOLD", "0.5")),
            min_speech_duration_ms=int(os.getenv("ASR_MIN_SPEECH_MS", "250")),
            max_speech_duration_s=float(os.getenv("ASR_MAX_SPEECH_S", "30.0")),
            batch_size=int(os.getenv("ASR_BATCH_SIZE", "8"))
        )


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    log_file: Optional[Path] = None
    enable_performance_logging: bool = True
    enable_metrics: bool = True

    @classmethod
    def from_env(cls) -> "LoggingConfig":
        """Create configuration from environment variables."""
        return cls(
            level=os.getenv("ASR_LOG_LEVEL", "INFO"),
            format=os.getenv("ASR_LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
            date_format=os.getenv("ASR_LOG_DATE_FORMAT", "%Y-%m-%d %H:%M:%S"),
            log_file=Path(os.getenv("ASR_LOG_FILE")) if os.getenv("ASR_LOG_FILE") else None,
            enable_performance_logging=os.getenv("ASR_PERF_LOGGING", "true").lower() == "true",
            enable_metrics=os.getenv("ASR_METRICS", "true").lower() == "true"
        )


@dataclass(frozen=True)
class ASRConfig:
    """Complete ASR system configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    supported_languages: Dict[str, str] = field(default_factory=lambda: {
        "en": "English",
        "ko": "Korean",
        "ja": "Japanese",
        "zh": "Chinese",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "ru": "Russian"
    })

    @classmethod
    def from_env(cls) -> "ASRConfig":
        """Create complete configuration from environment variables."""
        return cls(
            model=ModelConfig.from_env(),
            processing=ProcessingConfig.from_env(),
            logging=LoggingConfig.from_env()
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ASRConfig":
        """Create configuration from dictionary."""
        return cls(
            model=ModelConfig(**data.get("model", {})),
            processing=ProcessingConfig(**data.get("processing", {})),
            logging=LoggingConfig(**data.get("logging", {})),
            supported_languages=data.get("supported_languages", cls().supported_languages)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model": asdict(self.model),
            "processing": asdict(self.processing),
            "logging": asdict(self.logging),
            "supported_languages": self.supported_languages
        }

    def validate_language(self, language: str) -> None:
        """Validate language code."""
        if language not in self.supported_languages:
            raise ConfigurationError(
                f"Unsupported language: {language}",
                {
                    "language": language,
                    "supported": list(self.supported_languages.keys())
                }
            )
