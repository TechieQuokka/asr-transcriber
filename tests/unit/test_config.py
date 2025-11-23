"""Unit tests for configuration management."""

import pytest
from pathlib import Path

from asr_transcriber.config.settings import (
    ModelConfig,
    ProcessingConfig,
    LoggingConfig,
    ASRConfig
)
from asr_transcriber.exceptions import ConfigurationError


class TestModelConfig:
    """Test ModelConfig validation and creation."""

    def test_default_config(self):
        """Test default configuration."""
        config = ModelConfig()

        assert config.model_size == "large-v3"
        assert config.device == "auto"
        assert config.compute_type == "float16"
        assert config.num_workers == 4

    def test_invalid_num_workers(self):
        """Test num_workers validation."""
        with pytest.raises(ConfigurationError) as exc_info:
            ModelConfig(num_workers=0)

        assert "num_workers must be >= 1" in str(exc_info.value)

    def test_invalid_cuda_float32(self):
        """Test CUDA with float32 validation."""
        with pytest.raises(ConfigurationError) as exc_info:
            ModelConfig(device="cuda", compute_type="float32")

        assert "inefficient" in str(exc_info.value).lower()

    def test_from_env_defaults(self, monkeypatch):
        """Test environment variable loading with defaults."""
        monkeypatch.delenv("ASR_MODEL_SIZE", raising=False)

        config = ModelConfig.from_env()

        assert config.model_size == "large-v3"


class TestProcessingConfig:
    """Test ProcessingConfig validation and creation."""

    def test_default_config(self):
        """Test default configuration."""
        config = ProcessingConfig()

        assert config.chunk_size_seconds == 600
        assert config.overlap_seconds == 30
        assert config.sample_rate == 16000
        assert config.vad_filter is True

    def test_invalid_chunk_size(self):
        """Test chunk_size validation."""
        with pytest.raises(ConfigurationError) as exc_info:
            ProcessingConfig(chunk_size_seconds=0)

        assert "chunk_size_seconds must be positive" in str(exc_info.value)

    def test_invalid_overlap(self):
        """Test overlap validation."""
        with pytest.raises(ConfigurationError) as exc_info:
            ProcessingConfig(chunk_size_seconds=100, overlap_seconds=100)

        assert "overlap_seconds must be" in str(exc_info.value)

    def test_invalid_sample_rate(self):
        """Test sample_rate validation."""
        with pytest.raises(ConfigurationError) as exc_info:
            ProcessingConfig(sample_rate=12345)

        assert "sample_rate must be standard rate" in str(exc_info.value)

    def test_invalid_vad_threshold(self):
        """Test vad_threshold validation."""
        with pytest.raises(ConfigurationError) as exc_info:
            ProcessingConfig(vad_threshold=1.5)

        assert "vad_threshold must be between 0.0 and 1.0" in str(exc_info.value)


class TestASRConfig:
    """Test complete ASRConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = ASRConfig()

        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.processing, ProcessingConfig)
        assert isinstance(config.logging, LoggingConfig)
        assert "en" in config.supported_languages
        assert "ko" in config.supported_languages

    def test_validate_language_valid(self):
        """Test valid language validation."""
        config = ASRConfig()
        config.validate_language("en")

    def test_validate_language_invalid(self):
        """Test invalid language validation."""
        config = ASRConfig()

        with pytest.raises(ConfigurationError) as exc_info:
            config.validate_language("invalid")

        assert "Unsupported language" in str(exc_info.value)

    def test_to_dict(self):
        """Test configuration serialization."""
        config = ASRConfig()
        config_dict = config.to_dict()

        assert "model" in config_dict
        assert "processing" in config_dict
        assert "logging" in config_dict
        assert "supported_languages" in config_dict

    def test_from_dict(self):
        """Test configuration deserialization."""
        data = {
            "model": {"model_size": "base"},
            "processing": {"chunk_size_seconds": 300}
        }

        config = ASRConfig.from_dict(data)

        assert config.model.model_size == "base"
        assert config.processing.chunk_size_seconds == 300
