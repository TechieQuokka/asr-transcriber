"""
ASR Transcriber - Production-ready Faster-Whisper transcription pipeline.

This package provides a robust, production-ready ASR transcription system
using Faster-Whisper for high-performance speech recognition.
"""

__version__ = "2.0.0"
__author__ = "ASR Team"

from .core.asr_engine import ASREngine
from .core.pipeline import ASRPipeline
from .config.settings import ASRConfig

__all__ = ["ASREngine", "ASRPipeline", "ASRConfig"]
