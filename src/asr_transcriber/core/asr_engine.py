"""
ASR Engine - Faster-Whisper wrapper with production-ready features.

Provides a robust interface to Faster-Whisper with:
- Resource management
- Error handling
- Performance monitoring
- Thread safety
"""

import logging
from typing import List, Dict, Optional, Iterator
from pathlib import Path
import numpy as np
from contextlib import contextmanager
import threading

try:
    from faster_whisper import WhisperModel
except ImportError as e:
    raise ImportError(
        "faster-whisper is required. Install with: pip install faster-whisper"
    ) from e

from ..config.settings import ModelConfig
from ..exceptions import ModelLoadError, TranscriptionError, ResourceError


logger = logging.getLogger(__name__)


class ASREngine:
    """
    Production-ready ASR engine using Faster-Whisper.

    Features:
    - Thread-safe model access
    - Resource management (GPU memory)
    - Comprehensive error handling
    - Performance monitoring
    - Graceful degradation
    """

    def __init__(self, config: ModelConfig):
        """
        Initialize ASR engine.

        Args:
            config: Model configuration

        Raises:
            ModelLoadError: If model loading fails
            ResourceError: If resources cannot be allocated
        """
        self.config = config
        self.model: Optional[WhisperModel] = None
        self._lock = threading.RLock()
        self._is_loaded = False

        self._load_model()

    def _load_model(self) -> None:
        """
        Load Faster-Whisper model with error handling.

        Raises:
            ModelLoadError: If model cannot be loaded
        """
        try:
            logger.info(f"Loading Faster-Whisper model: {self.config.model_size}")
            logger.info(f"Device: {self.config.device}, Compute type: {self.config.compute_type}")

            self.model = WhisperModel(
                model_size_or_path=self.config.model_size,
                device=self.config.device,
                compute_type=self.config.compute_type,
                num_workers=self.config.num_workers,
                download_root=str(self.config.download_root) if self.config.download_root else None,
                local_files_only=self.config.local_files_only
            )

            self._is_loaded = True
            logger.info("Model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise ModelLoadError(
                f"Failed to load model {self.config.model_size}",
                {"model_size": self.config.model_size, "error": str(e)}
            ) from e

    @contextmanager
    def _model_context(self):
        """Context manager for thread-safe model access."""
        with self._lock:
            if not self._is_loaded or self.model is None:
                raise ResourceError("Model not loaded")
            yield self.model

    def transcribe(
        self,
        audio: np.ndarray,
        language: str,
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        vad_parameters: Optional[Dict] = None,
        word_timestamps: bool = False
    ) -> Iterator[Dict]:
        """
        Transcribe audio using Faster-Whisper.

        Args:
            audio: Audio array (float32, mono, 16kHz)
            language: Language code (e.g., 'en', 'ko', 'ja')
            initial_prompt: Optional prompt to guide transcription
            vad_filter: Enable Voice Activity Detection
            vad_parameters: VAD configuration parameters
            word_timestamps: Return word-level timestamps

        Yields:
            Segment dictionaries with transcription results

        Raises:
            TranscriptionError: If transcription fails
        """
        try:
            with self._model_context() as model:
                logger.debug(
                    f"Transcribing {len(audio)/16000:.2f}s audio "
                    f"(language={language}, vad={vad_filter})"
                )

                segments, info = model.transcribe(
                    audio,
                    language=language,
                    initial_prompt=initial_prompt,
                    vad_filter=vad_filter,
                    vad_parameters=vad_parameters or {},
                    word_timestamps=word_timestamps
                )

                logger.debug(
                    f"Detected language: {info.language} "
                    f"(probability: {info.language_probability:.2f})"
                )

                for segment in segments:
                    yield {
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text.strip(),
                        "words": [
                            {
                                "start": word.start,
                                "end": word.end,
                                "word": word.word,
                                "probability": word.probability
                            }
                            for word in (segment.words or [])
                        ] if word_timestamps else None,
                        "avg_logprob": segment.avg_logprob,
                        "no_speech_prob": segment.no_speech_prob,
                        "compression_ratio": segment.compression_ratio
                    }

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise TranscriptionError(
                "Failed to transcribe audio",
                {"language": language, "audio_duration": len(audio)/16000, "error": str(e)}
            ) from e

    def transcribe_batch(
        self,
        audio_chunks: List[np.ndarray],
        language: str,
        **kwargs
    ) -> List[List[Dict]]:
        """
        Transcribe multiple audio chunks.

        Args:
            audio_chunks: List of audio arrays
            language: Language code
            **kwargs: Additional arguments for transcribe()

        Returns:
            List of segment lists for each chunk

        Raises:
            TranscriptionError: If batch transcription fails
        """
        results = []
        for i, chunk in enumerate(audio_chunks):
            try:
                segments = list(self.transcribe(chunk, language, **kwargs))
                results.append(segments)
            except Exception as e:
                logger.error(f"Failed to transcribe chunk {i}: {e}")
                raise TranscriptionError(
                    f"Batch transcription failed at chunk {i}",
                    {"chunk_index": i, "total_chunks": len(audio_chunks), "error": str(e)}
                ) from e

        return results

    def detect_language(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Detect language probabilities from audio.

        Args:
            audio: Audio array

        Returns:
            Dictionary mapping language codes to probabilities

        Raises:
            TranscriptionError: If language detection fails
        """
        try:
            with self._model_context() as model:
                segments, info = model.transcribe(
                    audio[:16000*30],  # Use first 30 seconds
                    language=None
                )

                return {
                    "detected_language": info.language,
                    "language_probability": info.language_probability,
                    "all_language_probs": getattr(info, "all_language_probs", None)
                }

        except Exception as e:
            logger.error(f"Language detection failed: {e}")
            raise TranscriptionError(
                "Failed to detect language",
                {"error": str(e)}
            ) from e

    def get_model_info(self) -> Dict:
        """Get model information and capabilities."""
        return {
            "model_size": self.config.model_size,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "num_workers": self.config.num_workers,
            "is_loaded": self._is_loaded
        }

    def unload(self) -> None:
        """Unload model and free resources."""
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
                self._is_loaded = False
                logger.info("Model unloaded")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup resources."""
        self.unload()

    def __repr__(self) -> str:
        return (
            f"ASREngine(model={self.config.model_size}, "
            f"device={self.config.device}, "
            f"loaded={self._is_loaded})"
        )
