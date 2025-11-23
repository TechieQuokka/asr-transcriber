"""
Audio loading and validation utilities.

Handles audio file loading with validation and normalization.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional
import numpy as np

try:
    import librosa
    import soundfile as sf
except ImportError as e:
    raise ImportError(
        "librosa and soundfile are required. "
        "Install with: pip install librosa soundfile"
    ) from e

from ..exceptions import AudioProcessingError


logger = logging.getLogger(__name__)


class AudioLoader:
    """
    Audio file loader with validation.

    Provides consistent audio loading with format validation
    and normalization.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        mono: bool = True,
        normalize: bool = True
    ):
        """
        Initialize audio loader.

        Args:
            sample_rate: Target sample rate (Hz)
            mono: Convert to mono if True
            normalize: Normalize audio to [-1, 1] range
        """
        self.sample_rate = sample_rate
        self.mono = mono
        self.normalize = normalize

    def load(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Tuple of (audio_array, sample_rate)

        Raises:
            AudioProcessingError: If loading fails
        """
        path = Path(audio_path)

        if not path.exists():
            raise AudioProcessingError(
                f"Audio file not found: {audio_path}",
                {"path": audio_path}
            )

        try:
            logger.debug(f"Loading audio: {audio_path}")

            audio, sr = librosa.load(
                str(path),
                sr=self.sample_rate,
                mono=self.mono
            )

            if self.normalize:
                audio = self._normalize_audio(audio)

            logger.info(
                f"Audio loaded: {len(audio)/sr:.2f}s, {sr}Hz, "
                f"shape={audio.shape}"
            )

            return audio, sr

        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise AudioProcessingError(
                f"Failed to load audio file: {audio_path}",
                {"path": audio_path, "error": str(e)}
            ) from e

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range.

        Args:
            audio: Audio array

        Returns:
            Normalized audio array
        """
        max_val = np.abs(audio).max()
        if max_val > 0:
            return audio / max_val
        return audio

    def save(
        self,
        audio: np.ndarray,
        output_path: str,
        sample_rate: Optional[int] = None
    ) -> None:
        """
        Save audio to file.

        Args:
            audio: Audio array
            output_path: Output file path
            sample_rate: Sample rate (uses instance default if None)

        Raises:
            AudioProcessingError: If saving fails
        """
        sr = sample_rate or self.sample_rate

        try:
            logger.debug(f"Saving audio: {output_path}")

            sf.write(output_path, audio, sr)

            logger.info(f"Audio saved: {output_path}")

        except Exception as e:
            logger.error(f"Failed to save audio: {e}")
            raise AudioProcessingError(
                f"Failed to save audio file: {output_path}",
                {"path": output_path, "error": str(e)}
            ) from e


def validate_audio(
    audio: np.ndarray,
    sample_rate: int,
    expected_sample_rate: int = 16000,
    min_duration: float = 0.1,
    max_duration: Optional[float] = None
) -> None:
    """
    Validate audio array.

    Args:
        audio: Audio array to validate
        sample_rate: Audio sample rate
        expected_sample_rate: Expected sample rate
        min_duration: Minimum duration in seconds
        max_duration: Maximum duration in seconds (None = no limit)

    Raises:
        AudioProcessingError: If validation fails
    """
    if audio.size == 0:
        raise AudioProcessingError(
            "Empty audio array",
            {"size": audio.size}
        )

    duration = len(audio) / sample_rate

    if duration < min_duration:
        raise AudioProcessingError(
            f"Audio too short: {duration:.2f}s < {min_duration}s",
            {"duration": duration, "min_duration": min_duration}
        )

    if max_duration and duration > max_duration:
        raise AudioProcessingError(
            f"Audio too long: {duration:.2f}s > {max_duration}s",
            {"duration": duration, "max_duration": max_duration}
        )

    if sample_rate != expected_sample_rate:
        logger.warning(
            f"Sample rate mismatch: {sample_rate}Hz != {expected_sample_rate}Hz"
        )

    if audio.dtype not in [np.float32, np.float64]:
        logger.warning(f"Unexpected audio dtype: {audio.dtype}")

    max_amplitude = np.abs(audio).max()
    if max_amplitude > 1.0:
        logger.warning(f"Audio not normalized: max amplitude = {max_amplitude:.2f}")

    logger.debug(
        f"Audio validation passed: {duration:.2f}s, {sample_rate}Hz, "
        f"dtype={audio.dtype}, max_amp={max_amplitude:.3f}"
    )
