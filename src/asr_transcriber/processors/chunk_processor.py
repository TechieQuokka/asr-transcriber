"""
Improved chunk processing with strategy pattern.

Provides flexible chunk splitting strategies with overlap handling.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Tuple, Iterator
from dataclasses import dataclass
import numpy as np

from ..config.settings import ProcessingConfig
from ..exceptions import ChunkProcessingError


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioChunk:
    """Container for audio chunk with metadata."""

    audio: np.ndarray
    start_time: float
    end_time: float
    chunk_id: int
    sample_rate: int

    @property
    def duration(self) -> float:
        """Get chunk duration in seconds."""
        return self.end_time - self.start_time

    @property
    def samples(self) -> int:
        """Get number of samples."""
        return len(self.audio)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "samples": self.samples,
            "sample_rate": self.sample_rate
        }


class ChunkStrategy(ABC):
    """Abstract base class for chunk splitting strategies."""

    @abstractmethod
    def split(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> Iterator[AudioChunk]:
        """
        Split audio into chunks.

        Args:
            audio: Audio array
            sample_rate: Sample rate

        Yields:
            AudioChunk instances
        """
        pass


class OverlappingChunkStrategy(ChunkStrategy):
    """
    Strategy for splitting audio with overlapping chunks.

    Implements sliding window approach with configurable overlap.
    """

    def __init__(
        self,
        chunk_size_seconds: int,
        overlap_seconds: int
    ):
        """
        Initialize strategy.

        Args:
            chunk_size_seconds: Chunk size in seconds
            overlap_seconds: Overlap size in seconds
        """
        if overlap_seconds >= chunk_size_seconds:
            raise ChunkProcessingError(
                "Overlap must be less than chunk size",
                {
                    "chunk_size": chunk_size_seconds,
                    "overlap": overlap_seconds
                }
            )

        self.chunk_size_seconds = chunk_size_seconds
        self.overlap_seconds = overlap_seconds

    def split(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> Iterator[AudioChunk]:
        """Split audio with overlap."""
        chunk_samples = self.chunk_size_seconds * sample_rate
        overlap_samples = self.overlap_seconds * sample_rate
        stride_samples = chunk_samples - overlap_samples

        total_samples = len(audio)
        chunk_id = 0
        position = 0

        while position < total_samples:
            chunk_start = position
            chunk_end = min(position + chunk_samples, total_samples)

            chunk_audio = audio[chunk_start:chunk_end]

            start_time = chunk_start / sample_rate
            end_time = chunk_end / sample_rate

            yield AudioChunk(
                audio=chunk_audio,
                start_time=start_time,
                end_time=end_time,
                chunk_id=chunk_id,
                sample_rate=sample_rate
            )

            chunk_id += 1
            position += stride_samples

            if chunk_end >= total_samples:
                break


class AdaptiveChunkStrategy(ChunkStrategy):
    """
    Adaptive chunking based on silence detection.

    Splits at silence boundaries when possible.
    """

    def __init__(
        self,
        target_chunk_size: int = 600,
        max_chunk_size: int = 900,
        silence_threshold: float = 0.01,
        min_silence_duration: float = 0.5
    ):
        """
        Initialize adaptive strategy.

        Args:
            target_chunk_size: Target chunk size in seconds
            max_chunk_size: Maximum chunk size in seconds
            silence_threshold: Amplitude threshold for silence
            min_silence_duration: Minimum silence duration to split
        """
        self.target_chunk_size = target_chunk_size
        self.max_chunk_size = max_chunk_size
        self.silence_threshold = silence_threshold
        self.min_silence_duration = min_silence_duration

    def _find_silence_boundaries(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> List[int]:
        """Find silence boundaries in audio."""
        min_silence_samples = int(self.min_silence_duration * sample_rate)

        is_silence = np.abs(audio) < self.silence_threshold

        boundaries = []
        silence_start = None

        for i, silent in enumerate(is_silence):
            if silent and silence_start is None:
                silence_start = i
            elif not silent and silence_start is not None:
                silence_duration = i - silence_start
                if silence_duration >= min_silence_samples:
                    boundaries.append((silence_start + i) // 2)
                silence_start = None

        return boundaries

    def split(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> Iterator[AudioChunk]:
        """Split audio at silence boundaries."""
        boundaries = self._find_silence_boundaries(audio, sample_rate)

        target_samples = self.target_chunk_size * sample_rate
        max_samples = self.max_chunk_size * sample_rate

        chunk_id = 0
        chunk_start = 0

        for boundary in boundaries:
            chunk_size = boundary - chunk_start

            if chunk_size >= target_samples:
                yield AudioChunk(
                    audio=audio[chunk_start:boundary],
                    start_time=chunk_start / sample_rate,
                    end_time=boundary / sample_rate,
                    chunk_id=chunk_id,
                    sample_rate=sample_rate
                )

                chunk_id += 1
                chunk_start = boundary

            elif chunk_size >= max_samples:
                yield AudioChunk(
                    audio=audio[chunk_start:boundary],
                    start_time=chunk_start / sample_rate,
                    end_time=boundary / sample_rate,
                    chunk_id=chunk_id,
                    sample_rate=sample_rate
                )

                chunk_id += 1
                chunk_start = boundary

        if chunk_start < len(audio):
            yield AudioChunk(
                audio=audio[chunk_start:],
                start_time=chunk_start / sample_rate,
                end_time=len(audio) / sample_rate,
                chunk_id=chunk_id,
                sample_rate=sample_rate
            )


class ChunkProcessor:
    """
    Main chunk processor with strategy selection.

    Handles audio chunking with configurable strategies.
    """

    def __init__(self, config: ProcessingConfig):
        """
        Initialize chunk processor.

        Args:
            config: Processing configuration
        """
        self.config = config
        self.strategy = self._create_strategy()

    def _create_strategy(self) -> ChunkStrategy:
        """Create chunking strategy based on configuration."""
        return OverlappingChunkStrategy(
            chunk_size_seconds=self.config.chunk_size_seconds,
            overlap_seconds=self.config.overlap_seconds
        )

    def process(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> List[AudioChunk]:
        """
        Process audio into chunks.

        Args:
            audio: Audio array
            sample_rate: Sample rate

        Returns:
            List of AudioChunk instances

        Raises:
            ChunkProcessingError: If processing fails
        """
        try:
            logger.info(
                f"Splitting audio into chunks "
                f"(size={self.config.chunk_size_seconds}s, "
                f"overlap={self.config.overlap_seconds}s)"
            )

            chunks = list(self.strategy.split(audio, sample_rate))

            logger.info(f"Created {len(chunks)} chunks")

            for chunk in chunks:
                logger.debug(
                    f"Chunk {chunk.chunk_id}: "
                    f"{chunk.start_time:.2f}s - {chunk.end_time:.2f}s "
                    f"({chunk.duration:.2f}s)"
                )

            return chunks

        except Exception as e:
            logger.error(f"Chunk processing failed: {e}")
            raise ChunkProcessingError(
                "Failed to process audio chunks",
                {"error": str(e)}
            ) from e

    def set_strategy(self, strategy: ChunkStrategy) -> None:
        """
        Change chunking strategy.

        Args:
            strategy: New chunking strategy
        """
        self.strategy = strategy
        logger.info(f"Chunk strategy changed to {strategy.__class__.__name__}")
