"""
ASR Pipeline - Main orchestration of transcription workflow.

Coordinates all components for end-to-end transcription.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import numpy as np

from ..config.settings import ASRConfig
from ..core.asr_engine import ASREngine
from ..processors.chunk_processor import ChunkProcessor
from ..processors.segment_processor import SegmentProcessor, SegmentValidator
from ..utils.audio import AudioLoader, validate_audio
from ..utils.performance import PerformanceMonitor
from ..exceptions import (
    ValidationError,
    AudioProcessingError,
    TranscriptionError
)


logger = logging.getLogger(__name__)


class ASRPipeline:
    """
    Complete ASR transcription pipeline.

    Orchestrates:
    - Audio loading and validation
    - Chunking
    - Transcription
    - Segment processing
    - Result validation
    - Output generation
    """

    def __init__(self, config: Optional[ASRConfig] = None):
        """
        Initialize pipeline.

        Args:
            config: ASR configuration (uses defaults if None)
        """
        self.config = config or ASRConfig()

        logger.info("Initializing ASR Pipeline")

        self.engine = ASREngine(self.config.model)
        self.chunk_processor = ChunkProcessor(self.config.processing)
        self.segment_processor = SegmentProcessor(
            overlap_duration=self.config.processing.overlap_seconds
        )
        self.segment_validator = SegmentValidator()
        self.audio_loader = AudioLoader(
            sample_rate=self.config.processing.sample_rate,
            mono=self.config.processing.channels == 1
        )

        self.monitor = PerformanceMonitor()

        logger.info("ASR Pipeline initialized successfully")

    def process(
        self,
        audio_path: str,
        language: str,
        metadata_path: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process audio file end-to-end.

        Args:
            audio_path: Path to audio file
            language: Language code
            metadata_path: Optional metadata JSON path
            output_path: Optional output JSON path

        Returns:
            Complete transcription result

        Raises:
            AudioProcessingError: If audio processing fails
            TranscriptionError: If transcription fails
            ValidationError: If validation fails
        """
        try:
            self.config.validate_language(language)

            logger.info(f"Starting ASR processing: {audio_path}")
            logger.info(f"Language: {self.config.supported_languages[language]}")

            with self.monitor.track("total_processing"):
                metadata = self._load_metadata(metadata_path) if metadata_path else {}

                audio, sample_rate = self._load_and_validate_audio(audio_path)

                chunks = self._create_chunks(audio, sample_rate)

                all_segments = self._transcribe_chunks(chunks, language)

                cleaned_segments = self._process_segments(all_segments, language)

                validation_result = self._validate_results(cleaned_segments)

                result = self._build_result(
                    audio_path=audio_path,
                    language=language,
                    metadata=metadata,
                    segments=cleaned_segments,
                    validation_result=validation_result,
                    audio_duration=len(audio) / sample_rate,
                    num_chunks=len(chunks)
                )

                if output_path:
                    self._save_result(result, output_path)

                self._log_performance_summary()

                return result

        except Exception as e:
            logger.error(f"Pipeline processing failed: {e}")
            raise

    def _load_and_validate_audio(
        self,
        audio_path: str
    ) -> tuple[np.ndarray, int]:
        """Load and validate audio file."""
        with self.monitor.track("load_audio"):
            audio, sample_rate = self.audio_loader.load(audio_path)

            validate_audio(
                audio,
                sample_rate,
                expected_sample_rate=self.config.processing.sample_rate
            )

            return audio, sample_rate

    def _create_chunks(self, audio: np.ndarray, sample_rate: int) -> List:
        """Create audio chunks."""
        with self.monitor.track("create_chunks"):
            chunks = self.chunk_processor.process(audio, sample_rate)
            logger.info(f"Created {len(chunks)} chunks")
            return chunks

    def _transcribe_chunks(self, chunks: List, language: str) -> List[Dict]:
        """Transcribe all chunks."""
        all_segments = []

        for chunk in chunks:
            with self.monitor.track("transcribe_chunk", chunk_id=chunk.chunk_id):
                try:
                    segments = list(self.engine.transcribe(
                        chunk.audio,
                        language=language,
                        vad_filter=self.config.processing.vad_filter
                    ))

                    adjusted_segments = self.segment_processor.adjust_timestamps(
                        segments,
                        time_offset=chunk.start_time,
                        chunk_id=chunk.chunk_id
                    )

                    all_segments.extend(adjusted_segments)

                    logger.info(
                        f"Chunk {chunk.chunk_id}: {len(segments)} segments extracted"
                    )

                except Exception as e:
                    logger.error(f"Failed to transcribe chunk {chunk.chunk_id}: {e}")
                    raise TranscriptionError(
                        f"Chunk transcription failed",
                        {"chunk_id": chunk.chunk_id, "error": str(e)}
                    ) from e

        logger.info(f"Total segments before processing: {len(all_segments)}")
        return all_segments

    def _process_segments(
        self,
        segments: List[Dict],
        language: str
    ) -> List[Dict]:
        """Process and clean segments."""
        with self.monitor.track("process_segments"):
            deduplicated = self.segment_processor.deduplicate(segments, language)

            merged = self.segment_processor.merge_short_segments(deduplicated)

            for i, segment in enumerate(merged):
                segment["id"] = i + 1

            logger.info(f"Processed segments: {len(merged)}")

            return merged

    def _validate_results(self, segments: List[Dict]):
        """Validate final results."""
        with self.monitor.track("validate_results"):
            validation = self.segment_validator.validate_segments(segments)

            if validation.errors:
                logger.warning(f"Validation found {len(validation.errors)} errors")
                for error in validation.errors[:10]:
                    logger.warning(f"  {error}")

            if validation.warnings:
                logger.info(f"Validation found {len(validation.warnings)} warnings")

            logger.info(f"Segment quality: {validation.quality.value}")

            return validation

    def _build_result(
        self,
        audio_path: str,
        language: str,
        metadata: Dict,
        segments: List[Dict],
        validation_result,
        audio_duration: float,
        num_chunks: int
    ) -> Dict[str, Any]:
        """Build final result dictionary."""
        performance_stats = self.monitor.get_stats()
        total_time = self.monitor.get_total_time()

        return {
            "input_file": {
                "audio_path": audio_path,
                "metadata": metadata
            },
            "asr_config": {
                "model": self.config.model.model_size,
                "device": self.config.model.device,
                "compute_type": self.config.model.compute_type,
                "language": language,
                "language_name": self.config.supported_languages[language],
                "chunk_size": self.config.processing.chunk_size_seconds,
                "overlap": self.config.processing.overlap_seconds,
                "vad_filter": self.config.processing.vad_filter
            },
            "processing_info": {
                "total_chunks": num_chunks,
                "total_segments": len(segments),
                "audio_duration_seconds": round(audio_duration, 2),
                "processing_time_seconds": round(total_time, 2),
                "processing_speed_ratio": round(audio_duration / total_time, 2) if total_time > 0 else 0,
                "processed_at": datetime.now().isoformat()
            },
            "quality_assessment": {
                "validation_passed": validation_result.is_valid,
                "quality_level": validation_result.quality.value,
                "num_errors": len(validation_result.errors),
                "num_warnings": len(validation_result.warnings)
            },
            "performance_metrics": performance_stats,
            "segments": segments
        }

    def _save_result(self, result: Dict, output_path: str) -> None:
        """Save result to JSON file."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(f"Results saved to {output_path}")

    def _load_metadata(self, metadata_path: str) -> Dict:
        """Load metadata from JSON file."""
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load metadata: {e}")
            return {}

    def _log_performance_summary(self) -> None:
        """Log performance summary."""
        stats = self.monitor.get_stats()

        logger.info("=== Performance Summary ===")
        for operation, metrics in stats.items():
            if metrics:
                logger.info(
                    f"{operation}: "
                    f"count={metrics['count']}, "
                    f"total={metrics['total_time']:.2f}s, "
                    f"avg={metrics['avg_time']:.3f}s"
                )

    def reset(self) -> None:
        """Reset pipeline state."""
        self.monitor.reset()
        logger.info("Pipeline reset")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.engine.unload()
