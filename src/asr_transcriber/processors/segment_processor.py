"""
Segment processing and validation.

Handles segment deduplication, validation, and quality assessment.
"""

import logging
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum

from ..exceptions import ValidationError


logger = logging.getLogger(__name__)


class SegmentQuality(Enum):
    """Segment quality levels."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INVALID = "invalid"


@dataclass
class ValidationResult:
    """Container for validation results."""

    is_valid: bool
    errors: List[str]
    warnings: List[str]
    quality: SegmentQuality

    @property
    def has_errors(self) -> bool:
        """Check if validation found errors."""
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """Check if validation found warnings."""
        return len(self.warnings) > 0


class SegmentValidator:
    """
    Validates transcription segments.

    Checks for:
    - Required fields
    - Timestamp validity
    - Text content
    - Temporal ordering
    - Quality metrics
    """

    REQUIRED_FIELDS = {"start", "end", "text"}
    OPTIONAL_FIELDS = {"id", "chunk_id", "words", "avg_logprob", "no_speech_prob"}

    def __init__(
        self,
        min_segment_duration: float = 0.01,
        max_segment_duration: float = 30.0,
        max_overlap_tolerance: float = 0.1,
        no_speech_threshold: float = 0.8,
        min_avg_logprob: float = -1.0
    ):
        """
        Initialize validator.

        Args:
            min_segment_duration: Minimum valid segment duration
            max_segment_duration: Maximum valid segment duration
            max_overlap_tolerance: Maximum allowed overlap between segments
            no_speech_threshold: Threshold for no-speech probability
            min_avg_logprob: Minimum average log probability
        """
        self.min_segment_duration = min_segment_duration
        self.max_segment_duration = max_segment_duration
        self.max_overlap_tolerance = max_overlap_tolerance
        self.no_speech_threshold = no_speech_threshold
        self.min_avg_logprob = min_avg_logprob

    def validate_segment(self, segment: Dict) -> ValidationResult:
        """
        Validate individual segment.

        Args:
            segment: Segment dictionary

        Returns:
            ValidationResult with findings
        """
        errors = []
        warnings = []

        for field in self.REQUIRED_FIELDS:
            if field not in segment:
                errors.append(f"Missing required field: {field}")

        if "start" in segment and "end" in segment:
            if segment["start"] >= segment["end"]:
                errors.append(
                    f"Invalid timestamps: start ({segment['start']}) >= end ({segment['end']})"
                )

            duration = segment["end"] - segment["start"]

            if duration < self.min_segment_duration:
                warnings.append(
                    f"Short segment: {duration:.3f}s < {self.min_segment_duration}s"
                )

            if duration > self.max_segment_duration:
                warnings.append(
                    f"Long segment: {duration:.3f}s > {self.max_segment_duration}s"
                )

            if segment["start"] < 0:
                errors.append(f"Negative start time: {segment['start']}")

        if "text" in segment:
            text = segment["text"].strip()
            if not text:
                warnings.append("Empty text content")

        if "no_speech_prob" in segment:
            if segment["no_speech_prob"] > self.no_speech_threshold:
                warnings.append(
                    f"High no-speech probability: {segment['no_speech_prob']:.3f}"
                )

        if "avg_logprob" in segment:
            if segment["avg_logprob"] < self.min_avg_logprob:
                warnings.append(
                    f"Low average log probability: {segment['avg_logprob']:.3f}"
                )

        quality = self._assess_quality(segment, errors, warnings)

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            quality=quality
        )

    def validate_segments(self, segments: List[Dict]) -> ValidationResult:
        """
        Validate list of segments.

        Args:
            segments: List of segment dictionaries

        Returns:
            Combined ValidationResult
        """
        all_errors = []
        all_warnings = []

        for i, segment in enumerate(segments):
            result = self.validate_segment(segment)

            for error in result.errors:
                all_errors.append(f"Segment {i}: {error}")

            for warning in result.warnings:
                all_warnings.append(f"Segment {i}: {warning}")

        for i in range(len(segments) - 1):
            current = segments[i]
            next_seg = segments[i + 1]

            if "end" in current and "start" in next_seg:
                overlap = current["end"] - next_seg["start"]

                if overlap > self.max_overlap_tolerance:
                    all_errors.append(
                        f"Segments {i} and {i+1}: Overlapping timestamps "
                        f"({current['end']:.2f} > {next_seg['start']:.2f})"
                    )

        quality = SegmentQuality.HIGH
        if all_errors:
            quality = SegmentQuality.INVALID
        elif len(all_warnings) > len(segments) * 0.3:
            quality = SegmentQuality.LOW
        elif all_warnings:
            quality = SegmentQuality.MEDIUM

        return ValidationResult(
            is_valid=len(all_errors) == 0,
            errors=all_errors,
            warnings=all_warnings,
            quality=quality
        )

    def _assess_quality(
        self,
        segment: Dict,
        errors: List[str],
        warnings: List[str]
    ) -> SegmentQuality:
        """Assess segment quality."""
        if errors:
            return SegmentQuality.INVALID

        if warnings:
            if len(warnings) > 2:
                return SegmentQuality.LOW
            return SegmentQuality.MEDIUM

        return SegmentQuality.HIGH


class SegmentProcessor:
    """
    Processes and cleans transcription segments.

    Handles:
    - Deduplication
    - Timestamp adjustment
    - Sentence completion detection
    - Segment merging
    """

    def __init__(
        self,
        overlap_duration: int = 30,
        time_threshold: float = 0.5
    ):
        """
        Initialize segment processor.

        Args:
            overlap_duration: Overlap duration between chunks (seconds)
            time_threshold: Time difference threshold for duplicate detection
        """
        self.overlap_duration = overlap_duration
        self.time_threshold = time_threshold

    def deduplicate(
        self,
        segments: List[Dict],
        language: str = "ko"
    ) -> List[Dict]:
        """
        Remove duplicate segments from overlapping chunks.

        Args:
            segments: List of segments
            language: Language code for sentence detection

        Returns:
            Deduplicated segment list
        """
        if not segments:
            return []

        logger.info(f"Deduplicating {len(segments)} segments")

        chunks = self._group_by_chunk(segments)
        result = []
        seen_segments: Set[Tuple[float, float]] = set()

        for chunk_id in sorted(chunks.keys()):
            for segment in chunks[chunk_id]:
                sig = (
                    round(segment["start"], 2),
                    round(segment["end"], 2)
                )

                if sig not in seen_segments:
                    is_overlap_region = self._is_in_overlap_region(
                        segment,
                        chunk_id
                    )

                    if is_overlap_region:
                        if self._is_complete_sentence(segment["text"], language):
                            result.append(segment)
                            seen_segments.add(sig)
                    else:
                        result.append(segment)
                        seen_segments.add(sig)

        result.sort(key=lambda x: x["start"])

        duplicates_removed = len(segments) - len(result)
        logger.info(f"Removed {duplicates_removed} duplicate segments")

        return result

    def adjust_timestamps(
        self,
        segments: List[Dict],
        time_offset: float,
        chunk_id: int
    ) -> List[Dict]:
        """
        Adjust segment timestamps and add chunk metadata.

        Args:
            segments: Segment list
            time_offset: Time offset to apply
            chunk_id: Chunk ID

        Returns:
            Adjusted segments
        """
        adjusted = []

        for segment in segments:
            adj_seg = segment.copy()
            adj_seg["start"] += time_offset
            adj_seg["end"] += time_offset
            adj_seg["chunk_id"] = chunk_id
            adjusted.append(adj_seg)

        return adjusted

    def merge_short_segments(
        self,
        segments: List[Dict],
        min_duration: float = 1.0,
        max_gap: float = 0.5
    ) -> List[Dict]:
        """
        Merge short segments with nearby segments.

        Args:
            segments: Segment list
            min_duration: Minimum segment duration
            max_gap: Maximum gap for merging

        Returns:
            Merged segments
        """
        if not segments:
            return []

        merged = []
        current = segments[0].copy()

        for next_seg in segments[1:]:
            current_duration = current["end"] - current["start"]
            gap = next_seg["start"] - current["end"]

            if current_duration < min_duration and gap <= max_gap:
                current["end"] = next_seg["end"]
                current["text"] = f"{current['text']} {next_seg['text']}"
            else:
                merged.append(current)
                current = next_seg.copy()

        merged.append(current)

        return merged

    def _group_by_chunk(self, segments: List[Dict]) -> Dict[int, List[Dict]]:
        """Group segments by chunk ID."""
        chunks = {}

        for segment in segments:
            chunk_id = segment.get("chunk_id", 0)
            if chunk_id not in chunks:
                chunks[chunk_id] = []
            chunks[chunk_id].append(segment)

        return chunks

    def _is_in_overlap_region(self, segment: Dict, chunk_id: int) -> bool:
        """Check if segment is in overlap region."""
        if chunk_id == 0:
            return False

        prev_chunk_end = chunk_id * 600

        return abs(segment["start"] - (prev_chunk_end - self.overlap_duration)) < self.overlap_duration

    def _is_complete_sentence(self, text: str, language: str) -> bool:
        """Check if text is a complete sentence."""
        text = text.strip()

        sentence_endings = {
            "ko": ["다.", "다!", "다?", "요.", "요!", "요?", "죠.", "습니다.", "ㅂ니다."],
            "en": [".", "!", "?"],
            "ja": ["。", "！", "？", "です。", "ます。", "だ。"],
            "zh": ["。", "！", "？"],
            "es": [".", "!", "?"],
            "fr": [".", "!", "?"],
            "de": [".", "!", "?"],
            "ru": [".", "!", "?"]
        }

        endings = sentence_endings.get(language, [".", "!", "?", "。"])

        return any(text.endswith(ending) for ending in endings)
