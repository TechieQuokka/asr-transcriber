"""Unit tests for segment processing."""

import pytest
from asr_transcriber.processors.segment_processor import (
    SegmentValidator,
    SegmentProcessor,
    SegmentQuality
)


class TestSegmentValidator:
    """Test SegmentValidator."""

    @pytest.fixture
    def validator(self):
        """Create validator instance."""
        return SegmentValidator()

    def test_valid_segment(self, validator):
        """Test validation of valid segment."""
        segment = {
            "start": 0.0,
            "end": 5.0,
            "text": "This is a test."
        }

        result = validator.validate_segment(segment)

        assert result.is_valid
        assert len(result.errors) == 0
        assert result.quality == SegmentQuality.HIGH

    def test_missing_required_field(self, validator):
        """Test validation with missing field."""
        segment = {
            "start": 0.0,
            "end": 5.0
        }

        result = validator.validate_segment(segment)

        assert not result.is_valid
        assert any("Missing required field" in e for e in result.errors)

    def test_invalid_timestamps(self, validator):
        """Test validation with invalid timestamps."""
        segment = {
            "start": 5.0,
            "end": 0.0,
            "text": "Invalid"
        }

        result = validator.validate_segment(segment)

        assert not result.is_valid
        assert any("Invalid timestamps" in e for e in result.errors)

    def test_negative_start_time(self, validator):
        """Test validation with negative start time."""
        segment = {
            "start": -1.0,
            "end": 5.0,
            "text": "Negative"
        }

        result = validator.validate_segment(segment)

        assert not result.is_valid
        assert any("Negative start time" in e for e in result.errors)

    def test_empty_text_warning(self, validator):
        """Test validation with empty text."""
        segment = {
            "start": 0.0,
            "end": 5.0,
            "text": "   "
        }

        result = validator.validate_segment(segment)

        assert result.is_valid
        assert any("Empty text" in w for w in result.warnings)

    def test_high_no_speech_probability(self, validator):
        """Test validation with high no-speech probability."""
        segment = {
            "start": 0.0,
            "end": 5.0,
            "text": "Maybe silence",
            "no_speech_prob": 0.9
        }

        result = validator.validate_segment(segment)

        assert result.is_valid
        assert any("no-speech probability" in w for w in result.warnings)

    def test_validate_segments_ordering(self, validator):
        """Test validation of segment ordering."""
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First"},
            {"start": 1.5, "end": 3.0, "text": "Overlapping"}
        ]

        result = validator.validate_segments(segments)

        assert not result.is_valid
        assert any("Overlapping timestamps" in e for e in result.errors)


class TestSegmentProcessor:
    """Test SegmentProcessor."""

    @pytest.fixture
    def processor(self):
        """Create processor instance."""
        return SegmentProcessor()

    def test_adjust_timestamps(self, processor):
        """Test timestamp adjustment."""
        segments = [
            {"start": 0.0, "end": 1.0, "text": "First"},
            {"start": 1.0, "end": 2.0, "text": "Second"}
        ]

        adjusted = processor.adjust_timestamps(segments, time_offset=10.0, chunk_id=1)

        assert adjusted[0]["start"] == 10.0
        assert adjusted[0]["end"] == 11.0
        assert adjusted[0]["chunk_id"] == 1
        assert adjusted[1]["start"] == 11.0
        assert adjusted[1]["end"] == 12.0

    def test_deduplicate_empty(self, processor):
        """Test deduplication with empty list."""
        result = processor.deduplicate([])
        assert result == []

    def test_deduplicate_no_duplicates(self, processor):
        """Test deduplication with no duplicates."""
        segments = [
            {"start": 0.0, "end": 1.0, "text": "First.", "chunk_id": 0},
            {"start": 1.0, "end": 2.0, "text": "Second.", "chunk_id": 0}
        ]

        result = processor.deduplicate(segments, language="en")

        assert len(result) == 2

    def test_is_complete_sentence_korean(self, processor):
        """Test Korean sentence completion detection."""
        assert processor._is_complete_sentence("이것은 테스트입니다.", "ko")
        assert processor._is_complete_sentence("완료했어요.", "ko")
        assert not processor._is_complete_sentence("이것은 테스트", "ko")

    def test_is_complete_sentence_english(self, processor):
        """Test English sentence completion detection."""
        assert processor._is_complete_sentence("This is a test.", "en")
        assert processor._is_complete_sentence("Really?", "en")
        assert not processor._is_complete_sentence("This is", "en")

    def test_merge_short_segments(self, processor):
        """Test merging of short segments."""
        segments = [
            {"start": 0.0, "end": 0.5, "text": "Short"},
            {"start": 0.6, "end": 1.0, "text": "segment"},
            {"start": 5.0, "end": 10.0, "text": "Long segment"}
        ]

        merged = processor.merge_short_segments(
            segments,
            min_duration=1.0,
            max_gap=0.5
        )

        assert len(merged) == 2
        assert "Short segment" in merged[0]["text"]
