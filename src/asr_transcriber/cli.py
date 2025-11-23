"""
Command-line interface for ASR Transcriber.

Provides user-friendly CLI for transcription tasks.
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import Optional

from .config.settings import ASRConfig
from .core.pipeline import ASRPipeline
from .utils.logger import setup_logging
from .exceptions import ASRTranscriberError


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        prog="asr-transcribe",
        description="Production-ready ASR transcription using Faster-Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Basic usage:
    asr-transcribe --input audio.wav --lang ko --output result.json

  With metadata:
    asr-transcribe --input audio.wav --metadata meta.json --lang en

  Custom configuration:
    asr-transcribe --input audio.wav --lang ja --model-size base --device cpu

  Batch processing:
    for file in *.wav; do
        asr-transcribe --input "$file" --lang ko
    done

Supported languages:
  en (English), ko (Korean), ja (Japanese), zh (Chinese),
  es (Spanish), fr (French), de (German), ru (Russian)

Environment variables:
  ASR_MODEL_SIZE      - Model size (default: large-v3)
  ASR_DEVICE          - Device (auto/cuda/cpu, default: auto)
  ASR_COMPUTE_TYPE    - Compute type (float16/int8, default: float16)
  ASR_LOG_LEVEL       - Log level (DEBUG/INFO/WARNING, default: INFO)
        """
    )

    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input audio file path (WAV format, 16kHz mono recommended)"
    )
    required.add_argument(
        "--lang",
        type=str,
        required=True,
        choices=["en", "ko", "ja", "zh", "es", "fr", "de", "ru"],
        help="Language code"
    )

    optional = parser.add_argument_group("optional arguments")
    optional.add_argument(
        "--output",
        type=str,
        help="Output JSON file path (default: <input>_asr_result.json)"
    )
    optional.add_argument(
        "--metadata",
        type=str,
        help="Input metadata JSON file path"
    )

    model = parser.add_argument_group("model configuration")
    model.add_argument(
        "--model-size",
        type=str,
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: from config or env)"
    )
    model.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        help="Processing device (default: auto)"
    )
    model.add_argument(
        "--compute-type",
        type=str,
        choices=["int8", "int8_float16", "int16", "float16", "float32"],
        help="Compute type (default: float16)"
    )

    processing = parser.add_argument_group("processing configuration")
    processing.add_argument(
        "--chunk-size",
        type=int,
        help="Chunk size in seconds (default: 600)"
    )
    processing.add_argument(
        "--overlap",
        type=int,
        help="Overlap size in seconds (default: 30)"
    )
    processing.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Voice Activity Detection"
    )

    output_opts = parser.add_argument_group("output options")
    output_opts.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    output_opts.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress non-error output"
    )

    return parser


def build_config(args: argparse.Namespace) -> ASRConfig:
    """Build configuration from CLI arguments."""
    config = ASRConfig.from_env()

    if args.model_size:
        config = ASRConfig(
            model=type(config.model)(
                model_size=args.model_size,
                device=args.device or config.model.device,
                compute_type=args.compute_type or config.model.compute_type,
                num_workers=config.model.num_workers,
                download_root=config.model.download_root,
                local_files_only=config.model.local_files_only
            ),
            processing=config.processing,
            logging=config.logging,
            supported_languages=config.supported_languages
        )

    if args.device or args.compute_type:
        config = ASRConfig(
            model=type(config.model)(
                model_size=config.model.model_size,
                device=args.device or config.model.device,
                compute_type=args.compute_type or config.model.compute_type,
                num_workers=config.model.num_workers,
                download_root=config.model.download_root,
                local_files_only=config.model.local_files_only
            ),
            processing=config.processing,
            logging=config.logging,
            supported_languages=config.supported_languages
        )

    if args.chunk_size or args.overlap or args.no_vad:
        config = ASRConfig(
            model=config.model,
            processing=type(config.processing)(
                chunk_size_seconds=args.chunk_size or config.processing.chunk_size_seconds,
                overlap_seconds=args.overlap or config.processing.overlap_seconds,
                sample_rate=config.processing.sample_rate,
                channels=config.processing.channels,
                vad_filter=not args.no_vad,
                vad_threshold=config.processing.vad_threshold,
                min_speech_duration_ms=config.processing.min_speech_duration_ms,
                max_speech_duration_s=config.processing.max_speech_duration_s,
                batch_size=config.processing.batch_size
            ),
            logging=config.logging,
            supported_languages=config.supported_languages
        )

    if args.verbose:
        config = ASRConfig(
            model=config.model,
            processing=config.processing,
            logging=type(config.logging)(
                level="DEBUG",
                format=config.logging.format,
                date_format=config.logging.date_format,
                log_file=config.logging.log_file,
                enable_performance_logging=True,
                enable_metrics=True
            ),
            supported_languages=config.supported_languages
        )
    elif args.quiet:
        config = ASRConfig(
            model=config.model,
            processing=config.processing,
            logging=type(config.logging)(
                level="ERROR",
                format=config.logging.format,
                date_format=config.logging.date_format,
                log_file=config.logging.log_file,
                enable_performance_logging=False,
                enable_metrics=False
            ),
            supported_languages=config.supported_languages
        )

    return config


def get_output_path(input_path: str, output_arg: Optional[str]) -> str:
    """Determine output file path."""
    if output_arg:
        return output_arg

    input_file = Path(input_path)
    return str(input_file.parent / f"{input_file.stem}_asr_result.json")


def print_banner():
    """Print application banner."""
    print("=" * 80)
    print("ASR Transcriber v2.0 - Faster-Whisper Transcription Pipeline")
    print("=" * 80)
    print()


def print_summary(result: dict):
    """Print processing summary."""
    print()
    print("=" * 80)
    print("Transcription Completed Successfully")
    print("=" * 80)

    info = result["processing_info"]
    quality = result["quality_assessment"]

    print(f"\nStatistics:")
    print(f"  Audio duration:     {info['audio_duration_seconds']:.2f}s")
    print(f"  Processing time:    {info['processing_time_seconds']:.2f}s")
    print(f"  Speed ratio:        {info['processing_speed_ratio']:.2f}x")
    print(f"  Total segments:     {info['total_segments']}")
    print(f"  Quality level:      {quality['quality_level']}")

    if quality["num_warnings"] > 0:
        print(f"  Warnings:           {quality['num_warnings']}")

    print()
    print("=" * 80)


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    try:
        print_banner()

        config = build_config(args)

        setup_logging(config.logging)

        output_path = get_output_path(args.input, args.output)

        print(f"Input:     {args.input}")
        print(f"Language:  {config.supported_languages[args.lang]}")
        print(f"Model:     {config.model.model_size}")
        print(f"Device:    {config.model.device}")
        print(f"Output:    {output_path}")
        print()

        with ASRPipeline(config) as pipeline:
            result = pipeline.process(
                audio_path=args.input,
                language=args.lang,
                metadata_path=args.metadata,
                output_path=output_path
            )

        print_summary(result)

        return 0

    except ASRTranscriberError as e:
        print(f"\nError: {e}", file=sys.stderr)
        if hasattr(e, "context") and e.context:
            print(f"Context: {e.context}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        return 130

    except Exception as e:
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        logging.exception("Unexpected error during processing")
        return 1


if __name__ == "__main__":
    sys.exit(main())
