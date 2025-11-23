"""
Structured logging system with performance tracking.

Provides:
- Hierarchical loggers
- Performance metrics logging
- Structured logging format
- File and console output
"""

import logging
import sys
from typing import Optional
from pathlib import Path
from datetime import datetime

from ..config.settings import LoggingConfig


class PerformanceFilter(logging.Filter):
    """Filter to add performance context to log records."""

    def __init__(self, enable_metrics: bool = True):
        super().__init__()
        self.enable_metrics = enable_metrics

    def filter(self, record: logging.LogRecord) -> bool:
        """Add performance metadata to records."""
        if not hasattr(record, "performance"):
            record.performance = {}
        return True


class StructuredFormatter(logging.Formatter):
    """Enhanced formatter with structured output."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with additional context."""
        base_msg = super().format(record)

        if hasattr(record, "performance") and record.performance:
            perf_items = [f"{k}={v}" for k, v in record.performance.items()]
            perf_str = " | ".join(perf_items)
            return f"{base_msg} | {perf_str}"

        return base_msg


def setup_logging(config: LoggingConfig) -> None:
    """
    Configure logging system.

    Args:
        config: Logging configuration

    Sets up:
    - Root logger with specified level
    - Console handler with structured formatting
    - Optional file handler
    - Performance filter
    """
    root_logger = logging.getLogger("asr_transcriber")
    root_logger.setLevel(getattr(logging, config.level))

    root_logger.handlers.clear()

    formatter = StructuredFormatter(
        fmt=config.format,
        datefmt=config.date_format
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, config.level))
    console_handler.setFormatter(formatter)

    if config.enable_metrics:
        console_handler.addFilter(PerformanceFilter(config.enable_metrics))

    root_logger.addHandler(console_handler)

    if config.log_file:
        log_file_path = Path(config.log_file)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(
            log_file_path,
            encoding="utf-8"
        )
        file_handler.setLevel(getattr(logging, config.level))
        file_handler.setFormatter(formatter)

        if config.enable_metrics:
            file_handler.addFilter(PerformanceFilter(config.enable_metrics))

        root_logger.addHandler(file_handler)

    root_logger.info(
        f"Logging initialized (level={config.level}, "
        f"file={config.log_file}, metrics={config.enable_metrics})"
    )


def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance with hierarchical naming.

    Args:
        name: Logger name (will be prefixed with 'asr_transcriber.')

    Returns:
        Configured logger instance
    """
    full_name = f"asr_transcriber.{name}" if name else "asr_transcriber"
    return logging.getLogger(full_name)


class LoggerAdapter(logging.LoggerAdapter):
    """
    Logger adapter with performance context.

    Allows adding structured context to log messages.
    """

    def process(self, msg, kwargs):
        """Add context to log message."""
        extra = kwargs.get("extra", {})

        if "performance" in extra:
            kwargs["extra"] = {"performance": extra["performance"]}

        return msg, kwargs
