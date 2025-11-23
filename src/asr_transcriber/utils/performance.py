"""
Performance monitoring and profiling utilities.

Provides tools for tracking execution time, memory usage,
and throughput metrics.
"""

import time
import logging
from typing import Optional, Dict, Any, Callable
from contextlib import contextmanager
from functools import wraps
from dataclasses import dataclass, field
from collections import defaultdict


logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Performance metrics container."""

    operation: str
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    duration: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def stop(self) -> float:
        """Stop timing and calculate duration."""
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        return self.duration

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "operation": self.operation,
            "duration_seconds": self.duration,
            "start_time": self.start_time,
            "end_time": self.end_time,
            **self.metadata
        }


class PerformanceMonitor:
    """
    Performance monitoring system with aggregation.

    Tracks operation performance and provides statistics.
    """

    def __init__(self):
        self._metrics: Dict[str, list] = defaultdict(list)
        self._current_operation: Optional[PerformanceMetrics] = None

    @contextmanager
    def track(self, operation: str, **metadata):
        """
        Context manager for tracking operation performance.

        Args:
            operation: Operation name
            **metadata: Additional metadata to track

        Yields:
            PerformanceMetrics instance

        Example:
            with monitor.track("transcribe_chunk", chunk_id=1):
                result = transcribe(chunk)
        """
        metrics = PerformanceMetrics(operation=operation, metadata=metadata)

        try:
            yield metrics
        finally:
            duration = metrics.stop()
            self._metrics[operation].append(metrics)

            logger.debug(
                f"Performance: {operation}",
                extra={
                    "performance": {
                        "duration": f"{duration:.3f}s",
                        **metadata
                    }
                }
            )

    def get_stats(self, operation: Optional[str] = None) -> Dict[str, Any]:
        """
        Get performance statistics.

        Args:
            operation: Specific operation to get stats for (None = all)

        Returns:
            Dictionary with performance statistics
        """
        if operation:
            if operation not in self._metrics:
                return {}

            durations = [m.duration for m in self._metrics[operation] if m.duration]
            if not durations:
                return {}

            return {
                "operation": operation,
                "count": len(durations),
                "total_time": sum(durations),
                "avg_time": sum(durations) / len(durations),
                "min_time": min(durations),
                "max_time": max(durations)
            }

        all_stats = {}
        for op in self._metrics:
            all_stats[op] = self.get_stats(op)

        return all_stats

    def reset(self) -> None:
        """Clear all collected metrics."""
        self._metrics.clear()

    def get_total_time(self) -> float:
        """Get total time across all operations."""
        total = 0.0
        for metrics_list in self._metrics.values():
            for metrics in metrics_list:
                if metrics.duration:
                    total += metrics.duration
        return total

    def get_operation_count(self) -> int:
        """Get total number of tracked operations."""
        return sum(len(metrics) for metrics in self._metrics.values())


@contextmanager
def timer(operation: str, logger_instance: Optional[logging.Logger] = None):
    """
    Simple timing context manager.

    Args:
        operation: Operation being timed
        logger_instance: Logger to use (defaults to module logger)

    Example:
        with timer("load_audio"):
            audio = load_audio(path)
    """
    log = logger_instance or logger
    start = time.time()

    try:
        yield
    finally:
        duration = time.time() - start
        log.info(f"{operation} completed in {duration:.3f}s")


def profile(func: Callable) -> Callable:
    """
    Decorator for profiling function execution.

    Args:
        func: Function to profile

    Returns:
        Wrapped function with performance logging

    Example:
        @profile
        def process_chunk(chunk):
            return transcribe(chunk)
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            duration = time.time() - start
            logger.debug(
                f"Function {func.__name__} executed",
                extra={
                    "performance": {
                        "duration": f"{duration:.3f}s",
                        "function": func.__name__
                    }
                }
            )

    return wrapper
