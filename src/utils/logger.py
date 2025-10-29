"""
Logging utilities for the churn prediction pipeline.

Provides structured logging to both console and file.
"""

import logging
from pathlib import Path
from typing import Optional

def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: str = "INFO",
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger with console and optional file handlers.

    Args:
        name: Logger name (usually __name__)
        log_file: Path to log file (optional)
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Format
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    formatter = logging.Formatter(format_string)

    # Console handler (always)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class PipelineLogger:
    """Convenience class for pipeline logging."""

    _loggers = {}

    @classmethod
    def get_logger(cls, module_name: str, log_file: Optional[Path] = None) -> logging.Logger:
        """Get or create a logger for a module."""
        if module_name not in cls._loggers:
            cls._loggers[module_name] = setup_logger(module_name, log_file)
        return cls._loggers[module_name]

    @classmethod
    def info(cls, module_name: str, message: str):
        """Log info message."""
        cls.get_logger(module_name).info(message)

    @classmethod
    def warning(cls, module_name: str, message: str):
        """Log warning message."""
        cls.get_logger(module_name).warning(message)

    @classmethod
    def error(cls, module_name: str, message: str):
        """Log error message."""
        cls.get_logger(module_name).error(message)

    @classmethod
    def debug(cls, module_name: str, message: str):
        """Log debug message."""
        cls.get_logger(module_name).debug(message)
