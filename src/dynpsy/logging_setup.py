"""Logging infrastructure for dynpsy.

Configures the root 'dynpsy' logger based on a LoggingConfig instance.
All scientific modules must use logging.getLogger(__name__) — never print().

Usage:
    from dynpsy.config import DynPsyConfig
    from dynpsy.logging_setup import configure_logging

    cfg = DynPsyConfig.from_yaml("configs/my_run.yaml")
    configure_logging(cfg.run.logging)
"""

from __future__ import annotations

import logging
from pathlib import Path

from dynpsy.config import LoggingConfig


def configure_logging(config: LoggingConfig, run_id: str = "") -> logging.Logger:
    """Configure the 'dynpsy' logger from a LoggingConfig.

    Args:
        config: Logging configuration (level, file, format).
        run_id: Optional run identifier added to every log record.

    Returns:
        The configured 'dynpsy' root logger.
    """
    logger = logging.getLogger("dynpsy")
    logger.setLevel(config.level)
    for _h in list(logger.handlers):
        _h.close()
    logger.handlers.clear()

    formatter = _build_formatter(config.format, run_id)

    # Console handler — always present
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler — optional
    if config.file is not None:
        file_path = Path(config.file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def _build_formatter(fmt: str, run_id: str) -> logging.Formatter:
    if run_id:
        fmt = fmt.replace("%(message)s", f"[run={run_id}] %(message)s")
    return logging.Formatter(fmt)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'dynpsy' hierarchy.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A logger named 'dynpsy.<name>'.
    """
    if not name.startswith("dynpsy"):
        name = f"dynpsy.{name}"
    return logging.getLogger(name)
