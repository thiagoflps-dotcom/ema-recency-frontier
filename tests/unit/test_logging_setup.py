"""Tests for logging infrastructure."""

from __future__ import annotations

import logging
from pathlib import Path

from dynpsy.config import LoggingConfig
from dynpsy.logging_setup import configure_logging, get_logger


class TestConfigureLogging:
    def teardown_method(self) -> None:
        # Close and clear handlers to avoid ResourceWarnings and interference
        logger = logging.getLogger("dynpsy")
        for handler in list(logger.handlers):
            handler.close()
        logger.handlers.clear()

    def test_returns_logger(self) -> None:
        cfg = LoggingConfig(level="WARNING")
        logger = configure_logging(cfg)
        assert isinstance(logger, logging.Logger)

    def test_level_set_correctly(self) -> None:
        cfg = LoggingConfig(level="DEBUG")
        logger = configure_logging(cfg)
        assert logger.level == logging.DEBUG

    def test_console_handler_added(self) -> None:
        cfg = LoggingConfig()
        logger = configure_logging(cfg)
        stream_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
        assert len(stream_handlers) >= 1

    def test_file_handler_added_when_configured(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        cfg = LoggingConfig(file=log_file)
        logger = configure_logging(cfg)
        file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 1

    def test_log_file_created(self, tmp_path: Path) -> None:
        log_file = tmp_path / "subdir" / "run.log"
        cfg = LoggingConfig(file=log_file)
        configure_logging(cfg)
        assert log_file.parent.exists()

    def test_no_propagation(self) -> None:
        cfg = LoggingConfig()
        logger = configure_logging(cfg)
        assert logger.propagate is False

    def test_run_id_in_format(self) -> None:
        cfg = LoggingConfig()
        logger = configure_logging(cfg, run_id="test_run_42")
        handler = logger.handlers[0]
        assert handler.formatter is not None
        fmt = handler.formatter._fmt
        assert fmt is not None
        assert "test_run_42" in fmt

    def test_reconfigure_clears_old_handlers(self) -> None:
        cfg = LoggingConfig()
        configure_logging(cfg)
        configure_logging(cfg)
        logger = logging.getLogger("dynpsy")
        assert len(logger.handlers) == 1


class TestGetLogger:
    def test_already_prefixed_name_not_doubled(self) -> None:
        logger = get_logger("dynpsy.config")
        assert logger.name == "dynpsy.config"  # prefix not doubled

    def test_non_dynpsy_prefixed_name_gets_prefix(self) -> None:
        logger = get_logger("mymodule")
        assert logger.name.startswith("dynpsy.")
