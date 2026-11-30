"""Tests for RunState lifecycle management."""

from __future__ import annotations

from pathlib import Path

import pytest

from dynpsy.exceptions import RunStateError
from dynpsy.run_state import RunState, RunStatus


class TestRunState:
    def test_initial_status_none(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        assert state.current_status() is None

    def test_set_pending_creates_dir(self, tmp_path: Path) -> None:
        d = tmp_path / "exp" / "run_01"
        state = RunState(d)
        state.set_pending()
        assert d.exists()
        assert (d / "status.json").exists()

    def test_pending_status_is_pending(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        assert state.current_status() == RunStatus.PENDING

    def test_running_after_pending(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        state.set_running()
        assert state.current_status() == RunStatus.RUNNING

    def test_completed_after_running(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        state.set_running()
        state.set_completed()
        assert state.current_status() == RunStatus.COMPLETED

    def test_failed_after_running(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        state.set_running()
        state.set_failed(reason="test error")
        assert state.current_status() == RunStatus.FAILED

    def test_failed_after_pending(self, tmp_path: Path) -> None:
        """Failed is allowed from any state (abort at any point)."""
        state = RunState(tmp_path / "run")
        state.set_pending()
        state.set_failed(reason="abort early")
        assert state.current_status() == RunStatus.FAILED

    def test_running_without_pending_raises(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        with pytest.raises(RunStateError):
            state.set_running()

    def test_completed_without_running_raises(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        with pytest.raises(RunStateError):
            state.set_completed()

    def test_overwrite_completed_blocked_by_default(self, tmp_path: Path) -> None:
        d = tmp_path / "run"
        state = RunState(d)
        state.set_pending()
        state.set_running()
        state.set_completed()

        state2 = RunState(d)
        with pytest.raises(RunStateError, match="COMPLETED"):
            state2.set_pending()

    def test_overwrite_completed_allowed_with_flag(self, tmp_path: Path) -> None:
        d = tmp_path / "run"
        state = RunState(d)
        state.set_pending()
        state.set_running()
        state.set_completed()

        state2 = RunState(d, overwrite_completed=True)
        state2.set_pending()
        assert state2.current_status() == RunStatus.PENDING

    def test_is_resumable(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        assert state.is_resumable() is True
        state.set_running()
        assert state.is_resumable() is True
        state.set_completed()
        assert state.is_resumable() is False

    def test_is_completed(self, tmp_path: Path) -> None:
        state = RunState(tmp_path / "run")
        state.set_pending()
        assert state.is_completed() is False
        state.set_running()
        state.set_completed()
        assert state.is_completed() is True

    def test_status_file_is_valid_json(self, tmp_path: Path) -> None:
        import json
        state = RunState(tmp_path / "run")
        state.set_pending()
        data = json.loads((tmp_path / "run" / "status.json").read_text())
        assert data["status"] == "pending"
        assert "updated_utc" in data

    def test_artifacts_stored_in_completed(self, tmp_path: Path) -> None:
        import json
        state = RunState(tmp_path / "run")
        state.set_pending()
        state.set_running()
        state.set_completed(artifacts=["metrics_final.csv"])
        data = json.loads((tmp_path / "run" / "status.json").read_text())
        assert "metrics_final.csv" in data["artifacts"]
