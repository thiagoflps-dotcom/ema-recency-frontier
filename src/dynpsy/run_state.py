"""Run state management (pending → running → completed | failed).

Every run transitions through well-defined states, written atomically to
status.json in the result directory. This enables:
  - Detecting and resuming interrupted runs.
  - Preventing accidental overwrites of completed results.
  - Identifying partial / failed runs for cleanup.

Usage:
    from dynpsy.run_state import RunState, RunStatus

    state = RunState(result_dir=Path("results/exp/run_001"))
    state.set_pending(config={...})
    state.set_running()
    try:
        ...
    except Exception as exc:
        state.set_failed(reason=str(exc))
        raise
    state.set_completed(artifacts=["metrics_final.csv"])
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from dynpsy.exceptions import RunStateError


class RunStatus(StrEnum):
    """Valid run lifecycle states."""

    PENDING = "pending"
    RUNNING = "running"
    FAILED = "failed"
    COMPLETED = "completed"


class RunState:
    """Manages the lifecycle state of a single run.

    Args:
        result_dir: Directory for this run's outputs (will be created if absent).
        overwrite_completed: If False (default), raise RunStateError before
            overwriting a completed run.

    Raises:
        RunStateError: On invalid state transitions or attempted overwrites.
    """

    STATUS_FILE = "status.json"

    def __init__(self, result_dir: Path, overwrite_completed: bool = False) -> None:
        self._dir = result_dir
        self._overwrite_completed = overwrite_completed

    @property
    def result_dir(self) -> Path:
        return self._dir

    @property
    def status_file(self) -> Path:
        return self._dir / self.STATUS_FILE

    def current_status(self) -> RunStatus | None:
        """Return the current status, or None if status.json does not exist."""
        if not self.status_file.exists():
            return None
        data = json.loads(self.status_file.read_text(encoding="utf-8"))
        return RunStatus(data["status"])

    def set_pending(self, config: dict[str, Any] | None = None) -> None:
        """Transition to PENDING and write initial status.json.

        Args:
            config: Serialisable config dict to embed in status for reference.

        Raises:
            RunStateError: If the run is already COMPLETED and overwrite is off.
        """
        self._guard_overwrite()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._write(RunStatus.PENDING, config=config)

    def set_running(self) -> None:
        """Transition to RUNNING."""
        self._require_status(RunStatus.PENDING, "set_running")
        self._write(RunStatus.RUNNING)

    def set_failed(self, reason: str = "") -> None:
        """Transition to FAILED.

        Args:
            reason: Human-readable error message or traceback summary.
        """
        self._write(RunStatus.FAILED, reason=reason)

    def set_completed(self, artifacts: list[str] | None = None) -> None:
        """Transition to COMPLETED.

        Args:
            artifacts: List of output file names produced by the run.
        """
        self._require_status(RunStatus.RUNNING, "set_completed")
        self._write(RunStatus.COMPLETED, artifacts=artifacts or [])

    def is_resumable(self) -> bool:
        """Return True if the run can be resumed (PENDING or RUNNING)."""
        return self.current_status() in (RunStatus.PENDING, RunStatus.RUNNING)

    def is_completed(self) -> bool:
        """Return True if the run finished successfully."""
        return self.current_status() == RunStatus.COMPLETED

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _write(self, status: RunStatus, **extra: Any) -> None:
        payload: dict[str, Any] = {
            "status": status.value,
            "updated_utc": datetime.now(UTC).isoformat(),
        }
        payload.update({k: v for k, v in extra.items() if v is not None})
        self.status_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _require_status(self, expected: RunStatus, operation: str) -> None:
        current = self.current_status()
        if current != expected:
            raise RunStateError(
                f"Cannot call '{operation}': expected status '{expected.value}', "
                f"got '{current.value if current else None}'."
            )

    def _guard_overwrite(self) -> None:
        if not self._overwrite_completed and self.current_status() == RunStatus.COMPLETED:
            raise RunStateError(
                f"Run at '{self._dir}' is already COMPLETED. "
                "Set overwrite_completed=True to allow overwriting."
            )
