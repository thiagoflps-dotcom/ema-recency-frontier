"""Provenance capture for reproducible runs.

Every run must record its full provenance before producing any result.
This module captures: datetime, run_id, git branch/commit/status,
Python version, installed packages, OS, config path, seeds, and the
list of dynpsy module versions.

Usage:
    from dynpsy.provenance import capture_provenance, write_provenance

    prov = capture_provenance(run_id="run_001", config_path="configs/r.yaml")
    write_provenance(prov, result_dir=Path("results/exp/run_001"))
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def capture_provenance(
    run_id: str,
    experiment: str,
    config_path: str | Path | None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Capture full provenance for the current execution environment.

    Args:
        run_id: Unique run identifier.
        experiment: Experiment name.
        config_path: Path to the YAML config file that was loaded, or None.
        repo_root: Root of the git repository. Defaults to CWD.

    Returns:
        A JSON-serialisable dict with all provenance fields.
    """
    now = datetime.now(UTC)
    root = Path(repo_root) if repo_root else Path.cwd()

    git_info = _capture_git(root)

    return {
        "run_id": run_id,
        "experiment": experiment,
        "timestamp_utc": now.isoformat(),
        "config_path": str(config_path) if config_path else None,
        "git": git_info,
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "node": platform.node(),
        },
        "packages": _installed_packages(),
        "dynpsy_version": _dynpsy_version(),
    }


def write_provenance(
    provenance: dict[str, Any],
    result_dir: Path,
) -> None:
    """Write provenance dict to *result_dir*/metadata.json and git_commit.txt.

    Args:
        provenance: Dict returned by capture_provenance().
        result_dir: Directory where provenance files are written.
    """
    result_dir.mkdir(parents=True, exist_ok=True)

    (result_dir / "metadata.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    commit = provenance.get("git", {}).get("commit", "unknown")
    (result_dir / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")

    env_info = {
        "python": provenance.get("python", {}),
        "platform": provenance.get("platform", {}),
        "packages": provenance.get("packages", {}),
    }
    (result_dir / "environment.json").write_text(
        json.dumps(env_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _capture_git(root: Path) -> dict[str, str]:
    """Return git metadata from *root*."""
    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(
                cmd, cwd=root, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unavailable"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status": _run(["git", "status", "--short"]),
        "describe": _run(["git", "describe", "--tags", "--always", "--dirty"]),
    }


def _installed_packages() -> dict[str, str]:
    """Return name -> version for all installed packages."""
    return {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }


def _dynpsy_version() -> str:
    try:
        return importlib.metadata.version("dynpsy")
    except importlib.metadata.PackageNotFoundError:
        return "dev"
