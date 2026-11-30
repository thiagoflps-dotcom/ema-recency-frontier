"""Result directory management and run initialisation.

Creates the canonical result directory structure for every run and
writes the initial provenance, seeds, and config files before any
computation begins.

Result directory layout (per HANDOFF §13):
    results/<experiment>/<run_id>/
    ├── config.yaml          copy of the run config
    ├── metadata.json        full provenance (git, python, packages, platform)
    ├── git_commit.txt       short commit hash
    ├── environment.json     python + platform + packages
    ├── seeds.json           global seed + all component sub-seeds
    ├── status.json          run lifecycle state
    ├── execution.log        log file (optional, per LoggingConfig.file)
    └── checkpoints/         partial outputs for resumption

Usage:
    from dynpsy.results import initialise_run

    state, seed_manager = initialise_run(config, config_path="configs/r.yaml")
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from dynpsy.config import DynPsyConfig
from dynpsy.provenance import capture_provenance, write_provenance
from dynpsy.run_state import RunState
from dynpsy.seeds import SeedManager


def initialise_run(
    config: DynPsyConfig,
    config_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> tuple[RunState, SeedManager]:
    """Initialise the result directory for a new run.

    Steps:
      1. Set run status to PENDING.
      2. Write a copy of the YAML config (if path is given).
      3. Capture and write provenance to metadata.json, git_commit.txt, environment.json.
      4. Create seeds.json with global seed.
      5. Create checkpoints/ subdirectory.

    After calling this function, set status to RUNNING before starting computation.

    Args:
        config: Validated DynPsyConfig instance.
        config_path: Path to the YAML config file (for copying into result dir).
        repo_root: Git repository root. Defaults to CWD.

    Returns:
        A tuple (RunState, SeedManager) ready for use.
    """
    result_dir = config.result_dir
    state = RunState(result_dir)
    state.set_pending()

    # Write copy of config
    if config_path is not None:
        src = Path(config_path)
        if src.exists():
            shutil.copy2(src, result_dir / "config.yaml")

    # Write provenance
    provenance = capture_provenance(
        run_id=config.run.run_id,
        experiment=config.run.experiment,
        config_path=config_path,
        repo_root=repo_root,
    )
    write_provenance(provenance, result_dir)

    # Write initial seeds.json (only global seed at this point)
    seed_manager = SeedManager(config.run.seeds.global_seed)
    _write_seeds(seed_manager, result_dir)

    # Create checkpoint subdirectory
    (result_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    return state, seed_manager


def update_seeds_file(seed_manager: SeedManager, result_dir: Path) -> None:
    """Overwrite seeds.json with the current state of all registered seeds.

    Call after registering new component seeds to keep seeds.json in sync.

    Args:
        seed_manager: The run's SeedManager (may have new entries since last write).
        result_dir: The run's result directory.
    """
    _write_seeds(seed_manager, result_dir)


def write_run_config(config_dict: dict[str, Any], result_dir: Path) -> None:
    """Write a serialisable config dict as config.yaml in result_dir.

    Args:
        config_dict: Config content to write.
        result_dir: Target directory.
    """
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "config.yaml").write_text(
        yaml.dump(config_dict, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _write_seeds(seed_manager: SeedManager, result_dir: Path) -> None:
    (result_dir / "seeds.json").write_text(
        json.dumps(seed_manager.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
