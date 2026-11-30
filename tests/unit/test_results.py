"""Tests for result directory initialisation."""

from __future__ import annotations

import json
from pathlib import Path

from dynpsy.config import DynPsyConfig
from dynpsy.results import initialise_run, update_seeds_file
from dynpsy.run_state import RunStatus


def _make_config(
    tmp_path: Path, run_id: str = "r1", experiment: str = "e1", seed: int = 7
) -> DynPsyConfig:
    return DynPsyConfig.from_dict({
        "run": {
            "run_id": run_id,
            "experiment": experiment,
            "seeds": {"global_seed": seed},
            "results": {"base_dir": str(tmp_path / "results")},
        }
    })


class TestInitialiseRun:
    def test_status_is_pending(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        state, _ = initialise_run(cfg, repo_root=tmp_path)
        assert state.current_status() == RunStatus.PENDING

    def test_result_dir_created(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        state, _ = initialise_run(cfg, repo_root=tmp_path)
        assert state.result_dir.exists()

    def test_metadata_json_created(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        state, _ = initialise_run(cfg, repo_root=tmp_path)
        assert (state.result_dir / "metadata.json").exists()

    def test_seeds_json_created(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        state, _ = initialise_run(cfg, repo_root=tmp_path)
        assert (state.result_dir / "seeds.json").exists()

    def test_seeds_json_global_seed(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path, seed=99)
        state, _ = initialise_run(cfg, repo_root=tmp_path)
        data = json.loads((state.result_dir / "seeds.json").read_text())
        assert data["global_seed"] == 99

    def test_checkpoints_dir_created(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        state, _ = initialise_run(cfg, repo_root=tmp_path)
        assert (state.result_dir / "checkpoints").is_dir()

    def test_seed_manager_global_seed(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path, seed=42)
        _, sm = initialise_run(cfg, repo_root=tmp_path)
        assert sm.global_seed == 42

    def test_config_yaml_copied_when_path_given(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text("run:\n  run_id: r1\n", encoding="utf-8")
        state, _ = initialise_run(cfg, config_path=config_file, repo_root=tmp_path)
        assert (state.result_dir / "config.yaml").exists()

    def test_config_yaml_not_required(self, tmp_path: Path) -> None:
        cfg = _make_config(tmp_path)
        state, _ = initialise_run(cfg, config_path=None, repo_root=tmp_path)
        # No error, config.yaml is optional
        assert state.result_dir.exists()


class TestUpdateSeedsFile:
    def test_seeds_file_updated(self, tmp_path: Path) -> None:
        from dynpsy.seeds import SeedManager
        sm = SeedManager(5)
        sm.derive("comp_a")
        update_seeds_file(sm, tmp_path)
        data = json.loads((tmp_path / "seeds.json").read_text())
        assert "comp_a" in data["components"]
