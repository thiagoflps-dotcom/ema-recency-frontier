"""Tests for configuration loading and validation."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dynpsy.config import DynPsyConfig, LoggingConfig, RunConfig, SeedsConfig
from dynpsy.exceptions import ConfigurationError, OpenDecisionError

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_config_dict(
    run_id: str = "test_run",
    experiment: str = "test_exp",
    global_seed: int = 0,
) -> dict[str, Any]:
    return {
        "run": {
            "run_id": run_id,
            "experiment": experiment,
            "seeds": {"global_seed": global_seed},
        }
    }


# ---------------------------------------------------------------------------
# SeedsConfig
# ---------------------------------------------------------------------------

class TestSeedsConfig:
    def test_valid_seed(self) -> None:
        s = SeedsConfig(global_seed=42)
        assert s.global_seed == 42

    def test_zero_seed_valid(self) -> None:
        s = SeedsConfig(global_seed=0)
        assert s.global_seed == 0

    def test_negative_seed_raises(self) -> None:
        with pytest.raises(ValidationError):
            SeedsConfig(global_seed=-1)

    def test_missing_seed_raises(self) -> None:
        with pytest.raises(ValidationError):
            SeedsConfig()  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# LoggingConfig
# ---------------------------------------------------------------------------

class TestLoggingConfig:
    def test_defaults(self) -> None:
        cfg = LoggingConfig()
        assert cfg.level == "INFO"
        assert cfg.file is None

    def test_valid_levels(self) -> None:
        for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            cfg = LoggingConfig(level=level)
            assert cfg.level == level

    def test_lowercase_level_normalised(self) -> None:
        cfg = LoggingConfig(level="debug")
        assert cfg.level == "DEBUG"

    def test_invalid_level_raises(self) -> None:
        with pytest.raises(ValidationError):
            LoggingConfig(level="VERBOSE")


# ---------------------------------------------------------------------------
# RunConfig
# ---------------------------------------------------------------------------

class TestRunConfig:
    def test_valid_run_id(self) -> None:
        cfg = RunConfig(
            run_id="abc-123_X",
            experiment="exp_01",
            seeds=SeedsConfig(global_seed=1),
        )
        assert cfg.run_id == "abc-123_X"

    def test_invalid_run_id_raises(self) -> None:
        with pytest.raises(ValidationError):
            RunConfig(
                run_id="has space",
                experiment="exp",
                seeds=SeedsConfig(global_seed=0),
            )

    def test_invalid_experiment_raises(self) -> None:
        with pytest.raises(ValidationError):
            RunConfig(
                run_id="run",
                experiment="has/slash",
                seeds=SeedsConfig(global_seed=0),
            )

    def test_missing_run_id_raises(self) -> None:
        with pytest.raises(ValidationError):
            RunConfig(  # type: ignore[call-arg]
                experiment="exp",
                seeds=SeedsConfig(global_seed=0),
            )

    def test_missing_seeds_raises(self) -> None:
        with pytest.raises(ValidationError):
            RunConfig(run_id="r", experiment="e")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# DynPsyConfig — from_dict
# ---------------------------------------------------------------------------

class TestDynPsyConfigFromDict:
    def test_minimal_valid_config(self) -> None:
        cfg = DynPsyConfig.from_dict(_minimal_config_dict())
        assert cfg.run.run_id == "test_run"
        assert cfg.run.experiment == "test_exp"
        assert cfg.run.seeds.global_seed == 0

    def test_scientific_section_absent_is_ok(self) -> None:
        cfg = DynPsyConfig.from_dict(_minimal_config_dict())
        assert cfg.scientific is None

    def test_scientific_section_empty_is_ok(self) -> None:
        data = _minimal_config_dict()
        data["scientific"] = {}
        cfg = DynPsyConfig.from_dict(data)
        assert cfg.scientific is None

    def test_scientific_section_with_content_raises(self) -> None:
        data = _minimal_config_dict()
        data["scientific"] = {"state_dim": 5}
        with pytest.raises(OpenDecisionError):
            DynPsyConfig.from_dict(data)

    def test_extra_top_level_keys_raises(self) -> None:
        data = _minimal_config_dict()
        data["unknown_key"] = "value"
        with pytest.raises(ConfigurationError):
            DynPsyConfig.from_dict(data)

    def test_missing_run_raises(self) -> None:
        with pytest.raises(ConfigurationError):
            DynPsyConfig.from_dict({})

    def test_result_dir_property(self) -> None:
        cfg = DynPsyConfig.from_dict(_minimal_config_dict(run_id="r1", experiment="e1"))
        expected = Path("results") / "e1" / "r1"
        assert cfg.result_dir == expected

    def test_result_dir_custom_base(self) -> None:
        data = _minimal_config_dict(run_id="r", experiment="e")
        data["run"]["results"] = {"base_dir": "my_results"}
        cfg = DynPsyConfig.from_dict(data)
        assert cfg.result_dir == Path("my_results") / "e" / "r"


# ---------------------------------------------------------------------------
# DynPsyConfig — from_yaml
# ---------------------------------------------------------------------------

class TestDynPsyConfigFromYaml:
    def test_valid_yaml_file(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            run:
              run_id: yaml_run
              experiment: yaml_exp
              seeds:
                global_seed: 99
        """)
        f = tmp_path / "config.yaml"
        f.write_text(content, encoding="utf-8")
        cfg = DynPsyConfig.from_yaml(f)
        assert cfg.run.run_id == "yaml_run"
        assert cfg.run.seeds.global_seed == 99

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="not found"):
            DynPsyConfig.from_yaml(tmp_path / "nonexistent.yaml")

    def test_invalid_yaml_raises(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.yaml"
        f.write_text("run: [unclosed", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            DynPsyConfig.from_yaml(f)

    def test_non_mapping_yaml_raises(self, tmp_path: Path) -> None:
        f = tmp_path / "list.yaml"
        f.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="mapping"):
            DynPsyConfig.from_yaml(f)
