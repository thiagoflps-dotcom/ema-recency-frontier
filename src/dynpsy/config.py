"""Configuration loading and validation for dynpsy.

All configuration is loaded from YAML files and validated with Pydantic.
Missing required fields raise ConfigurationError immediately on load.
Fields that depend on OPEN decisions raise OpenDecisionError if accessed.

Scientific configuration (state dimensions, matrices, noise) is intentionally
absent from this module. It belongs to M2+ and requires decisions D01–D13.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from dynpsy.exceptions import ConfigurationError, OpenDecisionError

# ---------------------------------------------------------------------------
# Infrastructure configuration models
# ---------------------------------------------------------------------------


class LoggingConfig(BaseModel):
    """Logging infrastructure settings."""

    level: str = "INFO"
    file: Path | None = None
    format: str = "%(asctime)s %(name)s %(levelname)s %(message)s"

    @field_validator("level")
    @classmethod
    def _valid_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed:
            raise ValueError(f"log level must be one of {allowed}, got '{v}'")
        return v.upper()


class ResultsConfig(BaseModel):
    """Results directory settings."""

    base_dir: Path = Path("results")


class SeedsConfig(BaseModel):
    """Explicit seed control.

    global_seed is required — no default is provided because every run must
    declare its seed explicitly for reproducibility.
    """

    global_seed: int = Field(..., description="Master RNG seed for the run. Required.")

    @field_validator("global_seed")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"global_seed must be >= 0, got {v}")
        return v


class RunConfig(BaseModel):
    """Top-level run identification and infrastructure settings."""

    run_id: str = Field(..., description="Unique identifier for this run.")
    experiment: str = Field(..., description="Experiment name (matches configs/experiments/).")
    description: str = ""
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    results: ResultsConfig = Field(default_factory=ResultsConfig)
    seeds: SeedsConfig

    @field_validator("run_id")
    @classmethod
    def _valid_run_id(cls, v: str) -> str:
        if not re.match(r"^[a-zA-Z0-9_\-]+$", v):
            raise ValueError(
                f"run_id must contain only alphanumeric characters, hyphens, or underscores. "
                f"Got: '{v}'"
            )
        return v

    @field_validator("experiment")
    @classmethod
    def _valid_experiment(cls, v: str) -> str:
        if not re.match(r"^[a-zA-Z0-9_\-]+$", v):
            raise ValueError(
                f"experiment must contain only alphanumeric characters, hyphens, or underscores. "
                f"Got: '{v}'"
            )
        return v


# ---------------------------------------------------------------------------
# Scientific configuration placeholder (marker only)
# ---------------------------------------------------------------------------


class ScientificConfig(BaseModel):
    """Placeholder for scientific configuration — not usable in M1.

    This class is intentionally empty. All scientific parameters require
    decisions D01–D13 (see docs/decisions.md). The guard logic is in
    DynPsyConfig._check_scientific to allow clean error propagation.
    """

    model_config = {"extra": "forbid"}


# ---------------------------------------------------------------------------
# Root configuration
# ---------------------------------------------------------------------------


class DynPsyConfig(BaseModel):
    """Root configuration for a dynpsy run.

    Required top-level keys:
      - run: RunConfig (always required)

    Optional:
      - scientific: must be absent or empty in M1; any content raises OpenDecisionError.
    """

    model_config = {"extra": "forbid"}

    run: RunConfig
    scientific: ScientificConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _check_scientific(cls, data: Any) -> Any:
        """Block any non-empty scientific section in M1."""
        if isinstance(data, dict):
            sci = data.get("scientific")
            if sci:  # non-empty, non-None, non-{}
                raise OpenDecisionError(
                    "D01–D13",
                    "Scientific configuration requires decisions D01–D13 to be resolved. "
                    "No scientific parameters can be set until M2 is authorized.",
                )
            # Normalise: remove scientific key if empty/None
            if "scientific" in data and not data["scientific"]:
                data = {k: v for k, v in data.items() if k != "scientific"}
        return data

    @property
    def result_dir(self) -> Path:
        """Absolute path to this run's result directory."""
        return self.run.results.base_dir / self.run.experiment / self.run.run_id

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> DynPsyConfig:
        """Load and validate configuration from a YAML file.

        Raises:
            ConfigurationError: If the file does not exist, is not valid YAML,
                or fails Pydantic validation.
            OpenDecisionError: If the 'scientific' section is non-empty.
        """
        from dynpsy.exceptions import DynPsyError

        p = Path(path)
        if not p.exists():
            raise ConfigurationError(f"Configuration file not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {p}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigurationError(
                f"Configuration file must contain a YAML mapping at the top level. Got: {type(raw)}"
            )
        try:
            return cls.model_validate(raw)
        except DynPsyError:
            raise
        except Exception as exc:
            raise ConfigurationError(f"Configuration validation failed for {p}: {exc}") from exc

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynPsyConfig:
        """Load and validate configuration from a dict (useful in tests).

        Raises:
            ConfigurationError: If Pydantic validation fails.
            OpenDecisionError: If the 'scientific' section is non-empty.
        """
        from dynpsy.exceptions import DynPsyError

        try:
            return cls.model_validate(data)
        except DynPsyError:
            raise
        except Exception as exc:
            raise ConfigurationError(f"Configuration validation failed: {exc}") from exc
