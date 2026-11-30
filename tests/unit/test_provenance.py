"""Tests for provenance capture and writing."""

from __future__ import annotations

import json
from pathlib import Path

from dynpsy.provenance import capture_provenance, write_provenance


class TestCaptureProvenance:
    def test_required_keys_present(self, tmp_path: Path) -> None:
        prov = capture_provenance(
            run_id="prov_run",
            experiment="prov_exp",
            config_path="configs/test.yaml",
            repo_root=tmp_path,
        )
        required_keys = (
            "run_id", "experiment", "timestamp_utc", "config_path",
            "git", "python", "platform", "packages", "dynpsy_version",
        )
        for key in required_keys:
            assert key in prov, f"Missing key: {key}"

    def test_run_id_stored(self, tmp_path: Path) -> None:
        prov = capture_provenance("my_run", "my_exp", None, repo_root=tmp_path)
        assert prov["run_id"] == "my_run"

    def test_experiment_stored(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "my_experiment", None, repo_root=tmp_path)
        assert prov["experiment"] == "my_experiment"

    def test_config_path_stored(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", "configs/run.yaml", repo_root=tmp_path)
        assert prov["config_path"] == "configs/run.yaml"

    def test_config_path_none(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        assert prov["config_path"] is None

    def test_timestamp_is_utc_iso(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        ts = prov["timestamp_utc"]
        assert "+00:00" in ts or "Z" in ts or "UTC" in ts

    def test_python_info_present(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        assert "version" in prov["python"]
        assert "executable" in prov["python"]

    def test_platform_info_present(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        for key in ("system", "release", "machine"):
            assert key in prov["platform"]

    def test_packages_is_dict(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        assert isinstance(prov["packages"], dict)

    def test_git_keys_present(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        for key in ("commit", "branch", "status"):
            assert key in prov["git"]


class TestWriteProvenance:
    def test_metadata_json_created(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        write_provenance(prov, tmp_path)
        assert (tmp_path / "metadata.json").exists()

    def test_git_commit_txt_created(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        write_provenance(prov, tmp_path)
        assert (tmp_path / "git_commit.txt").exists()

    def test_environment_json_created(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        write_provenance(prov, tmp_path)
        assert (tmp_path / "environment.json").exists()

    def test_metadata_json_is_valid(self, tmp_path: Path) -> None:
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        write_provenance(prov, tmp_path)
        data = json.loads((tmp_path / "metadata.json").read_text())
        assert data["run_id"] == "r"

    def test_creates_result_dir_if_absent(self, tmp_path: Path) -> None:
        d = tmp_path / "new" / "dir"
        prov = capture_provenance("r", "e", None, repo_root=tmp_path)
        write_provenance(prov, d)
        assert (d / "metadata.json").exists()
