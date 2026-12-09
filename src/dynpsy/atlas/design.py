"""Frozen design of the openESM atlas: eligibility, groups, primary items, reserve draw.

Everything here is decided from catalog metadata only (openESM ``datasets.json``,
sha256 ``CATALOG_SHA256``). No outcome data were downloaded or inspected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CATALOG_SHA256 = "ac01df51b778d897b25d8c33311b73cb2a537656b4695559ce65f7c73446324c"
RESERVE_SEED = 20261205
RESERVE_FRACTION = 1.0 / 3.0

#: Datasets already analysed in this programme (excluded from the atlas).
BURNED: dict[str, str] = {
    "0039": "H1 pilot (Kuczynski)",
    "0006": "H1 replication, counterfactuals, H2 exploration (Rowland)",
    "0060": "H1 replication (Beck)",
    "0024": "H2 confirmatory (Hasselhorn)",
    "0033": "prereg v1.2.2 stage 1 (Fisher)",
    "0010": "prereg v1.2.2 stage 2 (Geschwind)",
}


@dataclass(frozen=True)
class AtlasDataset:
    """One eligible dataset with its a priori primary item and independence group."""

    dataset_id: str
    group: str
    primary_item: str
    domain: str  # "sad/depressed" or "anxious"
    n_categories: int
    stratum: str  # "low" (<=4 prompts/day) or "high" (>=5 prompts/day)
    flags: str = ""


# Primary-item rule (fixed before any data): momentary or since-last-prompt general
# sad/down/depressed item asked at every prompt; if absent, general anxious/nervous item.
# Exclusions: context-specific items (after interaction, about a condition), bipolar
# composites, recall windows much longer than the sampling interval, unclear coding.
ATLAS: tuple[AtlasDataset, ...] = (
    AtlasDataset("0001", "fried", "nervous", "anxious", 5, "low", "no sad item"),
    AtlasDataset("0003", "hawks", "depressed", "sad/depressed", 5, "low",
                 "frequency wording since last survey"),
    AtlasDataset("0004", "dartmouth", "anxious", "anxious", 5, "low",
                 "1/day irregular; sad item conditional"),
    AtlasDataset("0005", "dartmouth", "depressed", "sad/depressed", 4, "low",
                 "3/week; schizophrenia sample"),
    AtlasDataset("0008", "westhoff", "depressed", "sad/depressed", 101, "high"),
    AtlasDataset("0011", "kuppens", "sad", "sad/depressed", 100, "high"),
    AtlasDataset("0012", "kuppens", "sad", "sad/depressed", 101, "high"),
    AtlasDataset("0031", "kuppens", "sad", "sad/depressed", 101, "high"),
    AtlasDataset("0032", "kuppens", "sad", "sad/depressed", 101, "high",
                 "coauthor Lischetzke shared with burned 0024"),
    AtlasDataset("0037", "fisher", "down", "sad/depressed", 101, "low",
                 "lab of burned 0033"),
    AtlasDataset("0042", "mostajabi", "sad", "sad/depressed", 101, "high"),
    AtlasDataset("0043", "mostajabi", "sad", "sad/depressed", 101, "high"),
    AtlasDataset("0044", "mostajabi", "sad", "sad/depressed", 101, "high",
                 "schedule unclear"),
    AtlasDataset("0045", "kullar", "sad", "sad/depressed", 7, "high",
                 "wording unclear"),
    AtlasDataset("0052", "marian", "depressed", "sad/depressed", 4, "low",
                 "PHQ-type frequency wording"),
    AtlasDataset("0053", "stevens", "depressed", "sad/depressed", 101, "high",
                 "wording not fully clear"),
    AtlasDataset("0055", "lydonstaley", "sad", "sad/depressed", 100, "high"),
    AtlasDataset("0058", "gainey", "sad", "sad/depressed", 5, "high",
                 "wording 'recently'"),
    AtlasDataset("0059", "blanke", "nervous", "anxious", 7, "high"),
    AtlasDataset("0062", "neubauer", "sad", "sad/depressed", 7, "high"),
    AtlasDataset("0063", "vanwoerkom", "down", "sad/depressed", 7, "high"),
    AtlasDataset("0071", "muenster", "sad", "sad/depressed", 6, "high",
                 "same group as 0056/0057 (excluded: context-specific items)"),
)


def file_sha256(path: Path) -> str:
    """Return the hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def groups_by_stratum(atlas: tuple[AtlasDataset, ...] = ATLAS) -> dict[str, list[str]]:
    """Map each stratum to its sorted list of independence groups.

    Raises ValueError if a group spans two strata.
    """
    seen: dict[str, str] = {}
    for ds in atlas:
        if seen.setdefault(ds.group, ds.stratum) != ds.stratum:
            raise ValueError(f"group {ds.group} spans strata")
    out: dict[str, list[str]] = {}
    for g, s in seen.items():
        out.setdefault(s, []).append(g)
    return {s: sorted(v) for s, v in sorted(out.items())}


def draw_reserve(
    seed: int = RESERVE_SEED, fraction: float = RESERVE_FRACTION,
    atlas: tuple[AtlasDataset, ...] = ATLAS,
) -> dict[str, list[str]]:
    """Draw reserved (untouched) groups per stratum, round(fraction * n_groups) each."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {}
    for stratum, groups in groups_by_stratum(atlas).items():
        k = int(round(fraction * len(groups)))
        out[stratum] = sorted(rng.choice(groups, size=k, replace=False).tolist())
    return out


def build_design(catalog_path: Path | None = None) -> dict[str, object]:
    """Assemble the frozen design record; verifies the catalog hash when given."""
    if catalog_path is not None and file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("catalog sha256 mismatch")
    if any(ds.dataset_id in BURNED for ds in ATLAS):
        raise ValueError("burned dataset in atlas")
    reserve = draw_reserve()
    reserved_groups = {g for gs in reserve.values() for g in gs}
    return {
        "catalog_sha256": CATALOG_SHA256,
        "seed": RESERVE_SEED,
        "fraction": RESERVE_FRACTION,
        "burned": BURNED,
        "groups_by_stratum": groups_by_stratum(),
        "reserve_groups": reserve,
        "datasets": [
            {**asdict(ds), "split": "reserve" if ds.group in reserved_groups else "development"}
            for ds in ATLAS
        ],
    }


if __name__ == "__main__":  # pragma: no cover
    import sys

    cat = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    rec = build_design(cat)
    Path("reports/atlas/design_v1.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec["reserve_groups"]))
