"""Synthetic, non-clinically-calibrated ``OrdinalChannelSpec`` fixtures (D03, D04).

Fixtures registered here name no real instrument, item, or clinical
population, and their thresholds are not clinical cutoffs — D04 explicitly
defers any concrete channel binding. Each fixture is a plain
``OrdinalChannelSpec`` instance; no new mathematics or validation is
introduced by this module.

``SYN_OBS_001`` is the original single-channel fixture (loading on ``T``
only) and is left byte-for-byte unchanged. ``SYN_OBS_BATTERY_5D`` adds one
sibling channel per remaining canonical domain (``A``, ``D``, ``V``, ``F``)
so that a battery covering all of ``[T, A, D, V, F]`` is available to
experiments that need per-domain observational coverage. Every sibling
reuses the *identical* structure already exercised in the Gate 3 ordinal
bridge and coverage checks — 5 categories, a single loading of ``4.0`` on
its own domain, ``b = 0``, thresholds ``(0.5, 1.5, 2.5, 3.5)`` — so no new
observational design parameter is invented here. All remain explicitly
``clinically_calibrated=False``.
"""

from __future__ import annotations

from dynpsy.observation.channel import OrdinalChannelSpec

SYN_OBS_001 = OrdinalChannelSpec(
    channel_id="SYN-OBS-001",
    name="Worry",
    num_categories=5,
    a=(4.0, 0.0, 0.0, 0.0, 0.0),
    b=(0.0, 0.0, 0.0),
    thresholds=(0.5, 1.5, 2.5, 3.5),
    clinically_calibrated=False,
)

# Shared structural parameters of the battery (identical to SYN_OBS_001).
_BATTERY_LOADING = 4.0
_BATTERY_THRESHOLDS = (0.5, 1.5, 2.5, 3.5)
_BATTERY_NUM_CATEGORIES = 5


def _battery_channel(channel_id: str, name: str, domain_index: int) -> OrdinalChannelSpec:
    """Build one battery channel loading only on ``domain_index`` (canonical order)."""
    loadings = [0.0, 0.0, 0.0, 0.0, 0.0]
    loadings[domain_index] = _BATTERY_LOADING
    return OrdinalChannelSpec(
        channel_id=channel_id,
        name=name,
        num_categories=_BATTERY_NUM_CATEGORIES,
        a=tuple(loadings),
        b=(0.0, 0.0, 0.0),
        thresholds=_BATTERY_THRESHOLDS,
        clinically_calibrated=False,
    )


SYN_OBS_002_A = _battery_channel("SYN-OBS-002", "Anxiety-indicator", 1)
SYN_OBS_003_D = _battery_channel("SYN-OBS-003", "Sleep-indicator", 2)
SYN_OBS_004_V = _battery_channel("SYN-OBS-004", "Avoidance-indicator", 3)
SYN_OBS_005_F = _battery_channel("SYN-OBS-005", "Functioning-indicator", 4)

# One channel per canonical domain, in the canonical order [T, A, D, V, F].
SYN_OBS_BATTERY_5D: tuple[OrdinalChannelSpec, ...] = (
    SYN_OBS_001,
    SYN_OBS_002_A,
    SYN_OBS_003_D,
    SYN_OBS_004_V,
    SYN_OBS_005_F,
)
