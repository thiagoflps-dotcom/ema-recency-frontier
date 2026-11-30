"""Oracle labels over true latent states (Gate 3).

Deterministic classifiers applied *directly to the true latent states*, used
as reference oracles — not estimators, filters, or observation models. G3-O1
provides the off-track classifier (``classify_offtrack``) and its four frozen
classes (``DET``, ``NRESP``, ``PLAT``, ``FUNC``) with the resulting
supervisory action (``A0``/``A2``/``A3``). All thresholds are synthetic and
configurable (``OffTrackConfig``) and are not clinically validated. This
package is external to the trajectory generator and never modifies the
M2-core.
"""

from __future__ import annotations

from dynpsy.oracle.mbc_rom import (
    MbcRomConfig,
    MbcRomResult,
    RomClass,
    classify_mbc_rom,
)
from dynpsy.oracle.offtrack import (
    ClassDetection,
    OffTrackAction,
    OffTrackClass,
    OffTrackConfig,
    OffTrackResult,
    classify_offtrack,
)
from dynpsy.oracle.synthetic_probe import OffTrackProbe, probe_offtrack

__all__ = [
    "ClassDetection",
    "MbcRomConfig",
    "MbcRomResult",
    "OffTrackAction",
    "OffTrackClass",
    "OffTrackConfig",
    "OffTrackProbe",
    "OffTrackResult",
    "RomClass",
    "classify_mbc_rom",
    "classify_offtrack",
    "probe_offtrack",
]
