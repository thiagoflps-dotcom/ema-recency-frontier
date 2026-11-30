"""Observability, conditioning, and PBH utilities for the M2-core dynamics matrix.

Pure, typed linear-algebra utilities over an arbitrary candidate dynamics
matrix ``M`` (D12) and observation matrix ``C`` (a synthetic loading pattern,
not the multichannel/multirate observation architecture of D03/D04). Does
not alter ``dynpsy.m2`` in any way: ``M`` here is always supplied by the
caller, exactly as validated M2-core candidate matrices (D20), never
constructed or defaulted here. No estimation, no likelihood, and no clinical
interpretation is introduced by this package — see notebook
``04_observability_conditioning_ordinal_information.ipynb`` for the
interpretive discussion required by CLAUDE.md's epistemological rules.
"""

from __future__ import annotations

from dynpsy.observability.matrix import (
    ObservabilityMetrics,
    observability_matrix,
    observability_metrics,
    pbh_observable,
)

__all__ = [
    "ObservabilityMetrics",
    "observability_matrix",
    "observability_metrics",
    "pbh_observable",
]
