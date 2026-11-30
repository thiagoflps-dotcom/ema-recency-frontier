"""Recovery experiments over the SYN-001/SYN_OBS_001 synthetic fixtures (Gate 2).

Contains E1 (recovery of ``T_0`` alone, with known dynamics) and E2 (joint
recovery of the ordinal channel's loading ``a_T`` and thresholds, given known
states). Both experiments are purely technical/synthetic exercises over
already-registered fixtures (``docs/candidate_matrices/SYN-001.md``, D20;
``SYN_OBS_001``, D04) — they do not estimate ``M``, ``B``, or ``E``, do not
claim clinical validity, and introduce no process noise or state filtering.
"""

from __future__ import annotations
