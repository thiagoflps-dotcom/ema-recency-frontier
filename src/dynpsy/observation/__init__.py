"""Observation-layer kernels for the mixed, multichannel architecture of D03/D04.

Implements only the reusable mathematical component for the first channel
type authorized by D04: ordinal-cumulative response with a logistic link
(Ordered Logit), plus a minimal immutable channel specification
(``OrdinalChannelSpec``) that evaluates against it. No concrete clinical
channel, item, or instrument meaning is bound here; estimation, likelihood,
and process noise remain out of scope (D04). ``SYN_OBS_001`` is a synthetic,
non-clinically-calibrated fixture (``dynpsy.observation.fixtures``) — not a
real instrument or clinical channel.
"""

from __future__ import annotations

from dynpsy.observation.channel import (
    OrdinalChannelSpec,
    channel_log_probabilities,
    channel_probabilities,
)
from dynpsy.observation.fixtures import (
    SYN_OBS_001,
    SYN_OBS_002_A,
    SYN_OBS_003_D,
    SYN_OBS_004_V,
    SYN_OBS_005_F,
    SYN_OBS_BATTERY_5D,
)
from dynpsy.observation.likelihood import (
    log_likelihood,
    log_likelihood_contributions,
    observation_log_likelihood,
)
from dynpsy.observation.ordinal_logit import (
    channel_eta,
    ordered_logit_fisher_information,
    ordered_logit_log_probabilities,
    ordered_logit_probabilities,
)
from dynpsy.observation.sampling import sample_ordered_logit, sample_ordered_logit_trajectory
from dynpsy.observation.trajectory import trajectory_channel_probabilities

__all__ = [
    "SYN_OBS_001",
    "SYN_OBS_002_A",
    "SYN_OBS_003_D",
    "SYN_OBS_004_V",
    "SYN_OBS_005_F",
    "SYN_OBS_BATTERY_5D",
    "OrdinalChannelSpec",
    "channel_eta",
    "channel_log_probabilities",
    "channel_probabilities",
    "log_likelihood",
    "log_likelihood_contributions",
    "observation_log_likelihood",
    "ordered_logit_fisher_information",
    "ordered_logit_log_probabilities",
    "ordered_logit_probabilities",
    "sample_ordered_logit",
    "sample_ordered_logit_trajectory",
    "trajectory_channel_probabilities",
]
