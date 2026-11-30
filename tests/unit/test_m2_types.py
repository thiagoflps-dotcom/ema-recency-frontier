"""Tests for M2-core dimensional constants and labels."""

from __future__ import annotations

from dynpsy.m2.types import (
    CONTEXT_DIM,
    CONTEXT_LABELS,
    INTERVENTION_DIM,
    INTERVENTION_DOMAIN_MAX,
    INTERVENTION_DOMAIN_MIN,
    INTERVENTION_LABELS,
    STATE_DIM,
    STATE_DOMAIN_MAX,
    STATE_DOMAIN_MIN,
    STATE_LABELS,
)


def test_state_dim_is_5() -> None:
    assert STATE_DIM == 5


def test_context_dim_is_3() -> None:
    assert CONTEXT_DIM == 3


def test_intervention_dim_is_3() -> None:
    assert INTERVENTION_DIM == 3


def test_state_labels_match_state_dim() -> None:
    assert len(STATE_LABELS) == STATE_DIM
    assert STATE_LABELS == ("T", "A", "D", "V", "F")


def test_context_labels_match_context_dim() -> None:
    assert len(CONTEXT_LABELS) == CONTEXT_DIM
    assert CONTEXT_LABELS == ("S", "Caff", "Alc")


def test_intervention_labels_match_intervention_dim() -> None:
    assert len(INTERVENTION_LABELS) == INTERVENTION_DIM
    assert INTERVENTION_LABELS == ("u_Psy", "u_Sleep", "u_Pharm")


def test_state_domain_is_unit_interval() -> None:
    assert STATE_DOMAIN_MIN == 0.0
    assert STATE_DOMAIN_MAX == 1.0


def test_intervention_domain_is_unit_interval() -> None:
    assert INTERVENTION_DOMAIN_MIN == 0.0
    assert INTERVENTION_DOMAIN_MAX == 1.0
