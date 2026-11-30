"""Tests for the SeedManager."""

from __future__ import annotations

import pytest

from dynpsy.exceptions import SeedError
from dynpsy.seeds import SeedManager


class TestSeedManager:
    def test_global_seed_stored(self) -> None:
        sm = SeedManager(42)
        assert sm.global_seed == 42

    def test_negative_seed_raises(self) -> None:
        with pytest.raises(SeedError):
            SeedManager(-1)

    def test_derive_returns_non_negative(self) -> None:
        sm = SeedManager(0)
        seed = sm.derive("component_a")
        assert seed >= 0

    def test_derive_deterministic(self) -> None:
        sm1 = SeedManager(123)
        sm2 = SeedManager(123)
        assert sm1.derive("noise") == sm2.derive("noise")

    def test_derive_different_global_seeds(self) -> None:
        sm1 = SeedManager(1)
        sm2 = SeedManager(2)
        # Very unlikely to collide
        assert sm1.derive("noise") != sm2.derive("noise")

    def test_derive_different_components(self) -> None:
        sm = SeedManager(42)
        s1 = sm.derive("component_a")
        s2 = sm.derive("component_b")
        assert s1 != s2

    def test_duplicate_registration_raises(self) -> None:
        sm = SeedManager(42)
        sm.derive("comp")
        with pytest.raises(SeedError, match="already registered"):
            sm.derive("comp")

    def test_empty_component_name_raises(self) -> None:
        sm = SeedManager(42)
        with pytest.raises(SeedError):
            sm.derive("")

    def test_rng_is_reproducible(self) -> None:
        sm1 = SeedManager(7)
        sm2 = SeedManager(7)
        rng1 = sm1.rng("test")
        rng2 = sm2.rng("test")
        values1 = [rng1.random() for _ in range(10)]
        values2 = [rng2.random() for _ in range(10)]
        assert values1 == values2

    def test_rng_different_seeds_different_values(self) -> None:
        sm1 = SeedManager(1)
        sm2 = SeedManager(2)
        rng1 = sm1.rng("test")
        rng2 = sm2.rng("test")
        values1 = [rng1.random() for _ in range(10)]
        values2 = [rng2.random() for _ in range(10)]
        assert values1 != values2

    def test_to_dict_structure(self) -> None:
        sm = SeedManager(99)
        sm.derive("c1")
        sm.derive("c2")
        d = sm.to_dict()
        assert d["global_seed"] == 99
        assert "c1" in d["components"]
        assert "c2" in d["components"]

    def test_to_dict_empty_components(self) -> None:
        sm = SeedManager(0)
        d = sm.to_dict()
        assert d["components"] == {}

    def test_order_independence(self) -> None:
        """Seed derived for a component does not depend on which other components were derived."""
        sm1 = SeedManager(42)
        sm2 = SeedManager(42)
        sm2.derive("other_first")
        s1 = sm1.derive("target")
        s2 = sm2.derive("target")
        assert s1 == s2
