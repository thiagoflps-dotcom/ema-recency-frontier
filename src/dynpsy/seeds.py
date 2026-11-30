"""Explicit seed management for reproducible runs.

Every stochastic operation must register a named sub-seed derived deterministically
from the run's global seed. This guarantees that:
  1. All seeds are recorded in seeds.json before any stochastic operation.
  2. Adding or reordering components does not silently alter other seeds.
  3. Seeds can be replayed independently for debugging.

Usage:
    from dynpsy.seeds import SeedManager

    manager = SeedManager(global_seed=42)
    rng_process_noise = manager.rng("process_noise")
    rng_obs = manager.rng("observation_noise")
    seeds_dict = manager.to_dict()  # for seeds.json
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from dynpsy.exceptions import SeedError


class SeedManager:
    """Derives and tracks named sub-seeds from a single global seed.

    Sub-seeds are derived deterministically via SHA-256 over the string
    ``"<global_seed>:<component_name>"`` to ensure independence from
    insertion order while remaining reproducible.

    Args:
        global_seed: Master integer seed for the run (from SeedsConfig).

    Raises:
        SeedError: If a component name is registered more than once.
    """

    def __init__(self, global_seed: int) -> None:
        if global_seed < 0:
            raise SeedError(f"global_seed must be >= 0, got {global_seed}")
        self._global_seed = global_seed
        self._registry: dict[str, int] = {}

    @property
    def global_seed(self) -> int:
        return self._global_seed

    def derive(self, component: str) -> int:
        """Return a deterministic integer sub-seed for *component*.

        Args:
            component: Unique name identifying the stochastic component
                (e.g., 'process_noise', 'obs_noise_channel_0').

        Returns:
            A non-negative integer sub-seed in [0, 2**31 - 1].

        Raises:
            SeedError: If *component* has already been registered in this run.
        """
        if not component:
            raise SeedError("Component name must be a non-empty string.")
        if component in self._registry:
            raise SeedError(
                f"Component '{component}' was already registered. "
                "Each component must be registered exactly once per run."
            )
        digest = hashlib.sha256(f"{self._global_seed}:{component}".encode()).digest()
        sub_seed = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
        self._registry[component] = sub_seed
        return sub_seed

    def rng(self, component: str) -> random.Random:
        """Return a seeded ``random.Random`` instance for *component*.

        For scientific simulation, this provides a reproducible random source
        using only the standard library (no NumPy dependency in M1).

        Args:
            component: Unique component name.

        Returns:
            A seeded ``random.Random`` instance.
        """
        return random.Random(self.derive(component))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict of all registered seeds.

        Returns:
            Dict with keys 'global_seed' and 'components' (component -> sub-seed).
        """
        return {
            "global_seed": self._global_seed,
            "components": dict(self._registry),
        }
