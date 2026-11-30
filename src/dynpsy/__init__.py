"""Dynamic Psychiatric Modeling — reproducible infrastructure package.

M2-core (dynpsy.m2) provides only the deterministic one-step transition
skeleton x_{t+1} = M x_t + B u_t + E c_t. Observation, estimation, simulation,
process noise, and individual heterogeneity are not yet implemented — they
require decisions D04, D05, D06, D11, D15 to be resolved.

See docs/decisions.md for the status of each decision.
"""

__version__ = "0.1.0"
__marco__ = "M2-core"
