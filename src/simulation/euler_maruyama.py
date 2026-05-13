from __future__ import annotations

import math

import numpy as np

from typing import TYPE_CHECKING

from core.types import Array
from market.factors import b_x, b_y, nu

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


def correlated_brownian_increments(
    rng: np.random.Generator,
    dt: float,
    rho: float,
) -> tuple[float, float, float]:
    n1, n2, n3 = rng.normal(size=3)
    dws = math.sqrt(dt) * n1
    dwy = math.sqrt(dt) * (rho * n1 + math.sqrt(1.0 - rho**2) * n2)
    dwr = math.sqrt(dt) * n3
    return dws, dwy, dwr


def euler_maruyama_step(
    state: Array,
    u: float,
    dws: float,
    dwy: float,
    dwr: float,
    p: HedgeExecutionParameters,
) -> Array:
    x, y, q, r = state
    next_state = np.empty_like(state, dtype=float)
    next_state[0] = x + b_x(y, p) * p.dt + math.sqrt(float(nu(y, p))) * dws
    next_state[1] = y + b_y(y, p) * p.dt + p.sigma_y * dwy
    next_state[2] = q + r * p.dt
    next_state[3] = r + (u - p.gamma_r * r - p.chi_r * r**3) * p.dt + p.sigma_r * dwr
    return next_state
