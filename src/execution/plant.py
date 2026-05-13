from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

from core.types import Array, as_float_array
from market.target import a_func, qstar

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


def physical_initial_state(p: HedgeExecutionParameters) -> Array:
    q0 = qstar(p.x0, p.y0, p) + p.e0
    a0 = a_func(p.x0, p.y0, p)
    r0 = p.z0 + a0 - p.c1 * p.e0
    return np.array([p.x0, p.y0, q0, r0], dtype=float)


def state_diagnostics(
    state: Array,
    p: HedgeExecutionParameters,
    c1: float | None = None,
) -> dict[str, float]:
    if c1 is None:
        c1 = p.c1
    x, y, q, r = as_float_array(state)
    q_target = float(qstar(x, y, p))
    a_value = float(a_func(x, y, p))
    e = float(q - q_target)
    z = float(r - a_value + c1 * e)
    price = float(p.s0 * np.exp(x - p.x0))
    return {
        "X": float(x),
        "Y": float(y),
        "q": float(q),
        "r": float(r),
        "qstar": q_target,
        "A": a_value,
        "e": e,
        "z": z,
        "S": price,
    }
