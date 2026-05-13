from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


def logistic(y):
    y_arr = np.asarray(y, dtype=float)
    out = np.empty_like(y_arr, dtype=float)
    pos = y_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-y_arr[pos]))
    exp_y = np.exp(y_arr[~pos])
    out[~pos] = exp_y / (1.0 + exp_y)
    return float(out) if out.shape == () else out


def nu(y, p: HedgeExecutionParameters):
    level = logistic(y)
    return p.nu_min + (p.nu_max - p.nu_min) * level


def nu_y(y, p: HedgeExecutionParameters):
    level = logistic(y)
    return (p.nu_max - p.nu_min) * level * (1.0 - level)


def sqrt_nu_y(y, p: HedgeExecutionParameters):
    return 0.5 * nu_y(y, p) / np.sqrt(nu(y, p))


def b_x(y, p: HedgeExecutionParameters):
    return p.mu - 0.5 * nu(y, p)


def b_y(y, p: HedgeExecutionParameters):
    return p.kappa_y * (p.y_bar - y)
