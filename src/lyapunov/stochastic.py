from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

from market.target import ba_coeffs, b_coeffs

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


def ito_noise_floor(x, y, p: HedgeExecutionParameters, c1: float | None = None):
    if c1 is None:
        c1 = p.c1
    bs, by = b_coeffs(x, y, p)
    bas, bay = ba_coeffs(x, y, p)
    cs = bas + c1 * bs
    cy = bay + c1 * by
    d1 = 0.5 * (bs**2 + by**2 + 2.0 * p.rho * bs * by)
    d2 = 0.5 * (cs**2 + cy**2 + 2.0 * p.rho * cs * cy)
    return d1 + d2 + 0.5 * p.sigma_r**2


def generator_values(
    e,
    z,
    d_floor,
    c1: float,
    k: float,
):
    v = 0.5 * (e**2 + z**2)
    lam = 2.0 * min(c1, k)
    lv = -c1 * e**2 - k * z**2 + d_floor
    rhs = -lam * v + d_floor
    gap = rhs - lv
    return v, lv, rhs, gap


def mean_bounds(t, ev0: float, enorm20: float, ed, lam: float):
    ed = np.asarray(ed, dtype=float)
    t = np.asarray(t, dtype=float)
    d_hat = float(np.max(ed))

    bound_v_uniform = np.exp(-lam * t) * ev0 + (d_hat / lam) * (1.0 - np.exp(-lam * t))
    bound_norm2_uniform = np.exp(-lam * t) * enorm20 + (2.0 * d_hat / lam) * (
        1.0 - np.exp(-lam * t)
    )

    conv = np.zeros_like(t)
    for i in range(1, len(t)):
        kernel = np.exp(-lam * (t[i] - t[: i + 1]))
        conv[i] = np.trapezoid(kernel * ed[: i + 1], t[: i + 1])

    bound_v_conv = np.exp(-lam * t) * ev0 + conv
    bound_norm2_conv = 2.0 * bound_v_conv

    return {
        "d_hat": d_hat,
        "bound_V_uniform": bound_v_uniform,
        "bound_norm2_uniform": bound_norm2_uniform,
        "bound_V_conv": bound_v_conv,
        "bound_norm2_conv": bound_norm2_conv,
    }
