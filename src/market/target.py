from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

from market.factors import b_x, b_y, nu, nu_y, sqrt_nu_y

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


def theta_xy(x, y, p: HedgeExecutionParameters):
    return p.beta_x * (x - p.x_ref) + p.beta_y * (y - p.y_ref)


def tanh_derivatives(theta):
    h = np.tanh(theta)
    h1 = 1.0 - h**2
    h2 = -2.0 * h * h1
    h3 = 4.0 * h**2 * h1 - 2.0 * h1**2
    return h, h1, h2, h3


def qstar(x, y, p: HedgeExecutionParameters):
    return np.tanh(theta_xy(x, y, p))


def q_derivatives_up_to_3(x, y, p: HedgeExecutionParameters) -> dict[str, float]:
    theta = theta_xy(x, y, p)
    q, h1, h2, h3 = tanh_derivatives(theta)
    bx = p.beta_x
    by = p.beta_y
    return {
        "q": q,
        "qX": bx * h1,
        "qY": by * h1,
        "qXX": bx**2 * h2,
        "qXY": bx * by * h2,
        "qYY": by**2 * h2,
        "qXXX": bx**3 * h3,
        "qXXY": bx**2 * by * h3,
        "qXYY": bx * by**2 * h3,
        "qYYY": by**3 * h3,
    }


def a_func(x, y, p: HedgeExecutionParameters):
    d = q_derivatives_up_to_3(x, y, p)
    return (
        b_x(y, p) * d["qX"]
        + b_y(y, p) * d["qY"]
        + 0.5 * nu(y, p) * d["qXX"]
        + p.rho * np.sqrt(nu(y, p)) * p.sigma_y * d["qXY"]
        + 0.5 * p.sigma_y**2 * d["qYY"]
    )


def a_derivatives_first(x, y, p: HedgeExecutionParameters):
    d = q_derivatives_up_to_3(x, y, p)
    bx_y = -0.5 * nu_y(y, p)
    by_y = -p.kappa_y

    ax = (
        b_x(y, p) * d["qXX"]
        + b_y(y, p) * d["qXY"]
        + 0.5 * nu(y, p) * d["qXXX"]
        + p.rho * np.sqrt(nu(y, p)) * p.sigma_y * d["qXXY"]
        + 0.5 * p.sigma_y**2 * d["qXYY"]
    )

    ay = (
        bx_y * d["qX"]
        + b_x(y, p) * d["qXY"]
        + by_y * d["qY"]
        + b_y(y, p) * d["qYY"]
        + 0.5 * nu_y(y, p) * d["qXX"]
        + 0.5 * nu(y, p) * d["qXXY"]
        + p.rho
        * p.sigma_y
        * (sqrt_nu_y(y, p) * d["qXY"] + np.sqrt(nu(y, p)) * d["qXYY"])
        + 0.5 * p.sigma_y**2 * d["qYYY"]
    )
    return ax, ay


def b_coeffs(x, y, p: HedgeExecutionParameters):
    d = q_derivatives_up_to_3(x, y, p)
    b_s = d["qX"] * np.sqrt(nu(y, p))
    b_y_val = d["qY"] * p.sigma_y
    return b_s, b_y_val


def ba_coeffs(x, y, p: HedgeExecutionParameters):
    ax, ay = a_derivatives_first(x, y, p)
    ba_s = ax * np.sqrt(nu(y, p))
    ba_y = ay * p.sigma_y
    return ba_s, ba_y


def a_second_derivatives_numeric(x, y, p: HedgeExecutionParameters):
    h = p.finite_difference_step
    a00 = a_func(x, y, p)
    axx = (a_func(x + h, y, p) - 2.0 * a00 + a_func(x - h, y, p)) / h**2
    ayy = (a_func(x, y + h, p) - 2.0 * a00 + a_func(x, y - h, p)) / h**2
    axy = (
        a_func(x + h, y + h, p)
        - a_func(x + h, y - h, p)
        - a_func(x - h, y + h, p)
        + a_func(x - h, y - h, p)
    ) / (4.0 * h**2)
    return axx, axy, ayy


def a_generator(x, y, p: HedgeExecutionParameters):
    ax, ay = a_derivatives_first(x, y, p)
    axx, axy, ayy = a_second_derivatives_numeric(x, y, p)
    return (
        b_x(y, p) * ax
        + b_y(y, p) * ay
        + 0.5 * nu(y, p) * axx
        + p.rho * np.sqrt(nu(y, p)) * p.sigma_y * axy
        + 0.5 * p.sigma_y**2 * ayy
    )
