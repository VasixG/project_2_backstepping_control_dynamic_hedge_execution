from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from typing import TYPE_CHECKING

from controllers.backstepping import BacksteppingController, ExecutionController
from core.types import Array
from execution.plant import physical_initial_state, state_diagnostics
from lyapunov.stochastic import generator_values, ito_noise_floor, mean_bounds
from simulation.euler_maruyama import correlated_brownian_increments, euler_maruyama_step

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


@dataclass(frozen=True)
class SimulationResult:
    controller_name: str
    controller_display_name: str
    t: Array
    state: Array
    X: Array
    Y: Array
    S: Array
    q: Array
    r: Array
    qstar: Array
    A: Array
    e: Array
    z: Array
    u: Array
    V: Array
    D: Array
    LV: Array
    rhs: Array
    gap: Array
    alive: bool
    c1_used: float
    k_used: float


@dataclass(frozen=True)
class MonteCarloResult:
    controller_name: str
    controller_display_name: str
    t: Array
    sample_e: Array
    sample_z: Array
    sample_V: Array
    sample_norm2: Array
    sample_absU: Array
    EV: Array
    Enorm2: Array
    ED: Array
    EabsU: Array
    Eu2: Array
    Ee: Array
    Ez: Array
    StdV: Array
    StdNorm2: Array
    StdD: Array
    StdAbsU: Array
    Stde: Array
    Stdz: Array
    prob_eps: Array
    d_hat: float
    bound_V_uniform: Array
    bound_norm2_uniform: Array
    bound_V_conv: Array
    bound_norm2_conv: Array
    final_EV: float
    final_Enorm2: float
    tail_EV: float
    tail_Enorm2: float
    tail_rms_e: float
    tail_rms_z: float
    max_abs_u_mean: float
    alive_fraction: float


def _controller_gains(controller: ExecutionController, p: HedgeExecutionParameters) -> tuple[float, float]:
    if isinstance(controller, BacksteppingController):
        return controller.diagnostic_gains(p)
    return p.c1, p.k


def simulate_one(
    p: HedgeExecutionParameters,
    controller: ExecutionController,
    seed: int,
) -> SimulationResult:
    rng = np.random.default_rng(seed)
    n_steps = int(round((p.tf - p.t0) / p.dt))
    t = np.linspace(p.t0, p.t0 + n_steps * p.dt, n_steps + 1)
    c1_used, k_used = _controller_gains(controller, p)

    state = np.full((n_steps + 1, 4), np.nan, dtype=float)
    X = np.full(n_steps + 1, np.nan, dtype=float)
    Y = np.full(n_steps + 1, np.nan, dtype=float)
    S = np.full(n_steps + 1, np.nan, dtype=float)
    q = np.full(n_steps + 1, np.nan, dtype=float)
    r = np.full(n_steps + 1, np.nan, dtype=float)
    q_target = np.full(n_steps + 1, np.nan, dtype=float)
    A = np.full(n_steps + 1, np.nan, dtype=float)
    e = np.full(n_steps + 1, np.nan, dtype=float)
    z = np.full(n_steps + 1, np.nan, dtype=float)
    u = np.full(n_steps + 1, np.nan, dtype=float)
    V = np.full(n_steps + 1, np.nan, dtype=float)
    D = np.full(n_steps + 1, np.nan, dtype=float)
    LV = np.full(n_steps + 1, np.nan, dtype=float)
    rhs = np.full(n_steps + 1, np.nan, dtype=float)
    gap = np.full(n_steps + 1, np.nan, dtype=float)

    state[0] = physical_initial_state(p)
    alive = True

    for i in range(n_steps + 1):
        if not np.all(np.isfinite(state[i])):
            alive = False
            break
        if np.linalg.norm(state[i]) > p.state_max_norm:
            alive = False
            break

        d = state_diagnostics(state[i], p, c1=c1_used)
        X[i], Y[i], S[i], q[i], r[i] = d["X"], d["Y"], d["S"], d["q"], d["r"]
        q_target[i], A[i], e[i], z[i] = d["qstar"], d["A"], d["e"], d["z"]
        D[i] = ito_noise_floor(X[i], Y[i], p, c1=c1_used)
        V[i], LV[i], rhs[i], gap[i] = generator_values(e[i], z[i], D[i], c1_used, k_used)
        u[i] = controller.control(state[i], t[i], p)

        if i < n_steps:
            dws, dwy, dwr = correlated_brownian_increments(rng, p.dt, p.rho)
            state[i + 1] = euler_maruyama_step(state[i], u[i], dws, dwy, dwr, p)

    return SimulationResult(
        controller_name=controller.name,
        controller_display_name=controller.display_name,
        t=t,
        state=state,
        X=X,
        Y=Y,
        S=S,
        q=q,
        r=r,
        qstar=q_target,
        A=A,
        e=e,
        z=z,
        u=u,
        V=V,
        D=D,
        LV=LV,
        rhs=rhs,
        gap=gap,
        alive=alive,
        c1_used=c1_used,
        k_used=k_used,
    )


def simulate_many(
    p: HedgeExecutionParameters,
    controller: ExecutionController,
    n_paths: int,
    seed: int,
) -> MonteCarloResult:
    rng = np.random.default_rng(seed)
    first = simulate_one(p, controller, seed=int(rng.integers(0, 2**31 - 1)))
    n_t = len(first.t)

    V_all = np.empty((n_paths, n_t), dtype=float)
    norm2_all = np.empty((n_paths, n_t), dtype=float)
    D_all = np.empty((n_paths, n_t), dtype=float)
    abs_u_all = np.empty((n_paths, n_t), dtype=float)
    u2_all = np.empty((n_paths, n_t), dtype=float)
    e_all = np.empty((n_paths, n_t), dtype=float)
    z_all = np.empty((n_paths, n_t), dtype=float)
    alive_count = 0

    results = [first]
    for _ in range(n_paths - 1):
        results.append(simulate_one(p, controller, seed=int(rng.integers(0, 2**31 - 1))))

    for idx, result in enumerate(results):
        valid = np.isfinite(result.V)
        if result.alive:
            alive_count += 1
        V_all[idx] = np.where(valid, result.V, np.nan)
        norm2_all[idx] = np.where(valid, result.e**2 + result.z**2, np.nan)
        D_all[idx] = np.where(valid, result.D, np.nan)
        abs_u_all[idx] = np.where(valid, np.abs(result.u), np.nan)
        u2_all[idx] = np.where(valid, result.u**2, np.nan)
        e_all[idx] = np.where(valid, result.e, np.nan)
        z_all[idx] = np.where(valid, result.z, np.nan)

    EV = np.nanmean(V_all, axis=0)
    Enorm2 = np.nanmean(norm2_all, axis=0)
    ED = np.nanmean(D_all, axis=0)
    EabsU = np.nanmean(abs_u_all, axis=0)
    Eu2 = np.nanmean(u2_all, axis=0)
    Ee = np.nanmean(e_all, axis=0)
    Ez = np.nanmean(z_all, axis=0)
    StdV = np.nanstd(V_all, axis=0)
    StdNorm2 = np.nanstd(norm2_all, axis=0)
    StdD = np.nanstd(D_all, axis=0)
    StdAbsU = np.nanstd(abs_u_all, axis=0)
    Stde = np.nanstd(e_all, axis=0)
    Stdz = np.nanstd(z_all, axis=0)
    prob_eps = np.nanmean(np.sqrt(norm2_all) >= p.probability_epsilon, axis=0)

    c1_used, k_used = _controller_gains(controller, p)
    lam = 2.0 * min(c1_used, k_used)
    bounds = mean_bounds(first.t, float(EV[0]), float(Enorm2[0]), ED, lam)
    tail_mask = first.t >= first.t[-1] - min(1.0, 0.25 * (first.t[-1] - first.t[0]))

    return MonteCarloResult(
        controller_name=controller.name,
        controller_display_name=controller.display_name,
        t=first.t,
        sample_e=e_all,
        sample_z=z_all,
        sample_V=V_all,
        sample_norm2=norm2_all,
        sample_absU=abs_u_all,
        EV=EV,
        Enorm2=Enorm2,
        ED=ED,
        EabsU=EabsU,
        Eu2=Eu2,
        Ee=Ee,
        Ez=Ez,
        StdV=StdV,
        StdNorm2=StdNorm2,
        StdD=StdD,
        StdAbsU=StdAbsU,
        Stde=Stde,
        Stdz=Stdz,
        prob_eps=prob_eps,
        d_hat=bounds["d_hat"],
        bound_V_uniform=bounds["bound_V_uniform"],
        bound_norm2_uniform=bounds["bound_norm2_uniform"],
        bound_V_conv=bounds["bound_V_conv"],
        bound_norm2_conv=bounds["bound_norm2_conv"],
        final_EV=float(EV[-1]),
        final_Enorm2=float(Enorm2[-1]),
        tail_EV=float(np.nanmean(EV[tail_mask])),
        tail_Enorm2=float(np.nanmean(Enorm2[tail_mask])),
        tail_rms_e=float(np.sqrt(np.nanmean([r.e[tail_mask] ** 2 for r in results]))),
        tail_rms_z=float(np.sqrt(np.nanmean([r.z[tail_mask] ** 2 for r in results]))),
        max_abs_u_mean=float(np.nanmax(EabsU)),
        alive_fraction=float(alive_count / n_paths),
    )
