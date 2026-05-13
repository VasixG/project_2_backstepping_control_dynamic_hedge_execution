from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"


@dataclass(frozen=True)
class HedgeExecutionParameters:
    # Market model
    mu: float = 0.0
    rho: float = -0.45
    kappa_y: float = 1.8
    y_bar: float = 0.0
    sigma_y: float = 0.45
    nu_min: float = 0.006
    nu_max: float = 0.060

    # Hedge target q*(X,Y)
    beta_x: float = 1.15
    beta_y: float = -0.80
    x_ref: float = 0.0
    y_ref: float = 0.0

    # Execution model
    gamma_r: float = 2.0
    chi_r: float = 0.2
    sigma_r: float = 0.10

    # Proposed backstepping gains
    c1: float = 1.35
    k: float = 1.65

    # Baseline gains
    naive_kp: float = 1.2
    naive_kd: float = 1.0
    feedforward_kp: float = 2.0
    feedforward_kd: float = 1.8
    weak_c1: float = 0.45
    weak_k: float = 0.55

    # Simulation
    t0: float = 0.0
    tf: float = 6.0
    dt: float = 0.01
    x0: float = 0.0
    y0: float = 0.15
    e0: float = 0.45
    z0: float = -0.30
    s0: float = 100.0
    state_max_norm: float = 200.0

    # Monte Carlo / diagnostics
    n_paths: int = 100
    comparison_paths: int = 40
    seed_path: int = 12
    seed_mc: int = 123
    probability_epsilon: float = 0.80
    finite_difference_step: float = 1e-4

    @property
    def lam(self) -> float:
        return 2.0 * min(self.c1, self.k)


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section {name!r} must be an object.")
    return value


def load_experiment_config(path: Path = DEFAULT_CONFIG_PATH) -> HedgeExecutionParameters:
    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    market = _section(raw, "market")
    target = _section(raw, "target")
    execution = _section(raw, "execution")
    controller = _section(raw, "controller")
    baselines = _section(raw, "baselines")
    simulation = _section(raw, "simulation")
    numerics = _section(raw, "numerics")

    return HedgeExecutionParameters(
        mu=float(market.get("mu", 0.0)),
        rho=float(market.get("rho", -0.45)),
        kappa_y=float(market.get("kappa_y", 1.8)),
        y_bar=float(market.get("y_bar", 0.0)),
        sigma_y=float(market.get("sigma_y", 0.45)),
        nu_min=float(market.get("nu_min", 0.006)),
        nu_max=float(market.get("nu_max", 0.060)),
        beta_x=float(target.get("beta_x", 1.15)),
        beta_y=float(target.get("beta_y", -0.80)),
        x_ref=float(target.get("x_ref", 0.0)),
        y_ref=float(target.get("y_ref", 0.0)),
        gamma_r=float(execution.get("gamma_r", 2.0)),
        chi_r=float(execution.get("chi_r", 0.2)),
        sigma_r=float(execution.get("sigma_r", 0.10)),
        c1=float(controller.get("c1", 1.35)),
        k=float(controller.get("k", 1.65)),
        naive_kp=float(baselines.get("naive_kp", 1.2)),
        naive_kd=float(baselines.get("naive_kd", 1.0)),
        feedforward_kp=float(baselines.get("feedforward_kp", 2.0)),
        feedforward_kd=float(baselines.get("feedforward_kd", 1.8)),
        weak_c1=float(baselines.get("weak_c1", 0.45)),
        weak_k=float(baselines.get("weak_k", 0.55)),
        t0=float(simulation.get("t0", 0.0)),
        tf=float(simulation.get("tf", 6.0)),
        dt=float(simulation.get("dt", 0.01)),
        x0=float(simulation.get("x0", 0.0)),
        y0=float(simulation.get("y0", 0.15)),
        e0=float(simulation.get("e0", 0.45)),
        z0=float(simulation.get("z0", -0.30)),
        s0=float(simulation.get("s0", 100.0)),
        state_max_norm=float(simulation.get("state_max_norm", 200.0)),
        n_paths=int(numerics.get("n_paths", 100)),
        comparison_paths=int(numerics.get("comparison_paths", 40)),
        seed_path=int(numerics.get("seed_path", 12)),
        seed_mc=int(numerics.get("seed_mc", 123)),
        probability_epsilon=float(numerics.get("probability_epsilon", 0.80)),
        finite_difference_step=float(numerics.get("finite_difference_step", 1e-4)),
    )
