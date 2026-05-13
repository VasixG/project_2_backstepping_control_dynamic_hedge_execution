from __future__ import annotations

from dataclasses import dataclass

from controllers import (
    BacksteppingController,
    FeedforwardPDController,
    NaivePDController,
    NoControlController,
    WeakBacksteppingController,
)
from controllers.backstepping import ExecutionController
from experiments.config import HedgeExecutionParameters, load_experiment_config
from simulation import MonteCarloResult, SimulationResult, simulate_many, simulate_one


@dataclass(frozen=True)
class MainExperimentResult:
    params: HedgeExecutionParameters
    controller: ExecutionController
    path: SimulationResult
    monte_carlo: MonteCarloResult


@dataclass(frozen=True)
class ComparisonExperimentResult:
    params: HedgeExecutionParameters
    paths: dict[str, SimulationResult]
    monte_carlo: dict[str, MonteCarloResult]


def build_controllers() -> dict[str, ExecutionController]:
    return {
        "proposed_backstepping": BacksteppingController(),
        "feedforward_pd": FeedforwardPDController(),
        "naive_pd": NaivePDController(),
        "weak_backstepping": WeakBacksteppingController(),
        "no_control": NoControlController(),
    }


def run_main_experiment(
    params: HedgeExecutionParameters | None = None,
) -> MainExperimentResult:
    if params is None:
        params = load_experiment_config()
    controller = build_controllers()["proposed_backstepping"]
    path = simulate_one(params, controller, seed=params.seed_path)
    mc = simulate_many(params, controller, n_paths=params.n_paths, seed=params.seed_mc)
    return MainExperimentResult(
        params=params,
        controller=controller,
        path=path,
        monte_carlo=mc,
    )


def run_comparison_experiment(
    params: HedgeExecutionParameters | None = None,
) -> ComparisonExperimentResult:
    if params is None:
        params = load_experiment_config()
    controllers = build_controllers()
    paths: dict[str, SimulationResult] = {}
    monte_carlo: dict[str, MonteCarloResult] = {}
    for index, (name, controller) in enumerate(controllers.items()):
        paths[name] = simulate_one(params, controller, seed=params.seed_path + 1009 * index)
        monte_carlo[name] = simulate_many(
            params,
            controller,
            n_paths=params.comparison_paths,
            seed=params.seed_mc + 1009 * index,
        )
    return ComparisonExperimentResult(
        params=params,
        paths=paths,
        monte_carlo=monte_carlo,
    )
