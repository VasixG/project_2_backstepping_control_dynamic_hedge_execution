from __future__ import annotations

from experiments import (
    build_controllers,
    load_experiment_config,
    run_comparison_experiment,
    run_main_experiment,
)
from simulation import simulate_one
from visualization import (
    make_animation_dir,
    make_figure_dir,
    print_comparison_summary,
    print_main_summary,
    save_comparison_mean_spread_plots,
    save_comparison_phase_ensembles,
    save_comparison_plots,
    save_generator_check,
    save_market_microstructure_motivation,
    save_monte_carlo_bounds,
    save_monte_carlo_spread,
    save_orderbook_animation,
    save_phase_probability_radii,
    save_position_tracking_animation,
    save_probability_bound,
    save_single_path_dashboard,
    save_surfaces,
)


def main_experiment() -> None:
    params = load_experiment_config()
    result = run_main_experiment(params)
    output_dir = make_figure_dir("main")

    print_main_summary(result.path, result.monte_carlo, params)
    save_market_microstructure_motivation(params, output_dir)
    save_single_path_dashboard(result.path, output_dir)
    save_generator_check(result.path, output_dir)
    save_monte_carlo_bounds(result.monte_carlo, output_dir)
    save_monte_carlo_spread(result.monte_carlo, output_dir)
    save_probability_bound(result.monte_carlo, params, output_dir)
    save_phase_probability_radii(result.path, result.monte_carlo, output_dir)
    save_surfaces(params, output_dir)
    print(f"Saved main figures to {output_dir}")


def comparison_experiment() -> None:
    params = load_experiment_config()
    result = run_comparison_experiment(params)
    output_dir = make_figure_dir("comparison")

    print_comparison_summary(result.monte_carlo)
    save_comparison_plots(result.paths, result.monte_carlo, params, output_dir)
    save_comparison_mean_spread_plots(result.monte_carlo, params, output_dir)
    save_comparison_phase_ensembles(result.monte_carlo, output_dir)
    print(f"Saved comparison figures to {output_dir}")


def animation_experiment() -> None:
    params = load_experiment_config()
    controller = build_controllers()["proposed_backstepping"]
    result = simulate_one(params, controller, seed=params.seed_path)
    output_dir = make_animation_dir()

    save_orderbook_animation(
        result,
        params,
        output_dir / "orderbook_animation.gif",
        every=8,
        fps=18,
    )
    save_position_tracking_animation(
        result,
        output_dir / "position_tracking_animation.gif",
        every=8,
        fps=18,
    )
    print(f"Saved animations to {output_dir}")


def all_experiments() -> None:
    main_experiment()
    comparison_experiment()
    animation_experiment()
