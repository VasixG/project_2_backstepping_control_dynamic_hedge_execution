from __future__ import annotations

from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import TYPE_CHECKING

from market.target import qstar
from lyapunov.stochastic import ito_noise_floor
from simulation import MonteCarloResult, SimulationResult

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "figures"
ANIMATION_DIR = PROJECT_ROOT / "animations"
ORDER_BOOK_IMAGE = PROJECT_ROOT / "bitfinex-stakan.webp"


CONTROLLER_COLORS = {
    "proposed_backstepping": "tab:blue",
    "feedforward_pd": "tab:green",
    "naive_pd": "tab:orange",
    "weak_backstepping": "tab:purple",
    "no_control": "tab:red",
}


def make_figure_dir(*parts: str) -> Path:
    path = FIGURE_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_animation_dir(*parts: str) -> Path:
    path = ANIMATION_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def valid_mask(result: SimulationResult):
    return np.isfinite(result.V) & np.isfinite(result.e) & np.isfinite(result.z)


def sample_indices(n_samples: int, max_samples: int = 50) -> np.ndarray:
    if n_samples <= max_samples:
        return np.arange(n_samples)
    return np.unique(np.linspace(0, n_samples - 1, max_samples).astype(int))


def fill_mean_std(ax, t, mean, std, *, color: str, label: str, lower_zero: bool = True) -> None:
    lower = mean - std
    if lower_zero:
        lower = np.maximum(lower, 0.0)
    upper = mean + std
    ax.fill_between(t, lower, upper, color=color, alpha=0.16, linewidth=0)
    ax.plot(t, mean, color=color, linewidth=2.0, label=label)


def print_main_summary(path: SimulationResult, mc: MonteCarloResult, p: HedgeExecutionParameters) -> None:
    valid = valid_mask(path)
    last = np.where(valid)[0][-1]
    print("Stochastic backstepping hedge-execution experiment")
    print(f"  controller={path.controller_display_name}")
    print(f"  lambda=2 min(c1,k)={p.lam:.6f}")
    print(f"  c1={p.c1:.6f}, k={p.k:.6f}, rho={p.rho:.6f}")
    print(f"  dt={p.dt:.6f}, T={p.tf:.6f}, paths={p.n_paths}")
    print(f"  final state X,Y,q,r={path.state[last]}")
    print(f"  final e={path.e[last]:.6f}, z={path.z[last]:.6f}, V={path.V[last]:.6f}")
    print(f"  min generator gap={np.nanmin(path.gap):.6e}")
    print(f"  empirical d_hat=max_t E[D_t]={mc.d_hat:.6f}")
    print(f"  final E[V_T]={mc.final_EV:.6f}")
    print(f"  final convolution estimate={mc.bound_V_conv[-1]:.6f}")
    print(f"  final uniform-d bound={mc.bound_V_uniform[-1]:.6f}")
    print(f"  alive fraction={mc.alive_fraction:.3f}")


def print_comparison_summary(results: dict[str, MonteCarloResult]) -> None:
    print("Controller comparison")
    for name, result in results.items():
        print(f"  {name}:")
        print(f"    display={result.controller_display_name}")
        print(f"    final E[V]={result.final_EV:.6f}")
        print(f"    final E[||eta||^2]={result.final_Enorm2:.6f}")
        print(f"    tail RMS e={result.tail_rms_e:.6f}")
        print(f"    tail RMS z={result.tail_rms_z:.6f}")
        print(f"    max mean |u|={result.max_abs_u_mean:.6f}")
        print(f"    alive fraction={result.alive_fraction:.3f}")


def save_single_path_dashboard(result: SimulationResult, output_dir: Path) -> None:
    t = result.t
    valid = valid_mask(result)
    fig, ax = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    ax[0].plot(t[valid], result.S[valid], linewidth=1.5)
    ax[0].set_title("Market Price")
    ax[0].set_ylabel(r"$S_t$")
    ax[0].grid(True)

    ax[1].plot(t[valid], result.Y[valid], linewidth=1.3)
    ax[1].axhline(0.0, linestyle="--", linewidth=1.0)
    ax[1].set_title("OU Volatility Factor")
    ax[1].set_ylabel(r"$Y_t$")
    ax[1].grid(True)

    ax[2].plot(t[valid], result.qstar[valid], linewidth=1.7, label=r"$q^\star$")
    ax[2].plot(t[valid], result.q[valid], linewidth=1.4, label=r"$q$")
    ax[2].set_title("Dynamic Hedge Tracking")
    ax[2].set_ylabel("Inventory")
    ax[2].legend()
    ax[2].grid(True)

    ax[3].plot(t[valid], result.e[valid], linewidth=1.2, label=r"$e_t=q_t-q^\star_t$")
    ax[3].plot(t[valid], result.z[valid], linewidth=1.2, label=r"$z_t$")
    ax[3].set_title("Backstepping Errors")
    ax[3].set_xlabel("Time (s)")
    ax[3].set_ylabel("Error")
    ax[3].legend()
    ax[3].grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "01_single_path_dashboard.png", dpi=180)
    plt.close(fig)


def save_market_microstructure_motivation(p: HedgeExecutionParameters, output_dir: Path) -> None:
    _ = p
    fig, ax = plt.subplots(figsize=(12, 6.5))
    order_book = np.asarray(Image.open(ORDER_BOOK_IMAGE).convert("RGB"))
    ax.imshow(order_book)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "00_market_microstructure_motivation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_generator_check(result: SimulationResult, output_dir: Path) -> None:
    t = result.t
    valid = valid_mask(result)
    fig, ax = plt.subplots(4, 1, figsize=(12, 13), sharex=True)

    ax[0].plot(t[valid], result.V[valid], linewidth=1.4)
    ax[0].set_title(r"Lyapunov Function $V_t=\frac{1}{2}(e_t^2+z_t^2)$")
    ax[0].set_ylabel(r"$V_t$")
    ax[0].grid(True)

    ax[1].plot(t[valid], result.D[valid], linewidth=1.2)
    ax[1].set_title(r"Ito Noise Floor $D_t$")
    ax[1].set_ylabel(r"$D_t$")
    ax[1].grid(True)

    ax[2].plot(t[valid], result.LV[valid], linewidth=1.2, label=r"$LV=-c_1e^2-kz^2+D$")
    ax[2].plot(t[valid], result.rhs[valid], linewidth=1.2, linestyle="--", label=r"$-\lambda V+D$")
    ax[2].set_title("Pointwise Lyapunov-Generator Identity")
    ax[2].set_ylabel("Generator")
    ax[2].legend()
    ax[2].grid(True)

    ax[3].plot(t[valid], result.gap[valid], linewidth=1.2)
    ax[3].axhline(0.0, linewidth=1.0, linestyle="--")
    ax[3].set_title(r"Gap $(-\lambda V+D)-LV$; nonnegative for proposed gains")
    ax[3].set_xlabel("Time (s)")
    ax[3].set_ylabel("Gap")
    ax[3].grid(True)

    fig.suptitle(f"Generator check: min gap = {np.nanmin(result.gap):.3e}", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "02_lyapunov_generator_check.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_monte_carlo_bounds(mc: MonteCarloResult, output_dir: Path) -> None:
    t = mc.t
    fig, ax = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    ax[0].plot(t, mc.EV, linewidth=1.8, label=r"Monte Carlo $E[V_t]$")
    ax[0].plot(t, mc.bound_V_conv, linewidth=1.8, linestyle="--", label="empirical convolution estimate")
    ax[0].plot(t, mc.bound_V_uniform, linewidth=1.2, linestyle=":", label="uniform-d bound")
    ax[0].set_title("Mean Lyapunov Estimate")
    ax[0].set_ylabel(r"$E[V_t]$")
    ax[0].legend()
    ax[0].grid(True)

    ax[1].plot(t, mc.Enorm2, linewidth=1.8, label=r"Monte Carlo $E[e_t^2+z_t^2]$")
    ax[1].plot(t, mc.bound_norm2_conv, linewidth=1.8, linestyle="--", label="empirical convolution estimate")
    ax[1].plot(t, mc.bound_norm2_uniform, linewidth=1.2, linestyle=":", label="uniform-d bound")
    ax[1].set_title("Practical Mean-Square Tracking")
    ax[1].set_ylabel(r"$E[\|\eta_t\|^2]$")
    ax[1].legend()
    ax[1].grid(True)

    ax[2].plot(t, mc.ED, linewidth=1.4, label=r"$E[D_t]$")
    ax[2].axhline(mc.d_hat, linewidth=1.2, linestyle="--", label=r"$\hat d=\max_t E[D_t]$")
    ax[2].set_title("Empirical Mean Noise-Floor Estimate")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_ylabel(r"$E[D_t]$")
    ax[2].legend()
    ax[2].grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "03_monte_carlo_mean_bound.png", dpi=180)
    plt.close(fig)


def save_monte_carlo_spread(mc: MonteCarloResult, output_dir: Path, max_samples: int = 50) -> None:
    t = mc.t
    color = CONTROLLER_COLORS.get(mc.controller_name, "tab:blue")
    idxs = sample_indices(mc.sample_V.shape[0], max_samples=max_samples)
    fig, ax = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    for idx in idxs:
        ax[0].plot(t, mc.sample_V[idx], color=color, alpha=0.08, linewidth=0.7)
    fill_mean_std(ax[0], t, mc.EV, mc.StdV, color=color, label=r"mean $\pm$ std")
    ax[0].plot(t, mc.bound_V_conv, color="black", linewidth=1.2, linestyle="--", label="convolution bound")
    ax[0].set_title(r"Monte Carlo Spread: $V_t$")
    ax[0].set_ylabel(r"$V_t$")
    ax[0].legend()
    ax[0].grid(True)

    for idx in idxs:
        ax[1].plot(t, mc.sample_norm2[idx], color=color, alpha=0.08, linewidth=0.7)
    fill_mean_std(ax[1], t, mc.Enorm2, mc.StdNorm2, color=color, label=r"mean $\pm$ std")
    ax[1].plot(t, mc.bound_norm2_conv, color="black", linewidth=1.2, linestyle="--", label="convolution bound")
    ax[1].set_title(r"Monte Carlo Spread: $\|\eta_t\|^2=e_t^2+z_t^2$")
    ax[1].set_ylabel(r"$\|\eta_t\|^2$")
    ax[1].legend()
    ax[1].grid(True)

    for idx in idxs:
        ax[2].plot(t, mc.sample_absU[idx], color=color, alpha=0.08, linewidth=0.7)
    fill_mean_std(ax[2], t, mc.EabsU, mc.StdAbsU, color=color, label=r"mean $\pm$ std")
    ax[2].set_title(r"Monte Carlo Spread: Control Effort $|u_t|$")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_ylabel(r"$|u_t|$")
    ax[2].legend()
    ax[2].grid(True)

    fig.suptitle(
        f"{mc.controller_display_name}: {len(idxs)} faint sample paths with bright mean",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "08_monte_carlo_spread_samples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_probability_bound(mc: MonteCarloResult, p: HedgeExecutionParameters, output_dir: Path) -> None:
    t = mc.t
    eps = p.probability_epsilon
    markov_bound_conv = np.minimum(1.0, mc.bound_norm2_conv / eps**2)
    markov_bound_uniform = np.minimum(1.0, mc.bound_norm2_uniform / eps**2)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t, mc.prob_eps, linewidth=1.8, label=rf"Empirical $P(\|\eta_t\|\geq {eps:.2f})$")
    ax.plot(t, markov_bound_conv, linewidth=1.8, linestyle="--", label="Markov, convolution estimate")
    ax.plot(t, markov_bound_uniform, linewidth=1.2, linestyle=":", label="Markov, uniform-d")
    ax.set_title("Probability Bound From Practical Mean-Square Tracking")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Probability")
    ax.set_ylim(-0.02, 1.05)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / "04_probability_bound.png", dpi=180)
    plt.close(fig)


def save_phase_probability_radii(
    result: SimulationResult,
    mc: MonteCarloResult,
    output_dir: Path,
) -> None:
    valid = valid_mask(result)
    e = result.e[valid]
    z = result.z[valid]

    m2_final = float(mc.bound_norm2_conv[-1])
    alphas = [0.50, 0.25, 0.10, 0.05]
    radii = [math.sqrt(max(m2_final, 1e-14) / alpha) for alpha in alphas]
    max_r = max(max(radii) * 1.08, float(np.max(np.sqrt(e**2 + z**2))) * 1.2, 1.0)
    theta = np.linspace(0.0, 2.0 * np.pi, 600)

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    for alpha, radius in zip(alphas, radii):
        ax.plot(
            radius * np.cos(theta),
            radius * np.sin(theta),
            linewidth=1.4,
            linestyle="--",
            label=rf"$\alpha={alpha:.2f}$, $\epsilon={radius:.2f}$",
        )
        ax.text(
            radius / math.sqrt(2.0),
            radius / math.sqrt(2.0),
            rf"$P(outside)\leq {alpha:.2f}$",
            fontsize=8,
        )

    ax.plot(e, z, linewidth=1.5, label="sample path")
    ax.scatter([e[0]], [z[0]], marker="o", s=70, label="Start")
    ax.scatter([e[-1]], [z[-1]], marker="x", s=90, label="Finish")
    ax.axhline(0.0, linewidth=0.8)
    ax.axvline(0.0, linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-max_r, max_r)
    ax.set_ylim(-max_r, max_r)
    ax.set_title(r"Phase Portrait With Markov Probability Radii")
    ax.set_xlabel(r"$e$")
    ax.set_ylabel(r"$z$")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / "05_phase_portrait_probability_radii.png", dpi=180)
    plt.close(fig)


def save_surfaces(p: HedgeExecutionParameters, output_dir: Path) -> None:
    xs = np.linspace(-2.0, 2.0, 100)
    ys = np.linspace(-2.5, 2.5, 100)
    x_grid, y_grid = np.meshgrid(xs, ys)
    q_grid = qstar(x_grid, y_grid, p)
    d_grid = ito_noise_floor(x_grid, y_grid, p, c1=p.c1)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(x_grid, y_grid, q_grid, linewidth=0, antialiased=True, alpha=0.85)
    ax.set_title(r"Hedge Target Surface $q^\star(X,Y)$")
    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"$Y$")
    ax.set_zlabel(r"$q^\star$")
    fig.tight_layout()
    fig.savefig(output_dir / "06_target_surface.png", dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(x_grid, y_grid, d_grid, linewidth=0, antialiased=True, alpha=0.85)
    ax.set_title(r"Ito Noise-Floor Surface $D(X,Y)$")
    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"$Y$")
    ax.set_zlabel(r"$D$")
    fig.tight_layout()
    fig.savefig(output_dir / "07_noise_floor_surface.png", dpi=180)
    plt.close(fig)


def save_comparison_plots(
    paths: dict[str, SimulationResult],
    results: dict[str, MonteCarloResult],
    p: HedgeExecutionParameters,
    output_dir: Path,
) -> None:
    colors = CONTROLLER_COLORS

    fig, ax = plt.subplots(3, 2, figsize=(16, 15))
    axes = ax.ravel()

    for name, result in results.items():
        color = colors.get(name)
        axes[0].plot(result.t, result.EV, linewidth=1.8, color=color, label=result.controller_display_name)
    axes[0].set_title(r"Mean Lyapunov Energy $E[V_t]$")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$E[V_t]$")
    axes[0].grid(True)
    axes[0].legend(fontsize=8)

    for name, result in results.items():
        color = colors.get(name)
        axes[1].plot(result.t, result.Enorm2, linewidth=1.8, color=color, label=result.controller_display_name)
    axes[1].set_title(r"Mean-Square Tracking $E[\|\eta_t\|^2]$")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"$E[e_t^2+z_t^2]$")
    axes[1].grid(True)
    axes[1].legend(fontsize=8)

    for name, result in results.items():
        color = colors.get(name)
        axes[2].plot(result.t, result.prob_eps, linewidth=1.8, color=color, label=result.controller_display_name)
    axes[2].set_title(rf"Empirical $P(\|\eta_t\|\geq {p.probability_epsilon:.2f})$")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Probability")
    axes[2].set_ylim(-0.02, 1.05)
    axes[2].grid(True)
    axes[2].legend(fontsize=8)

    for name, result in results.items():
        color = colors.get(name)
        axes[3].plot(result.t, result.EabsU, linewidth=1.8, color=color, label=result.controller_display_name)
    axes[3].set_title(r"Mean Control Effort $E[|u_t|]$")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel(r"$E[|u_t|]$")
    axes[3].grid(True)
    axes[3].legend(fontsize=8)

    for name, path in paths.items():
        valid = valid_mask(path)
        color = colors.get(name)
        axes[4].plot(path.e[valid], path.z[valid], linewidth=1.5, color=color, label=path.controller_display_name)
        axes[4].scatter(path.e[valid][0], path.z[valid][0], color=color, marker="o", s=35)
        axes[4].scatter(path.e[valid][-1], path.z[valid][-1], color=color, marker="x", s=55)
    axes[4].axhline(0.0, linewidth=0.8)
    axes[4].axvline(0.0, linewidth=0.8)
    axes[4].set_title("Representative Error Phase Portraits")
    axes[4].set_xlabel(r"$e$")
    axes[4].set_ylabel(r"$z$")
    axes[4].grid(True)
    axes[4].legend(fontsize=8)

    names = list(results.keys())
    labels = [results[name].controller_display_name for name in names]
    final_ev = [results[name].final_EV for name in names]
    tail_norm = [results[name].tail_Enorm2 for name in names]
    x_pos = np.arange(len(names))
    width = 0.36
    axes[5].bar(x_pos - width / 2.0, final_ev, width, label=r"Final $E[V_T]$")
    axes[5].bar(x_pos + width / 2.0, tail_norm, width, label=r"Tail $E[\|\eta\|^2]$")
    axes[5].set_xticks(x_pos, labels, rotation=18, ha="right")
    axes[5].set_title("Summary Metrics")
    axes[5].grid(True, axis="y")
    axes[5].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "comparison_plots.png", dpi=170)
    plt.close(fig)

    table_path = output_dir / "comparison_metrics.md"
    with table_path.open("w", encoding="utf-8") as file:
        file.write("| Controller | Final E[V] | Final E[||eta||^2] | Tail RMS e | Tail RMS z | Max mean abs(u) | Alive fraction |\n")
        file.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for name in names:
            result = results[name]
            file.write(
                f"| {result.controller_display_name} | "
                f"{result.final_EV:.6f} | "
                f"{result.final_Enorm2:.6f} | "
                f"{result.tail_rms_e:.6f} | "
                f"{result.tail_rms_z:.6f} | "
                f"{result.max_abs_u_mean:.6f} | "
                f"{result.alive_fraction:.3f} |\n"
            )


def save_comparison_mean_spread_plots(
    results: dict[str, MonteCarloResult],
    p: HedgeExecutionParameters,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    axes = ax.ravel()

    for name, result in results.items():
        color = CONTROLLER_COLORS.get(name, None)
        fill_mean_std(axes[0], result.t, result.EV, result.StdV, color=color, label=result.controller_display_name)
    axes[0].set_title(r"Lyapunov Energy: Mean $\pm$ Std")
    axes[0].set_ylabel(r"$V_t$")
    axes[0].grid(True)
    axes[0].legend(fontsize=8)

    for name, result in results.items():
        color = CONTROLLER_COLORS.get(name, None)
        fill_mean_std(axes[1], result.t, result.Enorm2, result.StdNorm2, color=color, label=result.controller_display_name)
    axes[1].set_title(r"Tracking Energy: Mean $\pm$ Std")
    axes[1].set_ylabel(r"$e_t^2+z_t^2$")
    axes[1].grid(True)
    axes[1].legend(fontsize=8)

    for name, result in results.items():
        color = CONTROLLER_COLORS.get(name, None)
        exceed = np.sqrt(result.sample_norm2) >= p.probability_epsilon
        prob_std = np.nanstd(exceed.astype(float), axis=0)
        fill_mean_std(
            axes[2],
            result.t,
            result.prob_eps,
            prob_std,
            color=color,
            label=result.controller_display_name,
        )
    axes[2].set_title(rf"Threshold Probability: Mean $\pm$ Std, $\epsilon={p.probability_epsilon:.2f}$")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Indicator mean")
    axes[2].set_ylim(-0.02, 1.05)
    axes[2].grid(True)
    axes[2].legend(fontsize=8)

    for name, result in results.items():
        color = CONTROLLER_COLORS.get(name, None)
        fill_mean_std(axes[3], result.t, result.EabsU, result.StdAbsU, color=color, label=result.controller_display_name)
    axes[3].set_title(r"Control Effort: Mean $\pm$ Std")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel(r"$|u_t|$")
    axes[3].grid(True)
    axes[3].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "comparison_mean_spread.png", dpi=170)
    plt.close(fig)


def save_comparison_phase_ensembles(
    results: dict[str, MonteCarloResult],
    output_dir: Path,
    max_samples: int = 50,
) -> None:
    names = list(results.keys())
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    axes = ax.ravel()

    max_radius = 1.0
    for result in results.values():
        idxs = sample_indices(result.sample_e.shape[0], max_samples=max_samples)
        e = result.sample_e[idxs]
        z = result.sample_z[idxs]
        finite = np.isfinite(e) & np.isfinite(z)
        if np.any(finite):
            max_radius = max(max_radius, float(np.nanmax(np.sqrt(e[finite] ** 2 + z[finite] ** 2))) * 1.08)

    for axis, name in zip(axes, names):
        result = results[name]
        color = CONTROLLER_COLORS.get(name, None)
        idxs = sample_indices(result.sample_e.shape[0], max_samples=max_samples)
        for idx in idxs:
            valid = np.isfinite(result.sample_e[idx]) & np.isfinite(result.sample_z[idx])
            axis.plot(
                result.sample_e[idx, valid],
                result.sample_z[idx, valid],
                color=color,
                alpha=0.08,
                linewidth=0.8,
            )

        mean_valid = np.isfinite(result.Ee) & np.isfinite(result.Ez)
        axis.plot(result.Ee[mean_valid], result.Ez[mean_valid], color=color, linewidth=2.6, label="mean path")
        axis.scatter([result.Ee[mean_valid][0]], [result.Ez[mean_valid][0]], color=color, marker="o", s=45)
        axis.scatter([result.Ee[mean_valid][-1]], [result.Ez[mean_valid][-1]], color=color, marker="x", s=70)
        axis.axhline(0.0, linewidth=0.8)
        axis.axvline(0.0, linewidth=0.8)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-max_radius, max_radius)
        axis.set_ylim(-max_radius, max_radius)
        axis.set_title(result.controller_display_name)
        axis.set_xlabel(r"$e$")
        axis.set_ylabel(r"$z$")
        axis.grid(True)
        axis.legend(fontsize=8)

    for axis in axes[len(names) :]:
        axis.axis("off")

    fig.suptitle(f"Error Phase Portrait Ensembles: up to {max_samples} sample paths plus bright mean", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "phase_ensembles.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
