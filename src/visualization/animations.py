from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from typing import TYPE_CHECKING

from market.factors import nu
from simulation import SimulationResult

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


def _orderbook_depths(
    mid: float,
    y: float,
    q: float,
    q_target: float,
    p: HedgeExecutionParameters,
    n_levels: int = 12,
):
    local_vol = math.sqrt(float(nu(y, p)))
    tick = max(0.01, mid * 0.0007)
    spread = mid * (0.0008 + 0.004 * local_vol)
    half = 0.5 * spread
    bid_prices = mid - half - tick * np.arange(n_levels)
    ask_prices = mid + half + tick * np.arange(n_levels)
    levels = np.arange(n_levels)
    base = 80.0 * np.exp(-levels / 5.5) + 12.0
    pressure = float(np.tanh(2.2 * (q_target - q)))
    bid_depth = base * (1.0 + 0.45 * max(pressure, 0.0)) * (
        1.0 + 0.08 * np.sin(levels + mid * 0.02)
    )
    ask_depth = base * (1.0 + 0.45 * max(-pressure, 0.0)) * (
        1.0 + 0.08 * np.cos(levels + mid * 0.02)
    )
    return bid_prices, ask_prices, np.maximum(bid_depth, 3.0), np.maximum(ask_depth, 3.0)


def save_orderbook_animation(
    result: SimulationResult,
    p: HedgeExecutionParameters,
    output_path: Path,
    every: int = 8,
    fps: int = 18,
) -> None:
    t = result.t[::every]
    S = result.S[::every]
    Y = result.Y[::every]
    q = result.q[::every]
    q_target = result.qstar[::every]
    r = result.r[::every]
    e = result.e[::every]
    z = result.z[::every]
    V = result.V[::every]
    LV = result.LV[::every]
    rhs = result.rhs[::every]

    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.10, 1.45], height_ratios=[1.0, 1.0])
    ax_book = fig.add_subplot(gs[:, 0])
    ax_price = fig.add_subplot(gs[0, 1])
    ax_pos = fig.add_subplot(gs[1, 1])

    def update(frame: int):
        ax_book.clear()
        ax_price.clear()
        ax_pos.clear()

        mid = float(S[frame])
        bp, ap, bd, ad = _orderbook_depths(mid, float(Y[frame]), float(q[frame]), float(q_target[frame]), p)
        h_bid = abs(bp[0] - bp[1]) * 0.72 if len(bp) > 1 else 0.01
        h_ask = abs(ap[1] - ap[0]) * 0.72 if len(ap) > 1 else 0.01

        ax_book.barh(bp, -bd, height=h_bid, alpha=0.72, label="Bid depth")
        ax_book.barh(ap, ad, height=h_ask, alpha=0.72, label="Ask depth")
        ax_book.axhline(mid, linewidth=1.6, linestyle="--")

        need = float(q_target[frame] - q[frame])
        rate = float(r[frame])
        side = "BUY" if need >= 0.0 else "SELL"
        level = min(3, max(0, int(abs(need) * 6.0)))
        max_depth = max(float(bd.max()), float(ad.max()))
        order_size = min(0.85 * max_depth, 18.0 + 115.0 * abs(need) + 25.0 * abs(rate))

        if side == "BUY":
            order_price = float(bp[level])
            order_x = -order_size
            text_x = -0.96 * max_depth
            ax_book.barh([order_price], [-order_size], height=h_bid * 1.18, alpha=0.95, edgecolor="black")
        else:
            order_price = float(ap[level])
            order_x = order_size
            text_x = 0.12 * max_depth
            ax_book.barh([order_price], [order_size], height=h_ask * 1.18, alpha=0.95, edgecolor="black")

        ax_book.scatter([order_x], [order_price], marker="D", s=210, edgecolor="black", zorder=6)
        ax_book.annotate(
            f"POST {side}\nlevel={level + 1}\nsize={order_size:.1f}\nq*-q={need:+.3f}\nr={rate:+.3f}",
            xy=(order_x, order_price),
            xytext=(text_x, order_price + 3.0 * h_bid),
            arrowprops=dict(arrowstyle="->", linewidth=1.2),
            fontsize=9,
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", alpha=0.82),
        )

        ax_book.text(
            0.02,
            0.98,
            f"t={t[frame]:.2f}\nmid={mid:.2f}\nY={Y[frame]:+.2f}\nq={q[frame]:+.3f}\nq*={q_target[frame]:+.3f}",
            transform=ax_book.transAxes,
            va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", alpha=0.78),
        )
        ax_book.set_title("Synthetic Limit Order Book With Hedge Order Placement")
        ax_book.set_xlabel("Depth: bids left, asks right")
        ax_book.set_ylabel("Price level")
        ax_book.set_xlim(-max_depth * 1.55, max_depth * 1.55)
        ax_book.legend(loc="lower right", fontsize=8)

        idx0 = max(0, frame - 120)
        ax_price.plot(t[idx0 : frame + 1], S[idx0 : frame + 1], linewidth=1.8)
        ax_price.scatter([t[frame]], [S[frame]], s=45)
        ax_price.set_title("Price Path")
        ax_price.set_ylabel(r"$S_t$")
        ax_price.grid(alpha=0.25)

        ax_pos.plot(t[idx0 : frame + 1], q_target[idx0 : frame + 1], linewidth=1.8, label=r"$q^\star$")
        ax_pos.plot(t[idx0 : frame + 1], q[idx0 : frame + 1], linewidth=1.6, label=r"$q$")
        ax_pos.plot(t[idx0 : frame + 1], r[idx0 : frame + 1], linewidth=1.2, linestyle="--", label=r"$r$")
        ax_pos.scatter([t[frame]], [q[frame]], s=35)
        ax_pos.text(
            0.02,
            0.05,
            f"e={e[frame]:+.3f}\nz={z[frame]:+.3f}\nV={V[frame]:.3f}\nLV={LV[frame]:+.3f}\n-lambda V+D={rhs[frame]:+.3f}",
            transform=ax_pos.transAxes,
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black", alpha=0.78),
        )
        ax_pos.set_title("Position, Target, and Trading-Rate State")
        ax_pos.set_xlabel("Time (s)")
        ax_pos.set_ylabel("Inventory / rate")
        ax_pos.set_ylim(-1.4, 1.4)
        ax_pos.legend(loc="upper right")
        ax_pos.grid(alpha=0.25)

        fig.suptitle("Stochastic Backstepping Hedge Execution", fontsize=14)
        fig.tight_layout()

    animation = FuncAnimation(fig, update, frames=len(t), interval=1000 / fps)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def save_position_tracking_animation(
    result: SimulationResult,
    output_path: Path,
    every: int = 8,
    fps: int = 18,
) -> None:
    t = result.t[::every]
    q = result.q[::every]
    q_target = result.qstar[::every]
    e = result.e[::every]
    z = result.z[::every]
    V = result.V[::every]
    D = result.D[::every]
    gap = result.gap[::every]

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax_q, ax_e, ax_v, ax_gap = ax.ravel()

    def update(frame: int):
        for axis in ax.ravel():
            axis.clear()
        idx0 = max(0, frame - 120)
        ax_q.plot(t[idx0 : frame + 1], q_target[idx0 : frame + 1], linewidth=1.8, label=r"$q^\star$")
        ax_q.plot(t[idx0 : frame + 1], q[idx0 : frame + 1], linewidth=1.6, label=r"$q$")
        ax_q.scatter([t[frame]], [q[frame]], s=35)
        ax_q.set_title("Position vs Target")
        ax_q.set_ylim(-1.4, 1.4)
        ax_q.legend()
        ax_q.grid(alpha=0.25)

        ax_e.plot(t[idx0 : frame + 1], e[idx0 : frame + 1], linewidth=1.5, label=r"$e_t$")
        ax_e.plot(t[idx0 : frame + 1], z[idx0 : frame + 1], linewidth=1.5, label=r"$z_t$")
        ax_e.set_title("Backstepping Errors")
        ax_e.legend()
        ax_e.grid(alpha=0.25)

        ax_v.plot(t[idx0 : frame + 1], V[idx0 : frame + 1], linewidth=1.5, label=r"$V_t$")
        ax_v.plot(t[idx0 : frame + 1], D[idx0 : frame + 1], linewidth=1.2, label=r"$D_t$")
        ax_v.set_title("Lyapunov Energy and Ito Noise Floor")
        ax_v.legend()
        ax_v.grid(alpha=0.25)

        ax_gap.plot(t[idx0 : frame + 1], gap[idx0 : frame + 1], linewidth=1.5)
        ax_gap.axhline(0.0, linewidth=1.0, linestyle="--")
        ax_gap.set_title("Generator Inequality Gap")
        ax_gap.set_xlabel("Time (s)")
        ax_gap.grid(alpha=0.25)
        fig.suptitle(f"Tracking Animation, t={t[frame]:.2f}", fontsize=14)
        fig.tight_layout()

    animation = FuncAnimation(fig, update, frames=len(t), interval=1000 / fps)
    animation.save(output_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
