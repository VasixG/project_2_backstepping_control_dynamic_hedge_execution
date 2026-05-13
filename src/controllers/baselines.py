from __future__ import annotations

from typing import TYPE_CHECKING

from controllers.backstepping import BacksteppingController, ExecutionController
from core.types import Array
from execution.plant import state_diagnostics
from market.target import a_generator

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


class NoControlController(ExecutionController):
    def __init__(self):
        super().__init__(
            name="no_control",
            display_name="No control",
            c1_diagnostic=float("nan"),
            k_diagnostic=float("nan"),
        )

    def control(self, state: Array, t: float, p: HedgeExecutionParameters) -> float:
        _ = state
        _ = t
        _ = p
        return 0.0


class NaivePDController(ExecutionController):
    def __init__(self):
        super().__init__(
            name="naive_pd",
            display_name="Naive PD execution",
            c1_diagnostic=float("nan"),
            k_diagnostic=float("nan"),
        )

    def control(self, state: Array, t: float, p: HedgeExecutionParameters) -> float:
        _ = t
        d = state_diagnostics(state, p, c1=p.c1)
        return float(-p.naive_kp * d["e"] - p.naive_kd * d["r"])


class FeedforwardPDController(ExecutionController):
    def __init__(self):
        super().__init__(
            name="feedforward_pd",
            display_name="Feedforward PD, no backstepping",
            c1_diagnostic=float("nan"),
            k_diagnostic=float("nan"),
        )

    def control(self, state: Array, t: float, p: HedgeExecutionParameters) -> float:
        _ = t
        d = state_diagnostics(state, p, c1=p.c1)
        a_a = a_generator(d["X"], d["Y"], p)
        rate_error = d["r"] - d["A"]
        return float(
            p.gamma_r * d["r"]
            + p.chi_r * d["r"] ** 3
            + a_a
            - p.feedforward_kp * d["e"]
            - p.feedforward_kd * rate_error
        )


class WeakBacksteppingController(BacksteppingController):
    def __init__(self):
        super().__init__(
            c1=None,
            k=None,
            name="weak_backstepping",
            display_name="Weak-gain backstepping",
        )

    def _c1(self, p: HedgeExecutionParameters) -> float:
        return p.weak_c1

    def _k(self, p: HedgeExecutionParameters) -> float:
        return p.weak_k
