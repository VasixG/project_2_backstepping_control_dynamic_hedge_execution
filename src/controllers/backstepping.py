from __future__ import annotations

from typing import TYPE_CHECKING

from core.types import Array
from execution.plant import state_diagnostics
from market.target import a_generator

if TYPE_CHECKING:
    from experiments.config import HedgeExecutionParameters


class ExecutionController:
    def __init__(
        self,
        name: str,
        display_name: str,
        c1_diagnostic: float,
        k_diagnostic: float,
    ):
        self.name = name
        self.display_name = display_name
        self.c1_diagnostic = c1_diagnostic
        self.k_diagnostic = k_diagnostic

    def control(self, state: Array, t: float, p: HedgeExecutionParameters) -> float:
        raise NotImplementedError


class BacksteppingController(ExecutionController):
    def __init__(
        self,
        c1: float | None = None,
        k: float | None = None,
        name: str = "proposed_backstepping",
        display_name: str = "Stochastic backstepping",
    ):
        self._c1_override = c1
        self._k_override = k
        self._name = name
        self._display_name = display_name

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._display_name

    def _c1(self, p: HedgeExecutionParameters) -> float:
        return p.c1 if self._c1_override is None else float(self._c1_override)

    def _k(self, p: HedgeExecutionParameters) -> float:
        return p.k if self._k_override is None else float(self._k_override)

    @property
    def c1_diagnostic(self) -> float:
        if self._c1_override is None:
            return float("nan")
        return float(self._c1_override)

    @property
    def k_diagnostic(self) -> float:
        if self._k_override is None:
            return float("nan")
        return float(self._k_override)

    def diagnostic_gains(self, p: HedgeExecutionParameters) -> tuple[float, float]:
        return self._c1(p), self._k(p)

    def control(self, state: Array, t: float, p: HedgeExecutionParameters) -> float:
        _ = t
        c1 = self._c1(p)
        k = self._k(p)
        d = state_diagnostics(state, p, c1=c1)
        a_a = a_generator(d["X"], d["Y"], p)
        return float(
            p.gamma_r * d["r"]
            + p.chi_r * d["r"] ** 3
            + a_a
            + c1**2 * d["e"]
            - d["e"]
            - (c1 + k) * d["z"]
        )
