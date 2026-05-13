"""Compatibility system module for the hedge-execution plant.

The concrete plant helpers live in ``execution.plant`` because the domain model
is an execution problem. This module keeps the ACM project layout close to the
previous projects, where system definitions live under ``src/systems``.
"""

from execution.plant import physical_initial_state, state_diagnostics

__all__ = ["physical_initial_state", "state_diagnostics"]

