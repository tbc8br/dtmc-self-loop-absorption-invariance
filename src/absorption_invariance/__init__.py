"""Utilities for absorbing DTMC self-loop deformation experiments."""

from .core import (
    absorption_probabilities,
    alpha_deform,
    condition_number,
    corridor_chain,
    deloop,
    fundamental_matrix,
    mean_steps,
    validate_blocks,
    variance_steps,
    verify_invariance,
    verify_statewise_invariance,
)

__all__ = [
    "absorption_probabilities",
    "alpha_deform",
    "condition_number",
    "corridor_chain",
    "deloop",
    "fundamental_matrix",
    "mean_steps",
    "validate_blocks",
    "variance_steps",
    "verify_invariance",
    "verify_statewise_invariance",
]
