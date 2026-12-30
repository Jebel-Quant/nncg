"""The projected-gradient pieces MPRGP steps along, and the longest step that stays feasible."""

from __future__ import annotations

import numpy as np
from cvx.linalg import Vector


def free_gradient(x: Vector, g: Vector) -> Vector:
    """Free gradient ``phi``: the gradient on the free set, zero on the active set.

    ``phi_i = g_i`` where ``x_i > 0`` (free) and ``0`` where ``x_i = 0`` (active).
    It drives the conjugate-gradient and expansion steps, which move only the
    free variables.
    """
    return np.where(x > 0.0, g, 0.0)


def chopped_gradient(x: Vector, g: Vector) -> Vector:
    """Chopped gradient ``beta``: the releasing part of the gradient on the active set.

    ``beta_i = min(g_i, 0)`` where ``x_i = 0`` (active) and ``0`` where
    ``x_i > 0`` (free). A negative gradient at a bound means the objective still
    decreases along the feasible ``+e_i`` direction, so the proportioning step
    follows ``beta`` to release such constraints.
    """
    return np.where(x > 0.0, 0.0, np.minimum(g, 0.0))


def reduced_free_gradient(x: Vector, g: Vector, alpha_bar: float) -> Vector:
    """Reduced free gradient ``phi~``: the free gradient capped by the feasible step.

    ``phi~_i = min(g_i, x_i / alpha_bar)`` on the free set and ``0`` on the active
    set. It measures the decrease a single ``alpha_bar`` projected-gradient step
    can realise on each free variable (a downhill move is limited by the distance
    ``x_i`` to the bound), and enters only the proportioning test.
    """
    return np.where(x > 0.0, np.minimum(g, x / alpha_bar), 0.0)


def max_feasible_step(x: Vector, p: Vector) -> float:
    """Largest ``alpha`` with ``x - alpha p >= 0``: ``min_{p_i > 0} x_i / p_i``.

    Only components that decrease (``p_i > 0``) can reach the bound; when none do,
    the whole ray is feasible and the step is unbounded (``+inf``).
    """
    decreasing = p > 0.0
    if not decreasing.any():
        return np.inf
    return float(np.min(x[decreasing] / p[decreasing]))
