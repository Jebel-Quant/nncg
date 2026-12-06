"""Primal-dual active-set primitives for the driver loop in :mod:`nncg.solver`.

The pure working-set algebra the outer loop is built from, factored out of the
:class:`~nncg.solver.ActiveSetSolver` orchestration: seeding the free set from a
cold or warm start (:func:`_init_active_set`), splitting the KKT violators into
primal and dual sets (:func:`_violators`), applying one guarded working-set pivot
(:func:`_pivot`), and the per-outer-step scaffolding (:func:`_init_run_state`,
:func:`_solve_free_set`). None of it knows about preconditioning or the inner
solver — it operates on boolean free masks and index arrays alone.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from cvx.linalg import Vector
from numpy.typing import NDArray

SubSolve = Callable[[NDArray[np.int_], "Vector | None"], "tuple[Vector, Vector | None, int]"]
"""Subproblem solve on a free set: ``(idx, x0) -> (x_F, lam, inner_iters)``."""

ReducedGradient = Callable[["Vector", "Vector | None"], "Vector"]
"""Reduced gradient of the subproblem: ``(x, lam) -> s``."""

Admissible = Callable[[NDArray[np.bool_]], bool]
"""Guard on a free mask, e.g. ``B_F`` has full row rank: ``free -> ok``."""


class _DriveOutcome(NamedTuple):
    """Raw outcome of :func:`_drive`, field for field what :class:`nncg.solver.Result` carries.

    Named rather than positional so the caller cannot silently swap the three
    adjacent ``int`` counters. Kept here, not in :mod:`nncg.solver`, so this
    module need not depend on :class:`~nncg.solver.Result`.

    Attributes:
        x: Final iterate.
        outer: Outer (active-set) steps taken.
        inner: Total inner iterations across all subproblem solves.
        fallback: Number of least-index Bland fallback pivots fired.
        converged: Whether the violator tests passed before the outer cap (and
            before the rank guard rejected every pivot, or a state repeated).
        free: Final free mask.
        lam: Equality multipliers from the last subproblem (None if bound-only).
        traj: Visited free-set trajectory when tracked, else None.
        residual: Natural residual ``max_i |min(x_i, s_i)|`` of the final
            iterate, ``s`` the reduced gradient of its subproblem.
    """

    x: Vector
    outer: int
    inner: int
    fallback: int
    converged: bool
    free: NDArray[np.bool_]
    lam: Vector | None
    traj: list[tuple[int, ...]] | None
    residual: float


def _init_active_set(n: int, warm: tuple[NDArray[np.bool_], Vector] | None) -> tuple[NDArray[np.bool_], Vector | None]:
    """Seed the free set and inner warm guess for the outer loop.

    Cold (``warm is None``): everything free (``F = {1..n}``) with no inner
    guess. Warm: a copy of the previous free mask and the previous iterate as
    the seed for every subproblem solve.
    """
    if warm is None:
        return np.ones(n, dtype=bool), None  # F = {1..n} initially
    return warm[0].copy(), warm[1]


def _violators(
    free: NDArray[np.bool_], x: Vector, s: Vector, tol: float
) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.int_]]:
    """Split the KKT violators at tolerance ``tol`` into primal and dual sets.

    Returns ``(prim, dual, viol)``: ``prim`` (set ``D``) are free indices whose
    primal value went negative, ``dual`` (set ``V``) are bound indices whose
    reduced gradient went negative, and ``viol`` is their concatenation. An empty
    ``viol`` certifies the KKT conditions at the unique global minimiser.
    """
    prim = np.flatnonzero(free & (x < -tol))  # D: free but negative
    dual = np.flatnonzero((~free) & (s < -tol))  # V: bound but s < 0
    return prim, dual, np.concatenate([prim, dual])


def _single_pivot(
    free: NDArray[np.bool_],
    viol: NDArray[np.int_],
    admissible: Admissible | None,
) -> bool:
    """Toggle the least-index violator whose toggle keeps the free set admissible.

    Without a guard (``admissible is None``) this is the plain least-index Bland
    pivot on ``min(viol)``. With a guard, a violator is skipped when toggling it
    alone would make the free set inadmissible; adding an index never removes a
    column of ``B_F``, so in the equality loop only primal drops are skipped.

    Returns:
        True when a pivot was applied, False when the guard rejected every
        single toggle (``free`` is then left unchanged).
    """
    for i in np.sort(viol):
        free[i] = not free[i]
        if admissible is None or admissible(free):
            return True
        free[i] = not free[i]  # rejected: undo and try the next index
    return False


def _swap_pivot(
    free: NDArray[np.bool_],
    prim: NDArray[np.int_],
    s: Vector,
    admissible: Admissible,
) -> bool:
    """Drop a primal violator and add a bound index in one step, keeping the guard.

    The last resort when the guard rejects every single toggle: in the equality
    loop that means every violator is a primal drop that would leave ``B_F``
    rank deficient. For the least-index primal violator ``i`` whose partner
    exists, ``i`` is dropped and the bound index ``j`` with the smallest reduced
    gradient ``s_j`` (least index on ties) among those that restore the guard is
    added in its place.

    Returns:
        True when a swap was applied, False when no pair keeps the free set
        admissible (``free`` is then left unchanged).
    """
    for i in np.sort(prim):
        free[i] = False
        bound = np.flatnonzero(~free)
        bound = bound[bound != i]
        for j in bound[np.lexsort((bound, s[bound]))]:
            free[j] = True
            if admissible(free):
                return True
            free[j] = False
        free[i] = True
    return False


def _pivot(
    free: NDArray[np.bool_],
    prim: NDArray[np.int_],
    dual: NDArray[np.int_],
    viol: NDArray[np.int_],
    n_bar: int,
    patience: int,
    p_max: int,
    admissible: Admissible | None = None,
    s: Vector | None = None,
) -> tuple[int, int, int, bool]:
    """Apply one working-set pivot, mutating ``free`` in place.

    Takes the fast batch exchange — drop every primal violator ``D``, add every
    dual violator ``V`` — while the violator count strictly drops below ``n_bar``
    (patience reset to ``p_max``) or patience remains (decremented). Once patience
    is exhausted without progress it falls back to a single least-index Bland
    pivot, the load-bearing anti-cycling guarantee behind finite termination.

    The optional ``admissible`` guard is the equality-augmented loop's rank
    safeguard (``B_F`` keeps full row rank): a free set that is admissible before
    the pivot stays admissible after it. A batch exchange that would break the
    guard is rejected in favour of a single pivot, and the single pivot skips
    violators whose toggle would break it. A free set that is inadmissible to
    begin with (a warm start) is not guarded. When the guard rejects every single
    toggle and ``s`` is given, :func:`_swap_pivot` pairs a primal drop with an
    add that keeps the free set admissible.

    Returns the updated ``(n_bar, patience, fallback_increment, stuck)``. The
    increment is 1 when a single pivot or a swap fired (the Bland fallback, or a
    batch exchange rejected by the guard) and 0 on the batch fast path; ``stuck``
    is True when the guard rejected every candidate and ``free`` is unchanged.
    """
    guard = admissible if admissible is not None and admissible(free) else None
    n_viol = viol.size
    if n_viol < n_bar or patience > 0:  # fast path: progress, or patience remains
        trial = free.copy()
        trial[prim] = False  # batch exchange: drop all D, add all V
        trial[dual] = True
        if guard is None or guard(trial):
            if n_viol < n_bar:
                n_bar = n_viol
                patience = p_max
            else:
                patience -= 1
            free[:] = trial
            return n_bar, patience, 0, False
    # anti-cycling fallback, or a batch exchange the guard rejected: a single
    # least-index pivot among the admissible ones
    if _single_pivot(free, viol, guard):
        return n_bar, patience, 1, False
    if guard is not None and s is not None and _swap_pivot(free, prim, s, guard):
        return n_bar, patience, 1, False
    return n_bar, patience, 0, True


def _init_run_state(
    n: int, track: bool, max_outer: int | None, warm: tuple[NDArray[np.bool_], Vector] | None
) -> tuple[NDArray[np.bool_], Vector | None, list[tuple[int, ...]] | None, float]:
    """Seed the free set, inner guess, trajectory log and outer-iteration cap.

    Delegates the free set and warm inner guess to :func:`_init_active_set`,
    allocates the trajectory list only when ``track`` is set, and resolves
    ``max_outer`` (``None`` for uncapped) into a numeric loop bound so the
    driver's ``while`` condition stays branch-free.

    Returns:
        ``(free, x_guess, traj, cap)``: the initial free mask, the inner warm
        guess (``None`` on a cold start), the trajectory list (or ``None``),
        and the outer-iteration cap (``math.inf`` when uncapped).
    """
    free, x_guess = _init_active_set(n, warm)
    traj: list[tuple[int, ...]] | None = [] if track else None
    cap = math.inf if max_outer is None else max_outer
    return free, x_guess, traj, cap


def _solve_free_set(
    free: NDArray[np.bool_],
    n: int,
    sub_solve: SubSolve,
    x_guess: Vector | None,
    traj: list[tuple[int, ...]] | None,
) -> tuple[Vector, Vector | None, int]:
    """Solve the subproblem on the current free set and scatter it into ``R^n``.

    Records the free set on ``traj`` when tracking, seeds the inner solve
    from ``x_guess`` restricted to the free set (cold when ``None``), and
    places the returned free-block solution back into a full zero vector.

    Args:
        free: Boolean free-set mask over the ``n`` variables.
        n: Problem dimension.
        sub_solve: Subproblem callback ``(idx, x0) -> (x_F, lam, inner_iters)``.
        x_guess: Inner warm guess over all variables, or ``None`` (cold).
        traj: Trajectory list to append the free set to, or ``None``.

    Returns:
        ``(x, lam, inner_iters)``: the full-length iterate, the equality
        multipliers (``None`` for the bound-only problem), and the inner
        iteration count from the callback.
    """
    idx = np.flatnonzero(free)
    if traj is not None:
        traj.append(tuple(idx.tolist()))
    x0 = x_guess[idx] if x_guess is not None else None
    xf, lam, k_step = sub_solve(idx, x0)
    x: Vector = np.zeros(n)
    x[idx] = xf
    return x, lam, k_step


def _drive(
    tol: float,
    p_max: int,
    track: bool,
    max_outer: int | None,
    n: int,
    sub_solve: SubSolve,
    reduced_gradient: ReducedGradient,
    warm: tuple[NDArray[np.bool_], Vector] | None,
    admissible: Admissible | None = None,
) -> _DriveOutcome:
    """Run the guarded primal-dual active-set loop and return its raw outcome.

    Owns everything the termination proof depends on: the primal and dual
    violator tests (:func:`_violators`), the batch exchange with its patience
    counter and the least-index Bland fallback (:func:`_pivot`). What is solved
    on each free set enters through ``sub_solve``, with ``reduced_gradient``
    supplying the matching dual test quantity; the thresholds come straight from
    :class:`nncg.solver.ActiveSetConfig`. Returns a :class:`_DriveOutcome` so this
    module need not depend on :class:`nncg.solver.Result` — the caller wraps it.

    Args:
        tol: Violator tolerance of the primal and dual KKT tests.
        p_max: Patience budget before the least-index Bland fallback pivot.
        track: Record the visited free-set trajectory.
        max_outer: Optional cap on outer steps (``None`` for uncapped).
        n: Problem dimension.
        sub_solve: Callback ``(idx, x0) -> (x_F, lam, inner_iters)`` solving the
            subproblem on the free set ``idx``.
        reduced_gradient: Callback ``(x, lam) -> s`` for the dual violator test.
        warm: Optional ``(free_mask, x_prev)`` pair from a previous solve.
        admissible: Optional guard on the free mask, passed to :func:`_pivot`
            (the equality loop's rank safeguard). When it rejects every
            candidate pivot and swap the loop stops with ``converged=False``.

    The loop also stops with ``converged=False`` when it revisits a state
    ``(free, n_bar, patience)``: the next pivot is a function of that state (up
    to the inner solver's warm start), so it would repeat the same steps
    forever. Without the guard this cannot happen with exact inner solves (the
    least-index rule terminates finitely); with it, it can, since no
    termination theorem covers the equality-augmented loop.

    Returns:
        A :class:`_DriveOutcome` with the final iterate, counters, free set and
        natural residual.
    """
    free, x_guess, traj, cap = _init_run_state(n, track, max_outer, warm)
    x: Vector = np.zeros(n)
    lam: Vector | None = None
    s: Vector | None = None
    n_bar, patience = n + 1, p_max
    outer = inner_total = fallback = 0
    converged = True
    seen: set[tuple[bytes, int, int]] = set()

    while outer < cap:
        state = (free.tobytes(), n_bar, patience)
        if state in seen:
            converged = False  # the pivot rule revisited a state: it would cycle
            break
        seen.add(state)
        x, lam, k_step = _solve_free_set(free, n, sub_solve, x_guess, traj)
        outer += 1
        inner_total += k_step
        if x_guess is not None:
            x_guess = x  # warm mode: newest iterate seeds the next reduced solve
        s = reduced_gradient(x, lam)
        prim, dual, viol = _violators(free, x, s, tol)
        if viol.size == 0:
            break  # violator tests pass; the caller checks the natural residual
        n_bar, patience, fired, stuck = _pivot(free, prim, dual, viol, n_bar, patience, p_max, admissible, s)
        fallback += fired
        if stuck:
            converged = False  # the rank guard rejected every pivot
            break
    else:
        converged = False  # outer cap reached without certifying KKT

    if s is None:  # no outer step was taken (max_outer = 0)
        s = reduced_gradient(x, lam)
    return _DriveOutcome(
        x=x,
        outer=outer,
        inner=inner_total,
        fallback=fallback,
        converged=converged,
        free=free,
        lam=lam,
        traj=traj,
        residual=_natural_residual(x, s),
    )


def _natural_residual(x: Vector, s: Vector) -> float:
    """Return the natural residual ``max_i |min(x_i, s_i)|`` of the complementarity system.

    Zero exactly at the solution of ``x >= 0, s >= 0, x's = 0``; for the
    bound-constrained problem it bounds the error a posteriori by
    ``||x - x*||_2 <= (1 + lambda_max(A)) / lambda_min(A) * ||min(x, s)||_2``.
    """
    return float(np.max(np.abs(np.minimum(x, s)), initial=0.0))
