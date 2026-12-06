"""Non-negative conjugate gradients: the active-set / block-principal-pivoting loop.

Solves the strictly convex non-negative quadratic program

    min_{x >= 0}  1/2 x^T A x - b^T x,        A symmetric positive definite,

and its equality-augmented variant with a general linear system ``B x = c``,
by wrapping a matrix-free inner solver in a primal-dual active-set outer loop.
The working-set toggles are the principal pivots of the linear complementarity
problem LCP(A, -b); guarding the fast block-pivot path with a least-index Bland
fallback gives unconditional finite termination at the unique global minimiser
— no non-degeneracy assumption (Theorem 5.1 of the accompanying paper). See
https://github.com/Jebel-Quant/mean_variance_solvers.

:class:`ActiveSetSolver` is the outer loop and the entry point. It knows nothing
about preconditioning: it asks its :class:`nncg.inner.InnerSolver` for a
per-free-block solve and drives the pivots around it. The quadratic term enters
as a :class:`cvx.linalg.SymmetricOperator`, accessed only through block products
— wrap an explicit SPD array in ``DenseOperator``, or pass ``GramOperator(M,
ridge)`` for ``A = M^T M + ridge I`` so the ``n x n`` matrix is never formed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
from cvx.linalg import Matrix, SymmetricOperator, Vector
from numpy.typing import NDArray

from ._active_set import Admissible, ReducedGradient, SubSolve, _drive
from ._equality import _eq_feasible, _full_row_rank, _independent_rows, _require_eq_shapes, _saddle_solve
from .certificate import _require_operator


class InnerSolver(Protocol):
    """The inner-solver interface the active-set loop depends on (dependency inversion).

    Structural (a :class:`typing.Protocol`): anything with a matching
    :meth:`solve` is an inner solver, so implementations need neither import
    nor subclass this — this module (the high-level loop) owns the interface, and
    the implementations depend on it, not the other way round. The built-ins live
    in :mod:`nncg.inner` (:class:`~nncg.inner.CG`, :class:`~nncg.inner.Jacobi`,
    :class:`~nncg.inner.Nystrom`, :class:`~nncg.inner.Exact`); further ones —
    Clarabel- or KKT-equation-based — live in Jebel-Quant/mean_variance_solvers.
    """

    def solve(self, op: SymmetricOperator, idx: NDArray[np.int_], rhs: Vector, x0: Vector | None) -> tuple[Vector, int]:
        """Solve the free-block system ``A[F, F] y = rhs``, warm-started at ``x0``.

        Returns the free-block solution and the inner iteration count (each
        direct solve counts as one). Called once per outer step by the
        bound-constrained loop, and once per ``p + 1`` right-hand side per outer
        step by the equality-augmented loop.
        """
        ...


@dataclass(frozen=True)
class ActiveSetConfig:
    """Configuration of the active-set outer loop (:class:`ActiveSetSolver`).

    Bundles the outer-loop knobs into one argument; the inner solver and its
    tolerances live in :class:`nncg.inner.InnerSolver`, and the warm start stays
    a separate argument.

    Attributes:
        tol: Threshold of the primal and dual KKT violator tests.
        p_max: Patience budget — non-improving batch steps tolerated before a
            least-index Bland fallback pivot. Any value gives finite termination.
        track: Record the visited free-set trajectory in ``Result.traj``.
        max_outer: Optional cap on outer steps; when hit, the current iterate is
            returned with ``converged=False``. Without a cap the loop still
            ends: it stops with ``converged=False`` when it revisits a state
            (free set, best violator count, patience), which the pivot rule
            would then repeat forever.
    """

    tol: float = 1e-8
    p_max: int = 3
    track: bool = False
    max_outer: int | None = None


@dataclass(frozen=True)
class Result:
    """Outcome of an active-set solve.

    Attributes:
        x: The minimiser (or the final iterate if ``converged`` is False).
        outer: Number of outer active-set steps taken.
        inner: Total inner (CG/PCG) iterations across all outer steps; each
            direct inner solve counts as one.
        fallback: Number of single pivots taken: least-index Bland fallbacks,
            and (equality-augmented solves) batch exchanges replaced by a
            single pivot or a swap because they would have broken the rank of
            ``B_F``.
        converged: True when the loop stopped at the sign tests *and* the
            natural residual is small, ``residual <= tol * max(1, max|b|)``.
            False when the ``max_outer`` cap stopped the loop first, when the
            loop revisited a state, when the sign tests passed but the residual
            is too large (a loose inner solve), or (equality-augmented solves)
            when the final iterate violates ``B x = c`` or every pivot and swap
            would break the rank of ``B_F``. ``converged`` bounds the residual, not the error: the
            error obeys ``||x - x*||_2 <= (1 + lambda_max(A)) / lambda_min(A)
            * ||min(x, s)||_2`` and can stay large on an ill-conditioned
            ``A`` (Proposition 5 of the accompanying paper).
        free: Boolean mask of the final free set.
        lam: Multipliers of the equality constraints (equality-augmented
            solves only; None otherwise).
        traj: The sequence of visited free sets as index tuples when
            trajectory tracking was requested; None otherwise.
        residual: Natural residual ``max_i |min(x_i, s_i)|`` of the final
            iterate, with ``s = A x - b`` (``s = A x - b - B^T lam`` for
            equality-augmented solves). NaN only for a hand-built ``Result``.
    """

    x: Vector
    outer: int
    inner: int
    fallback: int
    converged: bool
    free: NDArray[np.bool_]
    lam: Vector | None = None
    traj: list[tuple[int, ...]] | None = None
    residual: float = math.nan


@dataclass(frozen=True)
class ActiveSetSolver:
    """The primal-dual active-set outer loop for the non-negative quadratic program.

    Holds the outer-loop :class:`ActiveSetConfig` and an
    :class:`nncg.inner.InnerSolver`, and drives the guarded block-pivot loop
    around the per-free-block solve the inner solver provides. It never touches a
    preconditioner — everything about CG/PCG/Nyström lives in ``inner``.

    Attributes:
        inner: The inner solver for each free block — e.g. :class:`nncg.inner.CG`
            (plain CG), :class:`nncg.inner.Jacobi`, :class:`nncg.inner.Nystrom`
            or :class:`nncg.inner.Exact`.
        config: Outer-loop configuration (violator tolerance, patience,
            trajectory tracking, outer-step cap).

    Examples:
        ``A`` enters as an operator, never as a bare array:

        >>> import numpy as np
        >>> from cvx.linalg import DenseOperator
        >>> from nncg import ActiveSetSolver, CG, kkt_violation
        >>> a = DenseOperator(np.array([[2.0, 0.0], [0.0, 2.0]]))
        >>> b = np.array([2.0, -2.0])

        The unconstrained minimiser would be ``(1, -1)``, so the bound binds on
        the second coordinate and the loop returns ``(1, 0)`` with that
        coordinate active:

        >>> res = ActiveSetSolver(inner=CG()).solve(a, b)
        >>> res.converged
        True
        >>> bool(np.allclose(res.x, [1.0, 0.0]))
        True
        >>> res.free.tolist()
        [True, False]

        ``converged`` means the sign tests passed and the natural residual
        ``res.residual`` is within tolerance; :func:`nncg.kkt_violation` scores the
        iterate independently — zero certifies the unique global minimiser:

        >>> round(kkt_violation(a, b, res.x), 12)
        0.0

        Generic data never needs the Bland fallback; that it stayed dormant is
        reported rather than assumed:

        >>> res.fallback
        0

        Swap the inner solver freely — the outer loop is unchanged, and on this
        problem so is the answer:

        >>> from nncg import Exact
        >>> direct = ActiveSetSolver(inner=Exact()).solve(a, b)
        >>> bool(np.allclose(direct.x, res.x))
        True
    """

    inner: InnerSolver
    config: ActiveSetConfig = field(default_factory=ActiveSetConfig)

    def solve(
        self,
        a: SymmetricOperator,
        b: Vector,
        warm: tuple[NDArray[np.bool_], Vector] | None = None,
    ) -> Result:
        """Minimise ``1/2 x^T A x - b^T x`` over ``x >= 0`` by the active-set loop.

        Each free-block solve is delegated to :attr:`inner`; the reduced matrix
        is never materialised and ``A`` is never refactorised. The batch
        block-pivot fast path is guarded by a least-index Bland fallback, so
        with exact inner solves termination at the unique global minimiser is
        unconditional. With inexact (CG) inner solves the loop stops when the
        signs of ``x_F`` and ``s_B`` pass the tests, which a loose inner
        tolerance can reach far from the minimiser; the natural-residual check
        behind ``converged`` catches that.

        Args:
            a: The SPD operator ``A`` (a :class:`cvx.linalg.SymmetricOperator`) —
                ``DenseOperator`` for an explicit array, ``GramOperator(M, ridge)``
                for ``A = M^T M + ridge I`` whose Gram matrix is never formed.
            b: The linear term ``b``.
            warm: Optional ``(free_mask, x_prev)`` pair from a previous solve.
                Starts the loop from that free set and warm-starts every inner
                solve from the newest iterate (the :class:`nncg.inner.Exact`
                inner solver is direct, so it has nothing to seed but still
                starts from the warm free set) — across a support-stable
                parameter step the loop then terminates in a single outer step.

        Returns:
            A :class:`Result`. ``converged`` is True iff the sign tests passed
            at ``config.tol`` and the natural residual satisfies
            ``max|min(x, A x - b)| <= tol * max(1, max|b|)``. It certifies a
            small residual, not a small error; the error bound is
            ``||x - x*||_2 <= (1 + lambda_max(A)) / lambda_min(A) *
            ||min(x, A x - b)||_2``, so on an ill-conditioned ``A`` tighten the
            inner tolerance or check against that bound.

        Raises:
            TypeError: When ``a`` is not a :class:`cvx.linalg.SymmetricOperator`.
            ValueError: When the operator dimension does not match ``len(b)``, or
                on the inner solver's own conditions in
                :meth:`InnerSolver.solve`.
            NotImplementedError: When a diagonal-preconditioned inner solver
                (:class:`nncg.inner.Jacobi`) meets a backend without ``diag``
                (propagated from ``cvx.linalg``).
        """
        _require_operator(a, b)

        def sub_solve(idx: NDArray[np.int_], x0: Vector | None) -> tuple[Vector, Vector | None, int]:
            """Solve the reduced system ``A_F x_F = b_F`` with the chosen inner solver."""
            xf, k_step = self.inner.solve(a, idx, b[idx], x0)
            return xf, None, k_step

        def reduced_gradient(x: Vector, lam: Vector | None) -> Vector:  # noqa: ARG001
            """Return the reduced gradient ``s = A x - b``."""
            return a.matvec(x) - b

        return self._run(len(b), sub_solve, reduced_gradient, warm, _scale(b))

    def solve_eq(
        self,
        a: SymmetricOperator,
        b: Vector,
        b_eq: Matrix,
        c_eq: Vector,
        warm: tuple[NDArray[np.bool_], Vector] | None = None,
    ) -> Result:
        """Solve ``min 1/2 x^T A x - b^T x`` subject to ``x >= 0`` and ``B x = c``.

        On each free set the saddle system is solved by eliminating the
        multiplier ``lambda`` in R^p through the p-by-p Schur complement
        ``S = B_F A_F^{-1} B_F^T``: the ``p + 1`` right-hand sides share the
        operator ``A_F`` and are each one inner solve, then ``S lambda = c - B_F
        v0`` fixes the multipliers in closed form. The single normalisation
        ``1^T x = beta`` is the ``p = 1`` case.

        ``B_F`` must have full row rank on every visited free set for ``S`` to be
        invertible. A primal drop can remove columns of ``B_F`` and break this
        (for ``p > 1``, or a row of ``B`` with few non-zeros), so the pivots are
        guarded: a batch exchange that would leave ``B_F`` rank deficient is
        rejected in favour of a single least-index pivot, and single pivots that
        would do so are skipped. When every single pivot is rejected, a primal
        violator is swapped out against the bound index of smallest reduced
        gradient that keeps the rank. Only when no swap keeps it either does the
        loop stop with ``converged=False``. A rank-deficient ``B`` is first
        replaced by ``r = rank(B)`` independent rows spanning the same row space
        (``U_r^T B x = U_r^T c`` from the SVD ``B = U S V^T``), which has the same
        solutions when ``c`` is consistent; the multipliers are mapped back to
        one per row of ``B``. The guard only protects a free set of full row
        rank; on a warm-start free set that is rank deficient the multipliers
        fall back to least squares and the feasibility check below decides.

        Args:
            a: The SPD operator ``A`` (a :class:`cvx.linalg.SymmetricOperator`).
            b: The linear term ``b``.
            b_eq: Equality matrix ``B`` of shape ``(p, n)``; a rank-deficient
                ``B`` is reduced to independent rows (see above).
            c_eq: Equality right-hand side ``c`` of shape ``(p,)``.
            warm: Optional ``(free_mask, x_prev)`` pair from a previous solve.
                Starts the loop from that free set and seeds the ``v0`` solve of
                every saddle step from the newest iterate; the ``v1`` columns are
                re-solved cold (their right-hand sides are the rows of ``B_F``,
                unrelated to ``x_prev``). Across a support-stable parameter step
                the loop then terminates in a single outer step.

        Returns:
            A :class:`Result` with the multipliers in ``lam``. The reduced
            gradient underlying the dual test is ``s = A x - b - B^T lam``.
            ``converged`` requires the natural residual
            ``max|min(x, s)| <= tol * max(1, max|b|)`` as in :meth:`solve`, and
            additionally ``max|B x - c| <= tol * max(1, max|c|)``: a
            rank-deficient ``B`` with an inconsistent ``c`` can pass the KKT
            test while infeasible, and is returned with ``converged=False``
            rather than certified.

        Raises:
            TypeError: When ``a`` is not a :class:`cvx.linalg.SymmetricOperator`.
            ValueError: When the operator dimension does not match ``len(b)``,
                when ``b_eq`` is not of shape ``(p, n)`` or ``c_eq`` not of shape
                ``(p,)``, or on the inner solver's own conditions in
                :meth:`InnerSolver.solve`.
            NotImplementedError: When a diagonal-preconditioned inner solver
                (:class:`nncg.inner.Jacobi`) meets a backend without ``diag``
                (propagated from ``cvx.linalg``).
        """
        _require_operator(a, b)
        _require_eq_shapes(b_eq, c_eq, len(b))
        b_red, c_red, u_r = _independent_rows(b_eq, c_eq)

        def sub_solve(idx: NDArray[np.int_], x0: Vector | None) -> tuple[Vector, Vector | None, int]:
            """Solve the saddle system on the free set via the p-by-p Schur complement."""
            return _saddle_solve(self.inner, a, b, b_red, c_red, idx, x0)

        def reduced_gradient(x: Vector, lam: Vector | None) -> Vector:
            """Return the constrained reduced gradient ``s = A x - b - B^T lam``."""
            correction = b_red.T @ lam if lam is not None else np.zeros_like(b)
            return a.matvec(x) - b - correction

        p = b_red.shape[0]

        def full_row_rank(free: NDArray[np.bool_]) -> bool:
            """Return whether ``B_F`` keeps full row rank ``p`` on the free mask."""
            return _full_row_rank(b_red[:, free], p)

        result = self._run(len(b), sub_solve, reduced_gradient, warm, _scale(b), full_row_rank)
        if u_r is not None and result.lam is not None:
            result = replace(result, lam=u_r @ result.lam)
        if result.converged and not _eq_feasible(b_eq, c_eq, result.x, self.config.tol):
            return replace(result, converged=False)
        return result

    def _run(
        self,
        n: int,
        sub_solve: SubSolve,
        reduced_gradient: ReducedGradient,
        warm: tuple[NDArray[np.bool_], Vector] | None,
        scale: float,
        admissible: Admissible | None = None,
    ) -> Result:
        """Run the guarded primal-dual active-set loop.

        The driver owns everything the termination proof depends on: the primal
        and dual violator tests, the batch exchange with its patience counter,
        and the least-index Bland fallback. What is solved on each free set — a
        single reduced system (:meth:`solve`), or the equality-augmented saddle
        system (:meth:`solve_eq`) — enters through the ``sub_solve`` callback,
        with ``reduced_gradient`` supplying the matching dual test quantity. The
        thresholds (``tol``, ``p_max``, ``track``, ``max_outer``) are read from
        :attr:`config`.

        Args:
            n: Problem dimension.
            sub_solve: Callback ``(idx, x0) -> (x_F, lam, inner_iters)`` solving
                the subproblem on the free set ``idx``. ``x0`` is a warm inner
                guess restricted to ``idx`` (None on a cold start); ``lam`` are
                the equality multipliers (None for the bound-only problem).
            reduced_gradient: Callback ``(x, lam) -> s`` computing the reduced
                gradient that drives the dual violator test.
            warm: Optional ``(free_mask, x_prev)`` pair from a previous solve.
                Starts the loop from that free set and seeds every subproblem
                solve from the newest iterate.
            scale: Scale of the natural-residual test: ``converged`` requires
                ``residual <= tol * scale``.
            admissible: Optional guard on the free mask (the rank safeguard of
                :meth:`solve_eq`).

        Returns:
            A :class:`Result`; ``lam`` is whatever the last subproblem returned.
        """
        cfg = self.config
        out = _drive(cfg.tol, cfg.p_max, cfg.track, cfg.max_outer, n, sub_solve, reduced_gradient, warm, admissible)
        return Result(
            x=out.x,
            outer=out.outer,
            inner=out.inner,
            fallback=out.fallback,
            converged=out.converged and out.residual <= cfg.tol * scale,
            free=out.free,
            lam=out.lam,
            traj=out.traj,
            residual=out.residual,
        )


def _scale(b: Vector) -> float:
    """Scale of the natural-residual test, ``max(1, max|b|)`` (as for ``B x = c``)."""
    return max(1.0, float(np.max(np.abs(b), initial=0.0)))
