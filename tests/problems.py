"""Planted-optimum problem generators.

Synthetic SPD test families with a known optimum in closed form: a
complementary pair ``(x*, s*)`` is planted and ``b = A x* - s*``, so
``(x*, s*)`` solves the LCP and ``x*`` is the unique minimiser. These power
the package's test suite and the numerical study of the accompanying paper —
planting a known optimum is the honest way to test any bound-constrained QP
solver. They live outside the installed package, next to the tests, and stay
importable from here for later experiments and notebooks.
"""

from __future__ import annotations

import numpy as np
from cvx.linalg import Matrix, Vector


def make_problem(
    n: int,
    kappa: float,
    support_frac: float = 0.5,
    seed: int = 0,
) -> tuple[Matrix, Vector, Vector, Vector]:
    """Random SPD problem with prescribed condition number and planted optimum.

    ``A = Q diag(eig) Q^T`` with Haar-random ``Q`` and a geometric spectrum on
    ``[1, kappa]``. A support of size ``round(support_frac * n)`` is chosen;
    ``x*`` is positive there and zero elsewhere, ``s*`` is zero there and
    positive elsewhere, and ``b = A x* - s*``.

    Args:
        n: Problem dimension.
        kappa: Spectral condition number of ``A``.
        support_frac: Fraction of indices in the optimal support.
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, x_star, s_star)``; ``x_star`` is the unique
        minimiser of ``min_{x>=0} 1/2 x^T A x - b^T x`` and ``s_star`` its
        reduced gradient.
    """
    rng = np.random.default_rng(seed)
    eig = np.geomspace(1.0, kappa, n)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = (q * eig) @ q.T
    a = 0.5 * (a + a.T)

    k = max(1, round(support_frac * n))
    perm = rng.permutation(n)
    supp = perm[:k]

    x_star = np.zeros(n)
    x_star[supp] = rng.uniform(0.5, 1.5, size=k)
    s_star = np.zeros(n)
    off = perm[k:]
    s_star[off] = rng.uniform(0.5, 1.5, size=n - k)
    b = a @ x_star - s_star
    return a, b, x_star, s_star


def make_eq_problem(
    n: int,
    kappa: float,
    p: int,
    support_frac: float = 0.5,
    seed: int = 0,
) -> tuple[Matrix, Vector, Matrix, Vector, Vector, Vector, Vector]:
    """Equality-augmented planted problem for ``min f(x)`` s.t. ``Bx = c``, ``x >= 0``.

    Plants ``(x*, lambda*, s*)`` satisfying the KKT system: ``x* > 0`` on a
    support of size at least ``p + 1`` (so ``B_F`` has full row rank
    generically), ``s* = 0`` there and positive off it, ``lambda*`` arbitrary;
    then ``b = A x* - B^T lambda* - s*`` and ``c = B x*``.

    Args:
        n: Problem dimension.
        kappa: Spectral condition number of ``A``.
        p: Number of equality constraints (rows of ``B``).
        support_frac: Fraction of indices in the optimal support.
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, B, c, x_star, lam_star, s_star)``.
    """
    rng = np.random.default_rng(seed)
    eig = np.geomspace(1.0, kappa, n)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = (q * eig) @ q.T
    a = 0.5 * (a + a.T)
    k = max(p + 1, round(support_frac * n))
    perm = rng.permutation(n)
    supp, off = perm[:k], perm[k:]
    x_star = np.zeros(n)
    x_star[supp] = rng.uniform(0.5, 1.5, size=k)
    s_star = np.zeros(n)
    s_star[off] = rng.uniform(0.5, 1.5, size=n - k)
    b_eq = rng.standard_normal((p, n))
    lam_star = rng.standard_normal(p)
    b = a @ x_star - b_eq.T @ lam_star - s_star
    c_eq = b_eq @ x_star
    return a, b, b_eq, c_eq, x_star, lam_star, s_star


def make_simplex_problem(
    n: int,
    kappa: float,
    beta: float = 1.0,
    support_frac: float = 0.5,
    seed: int = 0,
) -> tuple[Matrix, Vector, float, Vector, float, Vector]:
    """Planted optimum on the scaled simplex ``{x >= 0, 1^T x = beta}``.

    The ``p = 1`` equality-augmented plant whose single constraint is the
    all-ones normalisation ``1^T x = beta`` — the shared fixture for comparing
    the equality solvers (``ActiveSetSolver.solve_eq`` with ``B = 1^T``, OSQP, Clarabel)
    against the simplex-restricted first-order method (Duchi), which is defined
    only for this constraint. ``A`` is built as in :func:`make_problem`; a
    support of size at least two carries ``x* > 0`` rescaled to sum to
    ``beta``, ``s* = 0`` there and positive off it, ``lambda*`` is a scalar,
    and ``b = A x* - lambda* 1 - s*``.

    Args:
        n: Problem dimension.
        kappa: Spectral condition number of ``A``.
        beta: Target of the normalisation ``1^T x = beta`` (the simplex scale).
        support_frac: Fraction of indices in the optimal support.
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, beta, x_star, lam_star, s_star)``; ``x_star`` is the
        unique minimiser of ``min 1/2 x^T A x - b^T x`` over
        ``{x >= 0, 1^T x = beta}`` and ``lam_star`` its scalar multiplier.
    """
    if beta <= 0.0:
        msg = "beta must be positive"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    eig = np.geomspace(1.0, kappa, n)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = (q * eig) @ q.T
    a = 0.5 * (a + a.T)

    k = max(2, round(support_frac * n))
    perm = rng.permutation(n)
    supp, off = perm[:k], perm[k:]
    x_star = np.zeros(n)
    x_star[supp] = rng.uniform(0.5, 1.5, size=k)
    x_star[supp] *= beta / x_star[supp].sum()  # enforce 1^T x* = beta
    s_star = np.zeros(n)
    s_star[off] = rng.uniform(0.5, 1.5, size=n - k)
    lam_star = float(rng.standard_normal())
    b = a @ x_star - lam_star * np.ones(n) - s_star
    return a, b, beta, x_star, lam_star, s_star


def make_adversarial(
    n: int,
    seed: int = 0,
    noise: float = 1e-2,
    ridge: float = 1e-6,
) -> tuple[Matrix, Vector]:
    """Anti-correlated design on which the unguarded batch path cycles.

    Columns arrive in near-anti-parallel pairs, ``M = [M0, -M0 + noise * E]``,
    so pushing a variable to its bound flips the sign of its partner and a
    batch exchange systematically over-shoots. Pure block principal pivoting
    (no fallback) cycles on a sizeable fraction of seeds; the guarded loop
    terminates on all of them. The ridge keeps ``A`` a P-matrix.

    Args:
        n: Problem dimension (must be even).
        seed: Seed of the random generator.
        noise: Size of the perturbation breaking exact anti-parallelism.
        ridge: Diagonal shift keeping ``A`` strictly positive definite.

    Returns:
        The pair ``(A, b)``. No optimum is planted; certify a solve with
        :func:`nncg.certificate.kkt_violation`.
    """
    rng = np.random.default_rng(seed)
    m0 = rng.standard_normal((n, n // 2))
    m = np.hstack([m0, -m0 + noise * rng.standard_normal((n, n // 2))])
    a = m.T @ m + ridge * np.eye(n)
    return a, m.T @ rng.standard_normal(n)


def make_scaled_eq_problem(
    n: int,
    kappa_core: float,
    spread: float,
    p: int,
    support_frac: float = 0.5,
    seed: int = 0,
) -> tuple[Matrix, Vector, Matrix, Vector, Vector, Vector, Vector]:
    """Equality-augmented planted problem under a bad diagonal scaling.

    Combines :func:`make_eq_problem`'s planted KKT triple with
    :func:`make_scaled_problem`'s ill-conditioned-by-scaling ``A``: a
    well-conditioned core (condition number ``kappa_core``) wrapped in a
    diagonal scaling ``D`` spanning ``[1, spread]``. Jacobi preconditioning
    removes the scaling, so PCG inner solves run at the core's conditioning
    while plain CG pays for the full spread — the equality-constrained analogue
    of the ``make_scaled_problem`` preconditioning win.

    Args:
        n: Problem dimension.
        kappa_core: Condition number of the unscaled core.
        spread: Ratio between the largest and smallest diagonal scale.
        p: Number of equality constraints (rows of ``B``).
        support_frac: Fraction of indices in the optimal support.
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, B, c, x_star, lam_star, s_star)``.
    """
    rng = np.random.default_rng(seed)
    eig = np.geomspace(1.0, kappa_core, n)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    core = 0.5 * ((q * eig) @ q.T + ((q * eig) @ q.T).T)
    d = rng.permutation(np.geomspace(1.0, spread, n))
    a = core * np.sqrt(np.outer(d, d))
    k = max(p + 1, round(support_frac * n))
    perm = rng.permutation(n)
    supp, off = perm[:k], perm[k:]
    x_star = np.zeros(n)
    x_star[supp] = rng.uniform(0.5, 1.5, size=k)
    s_star = np.zeros(n)
    s_star[off] = rng.uniform(0.5, 1.5, size=n - k)
    b_eq = rng.standard_normal((p, n))
    lam_star = rng.standard_normal(p)
    b = a @ x_star - b_eq.T @ lam_star - s_star
    c_eq = b_eq @ x_star
    return a, b, b_eq, c_eq, x_star, lam_star, s_star


def make_scaled_problem(
    n: int,
    kappa_core: float,
    spread: float,
    support_frac: float = 0.5,
    seed: int = 0,
) -> tuple[Matrix, Vector, Vector]:
    """Well-conditioned core under a bad diagonal scaling, with planted optimum.

    ``A = D^{1/2} (Q Lambda Q^T) D^{1/2}`` with the entries of ``D`` spread
    over ``[1, spread]``. Jacobi preconditioning removes the scaling, so PCG
    runs at the core's condition number regardless of the spread while plain
    CG pays for it in full.

    Args:
        n: Problem dimension.
        kappa_core: Condition number of the unscaled core.
        spread: Ratio between the largest and smallest diagonal scale.
        support_frac: Fraction of indices in the optimal support.
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, x_star)``.
    """
    rng = np.random.default_rng(seed)
    eig = np.geomspace(1.0, kappa_core, n)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    core = 0.5 * ((q * eig) @ q.T + ((q * eig) @ q.T).T)
    d = rng.permutation(np.geomspace(1.0, spread, n))
    a = core * np.sqrt(np.outer(d, d))
    k = max(1, round(support_frac * n))
    perm = rng.permutation(n)
    x_star = np.zeros(n)
    x_star[perm[:k]] = rng.uniform(0.5, 1.5, size=k)
    s_star = np.zeros(n)
    s_star[perm[k:]] = rng.uniform(0.5, 1.5, size=n - k)
    return a, a @ x_star - s_star, x_star


def make_deriv2_nnls(n: int, alpha: float, noise: float = 1e-3, seed: int = 0) -> tuple[Matrix, Vector, float]:
    """Tikhonov-regularised NNLS on Hansen's ``deriv2`` test problem (no planted optimum).

    ``M`` is the Galerkin discretisation of the Green's function of the second
    derivative on ``[0, 1]`` (Regularization Tools, example 1), the data are
    ``d = M t`` plus Gaussian noise of relative size ``noise``, and the problem is
    ``min_{x >= 0} 1/2 ||M x - d||^2 + beta/2 ||x||^2`` with ``beta = alpha
    ||M||_2^2``, so ``A = M^T M + beta I`` has condition number about
    ``1 + 1/alpha``. The minimiser is not known in closed form: compare against
    an exact-inner solve.

    Args:
        n: Problem dimension.
        alpha: Relative Tikhonov weight.
        noise: Relative size of the data noise.
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, lambda_min)`` with ``lambda_min = beta`` a lower bound
        on the smallest eigenvalue of ``A``.
    """
    h = 1.0 / n
    i = np.arange(1, n + 1)[:, None]
    j = np.arange(1, n + 1)[None, :]
    lower = np.where(j < i, h**2 * (j - 0.5) * ((i - 0.5) * h - 1.0), 0.0)
    m = lower + lower.T
    k = np.arange(1, n + 1)
    m[np.diag_indices(n)] = h**2 * ((k**2 - k + 0.25) * h - (k - 2.0 / 3.0))
    t = (np.arange(n) + 0.5) * h
    rng = np.random.default_rng(seed)
    d = m @ t
    d = d + noise * np.linalg.norm(d) / np.sqrt(n) * rng.standard_normal(n)
    beta = alpha * float(np.linalg.norm(m, 2)) ** 2
    a = m.T @ m + beta * np.eye(n)
    return a, m.T @ d, beta


def make_sparse_eq_problem(seed: int) -> tuple[Matrix, Vector, Matrix, Vector]:
    """Random feasible QP whose equality rows have only 1-3 non-zeros.

    With so few columns per row a primal drop often removes the last free column
    of a row, so the rank safeguard of ``solve_eq`` is exercised on most
    instances, and ``B`` itself is sometimes rank deficient. ``n`` is drawn from
    ``8..39``, ``p`` from ``2..5``; ``c = B x0`` for a random ``x0 >= 0``, so the
    problem is feasible. There is no planted optimum: compare against an
    exact-inner solve or check the KKT conditions.

    Args:
        seed: Seed of the random generator.

    Returns:
        The tuple ``(A, b, B, c)`` with ``A`` SPD of shape ``(n, n)``.
    """
    rng = np.random.default_rng(seed)
    n, p, k = int(rng.integers(8, 40)), int(rng.integers(2, 6)), int(rng.integers(1, 4))
    b_eq = np.zeros((p, n))
    for i in range(p):
        b_eq[i, rng.choice(n, k, replace=False)] = rng.uniform(0.5, 2.0, k)
    c_eq = b_eq @ np.abs(rng.standard_normal(n))
    m = rng.standard_normal((n, n))
    a = m.T @ m / n + 0.1 * np.eye(n)
    return a, 3.0 * rng.standard_normal(n), b_eq, c_eq
