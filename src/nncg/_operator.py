"""The operator/right-hand-side precondition shared by every solver entry point and the certificate."""

from __future__ import annotations

from cvx.linalg import SymmetricOperator, Vector

_NEEDS_OPERATOR = (
    "the quadratic term must be a cvx.linalg.SymmetricOperator: wrap a dense SPD "
    "array in DenseOperator(a), or pass GramOperator(M, ridge) for A = M'M + ridge*I"
)


def require_operator(a: SymmetricOperator, b: Vector) -> None:
    """Validate that ``a`` is a symmetric operator whose dimension matches ``b``.

    Args:
        a: The quadratic term, expected to be a :class:`cvx.linalg.SymmetricOperator`.
        b: The linear term ``b``.

    Raises:
        TypeError: When ``a`` is not a :class:`cvx.linalg.SymmetricOperator`.
        ValueError: When the operator dimension does not match ``len(b)``.
    """
    if not isinstance(a, SymmetricOperator):
        raise TypeError(_NEEDS_OPERATOR)
    if a.n != len(b):
        msg = f"operator dimension {a.n} does not match len(b) = {len(b)}"
        raise ValueError(msg)
