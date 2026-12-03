from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import inf
from operator import index
from typing import Any, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _basin

FloatArray = NDArray[np.float64]
MinimizeBounds = Iterable[tuple[float | None, float | None]]
LeastSquaresBounds = tuple[ArrayLike | None, ArrayLike | None]


@dataclass(frozen=True, slots=True, eq=False)
class OptimizeResult:
    """Final iterate, objective value, stopping status, and evaluation counts."""

    x: FloatArray
    fun: float
    success: bool
    status: int
    message: str
    nit: int
    nfev: int
    njev: int


@dataclass(frozen=True, slots=True, eq=False)
class LeastSquaresResult:
    """Final iterate, matching residuals, and half the sum of squared residuals.

    ``fun`` is ``None`` if the solver stops before evaluating a residual.
    """

    x: FloatArray
    fun: FloatArray | None
    cost: float
    success: bool
    status: int
    message: str
    nit: int
    nfev: int
    njev: int


@dataclass(frozen=True, slots=True)
class RootResult:
    """Root estimate, signed function value, final bracket, and stopping status."""

    root: float
    value: float
    bracket: tuple[float, float]
    converged: bool
    flag: str
    iterations: int
    function_calls: int


def minimize(
    fun: Callable[..., float],
    x0: ArrayLike,
    args: tuple[Any, ...] = (),
    *,
    method: str | None = None,
    jac: Callable[..., ArrayLike] | None = None,
    bounds: MinimizeBounds | None = None,
    options: Mapping[str, float | None] | None = None,
) -> OptimizeResult:
    """Minimize ``fun(x, *args)`` from a nonempty one-dimensional ``x0``.

    The default method is BFGS, or L-BFGS-B when ``bounds`` are supplied.
    Nelder-Mead is available for derivative-free, unbounded minimization.
    BFGS and L-BFGS-B estimate the gradient when ``jac`` is omitted.

    For L-BFGS-B, give a ``(lower, upper)`` pair per coordinate. Use ``None``
    for an open endpoint. The solver projects the starting point into the box.

    ``options`` accepts ``maxiter`` for all methods, ``gtol`` for BFGS and
    L-BFGS-B, and ``xatol`` and ``fatol`` for Nelder-Mead. ``gtol`` applies to
    the infinity norm of the gradient or projected gradient. ``xatol`` and
    ``fatol`` set the absolute simplex size and cost spread tolerances.
    """
    _check_callbacks(fun, jac)
    if method is None:
        method = "bfgs" if bounds is None else "l-bfgs-b"
    method = _method_name(method, ("bfgs", "l-bfgs-b", "nelder-mead"))
    if bounds is not None and method != "l-bfgs-b":
        raise ValueError("bounds require the L-BFGS-B method")
    if jac is not None and method == "nelder-mead":
        raise ValueError("jac is available for BFGS and L-BFGS-B")

    options = {} if options is None else options
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping")
    allowed = (
        {"maxiter", "xatol", "fatol"}
        if method == "nelder-mead"
        else {"maxiter", "gtol"}
    )
    unknown = options.keys() - allowed
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"unsupported options for {method} ({names})")

    start = _initial_point(x0)
    settings = {
        "method": method,
        "bounds": None if bounds is None else _minimize_bounds(bounds, start.size),
        "maxiter": _iteration_limit(options.get("maxiter")),
        "gtol": options.get("gtol"),
        "xatol": options.get("xatol"),
        "fatol": options.get("fatol"),
    }
    x, value, info = _basin.minimize(fun, start, tuple(args), jac, settings)
    return OptimizeResult(
        x,
        value,
        info.success,
        info.status,
        info.message,
        info.nit,
        info.nfev,
        info.njev,
    )


def least_squares(
    fun: Callable[..., ArrayLike],
    x0: ArrayLike,
    *,
    jac: Callable[..., ArrayLike] | None = None,
    bounds: LeastSquaresBounds | None = None,
    method: str = "trf",
    args: tuple[Any, ...] = (),
    gtol: float | None = None,
    maxiter: int | None = None,
) -> LeastSquaresResult:
    """Minimize half the sum of squares of the vector ``fun(x, *args)``.

    The trust-region reflective method (``"trf"``) accepts optional box bounds.
    Give ``bounds=(lower, upper)`` with a scalar or vector on each side. Use
    ``None`` for an open side or signed infinity for individual open endpoints.
    Equal endpoints fix a coordinate. The starting point must be feasible.

    If supplied, ``jac(x, *args)`` returns a dense array with one row per
    residual and one column per parameter. Otherwise Basin estimates it using
    finite differences. ``gtol`` sets the scaled gradient tolerance.
    """
    _method_name(method, ("trf",))
    _check_callbacks(fun, jac)
    start = _initial_point(x0)
    lower, upper = (None, None) if bounds is None else bounds
    settings = {
        "bounds": (
            _bound_side(lower, start.size, -inf),
            _bound_side(upper, start.size, inf),
        ),
        "gtol": gtol,
        "maxiter": _iteration_limit(maxiter),
    }
    x, residual, cost, info = _basin.least_squares(
        fun, start, tuple(args), jac, settings
    )
    return LeastSquaresResult(
        x,
        residual,
        cost,
        info.success,
        info.status,
        info.message,
        info.nit,
        info.nfev,
        info.njev,
    )


def root_scalar(
    fun: Callable[..., float],
    args: tuple[Any, ...] = (),
    *,
    bracket: tuple[float, float],
    method: str = "brentq",
    xtol: float | None = None,
    rtol: float | None = None,
    maxiter: int | None = None,
) -> RootResult:
    """Find a zero of a continuous scalar function using Brent's method.

    ``fun(x, *args)`` must return a finite scalar. Supply a finite bracket
    with an endpoint root or opposite signs. ``xtol`` and ``rtol`` control
    termination based on the bracket width.
    """
    _method_name(method, ("brentq",))
    _check_callbacks(fun, None)
    lower, upper = bracket
    root, value, final_bracket, converged, iterations, calls = _basin.root_scalar(
        fun, tuple(args), (lower, upper), xtol, rtol, _iteration_limit(maxiter)
    )
    flag = "converged" if converged else "maximum iterations reached"
    return RootResult(root, value, final_bracket, converged, flag, iterations, calls)


def _check_callbacks(fun: Callable, jac: Callable | None) -> None:
    if not callable(fun):
        raise TypeError("fun must be callable")
    if jac is not None and not callable(jac):
        raise TypeError("jac must be callable")


def _method_name(method: str, supported: tuple[str, ...]) -> str:
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    name = method.casefold()
    if name not in supported:
        raise ValueError(f"unknown method {method!r}")
    return name


def _real_array(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise TypeError(f"{name} must contain real values")
    return np.asarray(array, dtype=np.float64)


def _initial_point(x0: ArrayLike) -> FloatArray:
    point = _real_array(x0, "x0")
    if point.ndim != 1:
        raise ValueError("x0 must be a one-dimensional array")
    return np.require(point, requirements="A")


def _minimize_bounds(
    bounds: MinimizeBounds, size: int
) -> tuple[list[float], list[float]]:
    lower, upper = [], []
    for lo, hi in bounds:
        lower.append(-inf if lo is None else lo)
        upper.append(inf if hi is None else hi)
    lo = _real_array(lower, "lower bounds")
    hi = _real_array(upper, "upper bounds")
    if lo.shape != (size,) or hi.shape != (size,):
        raise ValueError("bounds must contain one pair per coordinate of x0")
    return lo.tolist(), hi.tolist()


def _bound_side(values: ArrayLike | None, size: int, unbounded: float) -> list[float]:
    if values is None:
        return [unbounded] * size
    side = _real_array(values, "bounds")
    if side.ndim == 0:
        return [side.item()] * size
    if side.shape != (size,):
        raise ValueError("bounds must be scalar or match the length of x0")
    return side.tolist()


def _iteration_limit(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, SupportsIndex):
        raise TypeError("maxiter must be an integer")
    limit = index(value)
    if not 0 <= limit < 2**64:
        raise ValueError("maxiter must be a nonnegative 64-bit integer")
    return limit
