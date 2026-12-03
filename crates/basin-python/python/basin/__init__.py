"""Numerical optimization for Python, powered by Basin."""

from importlib.metadata import version

from ._optimize import (
    LeastSquaresResult,
    OptimizeResult,
    RootResult,
    least_squares,
    minimize,
    root_scalar,
)

__all__ = [
    "LeastSquaresResult",
    "OptimizeResult",
    "RootResult",
    "__version__",
    "least_squares",
    "minimize",
    "root_scalar",
]

__version__ = version("basin-opt")
