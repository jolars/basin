r"""Compare installed Basin and SciPy entry points on known float64 solutions.

Run from the repository root in a virtual environment with NumPy, SciPy,
threadpoolctl, and Maturin. Install the release wheel you pass to --wheel.

    maturin build --release --locked --out target/python-scipy-bench/wheels
    python -m pip install target/python-scipy-bench/wheels/*.whl
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 7 \
        python crates/basin-python/benchmarks/compare.py \
        --wheel target/python-scipy-bench/wheels/*.whl

Choose an available CPU in place of 7. Use --verify-only for accuracy and
evaluation counts without timing. The baseline uses the versions recorded in
results/environment.json.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import basin
import numpy as np
import scipy
from scipy import optimize
from threadpoolctl import threadpool_info


@dataclass
class Case:
    name: str
    entry: str
    fun: object
    jac: object
    reference: object
    basin_options: dict
    scipy_options: dict
    parameter_tolerance: float
    value_tolerance: float
    bounds: tuple | None = None


def rosenbrock(x):
    gap = x[1:] - x[:-1] ** 2
    return np.sum(100.0 * gap**2 + (1.0 - x[:-1]) ** 2)


def rosenbrock_gradient(x):
    gap = x[1:] - x[:-1] ** 2
    gradient = np.zeros_like(x)
    gradient[:-1] = -400.0 * x[:-1] * gap + 2.0 * (x[:-1] - 1.0)
    gradient[1:] += 200.0 * gap
    return gradient


def rosenbrock2(x):
    a, b = x
    return (a - 1.0) ** 2 + 100.0 * (b - a * a) ** 2


def rosenbrock2_gradient(x):
    a, b = x
    gap = b - a * a
    return [2.0 * (a - 1.0) - 400.0 * a * gap, 200.0 * gap]


def bfgs_case(size, numerical=False):
    point = np.tile([-1.2, 1.0], size // 2)
    settings = {"gtol": 1e-7 if numerical else 1e-8, "maxiter": 1000}
    scipy_options = {
        "x0": point,
        "method": "BFGS",
        "options": {**settings, "norm": np.inf},
    }
    if numerical:
        scipy_options["jac"] = "3-point"
    return Case(
        f"BFGS Rosenbrock {size}D {'FD' if numerical else 'analytic'}",
        "minimize",
        rosenbrock2 if size == 2 else rosenbrock,
        None
        if numerical
        else (rosenbrock2_gradient if size == 2 else rosenbrock_gradient),
        np.ones(size),
        {"x0": point, "method": "BFGS", "options": settings},
        scipy_options,
        2e-6,
        1e-10,
    )


def box_quadratic_case(size=64):
    optimum = np.linspace(-0.75, 1.75, size)
    weights = np.geomspace(1.0, 100.0, size)
    lower, upper = np.zeros(size), np.ones(size)
    point = np.full(size, 0.5)
    options = {"maxiter": 1000, "gtol": 1e-8}
    scipy_options = {
        **options,
        "maxfun": 10000,
        "maxcor": 10,
        "ftol": 10 * np.finfo(float).eps,
    }

    def fun(x):
        delta = x - optimum
        return 0.5 * np.dot(delta, weights * delta)

    def jac(x):
        return weights * (x - optimum)

    common = {"x0": point, "method": "L-BFGS-B", "bounds": list(zip(lower, upper))}
    return Case(
        "L-BFGS-B box quadratic 64D",
        "minimize",
        fun,
        jac,
        np.clip(optimum, lower, upper),
        {**common, "options": options},
        {**common, "options": scipy_options},
        2e-6,
        1e-10,
        (lower, upper),
    )


def trf_case(name, fun, jac, start, reference, bounds=None):
    common = {"x0": start, "method": "trf", "gtol": 1e-8}
    if bounds is not None:
        common["bounds"] = bounds
    scipy_options = {
        **common,
        "max_nfev": 1000,
        "ftol": None,
        "xtol": None,
        "x_scale": 1.0,
        "tr_solver": "exact",
    }
    if jac is None:
        scipy_options["jac"] = "3-point"
    return Case(
        name,
        "least_squares",
        fun,
        jac,
        reference,
        {**common, "maxiter": 1000},
        scipy_options,
        2e-6,
        1e-7,
        bounds,
    )


def exponential_case(numerical=False):
    t = np.linspace(0.0, 4.0, 80)
    reference = np.array([3.0, 0.65, 0.25])
    data = reference[0] * np.exp(-reference[1] * t) + reference[2]
    bounds = (np.array([0.0, 0.0, -0.5]), np.array([5.0, 2.0, 2.0]))
    start = np.array([1.0, 1.3, 1.0])
    ones = np.ones_like(t)

    def fun(x):
        return x[0] * np.exp(-x[1] * t) + x[2] - data

    def jac(x):
        exponential = np.exp(-x[1] * t)
        return np.column_stack((exponential, -x[0] * t * exponential, ones))

    return trf_case(
        f"TRF bounded exponential 80x3 {'FD' if numerical else 'analytic'}",
        fun,
        None if numerical else jac,
        start,
        reference,
        bounds,
    )


def dense_case(rows, columns):
    rng = np.random.default_rng(42)
    design = rng.standard_normal((rows, columns)) / np.sqrt(rows)
    reference = np.linspace(-1.0, 1.0, columns)
    values = design @ reference

    def fun(x):
        return design @ x - values

    def jac(x):
        return design

    return trf_case(
        f"TRF dense linear {rows}x{columns}", fun, jac, np.zeros(columns), reference
    )


def cases():
    root_options = {
        "bracket": (0.0, 2.0),
        "method": "brentq",
        "xtol": 1e-12,
        "rtol": 4 * np.finfo(float).eps,
        "maxiter": 100,
    }
    nm_options = {
        "x0": np.array([-1.2, 1.0]),
        "method": "Nelder-Mead",
        "options": {"xatol": 1e-8, "fatol": 1e-8, "maxiter": 1000},
    }
    return [
        Case(
            "Brent root sqrt(2)",
            "root_scalar",
            lambda x: x * x - 2.0,
            None,
            math.sqrt(2.0),
            root_options,
            root_options,
            1e-12,
            3e-12,
        ),
        bfgs_case(2),
        bfgs_case(2, numerical=True),
        bfgs_case(20),
        box_quadratic_case(),
        Case(
            "Nelder-Mead Rosenbrock 2D",
            "minimize",
            rosenbrock2,
            None,
            np.ones(2),
            nm_options,
            nm_options,
            2e-6,
            1e-10,
        ),
        exponential_case(),
        exponential_case(numerical=True),
        dense_case(512, 32),
        dense_case(1024, 64),
    ]


def make_solver(library, case, fun, jac):
    module = basin if library == "Basin" else optimize
    kwargs = (case.basin_options if library == "Basin" else case.scipy_options).copy()
    if case.entry != "root_scalar":
        kwargs.setdefault("jac", jac)
    return partial(getattr(module, case.entry), fun, **kwargs)


def verify(library, case):
    function_calls = jac_calls = 0

    def counted_fun(x):
        nonlocal function_calls
        function_calls += 1
        return case.fun(x)

    def counted_jac(x):
        nonlocal jac_calls
        jac_calls += 1
        return case.jac(x)

    start = case.basin_options.get("x0")
    saved_start = None if start is None else start.copy()
    result = make_solver(
        library, case, counted_fun, counted_jac if case.jac else None
    )()
    if start is not None:
        np.testing.assert_array_equal(start, saved_start)
    violation = 0.0
    if case.entry == "root_scalar":
        parameter_error = abs(result.root - case.reference)
        value_error = abs(case.fun(result.root))
        success, reason = result.converged, result.flag
        iterations = result.iterations
    else:
        parameter_error = np.max(np.abs(result.x - case.reference))
        if case.entry == "least_squares":
            value_error = np.linalg.norm(case.fun(result.x))
        else:
            value_error = abs(case.fun(result.x) - case.fun(case.reference))
        if case.bounds is not None:
            lower, upper = case.bounds
            violation = max(0.0, np.max(lower - result.x), np.max(result.x - upper))
        success, reason = result.success, result.message
        iterations = getattr(result, "nit", None)
    meets_target = (
        parameter_error <= case.parameter_tolerance
        and value_error <= case.value_tolerance
        and violation <= 1e-12
    )
    return {
        "case": case.name,
        "library": library,
        "function_calls": function_calls,
        "analytic_derivative_calls": jac_calls,
        "derivative_requests": getattr(result, "njev", 0),
        "reported_function_calls": getattr(
            result, "nfev", getattr(result, "function_calls", None)
        ),
        "iterations": iterations,
        "success": bool(success),
        "reason": str(reason),
        "meets_target": bool(meets_target),
        "max_parameter_error": float(parameter_error),
        "value_error": float(value_error),
        "max_bound_violation": float(violation),
        "parameter_tolerance": case.parameter_tolerance,
        "value_tolerance": case.value_tolerance,
    }


def timed_batch(solve, count):
    wall = perf_counter_ns()
    cpu = process_time_ns()
    for _ in range(count):
        solve()
    cpu = process_time_ns() - cpu
    wall = perf_counter_ns() - wall
    return wall / count, cpu / count


def measure(case, samples):
    libraries = ("Basin", "SciPy")
    solvers = {lib: make_solver(lib, case, case.fun, case.jac) for lib in libraries}
    for _ in range(5):
        for solve in solvers.values():
            solve()
    batches = {}
    for library, solve in solvers.items():
        estimate, _ = timed_batch(solve, 5)
        batches[library] = max(1, min(5000, round(12e6 / estimate)))
    rows = []
    for sample in range(samples):
        order = libraries if sample % 2 == 0 else libraries[::-1]
        for library in order:
            count = batches[library]
            wall, cpu = timed_batch(solvers[library], count)
            rows.append(
                {
                    "case": case.name,
                    "sample": sample,
                    "library": library,
                    "solves_in_batch": count,
                    "wall_ns": wall,
                    "cpu_ns": cpu,
                }
            )
    return rows


def write_rows(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def settings(wheel):
    repo = Path.cwd()
    source_files = [repo / "Cargo.toml", repo / "Cargo.lock", repo / "pyproject.toml"]
    source_files += [
        p
        for p in (repo / "crates/basin-python").rglob("*")
        if p.suffix in {".rs", ".py", ".toml"}
    ]
    inputs = hashlib.sha256()
    for path in sorted(source_files):
        inputs.update(str(path.relative_to(repo)).encode())
        inputs.update(path.read_bytes())
    return {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "working_tree": subprocess.check_output(
            ["git", "status", "--short"], text=True
        ).splitlines(),
        "binding_sources_sha256": inputs.hexdigest(),
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "basin": basin.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cpu_model": next(
            line.partition(":")[2].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "blas": threadpool_info(),
        "command": sys.argv,
        "build": "maturin build --release --locked, workspace thin LTO, Vec<f64>/DenseMatrix",
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("target/python-scipy-bench"))
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    np.dot(np.ones(32), np.ones(32))
    metadata = settings(args.wheel)
    assert len(metadata["affinity"]) == 1, metadata["affinity"]
    assert all(pool["num_threads"] == 1 for pool in metadata["blas"]), metadata["blas"]
    print(
        f"Basin {basin.__version__}, SciPy {scipy.__version__}, NumPy {np.__version__}, Python {platform.python_version()}, CPU {metadata['affinity'][0]}"
    )
    diagnostics = []
    workloads = cases()
    for case in workloads:
        for library in ("Basin", "SciPy"):
            row = verify(library, case)
            diagnostics.append(row)
            print(
                f"{case.name:<36} {library:>5}  target={row['meets_target']}  "
                f"success={row['success']}  f={row['function_calls']:>4}  "
                f"jac={row['derivative_requests']!s:>4}  "
                f"xerr={row['max_parameter_error']:.3g}  "
                f"value_err={row['value_error']:.3g}",
                flush=True,
            )
    if args.verify_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "diagnostics.csv", diagnostics)
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    samples, summary = [], []
    for case in workloads:
        rows = measure(case, args.samples)
        samples.extend(rows)
        times = {}
        row = {"case": case.name}
        for lib in ("Basin", "SciPy"):
            observations = [sample for sample in rows if sample["library"] == lib]
            times[lib] = [sample["wall_ns"] / 1000.0 for sample in observations]
            p25, p75 = np.quantile(times[lib], [0.25, 0.75])
            row.update(
                {
                    f"{lib}_median_us": statistics.median(times[lib]),
                    f"{lib}_p25_us": float(p25),
                    f"{lib}_p75_us": float(p75),
                    f"{lib}_median_cpu_us": statistics.median(
                        sample["cpu_ns"] for sample in observations
                    )
                    / 1000.0,
                    f"{lib}_solves_in_batch": observations[0]["solves_in_batch"],
                }
            )
        ratios = [
            scipy_time / basin_time
            for scipy_time, basin_time in zip(
                times["SciPy"], times["Basin"], strict=True
            )
        ]
        row["paired_scipy_over_basin"] = statistics.median(ratios)
        ratio_p25, ratio_p75 = np.quantile(ratios, [0.25, 0.75])
        row["ratio_p25"], row["ratio_p75"] = float(ratio_p25), float(ratio_p75)
        summary.append(row)
        print(
            f"{case.name:<36} Basin {row['Basin_median_us']:>9.2f} µs  SciPy {row['SciPy_median_us']:>9.2f} µs  ratio {row['paired_scipy_over_basin']:>8.3g}x",
            flush=True,
        )
    write_rows(args.out / "samples.csv", samples)
    write_rows(args.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
