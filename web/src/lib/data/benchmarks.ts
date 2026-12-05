/**
 * Typed view over the committed backend-benchmark results.
 *
 * `task bench:backends` and `task bench:trf` generate the JSON from Criterion's
 * output via `web/scripts/collect-benchmarks.ts`.
 * This module just types it and adds display metadata, mirroring the
 * typed-data-module idiom of `solvers.ts` and `problems.ts`.
 */
import rawData from "./backend-benchmarks.json";
import trfData from "./trf-backend-benchmarks.json";

/** Solvers exercised by the curated backend cases, plus `newuoa` and
 * `cobyla`, which appear only on the competitor page. */
export type Solver =
    | "gd"
    | "nm"
    | "lbfgs"
    | "bfgs"
    | "cmaes"
    | "lm"
    | "slsqp"
    | "gn"
    | "trf"
    | "newuoa"
    | "cobyla";
/** Linear-algebra backends. */
export type Backend =
    | "vec"
    | "nalgebra"
    | "ndarray"
    | "faer"
    | "nalgebra-lapack"
    | "ndarray-blas";

export interface BenchResult {
    solver: Solver;
    problem: string;
    n: number;
    backend: Backend;
    /** Mean estimate, nanoseconds. */
    ns: number;
    /** 95% confidence interval on the mean, nanoseconds. */
    lowNs: number;
    highNs: number;
}

export interface BackendBenchmarks {
    /** ISO date (YYYY-MM-DD) the results were measured. */
    generatedAt: string;
    env: {
        os: string;
        arch: string;
        cpu: string;
        openBlasThreadSettings: string;
    };
    /** Iteration cap for each solve. */
    iterations: number;
    results: BenchResult[];
}

export const BACKEND_BENCHMARKS = rawData as BackendBenchmarks;
export const TRF_BACKEND_BENCHMARKS = trfData as BackendBenchmarks & {
    env: { rayonThreads: string };
};

export function backendBenchmarksFor(solver: Solver): BackendBenchmarks {
    return solver === "trf" ? TRF_BACKEND_BENCHMARKS : BACKEND_BENCHMARKS;
}

export const SOLVER_ORDER: Solver[] = [
    "gd",
    "nm",
    "lbfgs",
    "bfgs",
    "cmaes",
    "lm",
    "gn",
    "slsqp",
    "trf",
];
export const BACKEND_ORDER: Backend[] = [
    "vec",
    "nalgebra",
    "ndarray",
    "faer",
    "nalgebra-lapack",
    "ndarray-blas",
];

export const SOLVER_LABELS: Record<Solver, string> = {
    gd: "Gradient Descent",
    nm: "Nelder–Mead",
    lbfgs: "L-BFGS",
    bfgs: "BFGS",
    cmaes: "CMA-ES",
    lm: "Levenberg–Marquardt",
    gn: "Gauss–Newton",
    slsqp: "SLSQP",
    trf: "Trust Region Reflective",
    newuoa: "NEWUOA",
    cobyla: "COBYLA",
};

/** Display names for the problems referenced by the curated cases. */
export const PROBLEM_LABELS: Record<string, string> = {
    rosenbrock: "Rosenbrock",
    exp_fit: "Exponential fit",
    quadratic_2d: "Constrained quadratic",
    ackley: "Ackley",
    styblinski: "Styblinski–Tang",
    levy: "Levy",
    rastrigin: "Rastrigin",
    sparselsq: "Sparse least-squares",
    denselsq: "Dense linear least squares",
};

/** One curated (solver, problem) benchmark case. */
export interface Case {
    solver: Solver;
    problem: string;
    /** One line on what the case demonstrates, especially *why* a backend is
     * present or absent. Shown under the card title. */
    blurb: string;
}

/**
 * The curated case set, in display order. {@link backendsFor} reads each
 * case's backend coverage from the generated data. Keep the cases in sync
 * with `CASE_ORDER` in `scripts/collect-benchmarks.ts`.
 */
export const CASES: Case[] = [
    {
        solver: "gd",
        problem: "rosenbrock",
        blurb: "First-order, vector tier only: runs on all four backends.",
    },
    {
        solver: "nm",
        problem: "ackley",
        blurb: "Derivative-free simplex, vector tier only: all four backends on a multimodal landscape.",
    },
    {
        solver: "lbfgs",
        problem: "styblinski",
        blurb: "Quasi-Newton in compact form (no dense matrix): all four backends.",
    },
    {
        solver: "bfgs",
        problem: "levy",
        blurb: "Dense rank-2 inverse-Hessian update on Levy across all four backends.",
    },
    {
        solver: "cmaes",
        problem: "rastrigin",
        blurb: "Seeded optimization on Rastrigin with a symmetric eigendecomposition. Includes nalgebra with LAPACK.",
    },
    {
        solver: "slsqp",
        problem: "rosenbrock",
        blurb: "Dense sequential quadratic programming on unconstrained Rosenbrock. All four backends use the same internal least-squares kernel; accuracy 1e-10, with a 200-iteration cap.",
    },
    {
        solver: "lm",
        problem: "denselsq",
        blurb: "Damped dense normal equations with a known solution. Includes nalgebra with LAPACK Cholesky.",
    },
    {
        solver: "gn",
        problem: "denselsq",
        blurb: "Undamped dense normal equations on the same linear least-squares problem. Includes nalgebra with LAPACK Cholesky.",
    },
    {
        solver: "trf",
        problem: "denselsq",
        blurb: "Dense linear least squares with analytic Jacobians. Compares four pure-Rust backends and two LAPACK configurations.",
    },
    {
        solver: "lm",
        problem: "sparselsq",
        blurb: "Damped normal equations with sparse matrices and sparse Cholesky in nalgebra and faer.",
    },
    {
        solver: "gn",
        problem: "sparselsq",
        blurb: "Undamped Gauss–Newton on the same zero-residual design with sparse nalgebra and faer matrices.",
    },
];

/** Backends a case actually has data for, in canonical order. Drives both the
 * chart series and the bar rows, so coverage gaps render straight from the
 * data. */
export function backendsFor(solver: Solver, problem: string): Backend[] {
    return BACKEND_ORDER.filter((b) =>
        backendBenchmarksFor(solver).results.some(
            (r) =>
                r.solver === solver && r.problem === problem && r.backend === b,
        ),
    );
}

export const BACKEND_LABELS: Record<Backend, string> = {
    vec: "Vec<f64>",
    nalgebra: "nalgebra",
    ndarray: "ndarray",
    faer: "faer",
    "nalgebra-lapack": "nalgebra-lapack",
    "ndarray-blas": "ndarray-blas",
};

/** Line and legend colors per backend: mid-tone hues legible on both light and
 * dark backgrounds. Shared by the chart lines and labels. */
export const BACKEND_COLORS: Record<Backend, string> = {
    vec: "#6366f1",
    nalgebra: "#0ea5e9",
    ndarray: "#f59e0b",
    faer: "#f43f5e",
    "nalgebra-lapack": "#0d9488",
    "ndarray-blas": "#a855f7",
};

/** Format a nanosecond duration with an appropriate unit. */
export function formatDuration(ns: number): string {
    if (ns < 1_000) return `${ns.toFixed(0)} ns`;
    if (ns < 1_000_000) return `${(ns / 1_000).toFixed(1)} µs`;
    return `${(ns / 1_000_000).toFixed(2)} ms`;
}
