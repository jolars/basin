/**
 * Collect the solver backend benchmark results for the backend charts.
 *
 * Reads Criterion output, keeps only the `{solver}_{problem}_n*` groups
 * produced by the `solver_backends` bench
 * (ignoring the `lm_backends` microbench groups, `lm_gram`/`lm_full_solve`/…, and
 * competitor groups), and writes the headline timings to
 * `web/src/lib/data/backend-benchmarks.json`.
 *
 * Run `task bench:backends` or `task bench:trf` to measure the pure-Rust and
 * LAPACK builds and collect their results from a fresh Criterion directory.
 *
 * The pipeline is deliberately off CI: timings are machine-specific and
 * shared runners are noisy. Refresh locally and commit the regenerated JSON.
 */
import {
    existsSync,
    mkdirSync,
    readdirSync,
    readFileSync,
    writeFileSync,
} from "node:fs";
import { cpus } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = fileURLToPath(new URL(".", import.meta.url));
const repoRoot = resolve(scriptDir, "..", "..");
const trf = process.argv[2] === "--trf";
const criterionPath = process.argv[trf ? 3 : 2];
if (trf && !criterionPath) {
    throw new Error("--trf requires a Criterion directory");
}
const criterionDir = criterionPath
    ? resolve(criterionPath)
    : join(repoRoot, "target", "criterion");
const outFile = resolve(
    scriptDir,
    "..",
    "src",
    "lib",
    "data",
    trf ? "trf-backend-benchmarks.json" : "backend-benchmarks.json",
);

/** Iteration cap for each solve (`MAX_ITERS`). */
const ITERATIONS = 200;

const SOLVER_ORDER = [
    "gd",
    "nm",
    "lbfgs",
    "bfgs",
    "cmaes",
    "lm",
    "gn",
    "slsqp",
    "trf",
] as const;
const DENSE = ["vec", "nalgebra", "ndarray", "faer"] as const;
const DENSE_LAPACK = [...DENSE, "nalgebra-lapack"] as const;
const BACKEND_ORDER = [...DENSE_LAPACK, "ndarray-blas"] as const;
type Solver = (typeof SOLVER_ORDER)[number];
type Backend = (typeof BACKEND_ORDER)[number];

const DIMS = [2, 6, 20, 60, 200];
const SMALL_DIMS = [2, 4, 8, 16, 32];
const SPARSE = ["nalgebra", "faer"] as const;

/** Published cases and expected measurements, in display order. */
const CASE_ORDER: {
    solver: Solver;
    problem: string;
    dims: readonly number[];
    backends: readonly Backend[];
}[] = trf
    ? [
          {
              solver: "trf",
              problem: "denselsq",
              dims: [2, 8, 32, 64, 192],
              backends: BACKEND_ORDER,
          },
      ]
    : [
          { solver: "gd", problem: "rosenbrock", dims: DIMS, backends: DENSE },
          { solver: "nm", problem: "ackley", dims: DIMS, backends: DENSE },
          {
              solver: "lbfgs",
              problem: "styblinski",
              dims: DIMS,
              backends: DENSE,
          },
          { solver: "bfgs", problem: "levy", dims: DIMS, backends: DENSE },
          {
              solver: "cmaes",
              problem: "rastrigin",
              dims: SMALL_DIMS,
              backends: DENSE_LAPACK,
          },
          {
              solver: "slsqp",
              problem: "rosenbrock",
              dims: SMALL_DIMS,
              backends: DENSE,
          },
          {
              solver: "lm",
              problem: "denselsq",
              dims: DIMS,
              backends: DENSE_LAPACK,
          },
          {
              solver: "gn",
              problem: "denselsq",
              dims: DIMS,
              backends: DENSE_LAPACK,
          },
          { solver: "lm", problem: "sparselsq", dims: DIMS, backends: SPARSE },
          { solver: "gn", problem: "sparselsq", dims: DIMS, backends: SPARSE },
      ];

const caseIndex = (solver: Solver, problem: string) =>
    CASE_ORDER.findIndex((c) => c.solver === solver && c.problem === problem);

type BenchResult = {
    solver: Solver;
    problem: string;
    n: number;
    backend: Backend;
    /** Mean estimate, nanoseconds. */
    ns: number;
    /** 95% confidence interval on the mean, nanoseconds. */
    lowNs: number;
    highNs: number;
};

if (!existsSync(criterionDir)) {
    throw new Error(
        `No Criterion output at ${criterionDir}. Run task bench:${trf ? "trf" : "backends"}.`,
    );
}

/** Recursively collect every `new/estimates.json` path under `dir`. */
function findEstimates(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = join(dir, entry.name);
        if (entry.isDirectory()) {
            findEstimates(full, out);
        } else if (entry.name === "estimates.json" && basename(dir) === "new") {
            out.push(full);
        }
    }
    return out;
}

const GROUP_RE =
    /^(gd|nm|lbfgs|bfgs|cmaes|lm|gn|slsqp|trf)_(rosenbrock|ackley|styblinski|levy|rastrigin|sparselsq|denselsq)_n(\d+)$/;

const results: BenchResult[] = [];

for (const estimatesPath of findEstimates(criterionDir)) {
    const dir = dirname(estimatesPath);
    const benchPath = join(dir, "benchmark.json");
    if (!existsSync(benchPath)) continue;

    const bench = JSON.parse(readFileSync(benchPath, "utf8")) as {
        group_id: string;
        function_id: string | null;
        value_str: string | null;
    };

    const match = GROUP_RE.exec(bench.group_id);
    if (!match) continue; // ignore lm_backends microbench / competitor groups

    const solver = match[1] as Solver;
    const problem = match[2];
    // Skip any group not in the curated set: robust to stale criterion dirs
    // left by an earlier bench layout (e.g. a previous `nm_rosenbrock_n*`).
    if (caseIndex(solver, problem) < 0) continue;

    const backend = (bench.value_str ?? bench.function_id ?? "") as Backend;
    if (!BACKEND_ORDER.includes(backend)) continue;

    const est = JSON.parse(readFileSync(estimatesPath, "utf8")) as {
        mean: {
            point_estimate: number;
            confidence_interval: { lower_bound: number; upper_bound: number };
        };
    };

    results.push({
        solver,
        problem,
        n: Number(match[3]),
        backend,
        ns: est.mean.point_estimate,
        lowNs: est.mean.confidence_interval.lower_bound,
        highNs: est.mean.confidence_interval.upper_bound,
    });
}

const missing = new Set(
    CASE_ORDER.flatMap(({ solver, problem, dims, backends }) =>
        dims.flatMap((n) =>
            backends.map((backend) => `${solver}_${problem}_n${n}/${backend}`),
        ),
    ),
);
for (const { solver, problem, n, backend, ns, lowNs, highNs } of results) {
    const key = `${solver}_${problem}_n${n}/${backend}`;
    if (!missing.delete(key)) {
        throw new Error(`Unexpected or duplicate benchmark measurement ${key}`);
    }
    if (
        ![ns, lowNs, highNs].every(Number.isFinite) ||
        !(0 < lowNs && lowNs <= ns && ns <= highNs)
    ) {
        throw new Error(`Invalid timing estimate for ${key}`);
    }
}
if (missing.size > 0) {
    throw new Error(
        `Missing benchmark measurements: ${[...missing].join(", ")}`,
    );
}

// Deterministic order (curated case → n → backend) so the committed JSON has
// a stable diff.
results.sort(
    (a, b) =>
        caseIndex(a.solver, a.problem) - caseIndex(b.solver, b.problem) ||
        a.n - b.n ||
        BACKEND_ORDER.indexOf(a.backend) - BACKEND_ORDER.indexOf(b.backend),
);

const threadSettings = [
    "OPENBLAS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
]
    .filter((name) => process.env[name])
    .map((name) => `${name}=${process.env[name]}`)
    .join(", ");
const data = {
    generatedAt: new Date().toISOString().slice(0, 10),
    env: {
        os: process.platform,
        arch: process.arch,
        cpu: cpus()[0]?.model.trim() ?? "unknown",
        openBlasThreadSettings: threadSettings || "default",
        ...(trf && {
            rayonThreads:
                process.env.RAYON_NUM_THREADS ||
                process.env.RAYON_RS_NUM_CPUS ||
                "default",
        }),
    },
    iterations: ITERATIONS,
    results,
};

mkdirSync(dirname(outFile), { recursive: true });
writeFileSync(outFile, `${JSON.stringify(data, null, 2)}\n`);

console.log(`✓ wrote ${results.length} result(s) to ${outFile}`);
