/**
 * Collect the competitor-axis convergence traces into a committed JSON file
 * the library benchmark pages import.
 *
 * Reads the trace harness output at `target/competitor-traces.json` (basin
 * vs competing libraries as suboptimality-vs-time curves), wraps it with run metadata, and
 * writes `web/src/lib/data/competitor-benchmarks.json`.
 *
 * Run with: `npm run collect:competitors` (uses tsx). Produce the input first:
 *   cargo run -p competitor-bench --release --features lbfgsb-reference --bin trace > target/competitor-traces.json
 *
 * Like the backend collector, this is deliberately off CI: timings are
 * machine-specific and shared runners are noisy. Refresh locally and commit
 * the regenerated JSON.
 */
import { execFile } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { cpus } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import {
    COMPETITOR_CASES as CASE_ORDER,
    type CompetitorBackend,
    DENSE_BACKENDS,
    LIBRARY_ORDER,
    type Library,
    validateCompetitorResults,
} from "../src/lib/data/competitors";

const scriptDir = fileURLToPath(new URL(".", import.meta.url));
const repoRoot = resolve(scriptDir, "..", "..");
const tracesFile = join(repoRoot, "target", "competitor-traces.json");
const outFile = resolve(
    scriptDir,
    "..",
    "src",
    "lib",
    "data",
    "competitor-benchmarks.json",
);

/** Safety cap for GD, Nelder–Mead, BFGS, nonlinear CG, and L-BFGS; other caps are documented per case. */
const ITERATIONS = 10_000;

const caseIndex = (solver: string, problem: string) =>
    CASE_ORDER.findIndex((c) => c.solver === solver && c.problem === problem);

if (!existsSync(tracesFile)) {
    console.error(`✗ no trace output at ${tracesFile}`);
    console.error(
        "  run the harness first:\n" +
            "  cargo run -p competitor-bench --release --features lbfgsb-reference --bin trace > target/competitor-traces.json",
    );
    process.exit(1);
}

const traces = validateCompetitorResults(
    JSON.parse(readFileSync(tracesFile, "utf8")),
);

const backendOrder: readonly CompetitorBackend[] = [
    ...DENSE_BACKENDS,
    "native",
];
traces.sort(
    (a, b) =>
        caseIndex(a.solver, a.problem) - caseIndex(b.solver, b.problem) ||
        LIBRARY_ORDER.indexOf(a.library) - LIBRARY_ORDER.indexOf(b.library) ||
        backendOrder.indexOf(a.backend ?? "native") -
            backendOrder.indexOf(b.backend ?? "native"),
);

const packages = readFileSync(join(repoRoot, "Cargo.lock"), "utf8").split(
    "[[package]]",
);
function lockedVersion(name: string, prefix = "") {
    for (const entry of packages) {
        if (!entry.includes(`\nname = "${name}"\n`)) continue;
        const version = entry.match(/\nversion = "([^"]+)"/)?.[1];
        if (version?.startsWith(prefix)) return version;
    }
    throw new Error(`Missing locked version: ${name} ${prefix}`);
}

const versions = Object.fromEntries(
    [
        "basin",
        "argmin",
        "gomez",
        "slsqp",
        "nlopt",
        "cobyla",
        "lbfgsb",
        "cmaes",
        "levenberg-marquardt",
    ].map((name) => [name, lockedVersion(name)]),
);

const backendVersions: Partial<
    Record<Library, Partial<Record<CompetitorBackend, string>>>
> = {
    basin: {
        nalgebra: lockedVersion("nalgebra", "0.35."),
        ndarray: lockedVersion("ndarray", "0.17."),
        faer: lockedVersion("faer", "0.24."),
    },
    argmin: {
        nalgebra: lockedVersion("nalgebra", "0.34."),
        ndarray: lockedVersion("ndarray", "0.16."),
        faer: lockedVersion("faer", "0.23."),
    },
    gomez: { nalgebra: lockedVersion("nalgebra", "0.32.") },
    "levenberg-marquardt": { nalgebra: lockedVersion("nalgebra", "0.34.") },
    cmaes: { nalgebra: lockedVersion("nalgebra", "0.33.") },
};
const results = traces.map((trace) => {
    const backendVersion =
        trace.backend && backendVersions[trace.library]?.[trace.backend];
    return backendVersion ? { ...trace, backendVersion } : trace;
});
const exec = promisify(execFile);
const git = (...args: string[]) => exec("git", args, { cwd: repoRoot });
const [compiler, revision, status] = await Promise.all([
    exec("rustc", ["--version"]),
    git("rev-parse", "HEAD"),
    git("status", "--porcelain"),
]);
const threadOverrides = Object.fromEntries(
    [
        "RAYON_NUM_THREADS",
        "RAYON_RS_NUM_CPUS",
        "OPENBLAS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ]
        .filter((name) => process.env[name])
        .map((name) => [name, process.env[name]]),
);

const data = {
    generatedAt: new Date().toISOString().slice(0, 10),
    env: {
        compiler: compiler.stdout.trim(),
        revision: revision.stdout.trim(),
        dirty: status.stdout.trim().length > 0,
        threadOverrides,
        os: process.platform,
        arch: process.arch,
        cpu: cpus()[0]?.model.trim() ?? "unknown",
    },
    repetitions: 11,
    versions,
    iterations: ITERATIONS,
    results,
};

mkdirSync(dirname(outFile), { recursive: true });
writeFileSync(outFile, `${JSON.stringify(data, null, 2)}\n`);

console.log(`✓ wrote ${results.length} result(s) to ${outFile}`);
