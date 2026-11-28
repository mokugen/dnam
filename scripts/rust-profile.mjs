// @ts-check
/**
 * Shared profiling runner for Rust crates in the DNAM monorepo.
 * Supports headless `samply` CPU callstack sampling (`--profile profiling`) and
 * opt-in `hotpath-alloc` instrumentation (`HOTPATH_LIMIT=0`) via `--mode <samply|hotpath|both>`.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import {
  buildProfilingBenchBinary,
  prependCargoBinToPath,
  summarizeSamplyProfile,
} from "./samply-summary.mjs";

const DEFAULT_HOTPATH_ITERATIONS = 50;
const USAGE =
  "Usage: node scripts/rust-profile.mjs --package <crate> --bench <name> [--features <csv>] [--hotpath-alloc] [--exact <bench_filter>] [--iterations <n>] [--mode samply|hotpath|both] [--harness criterion|custom] [--bench-args <arg>]";

/**
 * @typedef {{
 *   pkg: string,
 *   bench: string,
 *   features: string,
 *   hotpathAlloc: boolean,
 *   exact: string,
 *   iterations: number,
 *   mode: "samply" | "hotpath" | "both",
 *   harness: "criterion" | "custom",
 *   benchArgs: string[],
 * }} RustProfileOptions
 */

/**
 * Parses and validates CLI flags, exiting with code 2 on invalid arguments.
 * @param {string[]} argv
 * @returns {RustProfileOptions}
 */
function parseCliArgs(argv) {
  const cleanArgv = argv[0] === "--" ? argv.slice(1) : argv;
  /** @type {ReturnType<typeof parseArgs>} */
  let parsed;
  try {
    parsed = parseArgs({
      args: cleanArgv,
      strict: true,
      allowPositionals: false,
      options: {
        package: { type: "string" },
        bench: { type: "string" },
        features: { type: "string", default: "" },
        "hotpath-alloc": { type: "boolean", default: false },
        exact: { type: "string", default: "" },
        iterations: { type: "string" },
        mode: { type: "string" },
        harness: { type: "string", default: "criterion" },
        "bench-args": { type: "string", multiple: true },
        help: { type: "boolean", short: "h", default: false },
      },
    });
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(2);
  }

  const vals = parsed.values;
  if (vals["help"]) {
    console.log(USAGE);
    process.exit(0);
  }

  const pkg = typeof vals["package"] === "string" ? vals["package"].trim() : "";
  const bench = typeof vals["bench"] === "string" ? vals["bench"].trim() : "";
  const features = typeof vals["features"] === "string" ? vals["features"].trim() : "";
  const hotpathAlloc = Boolean(vals["hotpath-alloc"]);
  const exact = typeof vals["exact"] === "string" ? vals["exact"].trim() : "";
  const rawMode =
    typeof vals["mode"] === "string" ? vals["mode"].trim() : hotpathAlloc ? "hotpath" : "samply";
  const harness = typeof vals["harness"] === "string" ? vals["harness"].trim() : "criterion";
  const rawIterations =
    typeof vals["iterations"] === "string"
      ? vals["iterations"].trim()
      : String(DEFAULT_HOTPATH_ITERATIONS);
  const iterations = Number(rawIterations);
  const benchArgs = Array.isArray(vals["bench-args"])
    ? vals["bench-args"].flatMap((arg) => (typeof arg === "string" && arg.length > 0 ? [arg] : []))
    : [];

  if (
    pkg.length === 0 ||
    bench.length === 0 ||
    (rawMode !== "samply" && rawMode !== "hotpath" && rawMode !== "both") ||
    (harness !== "criterion" && harness !== "custom") ||
    !Number.isInteger(iterations) ||
    iterations < 1
  ) {
    console.error(USAGE);
    process.exit(2);
  }

  if ((rawMode === "hotpath" || rawMode === "both") && harness === "criterion" && exact === "") {
    console.error(
      "Error: --exact <bench_filter> is required when running hotpath mode on a Criterion bench to avoid SESSION_STARTED multi-bench panic.",
    );
    process.exit(2);
  }

  return {
    pkg,
    bench,
    features,
    hotpathAlloc,
    exact,
    iterations,
    mode: rawMode,
    harness,
    benchArgs,
  };
}

/**
 * Merges base CSV features with the requested `hotpath` feature if not already present.
 * @param {string} baseCsv
 * @param {boolean} hotpathAlloc
 * @returns {string}
 */
function buildHotpathFeaturesCsv(baseCsv, hotpathAlloc) {
  const parts = baseCsv
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const hasHotpath = parts.some((f) => f === "hotpath" || f.startsWith("hotpath-"));
  if (!hasHotpath) {
    parts.push(hotpathAlloc ? "hotpath-alloc" : "hotpath");
  } else if (hotpathAlloc && !parts.includes("hotpath-alloc")) {
    parts.push("hotpath-alloc");
  }
  return parts.join(",");
}

/**
 * Executes `cargo bench --profile profiling` with `HOTPATH_LIMIT=0` (and Criterion fixed iterations).
 * @param {RustProfileOptions} opts
 * @param {NodeJS.ProcessEnv} env
 */
function runHotpathMode(opts, env) {
  const hotpathFeatures = buildHotpathFeaturesCsv(opts.features, opts.hotpathAlloc);
  /** @type {NodeJS.ProcessEnv} */
  const hotpathEnv = {
    ...env,
    HOTPATH_LIMIT: env["HOTPATH_LIMIT"] ?? "0",
  };
  if (opts.harness === "criterion") {
    hotpathEnv["HOTPATH_CRITERION_ITERATIONS"] = String(opts.iterations);
  }

  const cargoArgs = [
    "bench",
    "--package",
    opts.pkg,
    "--profile",
    "profiling",
    "--bench",
    opts.bench,
    "--features",
    hotpathFeatures,
  ];

  /** @type {string[]} */
  const binArgs = [];
  if (opts.harness === "criterion") {
    binArgs.push("--test", "--exact", opts.exact, ...opts.benchArgs);
  } else {
    binArgs.push(...opts.benchArgs);
  }
  if (binArgs.length > 0) {
    cargoArgs.push("--", ...binArgs);
  }

  execFileSync("cargo", cargoArgs, { env: hotpathEnv, stdio: "inherit" });
}

/**
 * Builds the profiling bench binary and captures a headless `samply` CPU trace.
 * @param {RustProfileOptions} opts
 * @param {NodeJS.ProcessEnv} env
 */
function runSamplyMode(opts, env) {
  const targetDir = process.env["CARGO_TARGET_DIR"] || path.resolve(process.cwd(), "target");
  const tmpDir =
    process.env["DNAM_PROFILE_TMP_DIR"] ||
    path.join(targetDir, `.${opts.pkg}-profile-${process.pid}`);
  mkdirSync(tmpDir, { recursive: true });

  const traceGz = path.join(tmpDir, "profile.json.gz");
  const symsJson = path.join(tmpDir, "profile.json.syms.json");

  /** @type {string[]} */
  let samplyBinArgs;
  if (opts.benchArgs.length > 0) {
    samplyBinArgs = [...opts.benchArgs];
    if (opts.harness === "criterion" && opts.exact && !samplyBinArgs.includes("--exact")) {
      samplyBinArgs.push("--exact", opts.exact);
    }
  } else if (opts.harness === "criterion") {
    samplyBinArgs = opts.exact ? ["--bench", "--exact", opts.exact] : ["--bench"];
  } else {
    samplyBinArgs = [];
  }

  try {
    const bin = buildProfilingBenchBinary({
      pkg: opts.pkg,
      bench: opts.bench,
      features: opts.features,
    });
    execFileSync(
      "samply",
      ["record", "-s", "--unstable-presymbolicate", "-o", traceGz, "--", bin, ...samplyBinArgs],
      { env, stdio: "inherit" },
    );
    const featSuffix = opts.features ? ` --features ${opts.features}` : "";
    summarizeSamplyProfile(
      traceGz,
      symsJson,
      (totalWeight) =>
        `${opts.pkg} (${opts.bench}) samply profile (--profile profiling${featSuffix}, weight=${totalWeight})`,
    );
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  const env = prependCargoBinToPath(process.env);

  if (opts.mode === "hotpath" || opts.mode === "both") {
    runHotpathMode(opts, env);
  }
  if (opts.mode === "samply" || opts.mode === "both") {
    runSamplyMode(opts, env);
  }
}

main();
