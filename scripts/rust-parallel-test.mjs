// @ts-check
/**
 * Parallel Rust test-binary runner (compiles once via `cargo test --no-run --message-format=json`
 * and runs all compiled test executables or LPT-sharded `--exact` jobs concurrently).
 */

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import {
  buildShardedCaptureJobs,
  buildShardedCaptureQualifyJobs,
  buildShardedTrainJobs,
} from "./rust-sharding.mjs";

const CHILD_KILL_GRACE_MS = 2_000;

/**
 * @typedef {{
 *   pkg: string,
 *   allFeatures: boolean,
 *   features: string,
 *   bins: boolean,
 *   release: boolean,
 *   filter: string,
 *   mode: "bins" | "sharded-capture" | "sharded-capture-qualify" | "sharded-train",
 * }} ParallelTestOptions
 *
 * @typedef {{ label: string, cmd: string[], usesGpu?: boolean }} TestJob
 */

/** @type {Set<import("node:child_process").ChildProcess>} */
const GLOBAL_ACTIVE_CHILDREN = new Set();

/**
 * Sends `SIGTERM` to live tracked children and awaits their exit (with `SIGKILL` fallback).
 * @param {Set<import("node:child_process").ChildProcess>} children
 * @returns {Promise<void>}
 */
async function terminateAndWait(children) {
  /** @type {import("node:child_process").ChildProcess[]} */
  const alive = [];
  for (const child of children) {
    if (!child.killed && child.exitCode === null) {
      child.kill("SIGTERM");
      alive.push(child);
    }
  }
  if (alive.length === 0) {
    return;
  }
  await new Promise((resolve) => {
    let remaining = alive.length;
    const timer = setTimeout(() => {
      for (const child of alive) {
        if (child.exitCode === null) {
          child.kill("SIGKILL");
        }
      }
      resolve(undefined);
    }, CHILD_KILL_GRACE_MS);
    timer.unref();
    for (const child of alive) {
      child.once("close", () => {
        remaining -= 1;
        if (remaining <= 0) {
          clearTimeout(timer);
          resolve(undefined);
        }
      });
    }
  });
}

function registerSignalCleanup() {
  for (const sig of /** @type {const} */ (["SIGINT", "SIGTERM"])) {
    process.once(sig, () => {
      terminateAndWait(GLOBAL_ACTIVE_CHILDREN).finally(() => {
        process.exit(sig === "SIGINT" ? 130 : 143);
      });
    });
  }
}

/**
 * Parses and validates CLI flags, exiting with code 2 on invalid arguments.
 * @param {string[]} argv
 * @returns {ParallelTestOptions}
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
        "all-features": { type: "boolean", default: false },
        features: { type: "string", default: "" },
        bins: { type: "boolean", default: false },
        release: { type: "boolean", default: false },
        filter: { type: "string", default: "" },
        mode: { type: "string", default: "bins" },
      },
    });
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(2);
  }

  const vals = parsed.values;
  const pkg = typeof vals["package"] === "string" ? vals["package"].trim() : "";
  const features = typeof vals["features"] === "string" ? vals["features"].trim() : "";
  const filter = typeof vals["filter"] === "string" ? vals["filter"].trim() : "";
  const mode = typeof vals["mode"] === "string" ? vals["mode"] : "bins";
  if (
    pkg.length === 0 ||
    (mode !== "bins" &&
      mode !== "sharded-capture" &&
      mode !== "sharded-capture-qualify" &&
      mode !== "sharded-train")
  ) {
    console.error(
      "Usage: node scripts/rust-parallel-test.mjs --package <crate> [--all-features] [--features <csv>] [--bins] [--release] [--filter <substr>] [--mode bins|sharded-capture|sharded-capture-qualify|sharded-train]",
    );
    process.exit(2);
  }

  return {
    pkg,
    allFeatures: Boolean(vals["all-features"]),
    features,
    bins: Boolean(vals["bins"]),
    release: Boolean(vals["release"]),
    filter,
    mode,
  };
}

/**
 * Spawns a subprocess, captures stdout/stderr, rejects on spawn error, and registers active child.
 * @param {string} cmd
 * @param {string[]} args
 * @param {string} cwd
 * @param {NodeJS.ProcessEnv} [extraEnv]
 * @returns {Promise<{ code: number, stdout: string, stderr: string, elapsedSec: number }>}
 */
function captureProcess(cmd, args, cwd, extraEnv = {}) {
  return new Promise((resolve, reject) => {
    const started = performance.now();
    const child = spawn(cmd, args, {
      cwd,
      env: { ...process.env, ...extraEnv },
      stdio: ["ignore", "pipe", "pipe"],
    });
    GLOBAL_ACTIVE_CHILDREN.add(child);
    /** @type {Buffer[]} */
    const stdoutChunks = [];
    /** @type {Buffer[]} */
    const stderrChunks = [];
    let settled = false;
    child.stdout.on("data", (chunk) => stdoutChunks.push(chunk));
    child.stderr.on("data", (chunk) => stderrChunks.push(chunk));
    child.once("error", (err) => {
      GLOBAL_ACTIVE_CHILDREN.delete(child);
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
    child.once("close", (code) => {
      GLOBAL_ACTIVE_CHILDREN.delete(child);
      if (!settled) {
        settled = true;
        resolve({
          code: code ?? 1,
          stdout: Buffer.concat(stdoutChunks).toString("utf8"),
          stderr: Buffer.concat(stderrChunks).toString("utf8"),
          elapsedSec: (performance.now() - started) / 1000,
        });
      }
    });
  });
}

/**
 * Collects unique compiled test binary paths from `cargo test --no-run --message-format=json` output.
 * @param {string} stdout
 * @returns {string[]}
 */
function collectTestExecutables(stdout) {
  /** @type {string[]} */
  const bins = [];
  /** @type {Set<string>} */
  const seen = new Set();
  for (const line of stdout.split(/\r?\n/)) {
    if (!line.startsWith("{")) {
      continue;
    }
    /** @type {{ reason?: string, executable?: unknown, profile?: { test?: boolean } }} */
    const obj = JSON.parse(line);
    const exe = obj.executable;
    if (
      obj.reason === "compiler-artifact" &&
      typeof exe === "string" &&
      obj.profile?.test &&
      !seen.has(exe) &&
      existsSync(exe)
    ) {
      seen.add(exe);
      bins.push(exe);
    }
  }
  return bins;
}

/**
 * Runs LPT-sharded jobs across a bounded worker pool with single-GPU mutex & fail-fast abort.
 * @param {TestJob[]} jobs
 * @param {number} maxWorkers
 * @param {string} cwd
 * @param {NodeJS.ProcessEnv} [jobEnv]
 * @returns {Promise<Array<{ name: string, elapsedSec: number }>>}
 */
async function runShardedPool(jobs, maxWorkers, cwd, jobEnv = {}) {
  /** @type {Array<{ name: string, elapsedSec: number }>} */
  const runs = [];
  const pending = [...jobs];
  let gpuBusy = false;
  let aborted = false;
  /** @type {Error | null} */
  let firstError = null;

  /** @param {Error} err */
  function abortPool(err) {
    aborted = true;
    firstError ??= err;
    for (const ch of GLOBAL_ACTIVE_CHILDREN) {
      if (!ch.killed && ch.exitCode === null) {
        ch.kill("SIGTERM");
      }
    }
  }

  /** @returns {TestJob | null} */
  function takeNextJob() {
    for (let i = 0; i < pending.length; i += 1) {
      const candidate = pending[i];
      if (!candidate || (candidate.usesGpu && gpuBusy)) {
        continue;
      }
      pending.splice(i, 1);
      if (candidate.usesGpu) {
        gpuBusy = true;
      }
      return candidate;
    }
    return null;
  }

  /** @param {TestJob} job */
  async function runOneJob(job) {
    try {
      const bin = job.cmd[0];
      if (!bin) {
        abortPool(new Error(`Empty command for job ${job.label}`));
        return;
      }
      const res = await captureProcess(bin, job.cmd.slice(1), cwd, jobEnv);
      if (res.code !== 0) {
        abortPool(
          new Error(
            `FAILED ${job.label} (${res.elapsedSec.toFixed(2)}s):\n${res.stdout}${res.stderr}`,
          ),
        );
        return;
      }
      runs.push({ name: job.label, elapsedSec: res.elapsedSec });
    } catch (err) {
      abortPool(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (job.usesGpu) {
        gpuBusy = false;
      }
    }
  }

  async function worker() {
    while (!aborted) {
      const job = takeNextJob();
      if (!job) {
        return;
      }
      await runOneJob(job);
    }
  }

  try {
    const workerCount = Math.max(1, Math.min(maxWorkers, jobs.length));
    await Promise.allSettled(Array.from({ length: workerCount }, () => worker()));
  } finally {
    await terminateAndWait(GLOBAL_ACTIVE_CHILDREN);
  }
  if (firstError) {
    throw firstError;
  }
  return runs;
}

async function main() {
  registerSignalCleanup();
  const opts = parseCliArgs(process.argv.slice(2));
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(scriptDir, "..");

  const cargoArgs = ["test", "--package", opts.pkg];
  if (opts.release) {
    cargoArgs.push("--release");
  }
  if (opts.allFeatures) {
    cargoArgs.push("--all-features");
  } else if (opts.features.length > 0) {
    cargoArgs.push("--features", opts.features);
  }
  if (opts.mode !== "sharded-capture-qualify") {
    cargoArgs.push("--lib");
  }
  if (opts.bins) {
    cargoArgs.push("--bins");
  }
  cargoArgs.push("--tests", "--no-run", "--message-format=json");

  const startedAll = performance.now();
  const build = await captureProcess("cargo", cargoArgs, repoRoot);
  if (build.code !== 0) {
    process.stderr.write(build.stdout);
    process.stderr.write(build.stderr);
    process.exitCode = build.code;
    return;
  }

  const bins = collectTestExecutables(build.stdout);
  if (bins.length === 0) {
    throw new Error(`No test binaries found in cargo test --no-run output for ${opts.pkg}`);
  }

  if (
    opts.mode === "sharded-capture" ||
    opts.mode === "sharded-capture-qualify" ||
    opts.mode === "sharded-train"
  ) {
    const totalCores = os.availableParallelism();
    const isQualify = opts.mode === "sharded-capture-qualify";
    const jobs =
      opts.mode === "sharded-capture"
        ? buildShardedCaptureJobs(bins, opts.pkg, repoRoot)
        : isQualify
          ? buildShardedCaptureQualifyJobs(bins, opts.pkg, repoRoot, opts.filter)
          : buildShardedTrainJobs(bins, opts.pkg);
    if (jobs.length === 0) {
      throw new Error(
        `No matching test jobs found for ${opts.pkg} (mode=${opts.mode}, filter='${opts.filter}')`,
      );
    }
    const workerCap = isQualify
      ? Math.max(2, Math.min(4, Math.floor(totalCores / 2)))
      : Math.max(4, Math.min(8, totalCores));
    /** @type {NodeJS.ProcessEnv} */
    const jobEnv = isQualify
      ? {
          RAYON_NUM_THREADS: String(Math.max(2, Math.floor(totalCores / workerCap))),
        }
      : {};
    const shardedRuns = await runShardedPool(jobs, workerCap, repoRoot, jobEnv);
    const totalSec = (performance.now() - startedAll) / 1000;
    const top5 = [...shardedRuns]
      .sort((a, b) => b.elapsedSec - a.elapsedSec)
      .slice(0, 5)
      .map((r) => `${r.name}=${r.elapsedSec.toFixed(2)}s`)
      .join(", ");
    console.log(
      `All ${jobs.length} ${opts.pkg} sharded test jobs passed across ${workerCap}w in ${totalSec.toFixed(2)}s (top5: ${top5})`,
    );
    return;
  }

  /** @type {Array<{ name: string, elapsedSec: number }>} */
  const runs = [];
  /** @type {Error | null} */
  let firstError = null;

  /** @param {Error} err */
  function abortSiblings(err) {
    firstError ??= err;
    for (const ch of GLOBAL_ACTIVE_CHILDREN) {
      if (!ch.killed && ch.exitCode === null) {
        ch.kill("SIGTERM");
      }
    }
  }

  /** @param {string} exe */
  async function runOneBinary(exe) {
    const base = path.basename(exe);
    const threads =
      base.includes("solver_suite") || base.includes("stimulus_and_align_suite") ? "4" : "2";
    try {
      const res = await captureProcess(exe, [`--test-threads=${threads}`], repoRoot);
      if (res.code !== 0) {
        abortSiblings(
          new Error(`FAILED ${base} (${res.elapsedSec.toFixed(2)}s):\n${res.stdout}${res.stderr}`),
        );
        return;
      }
      runs.push({ name: base, elapsedSec: res.elapsedSec });
    } catch (err) {
      abortSiblings(err instanceof Error ? err : new Error(String(err)));
    }
  }

  try {
    await Promise.allSettled(bins.map(runOneBinary));
  } finally {
    await terminateAndWait(GLOBAL_ACTIVE_CHILDREN);
  }
  if (firstError) {
    throw firstError;
  }

  const totalSec = (performance.now() - startedAll) / 1000;
  const summary = [...runs]
    .sort((a, b) => b.elapsedSec - a.elapsedSec)
    .map((r) => `${r.name}=${r.elapsedSec.toFixed(2)}s`)
    .join(", ");
  console.log(
    `All ${bins.length} ${opts.pkg} test binaries passed in ${totalSec.toFixed(2)}s (${summary})`,
  );
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  terminateAndWait(GLOBAL_ACTIVE_CHILDREN).finally(() => {
    process.exit(1);
  });
});
