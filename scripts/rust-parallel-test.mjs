// @ts-check
/**
 * Parallel Rust test-binary runner (compiles once via `cargo test --no-run --message-format=json`
 * and runs all compiled test executables or LPT-sharded `--exact` jobs concurrently).
 */

import { execFileSync, spawn } from "node:child_process";
import { closeSync, existsSync, openSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const CHILD_KILL_GRACE_MS = 2_000;
const MAX_STDIO_BUFFER_BYTES = 64 * 1024 * 1024;
const HEAVY_CAPTURE_KEYS = [
  "mode1_streaming",
  "48k_window",
  "strided_bezout",
  "coupled_hadamard",
  "routing_topologies",
  "mode0_shortcut",
  "trails_switch",
  "zero_name_heuristic",
  "hadamard",
  "two_path_capture_vault",
  "oracle_01",
  "oracle_02",
  "oracle_03",
  "compacted_star_center",
  "compacted_replace_capture",
  "p12_mode_a",
  "case_26_sixteen_stem",
  "cases_09_18_schoukens",
  "multirate_bitdepth",
  "step2_3_correctness_audit",
  "silent_muted",
  "steep_",
  "mode2_batch",
  "m25_00",
  "spec_verification",
  "chains_and_watermarks",
  "live_null",
  "case_09",
  "adversaries_and_topologies",
  "lfo_skew",
];

/**
 * @typedef {{
 *   pkg: string,
 *   allFeatures: boolean,
 *   features: string,
 *   bins: boolean,
 *   mode: "bins" | "sharded-capture",
 * }} ParallelTestOptions
 *
 * @typedef {{ label: string, cmd: string[] }} TestJob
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
  const mode = typeof vals["mode"] === "string" ? vals["mode"] : "bins";
  if (pkg.length === 0 || (mode !== "bins" && mode !== "sharded-capture")) {
    console.error(
      "Usage: node scripts/rust-parallel-test.mjs --package <crate> [--all-features] [--features <csv>] [--bins] [--mode bins|sharded-capture]",
    );
    process.exit(2);
  }

  return {
    pkg,
    allFeatures: Boolean(vals["all-features"]),
    features,
    bins: Boolean(vals["bins"]),
    mode,
  };
}

/**
 * Spawns a subprocess, captures stdout/stderr, rejects on spawn error, and registers active child.
 * @param {string} cmd
 * @param {string[]} args
 * @param {string} cwd
 * @returns {Promise<{ code: number, stdout: string, stderr: string, elapsedSec: number }>}
 */
function captureProcess(cmd, args, cwd) {
  return new Promise((resolve, reject) => {
    const started = performance.now();
    const child = spawn(cmd, args, { cwd, stdio: ["ignore", "pipe", "pipe"] });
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
 * Enumerates test names inside a compiled Rust test executable.
 * @param {string} binPath
 * @param {string} repoRoot
 * @param {string[]} extraArgs
 * @returns {string[]}
 */
function listBinaryTests(binPath, repoRoot, extraArgs) {
  const devNullFd = openSync(os.devNull, "w");
  try {
    const out = execFileSync(binPath, ["--list", ...extraArgs], {
      cwd: repoRoot,
      stdio: ["ignore", "pipe", devNullFd],
      encoding: "utf8",
      maxBuffer: MAX_STDIO_BUFFER_BYTES,
    });
    return out.split(/\r?\n/);
  } finally {
    closeSync(devNullFd);
  }
}

/**
 * Builds LPT-ordered per-test and lib-shard jobs for `--mode sharded-capture`.
 * @param {string[]} bins
 * @param {string} pkg
 * @param {string} repoRoot
 * @returns {TestJob[]}
 */
function buildShardedCaptureJobs(bins, pkg, repoRoot) {
  const crateSnake = pkg.replaceAll("-", "_");
  /** @type {TestJob[]} */
  const libJobs = [];
  /** @type {Array<{ priority: number, job: TestJob }>} */
  const heavyTagged = [];
  /** @type {TestJob[]} */
  const midJobs = [];

  for (const bin of bins) {
    const name = path.basename(bin);
    if (name.startsWith(`${crateSnake}-`)) {
      libJobs.push(
        { label: "lib:v3_varpro", cmd: [bin, "solver::v3_varpro::", "--test-threads=1"] },
        {
          label: "lib:solver_stage_b",
          cmd: [bin, "solver::stage_b_backbone::", "--test-threads=1"],
        },
        {
          label: "lib:solver_stage_c",
          cmd: [bin, "solver::stage_c_knobs::", "--test-threads=1"],
        },
        {
          label: "lib:solver_other",
          cmd: [
            bin,
            "solver::",
            "--skip",
            "solver::v3_varpro::",
            "--skip",
            "solver::stage_b_backbone::",
            "--skip",
            "solver::stage_c_knobs::",
            "--test-threads=1",
          ],
        },
        { label: "lib:stimulus_batch", cmd: [bin, "stimulus::batch::", "--test-threads=1"] },
        { label: "lib:stimulus_pipeline", cmd: [bin, "stimulus::pipeline::", "--test-threads=1"] },
        {
          label: "lib:stimulus_other",
          cmd: [
            bin,
            "stimulus::",
            "--skip",
            "stimulus::batch::",
            "--skip",
            "stimulus::pipeline::",
            "--test-threads=1",
          ],
        },
        {
          label: "lib:non_stimulus",
          cmd: [bin, "--skip", "solver::", "--skip", "stimulus::", "--test-threads=1"],
        },
      );
      continue;
    }
    const allLines = listBinaryTests(bin, repoRoot, []);
    const ignored = new Set(listBinaryTests(bin, repoRoot, ["--ignored"]));
    for (const line of allLines) {
      if (!line.endsWith(": test") || ignored.has(line)) {
        continue;
      }
      const testName = line.slice(0, -": test".length);
      /** @type {TestJob} */
      const entry = {
        label: testName,
        cmd: [bin, "--exact", testName, "--test-threads=1"],
      };
      const keyIdx = HEAVY_CAPTURE_KEYS.findIndex((key) => testName.includes(key));
      if (keyIdx >= 0) {
        heavyTagged.push({ priority: keyIdx, job: entry });
      } else {
        midJobs.push(entry);
      }
    }
  }
  heavyTagged.sort((a, b) => a.priority - b.priority);
  return [...heavyTagged.map((item) => item.job), ...libJobs, ...midJobs];
}

/**
 * Runs LPT-sharded jobs across a bounded worker pool with fail-fast sibling abort.
 * @param {TestJob[]} jobs
 * @param {number} maxWorkers
 * @param {string} cwd
 * @returns {Promise<Array<{ name: string, elapsedSec: number }>>}
 */
async function runShardedPool(jobs, maxWorkers, cwd) {
  /** @type {Array<{ name: string, elapsedSec: number }>} */
  const runs = [];
  let cursor = 0;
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

  async function worker() {
    while (!aborted) {
      const idx = cursor;
      cursor += 1;
      const job = jobs[idx];
      if (!job) {
        return;
      }
      const bin = job.cmd[0];
      if (!bin) {
        abortPool(new Error(`Empty command for job ${job.label}`));
        return;
      }
      try {
        const res = await captureProcess(bin, job.cmd.slice(1), cwd);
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
        return;
      }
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
  if (opts.allFeatures) {
    cargoArgs.push("--all-features");
  } else if (opts.features.length > 0) {
    cargoArgs.push("--features", opts.features);
  }
  cargoArgs.push("--lib");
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

  if (opts.mode === "sharded-capture") {
    const jobs = buildShardedCaptureJobs(bins, opts.pkg, repoRoot);
    const workerCap = Math.max(4, Math.min(8, os.availableParallelism()));
    const shardedRuns = await runShardedPool(jobs, workerCap, repoRoot);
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
