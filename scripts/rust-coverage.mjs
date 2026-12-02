// @ts-check
/**
 * Shared parallel LLVM coverage runner for Rust crates in the DNAM monorepo.
 * Uses a single-package `RUSTC_WRAPPER` so only `--package` compiles with
 * `-C instrument-coverage` while dependencies stay uninstrumented at full opt,
 * executes binaries or LPT-sharded test jobs concurrently, merges `.profraw`
 * files via `llvm-profdata`, prints `llvm-cov report`, and enforces `--min-lines`.
 */

import { execFileSync, spawn } from "node:child_process";
import {
  chmodSync,
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const MAX_STDIO_BUFFER_BYTES = 64 * 1024 * 1024;
const CHILD_KILL_GRACE_MS = 2_000;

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
 *   sources: string,
 *   profile: "cov" | "default",
 *   allFeatures: boolean,
 *   features: string,
 *   bins: boolean,
 *   mode: "bins" | "sharded-capture",
 *   minLines: number,
 * }} CoverageCliOptions
 *
 * @typedef {{
 *   label: string,
 *   cmd: string[],
 * }} CoverageJob
 */

/** @type {Set<import("node:child_process").ChildProcess>} */
const GLOBAL_ACTIVE_CHILDREN = new Set();

/**
 * Sends `SIGTERM` to all live tracked child processes and waits briefly before `SIGKILL`.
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
 * Parses and strictly validates CLI flags, exiting with code 2 on invalid input.
 * @param {string[]} argv
 * @returns {CoverageCliOptions}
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
        sources: { type: "string" },
        profile: { type: "string", default: "cov" },
        "all-features": { type: "boolean", default: false },
        features: { type: "string", default: "" },
        bins: { type: "boolean", default: false },
        mode: { type: "string", default: "bins" },
        "min-lines": { type: "string" },
        threshold: { type: "string" },
      },
    });
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(2);
  }

  const vals = parsed.values;
  const pkg = typeof vals["package"] === "string" ? vals["package"].trim() : "";
  const sources = typeof vals["sources"] === "string" ? vals["sources"].trim() : "";
  const features = typeof vals["features"] === "string" ? vals["features"].trim() : "";
  const profile = typeof vals["profile"] === "string" ? vals["profile"] : "cov";
  const mode = typeof vals["mode"] === "string" ? vals["mode"] : "bins";
  const thresholdRaw =
    typeof vals["min-lines"] === "string"
      ? vals["min-lines"]
      : typeof vals["threshold"] === "string"
        ? vals["threshold"]
        : "95";
  const thresholdTrimmed = thresholdRaw.trim();
  const minLines = Number(thresholdTrimmed);

  if (
    pkg.length === 0 ||
    sources.length === 0 ||
    thresholdTrimmed.length === 0 ||
    (profile !== "cov" && profile !== "default") ||
    (mode !== "bins" && mode !== "sharded-capture") ||
    !Number.isFinite(minLines) ||
    minLines < 0 ||
    minLines > 100
  ) {
    console.error(
      "Usage: node scripts/rust-coverage.mjs --package <crate> --sources <dir> [--profile cov|default] [--all-features] [--features <csv>] [--bins] [--mode bins|sharded-capture] [--min-lines 95]",
    );
    process.exit(2);
  }

  return {
    pkg,
    sources,
    profile,
    allFeatures: Boolean(vals["all-features"]),
    features,
    bins: Boolean(vals["bins"]),
    mode,
    minLines,
  };
}

/**
 * Resolves `llvm-profdata` and `llvm-cov` binaries from the active `rustc` sysroot.
 * @returns {{ llvmProfdata: string, llvmCov: string }}
 */
function resolveLlvmTools() {
  const sysroot = execFileSync("rustc", ["--print", "sysroot"], {
    encoding: "utf8",
    maxBuffer: MAX_STDIO_BUFFER_BYTES,
  }).trim();
  const vv = execFileSync("rustc", ["-vV"], {
    encoding: "utf8",
    maxBuffer: MAX_STDIO_BUFFER_BYTES,
  });
  const hostLine = vv.split(/\r?\n/).find((line) => line.startsWith("host: "));
  if (!hostLine) {
    throw new Error("Could not determine rustc host triple from `rustc -vV`");
  }
  const host = hostLine.slice("host: ".length).trim();
  const ext = process.platform === "win32" ? ".exe" : "";
  const llvmBin = path.join(sysroot, "lib", "rustlib", host, "bin");
  return {
    llvmProfdata: path.join(llvmBin, `llvm-profdata${ext}`),
    llvmCov: path.join(llvmBin, `llvm-cov${ext}`),
  };
}

/**
 * Spawns a subprocess with separate stdout/stderr capture, registering it for signal cleanup.
 * @param {string} cmd
 * @param {string[]} args
 * @param {string} cwd
 * @param {NodeJS.ProcessEnv} [env]
 * @returns {Promise<{ code: number, stdout: string, stderr: string }>}
 */
function runCommandSeparated(cmd, args, cwd, env = process.env) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      cwd,
      env,
      stdio: ["ignore", "pipe", "pipe"],
    });
    GLOBAL_ACTIVE_CHILDREN.add(child);
    /** @type {Buffer[]} */
    const outChunks = [];
    /** @type {Buffer[]} */
    const errChunks = [];
    let settled = false;
    child.stdout.on("data", (chunk) => outChunks.push(chunk));
    child.stderr.on("data", (chunk) => errChunks.push(chunk));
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
          stdout: Buffer.concat(outChunks).toString("utf8"),
          stderr: Buffer.concat(errChunks).toString("utf8"),
        });
      }
    });
  });
}

/**
 * Executes a single coverage test job, registering the child for sibling abort handling.
 * @param {CoverageJob} job
 * @param {NodeJS.ProcessEnv} env
 * @param {string} cwd
 * @param {Set<import("node:child_process").ChildProcess>} poolChildren
 * @returns {Promise<{ label: string, code: number, output: string, elapsedSec: number }>}
 */
function runJobAsync(job, env, cwd, poolChildren) {
  return new Promise((resolve, reject) => {
    const bin = job.cmd[0];
    if (!bin) {
      reject(new Error(`Empty command for job ${job.label}`));
      return;
    }
    const started = performance.now();
    const child = spawn(bin, job.cmd.slice(1), {
      cwd,
      env,
      stdio: ["ignore", "pipe", "pipe"],
    });
    GLOBAL_ACTIVE_CHILDREN.add(child);
    poolChildren.add(child);
    /** @type {Buffer[]} */
    const chunks = [];
    let settled = false;
    child.stdout.on("data", (chunk) => chunks.push(chunk));
    child.stderr.on("data", (chunk) => chunks.push(chunk));
    child.once("error", (err) => {
      GLOBAL_ACTIVE_CHILDREN.delete(child);
      poolChildren.delete(child);
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
    child.once("close", (code) => {
      GLOBAL_ACTIVE_CHILDREN.delete(child);
      poolChildren.delete(child);
      if (!settled) {
        settled = true;
        resolve({
          label: job.label,
          code: code ?? 1,
          output: Buffer.concat(chunks).toString("utf8"),
          elapsedSec: (performance.now() - started) / 1000,
        });
      }
    });
  });
}

/**
 * Sends `SIGTERM` to every still-live child in `children`.
 * @param {Set<import("node:child_process").ChildProcess>} children
 */
function signalChildrenTerm(children) {
  for (const ch of children) {
    if (!ch.killed && ch.exitCode === null) {
      ch.kill("SIGTERM");
    }
  }
}

/**
 * Runs jobs concurrently across up to `maxWorkers`, terminating and awaiting siblings if any fails.
 * @param {CoverageJob[]} jobs
 * @param {number} maxWorkers
 * @param {NodeJS.ProcessEnv} env
 * @param {string} cwd
 * @returns {Promise<Array<{ label: string, code: number, output: string, elapsedSec: number }>>}
 */
async function runPool(jobs, maxWorkers, env, cwd) {
  /** @type {Array<{ label: string, code: number, output: string, elapsedSec: number }>} */
  const results = [];
  /** @type {Set<import("node:child_process").ChildProcess>} */
  const poolChildren = new Set();
  let cursor = 0;
  let aborted = false;
  /** @type {Error | null} */
  let firstError = null;

  /** @param {Error} err */
  function abortPool(err) {
    aborted = true;
    firstError ??= err;
    signalChildrenTerm(poolChildren);
  }

  async function worker() {
    while (!aborted) {
      const idx = cursor;
      cursor += 1;
      const job = jobs[idx];
      if (!job) {
        return;
      }
      try {
        const res = await runJobAsync(job, env, cwd, poolChildren);
        results.push(res);
        if (res.code !== 0) {
          abortPool(
            new Error(`FAILED ${res.label} (${res.elapsedSec.toFixed(2)}s):\n${res.output}`),
          );
          return;
        }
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
    await terminateAndWait(poolChildren);
  }
  if (firstError) {
    throw firstError;
  }
  return results;
}

/**
 * Extracts the exact Cargo package name from Cargo's `package_id` field across both modern
 * PackageIdSpec URLs (`path+file://...#<name>@<ver>` or `.../<dir>#<ver>`) and legacy strings
 * (`<name> <ver> (...)`).
 * @param {string} packageId
 * @returns {string}
 */
function extractCargoPackageName(packageId) {
  const hashIdx = packageId.indexOf("#");
  if (hashIdx >= 0) {
    const fragment = packageId.slice(hashIdx + 1);
    const atIdx = fragment.indexOf("@");
    if (atIdx > 0) {
      return fragment.slice(0, atIdx);
    }
    const base = packageId.slice(0, hashIdx);
    const lastSlash = base.lastIndexOf("/");
    return lastSlash >= 0 ? base.slice(lastSlash + 1) : base;
  }
  const spaceIdx = packageId.search(/\s/);
  return spaceIdx >= 0 ? packageId.slice(0, spaceIdx) : packageId;
}

/**
 * Collects unique compiled test binary paths and non-test package bin executables
 * (for `CARGO_BIN_EXE_*` coverage) from `cargo test --no-run --message-format=json`.
 * @param {string} stdout
 * @param {string} pkg
 * @returns {{ bins: string[], extraObjects: string[] }}
 */
function collectTestExecutables(stdout, pkg) {
  /** @type {string[]} */
  const bins = [];
  /** @type {string[]} */
  const extraObjects = [];
  /** @type {Set<string>} */
  const seen = new Set();
  for (const line of stdout.split(/\r?\n/)) {
    if (!line.startsWith("{")) {
      continue;
    }
    /** @type {{ reason?: string, package_id?: string, executable?: unknown, profile?: { test?: boolean }, target?: { kind?: string[] } }} */
    const obj = JSON.parse(line);
    const exe = obj.executable;
    if (
      obj.reason !== "compiler-artifact" ||
      typeof exe !== "string" ||
      seen.has(exe) ||
      !existsSync(exe)
    ) {
      continue;
    }
    if (obj.profile?.test) {
      seen.add(exe);
      bins.push(exe);
    } else if (
      Array.isArray(obj.target?.kind) &&
      obj.target.kind.includes("bin") &&
      extractCargoPackageName(String(obj.package_id ?? "")) === pkg
    ) {
      seen.add(exe);
      extraObjects.push(exe);
    }
  }
  return { bins, extraObjects };
}

/**
 * Ensures `profDir/.cov-rustc-wrapper.sh` exists and cleans prior instrumented crate artifacts
 * when switching the active single-package coverage target for `profileKey`.
 * @param {string} profDir
 * @param {string} pkg
 * @param {"cov" | "default"} profileKey
 * @param {string} repoRoot
 * @returns {Promise<string>}
 */
async function prepareSinglePackageWrapper(profDir, pkg, profileKey, repoRoot) {
  const wrapperPath = path.join(profDir, ".cov-rustc-wrapper.sh");
  const script = [
    "#!/bin/sh",
    'case " $* " in',
    '  *" --crate-type proc-macro "*|*" --crate-type=proc-macro "*|*" --crate-name build_script_build "*|*" --crate-name=build_script_build "*|*" -vV "*|*" --print "*)',
    '    exec "$@"',
    "    ;;",
    "esac",
    'if [ -n "$DNAM_COV_TARGET_PKG" ] && [ "$CARGO_PKG_NAME" = "$DNAM_COV_TARGET_PKG" ]; then',
    '  exec "$@" -C instrument-coverage --cfg=coverage "--check-cfg=cfg(coverage)"',
    "fi",
    'exec "$@"',
    "",
  ].join("\n");
  writeFileSync(wrapperPath, script, "utf8");
  chmodSync(wrapperPath, 0o755);

  const markerPath = path.join(profDir, `.cov-active-pkg-${profileKey}`);
  const prevPkg = existsSync(markerPath) ? readFileSync(markerPath, "utf8").trim() : "";
  const cargoProfile = profileKey === "cov" ? "cov" : "dev";

  if (prevPkg.length === 0) {
    await runCommandSeparated(
      "cargo",
      ["clean", "--target-dir", profDir, "--profile", cargoProfile],
      repoRoot,
    );
    if (profileKey === "default") {
      await runCommandSeparated(
        "cargo",
        ["clean", "--target-dir", profDir, "--profile", "test"],
        repoRoot,
      );
    }
  } else if (prevPkg !== pkg) {
    const cleanTargeted = await runCommandSeparated(
      "cargo",
      ["clean", "--target-dir", profDir, "--profile", cargoProfile, "-p", prevPkg, "-p", pkg],
      repoRoot,
    );
    if (profileKey === "default") {
      await runCommandSeparated(
        "cargo",
        ["clean", "--target-dir", profDir, "--profile", "test", "-p", prevPkg, "-p", pkg],
        repoRoot,
      );
    }
    if (cleanTargeted.code !== 0) {
      await runCommandSeparated(
        "cargo",
        ["clean", "--target-dir", profDir, "--profile", cargoProfile],
        repoRoot,
      );
    }
  }
  writeFileSync(markerPath, `${pkg}\n`, "utf8");
  return wrapperPath;
}

/**
 * Enumerates tests inside a compiled Rust test binary without writing profraw noise or piping stderr.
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
      env: { ...process.env, LLVM_PROFILE_FILE: os.devNull },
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
 * Builds parallel execution jobs across unit tests, integration tests, and capture shards.
 * @param {string[]} bins
 * @param {CoverageCliOptions} opts
 * @param {string} repoRoot
 * @returns {CoverageJob[]}
 */
function buildJobs(bins, opts, repoRoot) {
  const crateSnake = opts.pkg.replaceAll("-", "_");
  if (opts.mode !== "sharded-capture") {
    return bins.map((bin) => {
      const name = path.basename(bin);
      const threads = name.startsWith(`${crateSnake}-`) ? "4" : "2";
      return { label: name, cmd: [bin, `--test-threads=${threads}`] };
    });
  }

  /** @type {CoverageJob[]} */
  const libJobs = [];
  /** @type {Array<{ priority: number, job: CoverageJob }>} */
  const heavyTagged = [];
  /** @type {CoverageJob[]} */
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
      /** @type {CoverageJob} */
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
 * Removes files in `dir` matching `predicate`.
 * @param {string} dir
 * @param {(name: string) => boolean} predicate
 */
function removeMatchingFiles(dir, predicate) {
  if (!existsSync(dir)) {
    return;
  }
  for (const name of readdirSync(dir)) {
    if (predicate(name)) {
      rmSync(path.join(dir, name), { force: true });
    }
  }
}

async function main() {
  registerSignalCleanup();
  const opts = parseCliArgs(process.argv.slice(2));
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(scriptDir, "..");
  const srcDir = path.resolve(repoRoot, opts.sources);
  const profDir = path.join(repoRoot, "target", "llvm-cov-target");
  const { llvmProfdata, llvmCov } = resolveLlvmTools();

  mkdirSync(profDir, { recursive: true });
  const profPrefix = `${opts.pkg}-cov-`;
  const profdataFile = `${opts.pkg}-cov.profdata`;
  const profdataPath = path.join(profDir, profdataFile);
  removeMatchingFiles(
    profDir,
    (name) => (name.startsWith(profPrefix) && name.endsWith(".profraw")) || name === profdataFile,
  );

  const wrapperPath = await prepareSinglePackageWrapper(profDir, opts.pkg, opts.profile, repoRoot);
  const cargoArgs = ["test", "--target-dir", profDir];
  if (opts.profile !== "default") {
    cargoArgs.push("--profile", opts.profile);
  }
  cargoArgs.push("--package", opts.pkg);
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

  const buildEnv = {
    ...process.env,
    RUSTC_WRAPPER: wrapperPath,
    DNAM_COV_TARGET_PKG: opts.pkg,
    CARGO_INCREMENTAL: "0",
  };
  const buildRes = await runCommandSeparated("cargo", cargoArgs, repoRoot, buildEnv);
  if (buildRes.code !== 0) {
    process.stderr.write(buildRes.stderr);
    process.exitCode = buildRes.code;
    return;
  }

  const { bins, extraObjects } = collectTestExecutables(buildRes.stdout, opts.pkg);
  const firstBin = bins[0];
  if (!firstBin) {
    process.stderr.write(buildRes.stderr);
    throw new Error(`No instrumented ${opts.pkg} test binaries found`);
  }

  const jobs = buildJobs(bins, opts, repoRoot);
  const workerCap =
    opts.mode === "sharded-capture"
      ? Math.max(4, Math.min(8, os.availableParallelism()))
      : Math.min(8, jobs.length);
  const runEnv = {
    ...process.env,
    LLVM_PROFILE_FILE: path.join(profDir, `${profPrefix}%p-%8m.profraw`),
  };

  const startedAll = performance.now();
  const timings = await runPool(jobs, workerCap, runEnv, repoRoot);
  const totalSec = (performance.now() - startedAll) / 1000;

  if (opts.mode === "sharded-capture") {
    const top5 = [...timings]
      .sort((a, b) => b.elapsedSec - a.elapsedSec)
      .slice(0, 5)
      .map((item) => `${item.label}=${item.elapsedSec.toFixed(1)}s`)
      .join(", ");
    console.log(
      `Sharded coverage tests passed (${jobs.length} jobs across ${workerCap}w in ${totalSec.toFixed(2)}s; top5: ${top5})`,
    );
  }

  const profraws = readdirSync(profDir)
    .filter((name) => name.startsWith(profPrefix) && name.endsWith(".profraw"))
    .map((name) => path.join(profDir, name));
  if (profraws.length === 0) {
    throw new Error(`No ${profPrefix}*.profraw files generated`);
  }

  execFileSync(llvmProfdata, ["merge", "-sparse", ...profraws, "-o", profdataPath], {
    cwd: repoRoot,
    stdio: "inherit",
    maxBuffer: MAX_STDIO_BUFFER_BYTES,
  });
  const objectArgs = [
    firstBin,
    ...[...bins.slice(1), ...extraObjects].map((bin) => `--object=${bin}`),
  ];
  execFileSync(
    llvmCov,
    ["report", `--instr-profile=${profdataPath}`, ...objectArgs, "--sources", srcDir],
    { cwd: repoRoot, stdio: "inherit", maxBuffer: MAX_STDIO_BUFFER_BYTES },
  );
  const exportJson = execFileSync(
    llvmCov,
    [
      "export",
      "--summary-only",
      `--instr-profile=${profdataPath}`,
      ...objectArgs,
      "--sources",
      srcDir,
    ],
    { cwd: repoRoot, encoding: "utf8", maxBuffer: MAX_STDIO_BUFFER_BYTES },
  );
  /** @type {{ data?: Array<{ totals?: { lines?: { percent?: number } } }> }} */
  const parsedExport = JSON.parse(exportJson);
  const pct = parsedExport.data?.[0]?.totals?.lines?.percent;
  if (typeof pct !== "number") {
    throw new Error("Could not parse line coverage percentage from llvm-cov export JSON");
  }

  removeMatchingFiles(
    profDir,
    (name) => (name.startsWith(profPrefix) && name.endsWith(".profraw")) || name === profdataFile,
  );

  console.log(
    `${opts.pkg} line coverage: ${pct.toFixed(2)}% (tests ran in ${totalSec.toFixed(2)}s)`,
  );
  if (pct < opts.minLines) {
    throw new Error(`Line coverage ${pct.toFixed(2)}% < ${opts.minLines.toFixed(1)}%`);
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  terminateAndWait(GLOBAL_ACTIVE_CHILDREN).finally(() => {
    process.exit(1);
  });
});
