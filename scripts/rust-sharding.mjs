// @ts-check
/**
 * Shared LPT test-sharding & GPU-exclusivity helpers for `rust-parallel-test.mjs` and `rust-coverage.mjs`.
 */

import { execFileSync } from "node:child_process";
import { closeSync, openSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const MAX_STDIO_BUFFER_BYTES = 64 * 1024 * 1024;

const HEAVY_CAPTURE_KEYS = [
  "fast_canary_chain",
  "plumbing_and_structural_contract",
  "vm_expressiveness_oracle",
  "coupled_hadamard",
  "test_t2_",
  "48k_window",
  "mode1_streaming",
  "lfo_brake",
  "lfo_skew",
  "strided_bezout",
  "routing_topologies",
  "mode0_shortcut",
  "trails_switch",
  "zero_name_heuristic",
  "hadamard",
  "two_path_capture_vault",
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
  "spec_verification",
  "live_null",
  "case_09",
  "adversaries_and_topologies",
  "direct_t1_matrix",
];

const GPU_JOB_KEYS = [
  "lib:solver_other",
  "lib:solver_stage_b_core",
  "lib:solver_stage_b_spectral_bus",
  "two_path_capture_vault",
  "step2_3_regressions",
  "oracles::",
  "wgpu_parity::",
  "cpu_wgpu_parity",
  "solver_end_to_end",
];

const QUALIFY_LPT_KEYS = [
  "wgpu_parity::test_cpu_vs_wgpu_e2e_chain01",
  "chain12",
  "chain14",
  "chain11",
  "chain13",
  "chain04",
  "chain15",
  "chain08",
  "chain16",
  "chain07",
  "chain17",
  "chain06",
  "chain10",
  "chain09",
  "chain02",
  "chain03",
  "chain01",
  "chain18",
  "chain05",
  "multirate_192khz",
  "wgpu_parity::",
  "hardware_fault_decorator",
  "self_tests::",
];

/**
 * @typedef {{ label: string, cmd: string[], usesGpu?: boolean }} ShardedRustJob
 */

/**
 * Returns `true` if the test job uses `gpu-wgpu` Metal compute and must be serialized.
 * @param {string} label
 * @returns {boolean}
 */
export function isGpuJob(label) {
  return GPU_JOB_KEYS.some((key) => label.includes(key));
}

/**
 * Creates a single-threaded shard job entry for `--mode sharded-train` or `sharded-capture`.
 * @param {string} bin
 * @param {string} label
 * @param {string | null} filter
 * @param {string[]} skips
 * @returns {ShardedRustJob}
 */
function shardJob(bin, label, filter, ...skips) {
  const cmd = filter ? [bin, filter] : [bin];
  for (const skip of skips) {
    cmd.push("--skip", skip);
  }
  cmd.push("--test-threads=1");
  return { label, cmd, usesGpu: isGpuJob(label) };
}

/**
 * Enumerates tests inside a compiled Rust test binary via `--list`.
 * @param {string} binPath
 * @param {string} repoRoot
 * @param {string[]} extraArgs
 * @param {NodeJS.ProcessEnv} [extraEnv]
 * @returns {string[]}
 */
export function listBinaryTests(binPath, repoRoot, extraArgs, extraEnv = {}) {
  const devNullFd = openSync(os.devNull, "w");
  try {
    const out = execFileSync(binPath, ["--list", ...extraArgs], {
      cwd: repoRoot,
      env: { ...process.env, ...extraEnv },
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
 * Builds LPT-ordered lib-shard and integration-binary jobs for `--mode sharded-train`.
 * @param {string[]} bins
 * @param {string} pkg
 * @returns {ShardedRustJob[]}
 */
export function buildShardedTrainJobs(bins, pkg) {
  const crateSnake = pkg.replaceAll("-", "_");
  /** @type {ShardedRustJob[]} */
  const libJobs = [];
  /** @type {ShardedRustJob[]} */
  const gpuBins = [];
  /** @type {ShardedRustJob[]} */
  const cpuBins = [];

  for (const bin of bins) {
    const name = path.basename(bin);
    if (name.startsWith(`${crateSnake}-`)) {
      libJobs.push(
        shardJob(
          bin,
          "lib:pass2_hybrid_contrastive_suite",
          "solver::pass2_opt::hybrid::contrastive_film::tests::",
        ),
        shardJob(bin, "lib:pass2_hybrid_phase2b", "solver::pass2_opt::hybrid::phase2b::"),
        shardJob(
          bin,
          "lib:pass2_opt_non_hybrid",
          "solver::pass2_opt::",
          "solver::pass2_opt::hybrid::",
        ),
        shardJob(bin, "lib:pass2_hybrid_phase2a", "solver::pass2_opt::hybrid::phase2a::"),
        shardJob(bin, "lib:pass2_hybrid_windows", "solver::pass2_opt::hybrid::windows::"),
        shardJob(
          bin,
          "lib:pass2_hybrid_contrastive_units",
          "solver::pass2_opt::hybrid::contrastive_film::",
          "solver::pass2_opt::hybrid::contrastive_film::tests::",
        ),
        shardJob(
          bin,
          "lib:pass2_hybrid_other",
          "solver::pass2_opt::hybrid::",
          "solver::pass2_opt::hybrid::contrastive_film::",
          "solver::pass2_opt::hybrid::phase2a::",
          "solver::pass2_opt::hybrid::phase2b::",
          "solver::pass2_opt::hybrid::windows::",
        ),
        shardJob(
          bin,
          "lib:pass3_varpro_rest",
          "solver::pass3_varpro::",
          "solver::pass3_varpro::pre_conv_proj::",
        ),
        shardJob(bin, "lib:pass3_pre_conv_proj", "solver::pass3_varpro::pre_conv_proj::"),
        shardJob(
          bin,
          "lib:solver_other",
          "solver::",
          "solver::pass1_probe::",
          "solver::pass2_opt::",
          "solver::pass3_varpro::",
        ),
        shardJob(bin, "lib:pass1_probe", "solver::pass1_probe::"),
        shardJob(bin, "lib:perceptual", "perceptual::"),
        shardJob(bin, "lib:core_other", null, "solver::", "perceptual::"),
      );
      continue;
    }
    const usesGpu = isGpuJob(name);
    const entry = { label: name, cmd: [bin, "--test-threads=2"], usesGpu };
    (usesGpu ? gpuBins : cpuBins).push(entry);
  }
  return [...gpuBins, ...libJobs, ...cpuBins];
}

/**
 * Builds LPT-ordered per-test and lib-shard jobs for `--mode sharded-capture`.
 * @param {string[]} bins
 * @param {string} pkg
 * @param {string} repoRoot
 * @param {NodeJS.ProcessEnv} [extraEnv]
 * @returns {ShardedRustJob[]}
 */
export function buildShardedCaptureJobs(bins, pkg, repoRoot, extraEnv = {}) {
  const crateSnake = pkg.replaceAll("-", "_");
  /** @type {ShardedRustJob[]} */
  const libJobs = [];
  /** @type {Array<{ priority: number, job: ShardedRustJob }>} */
  const heavyTagged = [];
  /** @type {ShardedRustJob[]} */
  const midJobs = [];

  for (const bin of bins) {
    const name = path.basename(bin);
    if (name.startsWith(`${crateSnake}-`)) {
      libJobs.push(
        shardJob(
          bin,
          "lib:stimulus_other",
          "stimulus::",
          "stimulus::batch::",
          "stimulus::pipeline::",
          "stimulus::physics_probe::",
        ),
        shardJob(
          bin,
          "lib:solver_stage_b_spectral_bus",
          "solver::stage_b_backbone::spectral_bus::",
        ),
        shardJob(
          bin,
          "lib:solver_stage_b_core",
          "solver::stage_b_backbone::",
          "solver::stage_b_backbone::spectral_bus::",
        ),
        shardJob(bin, "lib:stimulus_physics_probe", "stimulus::physics_probe::"),
        shardJob(bin, "lib:stimulus_pipeline", "stimulus::pipeline::"),
        shardJob(
          bin,
          "lib:solver_other",
          "solver::",
          "solver::stage_b_backbone::",
          "solver::stage_c_knobs::",
        ),
        shardJob(bin, "lib:solver_stage_c", "solver::stage_c_knobs::"),
        shardJob(bin, "lib:stimulus_batch", "stimulus::batch::"),
        shardJob(bin, "lib:non_stimulus", null, "solver::", "stimulus::"),
      );
      continue;
    }
    const allLines = listBinaryTests(bin, repoRoot, [], extraEnv);
    const ignored = new Set(listBinaryTests(bin, repoRoot, ["--ignored"], extraEnv));
    for (const line of allLines) {
      if (!line.endsWith(": test") || ignored.has(line)) {
        continue;
      }
      const testName = line.slice(0, -": test".length);
      /** @type {ShardedRustJob} */
      const entry = {
        label: testName,
        cmd: [bin, "--exact", testName, "--test-threads=1"],
        usesGpu: isGpuJob(testName),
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
  return [
    ...heavyTagged.slice(0, 4).map((item) => item.job),
    ...libJobs,
    ...heavyTagged.slice(4).map((item) => item.job),
    ...midJobs,
  ];
}

/**
 * Builds LPT-ordered per-test jobs across opt-in `--ignored` qualification targets for
 * `--mode sharded-capture-qualify`.
 * @param {string[]} bins
 * @param {string} pkg
 * @param {string} repoRoot
 * @param {string} [filterSubstr]
 * @param {NodeJS.ProcessEnv} [extraEnv]
 * @returns {ShardedRustJob[]}
 */
export function buildShardedCaptureQualifyJobs(
  bins,
  pkg,
  repoRoot,
  filterSubstr = "",
  extraEnv = {},
) {
  const crateSnake = pkg.replaceAll("-", "_");
  const trimmedFilter = filterSubstr.trim();
  /** @type {Array<{ priority: number, job: ShardedRustJob }>} */
  const tagged = [];

  for (const bin of bins) {
    const name = path.basename(bin);
    if (name.startsWith(`${crateSnake}-`)) {
      continue;
    }
    const ignoredLines = listBinaryTests(bin, repoRoot, ["--ignored"], extraEnv);
    for (const line of ignoredLines) {
      if (!line.endsWith(": test")) {
        continue;
      }
      const testName = line.slice(0, -": test".length);
      if (trimmedFilter.length > 0 && !testName.includes(trimmedFilter)) {
        continue;
      }
      /** @type {ShardedRustJob} */
      const job = {
        label: testName,
        cmd: [bin, "--ignored", "--exact", testName, "--test-threads=1", "--nocapture"],
        usesGpu: isGpuJob(testName),
      };
      const idx = QUALIFY_LPT_KEYS.findIndex((key) => testName.includes(key));
      tagged.push({
        priority: idx >= 0 ? idx : QUALIFY_LPT_KEYS.length,
        job,
      });
    }
  }

  tagged.sort((a, b) => a.priority - b.priority || a.job.label.localeCompare(b.job.label));
  return tagged.map((item) => item.job);
}
