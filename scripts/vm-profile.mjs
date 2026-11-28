// @ts-check
/**
 * Builds `dnam-vm` `realtime_wcet` under `--profile profiling --features profile-stages`,
 * records a headless `samply` CPU trace in a temporary folder, and summarizes the top
 * exclusive (self) and inclusive stage hotspots to stdout before removing trace artifacts.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import {
  buildProfilingBenchBinary,
  prependCargoBinToPath,
  summarizeSamplyProfile,
} from "./samply-summary.mjs";

function main() {
  const env = prependCargoBinToPath(process.env);
  const targetDir = process.env["CARGO_TARGET_DIR"] || path.resolve(process.cwd(), "target");
  const tmpDir =
    process.env["DNAM_PROFILE_TMP_DIR"] || path.join(targetDir, `.vm-profile-${process.pid}`);
  mkdirSync(tmpDir, { recursive: true });

  const traceGz = path.join(tmpDir, "wcet.json.gz");
  const symsJson = path.join(tmpDir, "wcet.json.syms.json");

  try {
    const bin = buildProfilingBenchBinary({
      pkg: "dnam-vm",
      bench: "realtime_wcet",
      features: "profile-stages",
    });
    execFileSync(
      "samply",
      ["record", "-s", "--unstable-presymbolicate", "-o", traceGz, "--", bin, "--test"],
      { env, stdio: "inherit" },
    );
    summarizeSamplyProfile(
      traceGz,
      symsJson,
      (totalWeight) =>
        `dnam-vm samply profile (--profile profiling --features profile-stages, weight=${totalWeight})`,
    );
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
