#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const pkgDir = resolve(scriptDir, "..");
const repoRoot = resolve(pkgDir, "../..");
const distDir = join(pkgDir, "dist");

const isDebug = process.argv.includes("--debug") || process.env["DNAM_BUILD_PROFILE"] === "debug";
const isProfiling =
  !isDebug &&
  (process.argv.includes("--profiling") ||
    process.env["DNAM_PROFILE"] === "1" ||
    process.env["DNAM_BUILD_PROFILE"] === "profiling");

const targetMode = isDebug ? "debug" : isProfiling ? "profiling" : "release";
const cargoProfileArgs =
  targetMode === "debug"
    ? []
    : targetMode === "profiling"
      ? ["--profile", "profiling"]
      : ["--release"];
const cargoTargetProfileDir = targetMode;

const nativeOutDir = join(distDir, "native", targetMode);
const wasmOutDir = join(distDir, "wasm", targetMode);
mkdirSync(nativeOutDir, { recursive: true });
mkdirSync(wasmOutDir, { recursive: true });

const platform = process.platform;
const arch = process.arch;
const libFileName =
  platform === "darwin"
    ? "libdnam_js.dylib"
    : platform === "win32"
      ? "dnam_js.dll"
      : "libdnam_js.so";
const nodeAddonFileName = `dnam.${platform}-${arch}.node`;
const destNodeAddon = join(nativeOutDir, nodeAddonFileName);

// 1. Build host Node-API v10 addon (`dnam-js` cdylib with default `testing` feature)
execFileSync("cargo", ["build", "--package", "dnam-js", ...cargoProfileArgs], {
  cwd: repoRoot,
  stdio: "inherit",
});
const hostLibPath = join(repoRoot, "target", cargoTargetProfileDir, libFileName);
if (!existsSync(hostLibPath)) {
  throw new Error(`Expected host cdylib at ${hostLibPath}`);
}
copyFileSync(hostLibPath, destNodeAddon);

const localWasmOptJs = join(pkgDir, "node_modules", "binaryen", "bin", "wasm-opt");

function hasNativeWasmOpt() {
  try {
    execFileSync("wasm-opt", ["--version"], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

const nativeWasmOptAvailable = hasNativeWasmOpt();

function optimizeWasm(optLevel, srcPath, destPath, skipInDebug) {
  if (targetMode === "debug" && skipInDebug) {
    copyFileSync(srcPath, destPath);
    return;
  }
  // Single-threaded JS `binaryen.js` takes >15 min at `-O3` on the 14+ MiB trainer binary,
  // whereas Rust already compiles with `opt-level = 3` + LTO + `+simd128`; use `-O1` on JS
  // `binaryen.js` fallback and full `-O3` whenever native C++ `wasm-opt` is available.
  const effectiveOpt = nativeWasmOptAvailable ? optLevel : "-O1";
  const wasmOptFlags = [
    effectiveOpt,
    "--strip-dwarf",
    ...(targetMode === "release" ? ["--strip-producers"] : ["--debuginfo"]),
    "--enable-simd",
    "--enable-bulk-memory",
    "--enable-nontrapping-float-to-int",
    "--enable-sign-ext",
    "--enable-mutable-globals",
    "-o",
    destPath,
    srcPath,
  ];
  if (nativeWasmOptAvailable) {
    execFileSync("wasm-opt", wasmOptFlags, {
      cwd: pkgDir,
      stdio: "inherit",
    });
  } else {
    execFileSync(process.execPath, [localWasmOptJs, ...wasmOptFlags], {
      cwd: pkgDir,
      stdio: "inherit",
    });
  }
}

// 2. Build lean WebAssembly SIMD128 runtime (`dnam.wasm`, `--no-default-features`, zero solver bloat)
const wasmExtraConfig =
  targetMode === "debug"
    ? ["--config", 'profile.dev.strip="debuginfo"']
    : targetMode === "profiling"
      ? ["--config", 'profile.profiling.strip="debuginfo"']
      : [];
execFileSync(
  "cargo",
  [
    "build",
    "--package",
    "dnam-js",
    "--target",
    "wasm32-unknown-unknown",
    ...cargoProfileArgs,
    "--no-default-features",
    ...wasmExtraConfig,
  ],
  {
    cwd: repoRoot,
    stdio: "inherit",
  },
);

const wasmSrcPath = join(
  repoRoot,
  "target",
  "wasm32-unknown-unknown",
  cargoTargetProfileDir,
  "dnam_js.wasm",
);
const destWasmPath = join(wasmOutDir, "dnam.wasm");
if (!existsSync(wasmSrcPath)) {
  throw new Error(`Expected WASM binary at ${wasmSrcPath}`);
}
optimizeWasm("-O1", wasmSrcPath, destWasmPath, false);

// 3. Build speed-compiled WebAssembly SIMD128 worker trainer (`dnam_capture_worker.wasm`,
//    `--no-default-features --features worker-trainer`, `opt-level = 3`, `+simd128`, LTO,
//    `4 MiB` WASM shadow stack matching `TRAINER_WASM_INITIAL_PAGES = 256` without
//    invalidating upstream cached workspace `.rmeta` artifacts for lean `dnam.wasm`).
const workerTrainerConfig =
  targetMode === "debug"
    ? [
        "--config",
        "profile.dev.opt-level=3",
        "--config",
        'profile.dev.lto="thin"',
        "--config",
        'profile.dev.strip="debuginfo"',
      ]
    : wasmExtraConfig;
execFileSync(
  "cargo",
  [
    "rustc",
    "--package",
    "dnam-js",
    "--target",
    "wasm32-unknown-unknown",
    ...cargoProfileArgs,
    "--no-default-features",
    "--features",
    "worker-trainer",
    ...workerTrainerConfig,
    "--",
    "-C",
    "link-arg=-zstack-size=4194304",
  ],
  {
    cwd: repoRoot,
    stdio: "inherit",
  },
);

const destWorkerWasmPath = join(wasmOutDir, "dnam_capture_worker.wasm");
if (!existsSync(wasmSrcPath)) {
  throw new Error(`Expected worker trainer WASM binary at ${wasmSrcPath}`);
}
optimizeWasm("-O3", wasmSrcPath, destWorkerWasmPath, true);
