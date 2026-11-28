// @ts-check
/**
 * Builds `dnam-vm` `realtime_wcet` under `--profile profiling --features profile-stages`,
 * records a headless `samply` CPU trace in a temporary folder, and summarizes the top
 * exclusive (self) and inclusive stage hotspots to stdout before removing trace artifacts.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { gunzipSync } from "node:zlib";

const MAX_STDIO_BYTES = 64 * 1024 * 1024;
const TOP_HOTSPOTS = 20;

/**
 * Resolves the compiled `realtime_wcet` binary emitted by `cargo bench --no-run`.
 * @returns {string}
 */
function buildProfilingWcetBinary() {
  const raw = execFileSync(
    "cargo",
    [
      "bench",
      "--package",
      "dnam-vm",
      "--profile",
      "profiling",
      "--features",
      "profile-stages",
      "--bench",
      "realtime_wcet",
      "--no-run",
      "--message-format=json",
    ],
    { encoding: "utf8", maxBuffer: MAX_STDIO_BYTES },
  );
  let bin = "";
  for (const line of raw.split("\n")) {
    if (!line.trim()) continue;
    const msg = JSON.parse(line);
    if (
      msg.reason === "compiler-artifact" &&
      msg.target?.name === "realtime_wcet" &&
      typeof msg.executable === "string"
    ) {
      bin = msg.executable;
    }
  }
  if (!bin) {
    throw new Error("Could not locate compiled realtime_wcet profiling executable");
  }
  return bin;
}

/**
 * Binary-searches sorted `[rva, end, name]` ranges for `addr`.
 * @param {Array<{ rva: number, end: number, name: string }>} table
 * @param {number} addr
 * @returns {string | null}
 */
function lookupSymbol(table, addr) {
  let lo = 0;
  let hi = table.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const entry = table[mid];
    if (!entry) return null;
    if (addr < entry.rva) {
      hi = mid - 1;
    } else if (addr >= entry.end) {
      lo = mid + 1;
    } else {
      return entry.name;
    }
  }
  return null;
}

/**
 * Builds per-library sorted RVA symbol tables from `wcet.json.syms.json`.
 * @param {string} symsPath
 * @returns {Map<string, Array<{ rva: number, end: number, name: string }>>}
 */
function loadSymbolTables(symsPath) {
  const syms = JSON.parse(readFileSync(symsPath, "utf8"));
  /** @type {string[]} */
  const strTbl = syms.string_table ?? [];
  /** @type {Map<string, Array<{ rva: number, end: number, name: string }>>} */
  const symByLib = new Map();

  for (const d of syms.data ?? []) {
    const sorted = (d.symbol_table ?? [])
      .map((/** @type {{ rva: number, size: number, symbol: number }} */ e) => ({
        rva: e.rva,
        end: e.rva + e.size,
        name: strTbl[e.symbol] ?? "",
      }))
      .sort((/** @type {{ rva: number }} */ a, /** @type {{ rva: number }} */ b) => a.rva - b.rva);
    symByLib.set(d.debug_name, sorted);
  }
  return symByLib;
}

/**
 * @typedef {{ debugName?: string, name?: string }} SamplyLib
 * @typedef {{
 *   stringArray: string[],
 *   resourceTable: { lib: Array<number | null> },
 *   funcTable: { name: number[], resource: Array<number | null> },
 *   frameTable: { func: number[], address: Array<number | null> },
 *   stackTable: { frame: number[], prefix: Array<number | null> },
 *   samples?: { stack: Array<number | null>, weight?: number[] },
 * }} SamplyThread
 */

/**
 * Resolves a single samply frame index into a demangled symbol name.
 * @param {SamplyThread} thread
 * @param {SamplyLib[]} libs
 * @param {Map<string, Array<{ rva: number, end: number, name: string }>>} symByLib
 * @param {number} frameIdx
 * @returns {string}
 */
function resolveFrameSymbol(thread, libs, symByLib, frameIdx) {
  const fnIdx = thread.frameTable.func[frameIdx];
  if (fnIdx === undefined) return "<unknown>";
  const resIdx = thread.funcTable.resource[fnIdx];
  const addr = thread.frameTable.address[frameIdx];
  if (resIdx != null && addr != null) {
    const libIdx = thread.resourceTable.lib[resIdx];
    const lib = libIdx != null ? libs[libIdx] : undefined;
    const libName = lib?.debugName ?? lib?.name;
    const tbl = typeof libName === "string" ? symByLib.get(libName) : undefined;
    const resolved = tbl ? lookupSymbol(tbl, addr) : null;
    if (resolved) return resolved;
  }
  const nameIdx = thread.funcTable.name[fnIdx];
  return String((nameIdx !== undefined ? thread.stringArray[nameIdx] : undefined) ?? "<unknown>");
}

/**
 * Accumulates exclusive (self) and inclusive weights across one profile thread.
 * @param {SamplyThread} thread
 * @param {SamplyLib[]} libs
 * @param {Map<string, Array<{ rva: number, end: number, name: string }>>} symByLib
 * @param {Map<string, number>} selfCounts
 * @param {Map<string, number>} inclCounts
 * @returns {number}
 */
function accumulateThreadSamples(thread, libs, symByLib, selfCounts, inclCounts) {
  const stacks = thread.samples?.stack ?? [];
  const weights = thread.samples?.weight;
  const stackFrames = thread.stackTable.frame;
  const stackPrefix = thread.stackTable.prefix;
  let threadWeight = 0;

  for (let i = 0; i < stacks.length; i++) {
    const st = stacks[i];
    if (st == null) continue;
    const w = weights?.[i] ?? 1;
    threadWeight += w;

    const topFrame = stackFrames[st];
    if (topFrame !== undefined) {
      const selfSym = resolveFrameSymbol(thread, libs, symByLib, topFrame);
      selfCounts.set(selfSym, (selfCounts.get(selfSym) ?? 0) + w);
    }

    const seen = new Set();
    /** @type {number | null | undefined} */
    let cur = st;
    while (cur != null) {
      const fr = stackFrames[cur];
      if (fr !== undefined) {
        const sym = resolveFrameSymbol(thread, libs, symByLib, fr);
        if (!seen.has(sym)) {
          seen.add(sym);
          inclCounts.set(sym, (inclCounts.get(sym) ?? 0) + w);
        }
      }
      cur = stackPrefix[cur];
    }
  }
  return threadWeight;
}

/**
 * Parses `wcet.json.gz` + `wcet.json.syms.json` and prints top self & inclusive hotspots.
 * @param {string} traceGzPath
 * @param {string} symsPath
 */
function summarizeSamplyProfile(traceGzPath, symsPath) {
  const prof = JSON.parse(gunzipSync(readFileSync(traceGzPath)).toString("utf8"));
  const symByLib = loadSymbolTables(symsPath);
  const libs = prof.libs ?? [];
  /** @type {Map<string, number>} */
  const selfCounts = new Map();
  /** @type {Map<string, number>} */
  const inclCounts = new Map();
  let totalWeight = 0;

  for (const thread of prof.threads ?? []) {
    totalWeight += accumulateThreadSamples(thread, libs, symByLib, selfCounts, inclCounts);
  }

  const printTop = (/** @type {string} */ title, /** @type {Map<string, number>} */ map) => {
    console.log(title);
    for (const [fn, w] of [...map.entries()].sort((a, b) => b[1] - a[1]).slice(0, TOP_HOTSPOTS)) {
      const pct = totalWeight > 0 ? ((100 * w) / totalWeight).toFixed(2).padStart(6) : "  0.00";
      console.log(`  ${pct}%  (${String(w).padStart(6)})  ${fn}`);
    }
  };

  console.log(
    `\n=== dnam-vm samply profile (--profile profiling --features profile-stages, weight=${totalWeight}) ===`,
  );
  printTop("--- TOP 20 SELF (EXCLUSIVE) ---", selfCounts);
  printTop("--- TOP 20 INCLUSIVE ---", inclCounts);
}

function main() {
  const cargoBinDir = path.join(os.homedir(), ".cargo", "bin");
  const currentPath = process.env["PATH"];
  const env = {
    ...process.env,
    PATH: currentPath ? `${cargoBinDir}:${currentPath}` : cargoBinDir,
  };
  const targetDir = process.env["CARGO_TARGET_DIR"] || path.resolve(process.cwd(), "target");
  const tmpDir =
    process.env["DNAM_PROFILE_TMP_DIR"] || path.join(targetDir, `.vm-profile-${process.pid}`);
  mkdirSync(tmpDir, { recursive: true });

  const traceGz = path.join(tmpDir, "wcet.json.gz");
  const symsJson = path.join(tmpDir, "wcet.json.syms.json");

  try {
    const bin = buildProfilingWcetBinary();
    execFileSync(
      "samply",
      ["record", "-s", "--unstable-presymbolicate", "-o", traceGz, "--", bin, "--test"],
      { env, stdio: "inherit" },
    );
    summarizeSamplyProfile(traceGz, symsJson);
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

main();
