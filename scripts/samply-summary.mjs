// @ts-check
/**
 * Shared `samply` CPU trace summarizer and profiling-binary builder for Rust crates
 * in the DNAM monorepo (`--profile profiling`, headless `--unstable-presymbolicate`).
 */

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { gunzipSync } from "node:zlib";

const MAX_STDIO_BYTES = 64 * 1024 * 1024;
const DEFAULT_TOP_HOTSPOTS = 20;

/**
 * @typedef {{ rva: number, end: number, name: string }} SymbolRange
 * @typedef {{ rva: number, size: number, symbol: number }} RawSymbolEntry
 * @typedef {{ debug_name: string, symbol_table?: RawSymbolEntry[] }} RawSymLibData
 * @typedef {{ string_table?: string[], data?: RawSymLibData[] }} RawSymFile
 * @typedef {{ debugName?: string, name?: string }} SamplyLib
 * @typedef {{
 *   stringArray: string[],
 *   resourceTable: { lib: (number | null)[] },
 *   funcTable: { name: number[], resource: (number | null)[] },
 *   frameTable: { func: number[], address: (number | null)[] },
 *   stackTable: { frame: number[], prefix: (number | null)[] },
 *   samples?: { stack: (number | null)[], weight?: number[] },
 * }} SamplyThread
 * @typedef {{ libs?: SamplyLib[], threads?: SamplyThread[] }} SamplyProfile
 */

/**
 * Returns a shallow clone of `baseEnv` with `$HOME/.cargo/bin` prepended to `PATH`.
 * @param {NodeJS.ProcessEnv} [baseEnv]
 * @returns {NodeJS.ProcessEnv}
 */
export function prependCargoBinToPath(baseEnv = process.env) {
  const cargoBinDir = path.join(os.homedir(), ".cargo", "bin");
  const currentPath = baseEnv["PATH"];
  return {
    ...baseEnv,
    PATH: currentPath ? `${cargoBinDir}:${currentPath}` : cargoBinDir,
  };
}

/**
 * Builds a Cargo benchmark target with `--profile profiling` and resolves its executable path.
 * @param {{ pkg: string, bench: string, features?: string }} opts
 * @returns {string}
 */
export function buildProfilingBenchBinary(opts) {
  const args = ["bench", "--package", opts.pkg, "--profile", "profiling"];
  if (opts.features && opts.features.trim().length > 0) {
    args.push("--features", opts.features.trim());
  }
  args.push("--bench", opts.bench, "--no-run", "--message-format=json");

  const raw = execFileSync("cargo", args, {
    encoding: "utf8",
    maxBuffer: MAX_STDIO_BYTES,
  });

  let bin = "";
  for (const line of raw.split("\n")) {
    if (!line.trim()) {
      continue;
    }
    /** @type {{ reason?: string, target?: { name?: string }, executable?: unknown }} */
    const msg = JSON.parse(line);
    if (
      msg.reason === "compiler-artifact" &&
      msg.target?.name === opts.bench &&
      typeof msg.executable === "string"
    ) {
      bin = msg.executable;
    }
  }
  if (!bin) {
    throw new Error(`Could not locate compiled ${opts.pkg}/${opts.bench} profiling executable`);
  }
  return bin;
}

/**
 * Binary-searches sorted `[rva, end, name]` ranges for `addr`.
 * @param {SymbolRange[]} table
 * @param {number} addr
 * @returns {string | null}
 */
function lookupSymbol(table, addr) {
  let lo = 0;
  let hi = table.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const entry = table[mid];
    if (!entry) {
      return null;
    }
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
 * Builds per-library sorted RVA symbol tables from `*.syms.json`.
 * @param {string} symsPath
 * @returns {Map<string, SymbolRange[]>}
 */
function loadSymbolTables(symsPath) {
  /** @type {RawSymFile} */
  const syms = JSON.parse(readFileSync(symsPath, "utf8"));
  const strTbl = syms.string_table ?? [];
  /** @type {Map<string, SymbolRange[]>} */
  const symByLib = new Map();

  for (const d of syms.data ?? []) {
    const sorted = (d.symbol_table ?? [])
      .map((e) => ({
        rva: e.rva,
        end: e.rva + e.size,
        name: strTbl[e.symbol] ?? "",
      }))
      .sort((a, b) => a.rva - b.rva);
    symByLib.set(d.debug_name, sorted);
  }
  return symByLib;
}

/**
 * Resolves a single samply frame index into a demangled symbol name.
 * @param {SamplyThread} thread
 * @param {SamplyLib[]} libs
 * @param {Map<string, SymbolRange[]>} symByLib
 * @param {number} frameIdx
 * @returns {string}
 */
function resolveFrameSymbol(thread, libs, symByLib, frameIdx) {
  const fnIdx = thread.frameTable.func[frameIdx];
  if (fnIdx === undefined) {
    return "<unknown>";
  }
  const resIdx = thread.funcTable.resource[fnIdx];
  const addr = thread.frameTable.address[frameIdx];
  if (resIdx != null && addr != null) {
    const libIdx = thread.resourceTable.lib[resIdx];
    const lib = libIdx != null ? libs[libIdx] : undefined;
    const libName = lib?.debugName ?? lib?.name;
    const tbl = typeof libName === "string" ? symByLib.get(libName) : undefined;
    const resolved = tbl ? lookupSymbol(tbl, addr) : null;
    if (resolved) {
      return resolved;
    }
  }
  const nameIdx = thread.funcTable.name[fnIdx];
  return String((nameIdx !== undefined ? thread.stringArray[nameIdx] : undefined) ?? "<unknown>");
}

/**
 * Accumulates exclusive (self) and inclusive weights across one profile thread.
 * @param {SamplyThread} thread
 * @param {SamplyLib[]} libs
 * @param {Map<string, SymbolRange[]>} symByLib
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
    if (st == null) {
      continue;
    }
    const w = weights?.[i] ?? 1;
    threadWeight += w;

    const topFrame = stackFrames[st];
    if (topFrame !== undefined) {
      const selfSym = resolveFrameSymbol(thread, libs, symByLib, topFrame);
      selfCounts.set(selfSym, (selfCounts.get(selfSym) ?? 0) + w);
    }

    /** @type {Set<string>} */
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
 * Parses a `samply` `.json.gz` + `.syms.json` pair and prints top self & inclusive hotspots.
 * @param {string} traceGzPath
 * @param {string} symsPath
 * @param {string | ((totalWeight: number) => string)} headerSpec
 * @param {number} [topHotspots]
 */
export function summarizeSamplyProfile(
  traceGzPath,
  symsPath,
  headerSpec,
  topHotspots = DEFAULT_TOP_HOTSPOTS,
) {
  /** @type {SamplyProfile} */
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

  /**
   * @param {string} title
   * @param {Map<string, number>} map
   */
  const printTop = (title, map) => {
    console.log(title);
    for (const [fn, w] of [...map.entries()].sort((a, b) => b[1] - a[1]).slice(0, topHotspots)) {
      const pct = totalWeight > 0 ? ((100 * w) / totalWeight).toFixed(2).padStart(6) : "  0.00";
      console.log(`  ${pct}%  (${String(w).padStart(6)})  ${fn}`);
    }
  };

  const header =
    typeof headerSpec === "function"
      ? headerSpec(totalWeight)
      : `${headerSpec}, weight=${totalWeight}`;
  console.log(`\n=== ${header} ===`);
  printTop(`--- TOP ${topHotspots} SELF (EXCLUSIVE) ---`, selfCounts);
  printTop(`--- TOP ${topHotspots} INCLUSIVE ---`, inclCounts);
}
