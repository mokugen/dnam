/**
 * Code Quality, Type Safety, Unsafe Isolation, Real-Time Instruction, Modular Decomposition,
 * and `zerocopy` Wire-Struct Guardrail Tests.
 *
 * verify[repo.code.type-safety-and-imports]
 * verify[repo.code.modular-decomposition-and-tests]
 * verify[arch.simd.zero-stall-lowering]
 * verify[sdk.rust.safe-rust-and-boundaries]
 * verify[sdk.rust.zerocopy-wire-structs]
 * verify[sdk.rust.shared-nostd-kernels]
 * verify[sdk.rust.modular-layout-and-proptest]
 * verify[sdk.rust.realtime-disassembly-audit]
 * verify[sdk.rust.explicit-simd-and-coverage]
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { describe, expect, it } from "vitest";
import {
  advanceAttributedBlockTracker,
  computeRustCfgTestLineMask,
  createBraceTracker,
  PACKAGES_DIR,
  REPO_ROOT,
  relPath,
  SCRIPTS_DIR,
  stripRustCommentsAndStrings,
  stripRustCommentsOnly,
  TESTS_DIR,
  TOOLS_DIR,
  walkFilesByExtensions,
} from "./test-support.js";

const STRICT_FORBID_ROOTS = [
  "packages/kernels/src/lib.rs",
  "packages/fixtures/src/lib.rs",
  "packages/capture/src/lib.rs",
  "packages/studio/rust/lib.rs",
  "packages/studio/rust/main.rs",
  "packages/studio/build.rs",
  "packages/js/build.rs",
  "tools/sona-shaders/src/lib.rs",
  "tools/sona-shaders/src/bin/sona_shaders_gen.rs",
  "tools/sona-shaders/crates/sona-shaders-gpu/src/lib.rs",
];

function checkTsAndMjsTypeSafety(): void {
  const tsViolations: string[] = [];
  const forbiddenTsPatterns = [
    new RegExp(`${"@ts"}-ignore\\b`),
    new RegExp(`${"@ts"}-expect-error\\b`),
    new RegExp(`:\\s*a${"ny"}\\b`),
    new RegExp(`\\bas\\s+a${"ny"}\\b`),
    new RegExp(`<a${"ny"}>`),
  ];
  for (const root of [PACKAGES_DIR, TESTS_DIR, SCRIPTS_DIR]) {
    for (const tsPath of walkFilesByExtensions(root, new Set([".ts", ".tsx", ".mjs"]))) {
      const lines = fs.readFileSync(tsPath, "utf8").split("\n");
      lines.forEach((line, idx) => {
        const trimmed = line.trim();
        if (trimmed.startsWith("//") || trimmed.startsWith("*")) return;
        if (forbiddenTsPatterns.some((pat) => pat.test(line))) {
          tsViolations.push(`${relPath(tsPath)}:${idx + 1}: ${trimmed}`);
        }
      });
    }
  }
  expect(tsViolations).toEqual([]);
}

function collectJsUnsafeViolations(
  unsafeOverrideRe: RegExp,
  unsafeConstructRe: RegExp,
  unsafeBlockRe: RegExp,
  unsafeViolations: string[],
): void {
  for (const rsFile of walkFilesByExtensions(path.join(PACKAGES_DIR, "js"), new Set([".rs"]))) {
    const rel = relPath(rsFile);
    const stripped = stripRustCommentsAndStrings(fs.readFileSync(rsFile, "utf8"));
    const isWasmExport =
      rel === "packages/js/rust/wasm.rs" ||
      (rel.startsWith("packages/js/rust/wasm/") && rel !== "packages/js/rust/wasm/abi.rs");
    if (unsafeBlockRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe block or item`);
    }
    if (!isWasmExport && (unsafeOverrideRe.test(stripped) || unsafeConstructRe.test(stripped))) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe_code override or #[unsafe(...)]`);
    }
  }
}

function collectVmUnsafeViolations(
  unsafeOverrideRe: RegExp,
  unsafeConstructRe: RegExp,
  unsafeViolations: string[],
): void {
  for (const rsFile of walkFilesByExtensions(path.join(PACKAGES_DIR, "vm"), new Set([".rs"]))) {
    const rel = relPath(rsFile).split(path.sep).join("/");
    const stripped = stripRustCommentsAndStrings(fs.readFileSync(rsFile, "utf8"));
    const isAllowedUnsafeMod =
      rel === "packages/vm/src/types/fp_env.rs" ||
      rel.startsWith("packages/vm/src/math/aarch64/") ||
      rel.startsWith("packages/vm/src/math/x86/");
    const isAllowedAllowAttr =
      isAllowedUnsafeMod || rel === "packages/vm/src/types.rs" || rel === "packages/vm/src/math.rs";
    if (!isAllowedUnsafeMod && unsafeConstructRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe block or item`);
    }
    if (!isAllowedAllowAttr && unsafeOverrideRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe_code override`);
    }
  }
}

function collectEngineUnsafeViolations(
  unsafeOverrideRe: RegExp,
  unsafeConstructRe: RegExp,
  unsafeViolations: string[],
): void {
  const engineSrcRoot = path.join(PACKAGES_DIR, "engine", "src");
  for (const rsFile of walkFilesByExtensions(engineSrcRoot, new Set([".rs"]))) {
    const rel = relPath(rsFile).split(path.sep).join("/");
    const stripped = stripRustCommentsAndStrings(fs.readFileSync(rsFile, "utf8"));
    const isAllowedUnsafeMod =
      rel === "packages/engine/src/ffi.rs" || rel === "packages/engine/src/provenance/sha256_hw.rs";
    const isAllowedAllowAttr =
      isAllowedUnsafeMod ||
      rel === "packages/engine/src/lib.rs" ||
      rel === "packages/engine/src/provenance.rs";
    if (!isAllowedUnsafeMod && unsafeConstructRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe block or item`);
    }
    if (!isAllowedAllowAttr && unsafeOverrideRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe_code override`);
    }
    if (rel === "packages/engine/src/lib.rs") {
      const allowCount = (stripped.match(/\ballow\s*\(\s*unsafe_code\s*\)/g) ?? []).length;
      if (
        allowCount > 1 ||
        (allowCount === 1 &&
          !/allow\s*\(\s*unsafe_code\s*\)\s*\]\s*pub\s+mod\s+ffi\b/.test(stripped))
      ) {
        unsafeViolations.push(`${rel}: #[allow(unsafe_code)] permitted solely on pub mod ffi`);
      }
    }
    if (rel === "packages/engine/src/provenance.rs") {
      const allowCount = (stripped.match(/\ballow\s*\(\s*unsafe_code\s*\)/g) ?? []).length;
      if (
        allowCount > 1 ||
        (allowCount === 1 &&
          !/allow\s*\(\s*unsafe_code\s*\)\s*\]\s*pub(?:\(crate\))?\s+mod\s+sha256_hw\b/.test(
            stripped,
          ))
      ) {
        unsafeViolations.push(`${rel}: #[allow(unsafe_code)] permitted solely on mod sha256_hw`);
      }
    }
  }
}

function collectTrainUnsafeViolations(
  unsafeOverrideRe: RegExp,
  unsafeConstructRe: RegExp,
  unsafeViolations: string[],
): void {
  for (const rsFile of walkFilesByExtensions(path.join(PACKAGES_DIR, "train"), new Set([".rs"]))) {
    const rel = relPath(rsFile).split(path.sep).join("/");
    const stripped = stripRustCommentsAndStrings(fs.readFileSync(rsFile, "utf8"));
    const isAllowedUnsafeMod =
      rel.startsWith("packages/train/src/math/aarch64/") ||
      rel === "packages/train/src/math/aarch64.rs" ||
      rel.startsWith("packages/train/src/math/x86/") ||
      rel === "packages/train/src/math/x86.rs";
    const isAllowedAllowAttr = isAllowedUnsafeMod || rel === "packages/train/src/math.rs";
    if (!isAllowedUnsafeMod && unsafeConstructRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe block or item`);
    }
    if (!isAllowedAllowAttr && unsafeOverrideRe.test(stripped)) {
      unsafeViolations.push(`${rel}: contains forbidden unsafe_code override`);
    }
    if (rel === "packages/train/src/math.rs") {
      const allowCount = (stripped.match(/\ballow\s*\(\s*unsafe_code\s*\)/g) ?? []).length;
      if (allowCount > 2) {
        unsafeViolations.push(
          `${rel}: extra #[allow(unsafe_code)] outside aarch64/x86 module gates`,
        );
      }
    }
  }
}

function checkRustUnsafeIsolation(): void {
  const forbidOrDenyRe = /#\s*!\s*\[\s*(?:forbid|deny)\s*\(\s*unsafe_code\s*\)\s*\]/;
  for (const rustLibRel of [
    "packages/vm/src/lib.rs",
    "packages/engine/src/lib.rs",
    "packages/train/src/lib.rs",
    "packages/js/rust/lib.rs",
  ]) {
    const libPath = path.join(REPO_ROOT, rustLibRel);
    expect(fs.existsSync(libPath), `${rustLibRel} must exist`).toBe(true);
    expect(forbidOrDenyRe.test(stripRustCommentsAndStrings(fs.readFileSync(libPath, "utf8")))).toBe(
      true,
    );
  }

  const strictForbidSet = new Set<string>(STRICT_FORBID_ROOTS);
  for (const safePkg of ["kernels", "fixtures", "capture", "studio", "train"]) {
    for (const subDir of ["src/bin", "rust/bin", "tests", "benches", "examples"]) {
      for (const p of walkFilesByExtensions(
        path.join(PACKAGES_DIR, safePkg, subDir),
        new Set([".rs"]),
      )) {
        strictForbidSet.add(relPath(p));
      }
    }
  }
  for (const p of walkFilesByExtensions(
    path.join(TOOLS_DIR, "sona-shaders", "tests"),
    new Set([".rs"]),
  )) {
    strictForbidSet.add(relPath(p));
  }
  const strictForbidRe = /#\s*!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]/;
  for (const strictRel of [...strictForbidSet].sort()) {
    const libPath = path.join(REPO_ROOT, strictRel);
    expect(fs.existsSync(libPath), `${strictRel} must exist`).toBe(true);
    expect(
      strictForbidRe.test(stripRustCommentsAndStrings(fs.readFileSync(libPath, "utf8"))),
      `${strictRel} missing #![forbid(unsafe_code)]`,
    ).toBe(true);
  }

  const unsafeOverrideRe = /\b(?:allow|warn|expect)\s*\([^)]*\bunsafe_code\b/;
  const unsafeConstructRe =
    /\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)|(?<!r#)\bunsafe\s*\(|#\s*!?\s*\[\s*unsafe\s*\(/;
  const unsafeBlockRe = /\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)/;
  const unsafeViolations: string[] = [];

  for (const safeRoot of [
    ...["kernels", "fixtures", "capture", "studio"].map((safePkg) =>
      path.join(PACKAGES_DIR, safePkg),
    ),
    path.join(TOOLS_DIR, "sona-shaders"),
  ]) {
    for (const rsFile of walkFilesByExtensions(safeRoot, new Set([".rs"]))) {
      const stripped = stripRustCommentsAndStrings(fs.readFileSync(rsFile, "utf8"));
      if (unsafeOverrideRe.test(stripped) || unsafeConstructRe.test(stripped)) {
        unsafeViolations.push(`${relPath(rsFile)}: contains forbidden unsafe construct`);
      }
    }
  }
  collectJsUnsafeViolations(unsafeOverrideRe, unsafeConstructRe, unsafeBlockRe, unsafeViolations);
  collectVmUnsafeViolations(unsafeOverrideRe, unsafeConstructRe, unsafeViolations);
  collectEngineUnsafeViolations(unsafeOverrideRe, unsafeConstructRe, unsafeViolations);
  collectTrainUnsafeViolations(unsafeOverrideRe, unsafeConstructRe, unsafeViolations);
  expect(unsafeViolations).toEqual([]);
}

function checkPackageLineCeilings(): void {
  const violations: string[] = [];
  const targets: Array<{ dir: string; exts: Set<string> }> = [
    { dir: path.join(PACKAGES_DIR, "kernels"), exts: new Set([".rs"]) },
    { dir: path.join(PACKAGES_DIR, "vm"), exts: new Set([".rs"]) },
    { dir: path.join(PACKAGES_DIR, "engine"), exts: new Set([".rs"]) },
    { dir: path.join(PACKAGES_DIR, "train"), exts: new Set([".rs"]) },
    { dir: path.join(PACKAGES_DIR, "fixtures"), exts: new Set([".rs"]) },
    { dir: path.join(PACKAGES_DIR, "capture"), exts: new Set([".rs"]) },
    { dir: path.join(PACKAGES_DIR, "ui"), exts: new Set([".ts", ".tsx"]) },
    { dir: path.join(PACKAGES_DIR, "js"), exts: new Set([".rs", ".ts", ".tsx"]) },
    { dir: path.join(PACKAGES_DIR, "studio"), exts: new Set([".rs", ".ts", ".tsx"]) },
    { dir: path.join(TOOLS_DIR, "sona-shaders"), exts: new Set([".rs"]) },
    { dir: TESTS_DIR, exts: new Set([".ts"]) },
    { dir: SCRIPTS_DIR, exts: new Set([".mjs"]) },
  ];
  for (const { dir, exts } of targets) {
    for (const srcFile of walkFilesByExtensions(dir, exts)) {
      const content = fs.readFileSync(srcFile, "utf8");
      const lineCount = content.endsWith("\n")
        ? content.split("\n").length - 1
        : content.split("\n").length;
      if (lineCount >= 900) violations.push(`${relPath(srcFile)} (${lineCount} lines >= 900)`);
    }
  }
  expect(violations).toEqual([]);
}

function scanRustProdLines(
  rsPath: string,
  checkLine: (strippedLine: string, commentFreeLine: string, lineNo: number) => void,
): void {
  const raw = fs.readFileSync(rsPath, "utf8");
  const commentFreeLines = stripRustCommentsOnly(raw).split("\n");
  const strippedLines = stripRustCommentsAndStrings(raw).split("\n");
  const cfgMask = computeRustCfgTestLineMask(strippedLines);
  for (let idx = 0; idx < strippedLines.length; idx++) {
    if (cfgMask[idx]) continue;
    checkLine(strippedLines[idx] ?? "", commentFreeLines[idx] ?? "", idx + 1);
  }
}

function scanBottomTestsAndTypes(
  rsPath: string,
  forbid64BitNonSpirv: boolean,
  violations: string[],
): void {
  const rel = relPath(rsPath);
  const raw = fs.readFileSync(rsPath, "utf8");
  const commentFreeLines = stripRustCommentsOnly(raw).split("\n");
  const strippedLines = stripRustCommentsAndStrings(raw).split("\n");
  const nonSpirvTracker = createBraceTracker();
  const cfgMask = computeRustCfgTestLineMask(strippedLines);
  const forbiddenTypeRe = /\b(?:f64|u64|i64|u128|i128)\b/;

  let inActiveTestMod = false;
  let completedTestMod = false;
  for (let idx = 0; idx < strippedLines.length; idx++) {
    const sLine = strippedLines[idx] ?? "";
    const cfTrimmed = (commentFreeLines[idx] ?? "").trim();
    const trimmed = sLine.trim();
    if (cfgMask[idx]) {
      if (/\bmod\s+[A-Za-z_][A-Za-z0-9_]*\b/.test(cfTrimmed)) {
        inActiveTestMod = true;
      }
      continue;
    }
    if (inActiveTestMod) {
      completedTestMod = true;
      inActiveTestMod = false;
    }
    if (completedTestMod && trimmed.length > 0) {
      violations.push(`${rel}:${idx + 1}: production code after #[cfg(test)] mod tests`);
      completedTestMod = false;
    }
    if (
      advanceAttributedBlockTracker(sLine, nonSpirvTracker, () =>
        /^#\s*\[\s*cfg\s*\(\s*not\s*\(\s*target_arch\s*=\s*"spirv"\s*\)\s*\)\s*\]/.test(cfTrimmed),
      )
    ) {
      continue;
    }
    if (forbid64BitNonSpirv && forbiddenTypeRe.test(sLine)) {
      violations.push(`${rel}:${idx + 1}: forbidden 64/128-bit type in GPU kernel: ${trimmed}`);
    }
  }
}

function checkRustModularFile(rsPath: string, violations: string[]): void {
  const sharedHelpers = new Set(["test_support.rs", "test_utils.rs", "testing.rs"]);
  const isolatedTestRe = /^(?:tests?|.*_tests|test_.*)\.rs$/;
  const externalModRe = /^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(?:tests|[a-z0-9_]+_tests)\s*;/m;
  const rel = relPath(rsPath).split(path.sep).join("/");
  const base = path.basename(rsPath);
  const content = fs.readFileSync(rsPath, "utf8");

  const prodSrcRe = /^(?:packages\/[^/]+|tools\/sona-shaders(?:\/crates\/[^/]+)?)\/(?:src|rust)\//;
  const prodBinRe =
    /^(?:packages\/[^/]+|tools\/sona-shaders(?:\/crates\/[^/]+)?)\/(?:src|rust)\/bin\//;
  const pkgTestsRe = /^(?:packages\/[^/]+|tools\/sona-shaders(?:\/crates\/[^/]+)?)\/tests\//;

  if (prodSrcRe.test(rel) && !prodBinRe.test(rel)) {
    if (isolatedTestRe.test(base) && !sharedHelpers.has(base)) {
      violations.push(`${rel}: isolated unit-test file in src/rust`);
    }
    const declMatch = externalModRe.exec(content);
    if (declMatch) violations.push(`${rel}: external unit-test mod '${declMatch[0].trim()}'`);
  }
  if (pkgTestsRe.test(rel) && base.endsWith("_coverage.rs")) {
    violations.push(`${rel}: grab-bag '*_coverage.rs' integration test file`);
  }
  if (/\\n\\(?:\r?\n)/.test(content)) {
    violations.push(`${rel}: literal '\\n\\\\' line-continuation golf`);
  }
}

function checkTsModularFile(tsPath: string, violations: string[]): void {
  const genericNames = new Set([
    "test.ts",
    "tests.ts",
    "test.tsx",
    "tests.tsx",
    "test.js",
    "tests.js",
    "test.mjs",
    "tests.mjs",
  ]);
  const rel = relPath(tsPath).split(path.sep).join("/");
  const base = path.basename(tsPath);
  const content = fs.readFileSync(tsPath, "utf8");
  const isSrc = /^packages\/[^/]+\/src\//.test(rel);
  const isPkgTest = /^packages\/[^/]+\/tests\//.test(rel);

  if (isSrc) {
    if (rel.includes("/__tests__/")) violations.push(`${rel}: isolated '__tests__/' directory`);
    if (genericNames.has(base)) violations.push(`${rel}: generic unpaired '${base}' in src/`);
    if (/\.spec\.(?:ts|tsx|js|mjs)$/.test(base)) violations.push(`${rel}: '*.spec.*' inside src/`);
  }
  if ((isSrc || isPkgTest) && /coverage[^/]*\.(?:test|spec)\.(?:ts|tsx|js|mjs)$/.test(base)) {
    violations.push(`${rel}: grab-bag '*coverage*' test file`);
  }
  if (/\\n\\(?:\r?\n)/.test(content)) {
    violations.push(`${rel}: literal '\\n\\\\' line-continuation golf`);
  }
}

const ENGINE_LEGACY_PATHS: readonly string[] = [
  "src/math",
  "src/math.rs",
  "src/operators",
  "src/operators.rs",
  "src/graph",
  "src/graph.rs",
  "src/control",
  "src/control.rs",
  "src/container/zoh.rs",
  "src/engine/oversampler.rs",
  "src/stages",
  "src/stages.rs",
  "src/graph/hot_core",
  "src/graph/hot_core.rs",
  "src/graph/stage3_cab",
  "src/graph/stage3_cab.rs",
  "src/graph/stage4_tank",
  "src/graph/stage4_tank.rs",
  "src/graph/router/v3_stage0",
  "src/graph/router/v3_stage0.rs",
  "src/graph/tank/v3_fdn",
  "src/graph/tank/v3_fdn.rs",
  "src/provenance/seal/v3_dnsl",
  "src/provenance/seal/v3_dnsl.rs",
  "src/control/bus/tick/tank_mod",
  "src/control/bus/tick/tank_mod.rs",
  "src/container/wire/slices_and_cp1/delay_and_stage3",
  "src/container/wire/slices_and_cp1/delay_and_stage3.rs",
  "src/graph/topology/router_and_head/stage4_and_laws",
  "src/graph/topology/router_and_head/stage4_and_laws.rs",
  "src/operators/reference/rail_crossing",
  "src/operators/reference/rail_crossing.rs",
  "src/schema/stages",
  "src/schema/stages.rs",
  "benches/stages_and_control.rs",
];

interface LegacyTokenRule {
  label: string;
  pattern: RegExp;
}

const ENGINE_LEGACY_TOKEN_RULES: readonly LegacyTokenRule[] = [
  {
    label: "src/stages module or path",
    pattern: new RegExp(
      [
        "\\bsrc/stages\\b",
        "\\b(?:crate|super|self|dnam_engine)::stages\\b",
        "\\bstages::",
        "\\bmod\\s+stages\\b",
        "\\bstages\\.rs\\b",
        "\\bstages/",
      ].join("|"),
    ),
  },
  {
    label: "hot_core module or path",
    pattern: /(?:\b(?:mod|use|pub\s+use)\s+[^;\n]*\bhot_core\b|hot_core(?:\.rs|::|\/))/,
  },
  { label: "stage3_cab", pattern: /\bstage3_cab\b/ },
  { label: "stage4_tank", pattern: /\bstage4_tank\b/ },
  { label: "v3_stage0", pattern: /\bv3_stage0\b/ },
  { label: "v3_fdn", pattern: /\bv3_fdn\b/ },
  { label: "v3_dnsl", pattern: /\bv3_dnsl\b/ },
  { label: "tank_mod", pattern: /\btank_mod\b/ },
  { label: "delay_and_stage3", pattern: /\bdelay_and_stage3\b/ },
  { label: "stage4_and_laws", pattern: /\bstage4_and_laws\b/ },
  {
    label: "rail_crossing module or path",
    pattern: new RegExp(
      [
        "\\b(?:mod|use|pub\\s+use)\\s+[^;\\n]*\\brail_crossing\\b",
        "rail_crossing(?:\\.rs|::|/)",
        "reference/rail_crossing\\b",
      ].join("|"),
    ),
  },
  {
    label: "eval_adaa_cubic_c2_wavefolder_f64",
    pattern: /\beval_adaa_cubic_c2_wavefolder_f64\b/,
  },
  { label: "avx2_tile_dot64_stereo", pattern: /\bavx2_tile_dot64_stereo\b/ },
  { label: "V3HotCore", pattern: /\bV3HotCore\b/ },
  { label: "V3CoreInstance", pattern: /\bV3CoreInstance\b/ },
  { label: "V3ColdTierModel", pattern: /\bV3ColdTierModel\b/ },
  { label: "V3MatryoshkaModel", pattern: /\bV3MatryoshkaModel\b/ },
  { label: "V3TierReadout", pattern: /\bV3TierReadout\b/ },
];

const ENGINE_LEGACY_SCHEMA_KEY_RE = /"(?:stage0_router|stage3_cabinet|stage4_tank)"/;

function collectEngineLineMatches(
  filePath: string,
  rules: readonly LegacyTokenRule[],
  violations: string[],
): void {
  const lines = fs.readFileSync(filePath, "utf8").split("\n");
  lines.forEach((line, idx) => {
    for (const rule of rules) {
      if (rule.pattern.test(line)) {
        violations.push(`${relPath(filePath)}:${idx + 1}: legacy '${rule.label}' reference`);
      }
    }
  });
}

function collectEngineSchemaKeyMatches(dirPath: string, violations: string[]): void {
  for (const rsPath of walkFilesByExtensions(dirPath, new Set([".rs"]))) {
    const lines = fs.readFileSync(rsPath, "utf8").split("\n");
    lines.forEach((line, idx) => {
      const match = ENGINE_LEGACY_SCHEMA_KEY_RE.exec(line);
      if (match) {
        violations.push(`${relPath(rsPath)}:${idx + 1}: legacy schema key ${match[0]}`);
      }
    });
  }
}

describe("DNAM Code Quality, Real-Time & Modular Decomposition Guardrails", () => {
  it("test_type_safety_unsafe_isolation_and_line_ceilings", () => {
    checkTsAndMjsTypeSafety();
    checkRustUnsafeIsolation();
    checkPackageLineCeilings();
  });

  it("test_engine_realtime_no_libm_or_float_rem_euclid", () => {
    const engineSrcDir = path.join(PACKAGES_DIR, "engine", "src");
    const vmSrcDir = path.join(PACKAGES_DIR, "vm", "src");
    const kernelsSrcDir = path.join(PACKAGES_DIR, "kernels", "src");
    const forbiddenCallRe =
      /\.(?:rem_euclid|sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|exp|exp2|ln|log2|log10|powf|powi|sqrt|cbrt|hypot)\s*\(/;
    const violations: string[] = [];

    for (const srcDir of [engineSrcDir, vmSrcDir, kernelsSrcDir]) {
      for (const rsPath of walkFilesByExtensions(srcDir, new Set([".rs"]))) {
        const base = path.basename(rsPath);
        if (base === "test_support.rs") continue;
        scanRustProdLines(rsPath, (sLine, _raw, ln) => {
          if (forbiddenCallRe.test(sLine)) {
            violations.push(`${relPath(rsPath)}:${ln}: ${sLine.trim()}`);
          }
        });
      }
    }
    for (const rsPath of walkFilesByExtensions(kernelsSrcDir, new Set([".rs"]))) {
      scanBottomTestsAndTypes(rsPath, true, violations);
    }
    for (const rsPath of walkFilesByExtensions(vmSrcDir, new Set([".rs"]))) {
      scanBottomTestsAndTypes(rsPath, false, violations);
    }
    const gpuShadersSrcDir = path.join(
      TOOLS_DIR,
      "sona-shaders",
      "crates",
      "sona-shaders-gpu",
      "src",
    );
    for (const rsPath of walkFilesByExtensions(gpuShadersSrcDir, new Set([".rs"]))) {
      scanBottomTestsAndTypes(rsPath, false, violations);
    }
    expect(violations).toEqual([]);
  });

  it("test_engine_no_coverage_off_or_simd_macros", () => {
    const engineSrcDir = path.join(PACKAGES_DIR, "engine", "src");
    const vmSrcDir = path.join(PACKAGES_DIR, "vm", "src");
    const kernelsSrcDir = path.join(PACKAGES_DIR, "kernels", "src");
    const trainSrcDir = path.join(PACKAGES_DIR, "train", "src");
    const violations: string[] = [];

    for (const srcDir of [engineSrcDir, vmSrcDir, kernelsSrcDir, trainSrcDir]) {
      for (const rsPath of walkFilesByExtensions(srcDir, new Set([".rs"]))) {
        if (fs.readFileSync(rsPath, "utf8").includes("coverage(off)")) {
          violations.push(`${relPath(rsPath)}: contains forbidden coverage(off)`);
        }
      }
    }
    for (const simdDir of [
      path.join(vmSrcDir, "math"),
      path.join(kernelsSrcDir, "simd"),
      path.join(trainSrcDir, "math"),
    ]) {
      for (const rsPath of walkFilesByExtensions(simdDir, new Set([".rs"]))) {
        if (fs.readFileSync(rsPath, "utf8").includes("macro_rules!")) {
          violations.push(`${relPath(rsPath)}: contains forbidden macro_rules! in SIMD modules`);
        }
      }
    }
    expect(violations).toEqual([]);
  });

  it("test_zerocopy_wire_no_manual_endian_byte_slicing", () => {
    const rawLeRe = /(?:\.|::)(?:from_le_bytes|to_le_bytes)\s*\(/;
    const violations: string[] = [];
    for (const safeDir of [
      path.join(PACKAGES_DIR, "kernels", "src"),
      path.join(PACKAGES_DIR, "vm", "src", "bin"),
      path.join(PACKAGES_DIR, "vm", "src", "control"),
      path.join(PACKAGES_DIR, "engine", "src"),
      path.join(PACKAGES_DIR, "train", "src"),
      path.join(PACKAGES_DIR, "studio", "rust"),
      path.join(TOOLS_DIR, "sona-shaders", "src"),
    ]) {
      for (const rsPath of walkFilesByExtensions(safeDir, new Set([".rs"]))) {
        scanRustProdLines(rsPath, (sLine, _raw, ln) => {
          if (rawLeRe.test(sLine)) violations.push(`${relPath(rsPath)}:${ln}: ${sLine.trim()}`);
        });
      }
    }
    expect(violations).toEqual([]);
  });

  it("test_modular_decomposition_and_no_barrels_or_isolated_tests", () => {
    const shaderToolDir = path.join(TOOLS_DIR, "sona-shaders");
    const rustRoots = [PACKAGES_DIR, shaderToolDir];
    const modRsFiles = rustRoots
      .flatMap((rootDir) => walkFilesByExtensions(rootDir, new Set([".rs"])))
      .filter((p) => path.basename(p) === "mod.rs")
      .map(relPath);
    expect(modRsFiles).toEqual([]);

    const violations: string[] = [];
    for (const rootDir of rustRoots) {
      for (const rsPath of walkFilesByExtensions(rootDir, new Set([".rs"]))) {
        checkRustModularFile(rsPath, violations);
      }
    }
    for (const tsPath of walkFilesByExtensions(
      PACKAGES_DIR,
      new Set([".ts", ".tsx", ".js", ".mjs"]),
    )) {
      checkTsModularFile(tsPath, violations);
    }
    expect(violations).toEqual([]);

    const allowedJsBarrels = new Set([
      "packages/js/src/index.ts",
      "packages/js/src/dsp/index.ts",
      "packages/js/src/parameters/index.ts",
      "packages/js/src/provenance/index.ts",
      "packages/js/src/schema/index.ts",
      "packages/js/src/tempo/index.ts",
      "packages/js/src/web-audio/index.ts",
    ]);
    const barrelViolations: string[] = [];
    for (const pkg of ["ui", "studio", "js"]) {
      for (const file of walkFilesByExtensions(
        path.join(PACKAGES_DIR, pkg, "src"),
        new Set([".ts", ".tsx"]),
      )) {
        const base = path.basename(file);
        if (base !== "index.ts" && base !== "index.tsx") continue;
        const rel = relPath(file).split(path.sep).join("/");
        if (pkg !== "js" || !allowedJsBarrels.has(rel)) {
          barrelViolations.push(`${rel}: forbidden internal barrel index file`);
        }
      }
    }
    expect(barrelViolations).toEqual([]);

    for (const dirPath of [
      path.join(PACKAGES_DIR, "kernels", "src"),
      path.join(PACKAGES_DIR, "vm", "src", "math"),
      path.join(PACKAGES_DIR, "vm", "src", "bin"),
      path.join(PACKAGES_DIR, "vm", "src", "control"),
      path.join(PACKAGES_DIR, "vm", "src", "graph"),
      path.join(PACKAGES_DIR, "vm", "tests"),
      path.join(PACKAGES_DIR, "engine", "src", "container"),
      path.join(PACKAGES_DIR, "engine", "src", "provenance"),
      path.join(PACKAGES_DIR, "engine", "src", "schema"),
      path.join(PACKAGES_DIR, "engine", "src", "host"),
      path.join(PACKAGES_DIR, "engine", "src", "engine"),
      path.join(PACKAGES_DIR, "engine", "tests"),
      path.join(PACKAGES_DIR, "train", "src", "math"),
      path.join(PACKAGES_DIR, "train", "src", "cpu"),
      path.join(PACKAGES_DIR, "train", "tests"),
      path.join(PACKAGES_DIR, "capture"),
      path.join(PACKAGES_DIR, "fixtures"),
      path.join(TOOLS_DIR, "sona-shaders", "tests"),
    ]) {
      const hasProptest = walkFilesByExtensions(dirPath, new Set([".rs"])).some((f) =>
        fs.readFileSync(f, "utf8").includes("proptest!"),
      );
      expect(hasProptest, `${relPath(dirPath)} missing proptest! suite`).toBe(true);
    }
  });

  it("test_engine_no_legacy_stage_or_v3_regressions", () => {
    const engineDir = path.join(PACKAGES_DIR, "engine");
    const violations: string[] = [];

    for (const rel of ENGINE_LEGACY_PATHS) {
      if (fs.existsSync(path.join(engineDir, rel))) {
        violations.push(`packages/engine/${rel}: forbidden legacy path exists`);
      }
    }
    for (const filePath of walkFilesByExtensions(engineDir, new Set([".rs", ".md", ".toml"]))) {
      collectEngineLineMatches(filePath, ENGINE_LEGACY_TOKEN_RULES, violations);
    }
    for (const subDir of ["src", "tests"]) {
      collectEngineSchemaKeyMatches(path.join(engineDir, subDir), violations);
    }
    expect(violations).toEqual([]);
  });

  it("test_no_non_descriptive_option_or_variant_labels", () => {
    const labelRe = /\b(?:Option|Variant|Alternative|Candidate)[\s-]+(?:[A-Z][0-9]*|[0-9]+)\b/;
    const campaignIdRe =
      /\b(?:C[0-9]+\.[0-9]+[a-z0-9-]*|Phase[\s-]+0[a-z]|Milestone[\s-]+[0-9]+)\b/;
    for (const ok of ["Phase 0 calibration", "Phase-0 loopback", "Phase 4 polyphase tap"]) {
      expect(campaignIdRe.test(ok), `False positive on '${ok}'`).toBe(false);
    }
    for (const bad of ["Phase 0a", "Phase-0b", "C1.2", "Milestone 2"]) {
      expect(campaignIdRe.test(bad), `Missed campaign token '${bad}'`).toBe(true);
    }
    const repoRoot = path.dirname(PACKAGES_DIR);
    const docsDir = path.join(repoRoot, "docs");
    const adrDir = path.join(docsDir, "adr");
    const violations: string[] = [];

    const checkFile = (filePath: string): void => {
      const content = fs.readFileSync(filePath, "utf8");
      const isSupersededAdr =
        filePath.startsWith(adrDir) && /^status:\s*superseded\b/m.test(content);
      content.split("\n").forEach((line, idx) => {
        if ((!isSupersededAdr && labelRe.test(line)) || campaignIdRe.test(line)) {
          violations.push(`${relPath(filePath)}:${idx + 1}: ${line.trim().slice(0, 100)}`);
        }
      });
    };

    for (const rootDir of [PACKAGES_DIR, path.join(TOOLS_DIR, "sona-shaders")]) {
      for (const filePath of walkFilesByExtensions(
        rootDir,
        new Set([".rs", ".ts", ".tsx", ".md", ".toml"]),
      )) {
        checkFile(filePath);
      }
    }
    for (const filePath of walkFilesByExtensions(docsDir, new Set([".md"]))) {
      checkFile(filePath);
    }
    for (const rootDoc of ["README.md", "AGENTS.md"]) {
      const p = path.join(repoRoot, rootDoc);
      if (fs.existsSync(p)) checkFile(p);
    }
    expect(violations).toEqual([]);
  });
});
