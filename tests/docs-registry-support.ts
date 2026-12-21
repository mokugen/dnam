/**
 * Shared language-leak and spec-text-parsing helpers for `tests/docs_registry_guardrails.test.ts`.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import {
  computeRustCfgTestLineMask,
  isGuardrailFile,
  PACKAGES_DIR,
  relPath,
  stripRustCommentsAndStrings,
  stripRustCommentsOnly,
  TESTS_DIR,
  walkFilesByExtensions,
} from "./test-support.js";

function isStandaloneTestSourcePath(rel: string): boolean {
  const norm = rel.split(path.sep).join("/");
  return (
    /(?:^|\/)tests\//.test(norm) ||
    /\.(?:test|spec)\.tsx?$/.test(norm) ||
    /(?:^|\/)(?:test_support|test_utils|testing)\.(?:rs|ts)$/.test(norm)
  );
}

function checkRustCfgTestSpecParse(
  rel: string,
  src: string,
  patterns: readonly RegExp[],
  violations: string[],
): void {
  const braceLines = stripRustCommentsAndStrings(src).split("\n");
  const codeLines = stripRustCommentsOnly(src).split("\n");
  const cfgMask = computeRustCfgTestLineMask(braceLines);
  const rawLines = src.split("\n");
  for (let idx = 0; idx < codeLines.length; idx++) {
    if (!cfgMask[idx]) continue;
    const codeLine = codeLines[idx] ?? "";
    if (patterns.some((pat) => pat.test(codeLine))) {
      violations.push(`${rel}:${idx + 1}: ${(rawLines[idx] ?? "").trim()}`);
    }
  }
}

function scanStandaloneTsTestFile(
  rel: string,
  src: string,
  patterns: readonly RegExp[],
  violations: string[],
): void {
  const lines = src.split("\n");
  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*")) {
      return;
    }
    if (patterns.some((pat) => pat.test(line))) {
      violations.push(`${rel}:${idx + 1}: ${trimmed}`);
    }
  });
}

function scanStandaloneRsTestFile(
  rel: string,
  src: string,
  patterns: readonly RegExp[],
  violations: string[],
): void {
  const rawLines = src.split("\n");
  const codeLines = stripRustCommentsOnly(src).split("\n");
  codeLines.forEach((codeLine, idx) => {
    if (patterns.some((pat) => pat.test(codeLine))) {
      violations.push(`${rel}:${idx + 1}: ${(rawLines[idx] ?? "").trim()}`);
    }
  });
}

export function collectSpecTextParseViolations(): string[] {
  const patterns = [
    new RegExp(`${"docs/specs"}/`),
    new RegExp(`${"docs/adr"}/`),
    new RegExp(`${"docs/requirements"}/`),
  ];
  const violations: string[] = [];
  for (const root of [TESTS_DIR, PACKAGES_DIR]) {
    for (const filePath of walkFilesByExtensions(root, new Set([".rs", ".ts", ".tsx"]))) {
      const rel = relPath(filePath);
      if (isGuardrailFile(filePath)) continue;
      const src = fs.readFileSync(filePath, "utf8");
      if (!isStandaloneTestSourcePath(rel)) {
        if (filePath.endsWith(".rs")) {
          checkRustCfgTestSpecParse(rel, src, patterns, violations);
        }
        continue;
      }
      if (filePath.endsWith(".rs")) {
        scanStandaloneRsTestFile(rel, src, patterns, violations);
      } else {
        scanStandaloneTsTestFile(rel, src, patterns, violations);
      }
    }
  }
  return violations;
}

const RUST_INTERNAL_SYM_ALT = [
  "SonaHotSlab|SonaInstance|SonaVm|DnamEngine|DynamicDnamEngine|DnamHostHandle|KernelVec4|SimdVec4",
  "GpuVec4|StereoVec8|WasmSimd128Backend|WasmSimd128TrainerBackend|DnamJsonHeader",
  "DnamProjManifest|hoist_groups_and_readouts|process_tick16_const|step_frame_sona",
  "step_frame_4x_sona|step_frame_4port_sona|step_frame_4x_4port_sona|step_control_tick_3khz",
  "strip_container_to_tier|rcp_pos_quad_nr2|f32x4_to_fp16x4|fp16x4_to_f32x4|flush_subnormal",
].join("|");
const RUST_ATTR_RE_SRC = [
  "#\\s*!?\\s*\\[(?:forbid|deny|allow|warn|expect|cfg|cfg_attr|repr|derive",
  "|inline|must_use|unsafe|napi|path|no_std)\\b",
].join("");
export const NON_SDK_SPEC_FORBIDDEN_RE = new RegExp(
  [
    "\\b(?:packages|tools|scripts)/",
    "(?:\\.\\./)+tests/|\\btests/(?:[A-Za-z0-9_*.-]+\\.(?:rs|ts|tsx|mjs|js))\\b",
    "\\btests/(?:integration|profile|e2e|setup|\\*)|`tests/",
    "\\.agents/|(?:\\b[A-Za-z0-9_-]+|\\*)\\.(?:rs|ts|tsx|mjs|cjs|toml)\\b",
    "\\b(?:package\\.json|tsconfig\\.json|biome\\.json|moon\\.yml|Cargo\\.lock)\\b",
    RUST_ATTR_RE_SRC,
    "\\b(?:proptest|macro_rules|include_str|include_bytes)!",
    "\\b(?:Result<|Vec<|Box<|Arc<|BTreeMap|BTreeSet|HashMap|HashSet|AtomicU64|AtomicUsize)\\b",
    "\\b(?:Float32Array|Float64Array|Uint8Array|Int32Array|SharedArrayBuffer)\\b",
    "\\b(?:dnam-kernels|dnam_kernels|dnam-vm|dnam_vm|dnam-train|dnam_train|dnam-engine|dnam_engine|dnam-capture|dnam_capture)\\b",
    "\\b(?:dnam-fixtures|dnam_fixtures|dnam-js|dnam_js|dnam-studio|dnam_studio|dnam-ui)\\b",
    "@dnam-project/[a-z-]+\\b|\\b(?:Rust|TypeScript|JavaScript|Biome|Vitest|Playwright|N-API)\\b",
    "\\b(?:AudioWorklet|Cargo|rustc|rustfmt|clippy|fast-check|zerocopy|serde|serde_json)\\b",
    "\\b(?:cargo-gpu|rlib|dnam\\.wasm)\\b|\\b[A-Z][A-Za-z0-9_]*Wire\\b",
    `\\b(?:${RUST_INTERNAL_SYM_ALT}|FtzDazGuard|TelemetryReader|ControlConsumer)\\b`,
    "\\b(?:FromBytes|IntoBytes|KnownLayout|from_le_bytes|to_le_bytes)\\b|`(?:Immutable|Unaligned)`",
    "\\b(?:r|ref|verify)\\[sdk\\.|\\b(?:rust_sdk|typescript_sdk)\\.md\\b",
  ].join("|"),
);
export const TS_SDK_RUST_FORBIDDEN_RE = new RegExp(
  [
    "(?:\\b[A-Za-z0-9_-]+|\\*)\\.rs\\b|\\[profile\\.[a-z]+\\]|\\bCargo\\.(?:toml|lock)\\b",
    "\\bpackages/(?:engine|kernels|vm|train|capture|fixtures)\\b|\\bpackages/(?:js|studio)/rust\\b",
    "\\btools/sona-shaders\\b",
    RUST_ATTR_RE_SRC,
    "\\b(?:dnam-kernels|dnam_kernels|dnam-vm|dnam_vm|dnam-train|dnam_train|dnam-engine|dnam_engine|dnam-capture|dnam_capture)\\b",
    "\\b(?:dnam-fixtures|dnam_fixtures|dnam-js|dnam_js|serde|serde_json|zerocopy|rustc)\\b",
    `\\b(?:cargo-gpu|proptest!|macro_rules!|ControlBus|${RUST_INTERNAL_SYM_ALT})\\b`,
  ].join("|"),
);
const RUST_PATH_COLON_RE = /\b[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_]/;

export function collectSpecLanguageLeaks(
  specPath: string,
  forbiddenRe: RegExp,
  isTsSdk: boolean,
  violations: string[],
): void {
  const rel = relPath(specPath);
  const lines = fs.readFileSync(specPath, "utf8").split("\n");
  for (let idx = 0; idx < lines.length; idx++) {
    let cleaned = (lines[idx] ?? "").replace(/(?:https?|mailto):\S+/g, "");
    cleaned = isTsSdk
      ? cleaned.replace(/\bref\[sdk\.rust\.[a-z0-9.-]+\]/g, "")
      : cleaned.replace(/\b(?:r|ref|verify)\[(?!sdk\.)[a-z0-9.-]+\]/g, "");
    const hit = forbiddenRe.exec(cleaned) ?? RUST_PATH_COLON_RE.exec(cleaned);
    if (hit) violations.push(`${rel}:${idx + 1}: forbidden token '${hit[0]}'`);
  }
}
