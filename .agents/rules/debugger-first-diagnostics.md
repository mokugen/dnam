---
trigger: always_on
---

# Debugger-First Diagnostics & Runtime Inspection Discipline

These rules are mandatory for every bug investigation, test failure diagnosis, native/WASM FFI inspection, and UI/AudioWorklet troubleshooting task in DNAM:

1. **Replace Ad-Hoc Console & Printf Logging with Real Debuggers:**
   - **Never scatter temporary `println!`, `eprintln!`, `dbg!`, `console.log`, `console.debug`, or `debugger;` statements** across production or test files to inspect state, bisect variables, or trace execution paths.
   - Inspect live program state at runtime using breakpoints, conditional watchpoints, stack backtraces, locals/register inspection, REPL expression evaluation, and structured execution traces without mutating source files just to observe values.

2. **Match the Sanctioned Debugger to the Stack Layer:**
   - **Rust, Native & N-API Binaries (`lldb-mcp`, `lldb`, `rust-lldb`):**
     - Prefer `lldb-mcp` when an LLDB MCP server is connected in the session; otherwise invoke `lldb` or `rust-lldb` directly (batch scripted via `lldb --batch -o "b <symbol|file:line>" -o "run <args>" -o "bt" -o "frame variable" -- <binary>` or interactive session via `manage_task`).
     - If the connected `lldb` MCP server does not expose `session_create` (e.g., LLVM 22 `lldb-mcp`, which shares a single `lldb-mcp://debugger/1` session across clients), use `lldb-mcp` only for single-agent interactive debugging: parallel swarm workers or subagents debugging concurrently must use isolated `lldb --batch` or `manage_task`-driven `rust-lldb` processes (and must not spawn extra `lldb -O "protocol start MCP"` servers, which conflict in `~/.lldb/`). When `session_create` is available, parallel workers may create and target their own explicit `debugger` URI.
     - Compile test/bench binaries with `cargo test -p <pkg> --no-run` (or `cargo bench -p <pkg> --profile profiling --no-run` when reproducing release/SIMD issues) and set breakpoints on exact functions, lines, or `rust_panic` rather than adding `eprintln!` or `dbg!`.
     - When debugging `@dnam-project/dnam` native N-API addons across the Rust ↔ JS boundary, launch or attach `lldb` / `lldb-mcp` directly against `$(mise which node)` running the target script or Vitest worker.
   - **Node.js, TypeScript & Vitest (`node inspect` / `node --inspect-brk`):**
     - Invoke Node via `mise exec -- node` using `node inspect <script>` (builtin CLI debugger: `cont`, `next`, `step`, `repl`, `watch(...)`, `backtrace`) or `node --inspect-brk` (and `pnpm exec vitest run --inspect-brk --no-file-parallelism` for test suites) to inspect variables, promises, and stacks interactively rather than editing source files with `console.log`.
   - **Browser, WebUI, Tauri & E2E (`Playwright Inspector`, Playwright MCP, `playwright-cli`):**
     - Prefer Playwright MCP tools (when connected), Playwright Inspector (`PWDEBUG=1 pnpm exec playwright test ...`, `playwright test --debug`, or `--trace on` inspected via `playwright show-trace`), or `playwright-cli` (`.agents/skills/playwright-cli/SKILL.md`: `snapshot`, `eval`, `console`, `requests`, `tracing-start`/`tracing-stop`, `attach --cdp=...`, `webmcp-call`) to inspect live DOM state, console errors, network requests, WebGPU/AudioWorklet runtime state, and action traces instead of adding `console.log` to React components or hooks.

3. **Turn Debugger Findings Into Permanent Regression Tests & Clean Commits:**
   - Keep structured diagnostic telemetry only where permanently designed into the system (for example `DNPR` snapshots or explicit `Result`/`VmError` diagnostics); never leave temporary printf/console logging or hardcoded `debugger;` traps in source trees.
   - Once the debugger isolates the root cause, encode the invariant in a co-located unit, property, or Playwright regression test (`#[cfg(test)] mod tests` or `*.test.ts(x)` / `*.spec.ts`), delete any temporary trace archives, scripts, or core dumps, and confirm a clean diff before `git commit -s`.
