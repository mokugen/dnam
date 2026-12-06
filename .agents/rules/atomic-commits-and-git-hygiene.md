---
trigger: always_on
---

# Small Atomic Commits & Git Hygiene

These software-engineering commit standards are mandatory for every single-agent and multi-agent task in DNAM (`CLA.md`, `CONTRIBUTING.md`):

1. **Decouple Commits From Planned Stages, Phases, Pillars & PRs:**
   - Commits represent **individual logical changes**, never "one commit per PR", "one commit per planned stage/phase/pillar", or "one commit per multi-agent wave."
   - A single feature, ADR, qualification milestone, or PR should typically land as **multiple ordered small atomic commits**—never saved up into one multi-thousand-line commit at the end of a milestone.

2. **Keep Every Commit Small, Single-Purpose, Revertible & `git bisect`-Safe:**
   - **Target Size:** Aim for **`~50–400` net production LOC** across **`1–8` cohesive files** (`<= 600` net production LOC soft ceiling, excluding mechanical code generation such as AOT `.wgsl` outputs or pure automated renames/format sweeps). If a commit subject requires multiple `"and"` clauses (`"add X, optimize Y, refactor Z, and fix W"`), split it into separate commits.
   - **Strictly Separate Concerns:** Never mix distinct change types into one commit:
     - **Preparatory refactors, file splits, or renames** (`refactor(...)`) separate from behavior changes (`feat(...)` / `fix(...)`).
     - **Performance optimizations** (`perf(...)`) separate from functional bug fixes (`fix(...)`) or new features (`feat(...)`).
     - **Specifications, ADRs, rules, and documentation** (`docs(...)` / `chore(...)`) separate from implementation code.
     - **Test-harness or qualification infrastructure** (`test(...)`) separate from core algorithm fixes.
     - **Cross-crate layers:** Land changes bottom-up along the workspace crate DAG (`dnam-kernels` -> `dnam-vm` -> `dnam-engine` / `dnam-train` -> `dnam-capture` -> `js` / `ui` / `studio`) in independently compiling, independently tested commits rather than bundling multi-crate mega-commits.
   - **Independently Green & `git bisect`-Safe:** Every commit must compile cleanly, pass its scoped formatting, linting, and unit/integration checks (`moon check <touched-pkgs>`, `moon check tests` when docs, rules, or structure change), and leave the repository in a valid, cleanly revertible state.

3. **Commit Continuously & Stage Selectively (Zero Sprawling Dirty Trees):**
   - Commit each verified cohesive unit **immediately** rather than hoarding completed work while debugging an unrelated failure or waiting for downstream work to finish.
   - Inspect `git status` and `git diff --stat` before staging; **never** run blind `git add -A` across mixed work. Stage strictly by explicit path or hunk (`git add <paths>` / `git add -p`), decompose mixed dirty trees into ordered independently green commits before committing, and leave pre-existing untouched local/untracked workspace files undisturbed.
   - In multi-agent workflows (`teamwork` / `swarm` / subagents), size each implementation and review iteration around a single small atomic commit unit rather than accumulating multi-thousand-line monolithic waves.

4. **Conventional Commits & DCO Sign-Off (`CLA.md`, `CONTRIBUTING.md`):**
   - Sign off every commit with `git commit -s` (`Signed-off-by:`).
   - Use Conventional Commits prefixes (`feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `build`) with a concise imperative subject (`<= 72` chars) naming the concrete domain change and a body explaining *why*—strictly free of internal campaign, sprint, stage, or milestone identifiers per `.agents/rules/descriptive-naming.md` (cite only durable identifiers such as `ADR-NNNN`, `REQ-X.Y`, and `ref[...]`).
