---
trigger: always_on
---

# Disk Space, Build Cache & Worktree Hygiene

These rules are mandatory across all builds, coverage runs, profiling sessions, and multi-agent campaigns in DNAM to prevent `target/` and parallel worktree bloat from exhausting host disk space (`ENOSPC`):

1. **Prune Heavy Regenerable Build, Coverage & Profiling Caches Promptly:**
   - Immediately remove heavy Cargo sub-targets (`rm -rf target/llvm-cov-target target/profiling`) once coverage (`moon run <pkg>:coverage`) or profiling (`moon run <pkg>:profile`, `samply`, `hotpath`) verification passes.
   - Delete temporary `/tmp` trace artifacts (`*.json.gz`, `*.syms.json`), disposable probe crates, and scratch binaries as soon as their metrics are recorded.
   - Avoid leaving unpruned multi-profile artifacts (`debug`, `release`, `profiling`, `llvm-cov-target`) accumulating indefinitely across multi-commit campaigns.

2. **Eliminate Stale Parallel Git Worktrees Immediately:**
   - Every parallel git worktree (`Workspace="share"` / `"branch"`) builds its own multi-gigabyte `target/` directory unless cleaned or sharing `CARGO_TARGET_DIR`.
   - Immediately after cherry-picking, merging, or discarding a worker's branch, remove the retired worktree (`git worktree remove --force <path>`) and any leftover worktree `target/` cache—never leave retired subagent worktrees on disk across phases.
   - Clean `target/llvm-cov-target` and `target/profiling` inside active parallel worktrees right after their checks finish.

3. **Monitor Disk Headroom at Commit & Phase Boundaries (`df -h /`):**
   - Check `df -h /` (and `du -sh target`) at commit/phase boundaries and before launching `llvm-cov`, `--profile profiling`, or multi-package `moon check` waves.
   - Whenever free disk space drops below `50 GiB` (or `target/` exceeds `35 GiB`), prune `target/llvm-cov-target` and `target/profiling` first—or run `cargo clean` when no active build depends on it—before continuing.
   - If free space approaches critical exhaustion (`< 10 GiB`), pause all builds, coverage runs, and new subagent spawns immediately so git objects, worktrees, and uncommitted source edits remain intact.
