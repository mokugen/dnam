# `dnam-train` — SONA v5.0 `f64` SIMD, WebGPU Runners, Chunked-BPTT & `.dnam-bin` Export

**`dnam-train`** (`packages/train/`) implements double-precision solver linear algebra, 192-bit expansion Gram contraction, 2-D GPU memory planning, bit-accurate CPU and `wgpu` compute execution, Strip-Highway `SonaV5ModelF64` forward and 16,384-frame chunked-BPTT adjoints, cached lower-tier strip replay, deterministic bit-exact multi-core CPU sharding, and perceptual loss evaluation. It depends solely on [`dnam-kernels`](../kernels/README.md), [`dnam-vm`](../vm/README.md), `zerocopy`, `sha2`, and optional `wgpu`.

---

## Core Capabilities

- **`f64` Multi-ISA `TrainerMathBackend` & `Wide192Accum`:** Extends [`MathBackend`](../vm/README.md) with [`SimdF64Vec2`](src/math/trainer/f64_vec2.rs) across ARM NEON/SVE2/SME, x86 SSE2/SSE4.2/AVX2, WASM SIMD128, and scalar paths, plus 3-limb Priest/Dekker [`Wide192Accum`](src/wide_gram.rs) `uplo='U'` contraction.
- **2-D VRAM Planner & Verified CPU/`wgpu` Runners:** Embeds all seven SONA v5.0 kernel pairs (14 `.wgsl` artifacts across Portable and Subgroups) from `tools/sona-shaders` via `include_str!`, executes strip `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` scans, 28-feature readout/downsample, and Ozaki split-64 scans on CPU and GPU, and shards stems deterministically across cores.
- **Strip-Highway `SonaV5ModelF64` & Chunked-BPTT:** Provides stack-safe boxed model storage (within 16,384 B), exact `.dnam-bin` round-trip matching `SonaVm` (`[15_552, 18_624, 24_320, 35_264]` B), `StereoVec8` and mono 4-lane fast paths, `HB31_LIVE` 2x direct trajectory evaluation, cached lower-tier `(y_strips_<t, s_core_<t)` replay, and exact chunked adjoints across 3-source `(u_in, s_core_<t, v_T)` strips, front `D_0`, `[16..64]` continuous-lag `T` reflections, `[1..4]` `TransportQuad`s, and `{P, Q}` pooled operators.
- **Perceptual `8-Domain UATT`, SIMO Circuit-Union & `AFARS` Solver:** Implements `MinPhaseErbletBank`, `2D-RBA`, `EnvOT`/`TF-Sinkhorn`, `[30, 58, 114, 226]` Block-Triangular VarPro / `STAT`, Wiener–Hammerstein `H_post` / `H_BLA` modal splitting with dual-rate short-lag `1..=6` `1x` ER taps, 524,288-pt GCC-PHAT delay seeding, Stage 1 `ReferencePivot` SIMO Circuit-Union board (`Theta_board`), Stage 2 dual harmonic-scaling control router + MST-rooted parallel homotopy per-setting solver + warm-state `MODE_A_SWEEP` rollout, Stage 3 `< 2 ms` Helmert-gauge Joint Functional-ANOVA `ControlBusAfarsV5Wire` (`11,968 B`) assembly & `< 2 ms` zero-WAV packed `W_s × 7,104 B` `"GRAS"` capsule re-solve, `< 1.5 µs` cubic-Bernstein `AFARS` BIBO projection, `< 1.5 ms` `PAFA` (`uatt_jnd`) active probe acquisition, Phase 1–3 control clamping, and `uplo='U'` Cholesky/L-BFGS primitives.

---

## Quality Gates

```bash
moon check train
cargo check -p dnam-train --no-default-features
cargo check -p dnam-train --no-default-features --target wasm32-unknown-unknown
moon run train:coverage
```
