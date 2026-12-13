# `dnam-train` — SONA v5.0 `f64` SIMD, WebGPU Runners, Chunked-BPTT & `.dnam-bin` Export

**`dnam-train`** (`packages/train/`) implements double-precision solver linear algebra, 192-bit expansion Gram contraction, 2-D GPU memory planning, bit-accurate CPU and `wgpu` compute execution, `SonaV5ModelF64` forward and `16,384`-frame chunked-BPTT adjoints, deterministic `0-ULP` multi-core CPU sharding, and perceptual loss evaluation. It depends solely on [`dnam-kernels`](../kernels/README.md), [`dnam-vm`](../vm/README.md), `zerocopy`, `sha2`, and optional `wgpu`.

---

## Core Capabilities

- **`f64` Multi-ISA `TrainerMathBackend` & `Wide192Accum`:** Extends [`MathBackend`](../vm/README.md) with [`SimdF64Vec2`](src/math/trainer/f64_vec2.rs) across ARM NEON/SVE2/SME, x86 SSE2/SSE4.2/AVX2, WASM SIMD128, and scalar paths, plus 3-limb Priest/Dekker [`Wide192Accum`](src/wide_gram.rs) `uplo='U'` contraction.
- **2-D VRAM Planner & Verified CPU/`wgpu` Runners:** Embeds all fourteen SONA v5.0 `.wgsl` artifacts from `tools/sona-shaders` via `include_str!`, executes strip `L+M`, `D+S`, readout/downsample, and Ozaki split-64 scans on CPU and GPU, and shards stems deterministically at `0-ULP` across cores.
- **`SonaV5ModelF64` & `16,384`-Frame Chunked-BPTT:** Provides stack-safe boxed v5.0 model storage (`<= 16 KiB`), exact `.dnam-bin` v5.0 round-trip matching `SonaVm`, `StereoVec8` + `1->1` 4-lane mono `0-ULP` fast path, `DECIM47_LIVE` `2x` direct trajectory evaluation, and exact chunked adjoints across strips, `L_modal`, `Node 0..2`, and `Op-T`.
- **Perceptual `8-Domain UATT`, Seeders & Control Safety:** Retains `MinPhaseErbletBank`, `2D-RBA`, `EnvOT`/`TF-Sinkhorn`, `524,288`-pt GCC-PHAT delay seeding, `NW-PANAMA` active corner sampling, `SSM-LFO` seeding, Phase 1–3 control clamping, and `uplo='U'` Cholesky/L-BFGS primitives.

---

## Quality Gates

```bash
moon check train
cargo check -p dnam-train --no-default-features
cargo check -p dnam-train --no-default-features --target wasm32-unknown-unknown
moon run train:coverage
```
