//! Deterministic CPU SIMD reference runners for `SONA v4.0` `fused_core_scan_256` (including
//! `Streamed` `12 × Vec4` checkpoint chaining) and 3-pass-equivalent reverse BPTT
//! `adjoint_scan_256` (`ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.isomorphism-parity]`).

mod adjoint;
pub(crate) mod adjoint_math;
mod forward;
mod streamed;

pub use adjoint::run_adjoint_scan_cpu;
pub(crate) use adjoint::run_adjoint_scan_wave_into;
pub use forward::run_fused_core_scan_cpu;
pub(crate) use forward::run_fused_core_scan_wave_into;
pub use streamed::run_fused_core_scan_planned_cpu;

use dnam_kernels::{
    CoreQuadV4Block0StateStereo8, CoreQuadV4ParamsStereo4, GpuVec4, InterleavedStereo8, KernelVec4,
    MIN_TPT_G, SonaBlockStateStereo8, SonaParaLruDuhemCoeffs4, SonaToneFoldedBlock0, StereoVec8,
    TptSvfCoeffs4, canonicalize_zero_f32_bits,
};
use dnam_vm::math::{DefaultMathBackend, MathBackend};

use adjoint_math::{QuadLaneParams, TileGradAccum};

use crate::error::TrainError;
use crate::gpu::abi::{QUAD_PARAMS_VEC4_STRIDE, TILE_CKPT_VEC4_STRIDE, quad_param_slots};
use crate::runner::types::unpack_core_quad_params;

#[inline(always)]
pub(crate) fn canon_vec4(v: GpuVec4) -> [f32; 4] {
    v.to_array().map(canonicalize_zero_f32_bits)
}

#[inline(always)]
fn gpu_vec4_to_backend<V: KernelVec4>(v: GpuVec4) -> V {
    V::from_array(v.to_array())
}

#[inline]
pub(super) fn params_to_backend<V: KernelVec4>(
    p: &CoreQuadV4ParamsStereo4<GpuVec4>,
) -> CoreQuadV4ParamsStereo4<V> {
    CoreQuadV4ParamsStereo4 {
        svf: TptSvfCoeffs4 {
            a1: gpu_vec4_to_backend(p.svf.a1),
            a2: gpu_vec4_to_backend(p.svf.a2),
            a3: gpu_vec4_to_backend(p.svf.a3),
            k: gpu_vec4_to_backend(p.svf.k),
            two_k: gpu_vec4_to_backend(p.svf.two_k),
        },
        tone: SonaToneFoldedBlock0 {
            c_lp: gpu_vec4_to_backend(p.tone.c_lp),
            c_bp: gpu_vec4_to_backend(p.tone.c_bp),
            c_kbp: gpu_vec4_to_backend(p.tone.c_kbp),
            c_u: gpu_vec4_to_backend(p.tone.c_u),
        },
        lru: SonaParaLruDuhemCoeffs4 {
            alpha_rel: gpu_vec4_to_backend(p.lru.alpha_rel),
            alpha_atk: gpu_vec4_to_backend(p.lru.alpha_atk),
            kappa: gpu_vec4_to_backend(p.lru.kappa),
            gamma_duhem: gpu_vec4_to_backend(p.lru.gamma_duhem),
            signed_mix: gpu_vec4_to_backend(p.lru.signed_mix),
            stereo_link: gpu_vec4_to_backend(p.lru.stereo_link),
        },
        two_svf_g: gpu_vec4_to_backend(p.two_svf_g),
        svf_k_nl: gpu_vec4_to_backend(p.svf_k_nl),
        rect_sign: gpu_vec4_to_backend(p.rect_sign),
        g0: gpu_vec4_to_backend(p.g0),
        g_inf: gpu_vec4_to_backend(p.g_inf),
        d_pre: gpu_vec4_to_backend(p.d_pre),
        se_w_sq: gpu_vec4_to_backend(p.se_w_sq),
        se_d_bus: gpu_vec4_to_backend(p.se_d_bus),
        adaa_drive: gpu_vec4_to_backend(p.adaa_drive),
        lru_bias_drive: gpu_vec4_to_backend(p.lru_bias_drive),
        lin_mix: gpu_vec4_to_backend(p.lin_mix),
        wavefolder_mix: gpu_vec4_to_backend(p.wavefolder_mix),
        glu_mix: gpu_vec4_to_backend(p.glu_mix),
        out_gain: gpu_vec4_to_backend(p.out_gain),
    }
}

pub(crate) fn read_checkpoint(
    ckpts: &[[f32; 4]],
    q_global: usize,
    num_tiles: usize,
    tile: usize,
) -> CoreQuadV4Block0StateStereo8<InterleavedStereo8<GpuVec4>> {
    let base = (q_global * num_tiles + tile) * TILE_CKPT_VEC4_STRIDE;
    CoreQuadV4Block0StateStereo8 {
        block: SonaBlockStateStereo8 {
            svf_s1: InterleavedStereo8::from_lr(
                GpuVec4::from_array(ckpts[base]),
                GpuVec4::from_array(ckpts[base + 1]),
            ),
            svf_s2: InterleavedStereo8::from_lr(
                GpuVec4::from_array(ckpts[base + 2]),
                GpuVec4::from_array(ckpts[base + 3]),
            ),
            lru_v: InterleavedStereo8::from_lr(
                GpuVec4::from_array(ckpts[base + 4]),
                GpuVec4::from_array(ckpts[base + 5]),
            ),
            adaa_prev: InterleavedStereo8::from_lr(
                GpuVec4::from_array(ckpts[base + 6]),
                GpuVec4::from_array(ckpts[base + 7]),
            ),
        },
        svf_lin_s1: InterleavedStereo8::from_lr(
            GpuVec4::from_array(ckpts[base + 8]),
            GpuVec4::from_array(ckpts[base + 9]),
        ),
        svf_lin_s2: InterleavedStereo8::from_lr(
            GpuVec4::from_array(ckpts[base + 10]),
            GpuVec4::from_array(ckpts[base + 11]),
        ),
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub(super) struct UnfusedCoreVec4(<DefaultMathBackend as MathBackend>::Vec4);

impl KernelVec4 for UnfusedCoreVec4 {
    #[inline(always)]
    fn splat(val: f32) -> Self {
        Self(<DefaultMathBackend as MathBackend>::Vec4::splat(val))
    }
    #[inline(always)]
    fn zero() -> Self {
        Self(<DefaultMathBackend as MathBackend>::Vec4::zero())
    }
    #[inline(always)]
    fn splat_pair(a: f32, b: f32) -> Self {
        Self(<DefaultMathBackend as MathBackend>::Vec4::splat_pair(a, b))
    }
    #[inline(always)]
    fn from_array(arr: [f32; 4]) -> Self {
        Self(<DefaultMathBackend as MathBackend>::Vec4::from_array(arr))
    }
    #[inline(always)]
    fn to_array(self) -> [f32; 4] {
        self.0.to_array()
    }
    #[inline(always)]
    fn load(src: &[f32; 4]) -> Self {
        Self(<DefaultMathBackend as MathBackend>::Vec4::load(src))
    }
    #[inline(always)]
    fn store(self, dst: &mut [f32; 4]) {
        self.0.store(dst);
    }
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0.add(rhs.0))
    }
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.sub(rhs.0))
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0.mul(rhs.0))
    }
    #[inline(always)]
    fn fma(self, a: Self, b: Self) -> Self {
        Self(self.0.add(a.0.mul(b.0)))
    }
    #[inline(always)]
    fn fms(self, a: Self, b: Self) -> Self {
        Self(self.0.sub(a.0.mul(b.0)))
    }
    #[inline(always)]
    fn fma_lane<const LANE: usize>(self, a: Self, v: Self) -> Self {
        Self(self.0.add(a.0.mul_lane::<LANE>(v.0)))
    }
    #[inline(always)]
    fn mul_lane<const LANE: usize>(self, v: Self) -> Self {
        Self(self.0.mul_lane::<LANE>(v.0))
    }
    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        Self(self.0.max(rhs.0))
    }
    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        Self(self.0.min(rhs.0))
    }
    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        Self(self.0.clamp(lo.0, hi.0))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.neg())
    }
    #[inline(always)]
    fn select_le(lhs: Self, rhs: Self, if_true: Self, if_false: Self) -> Self {
        Self(<DefaultMathBackend as MathBackend>::Vec4::select_le(
            lhs.0, rhs.0, if_true.0, if_false.0,
        ))
    }
    #[inline(always)]
    fn all_le(self, rhs: Self) -> bool {
        self.0.all_le(rhs.0)
    }
    #[inline(always)]
    fn pair_swap_neg(self) -> Self {
        Self(self.0.pair_swap_neg())
    }
    #[inline(always)]
    fn odd_pair_swap_neg(self) -> Self {
        Self(self.0.odd_pair_swap_neg())
    }
    #[inline(always)]
    fn rotate_left_1(self) -> Self {
        Self(self.0.rotate_left_1())
    }
    #[inline(always)]
    fn flush_subnormal(self) -> Self {
        Self(self.0.flush_subnormal())
    }
    #[inline(always)]
    fn flush_recursive_state(self) -> Self {
        Self(self.0.flush_recursive_state())
    }
    #[inline(always)]
    fn horizontal_sum(self) -> f32 {
        self.0.horizontal_sum()
    }
    #[inline(always)]
    fn horizontal_sum_pair(self, rhs: Self) -> (f32, f32) {
        self.0.horizontal_sum_pair(rhs.0)
    }
    #[inline(always)]
    fn dot(self, rhs: Self) -> f32 {
        self.0.dot(rhs.0)
    }
    #[inline(always)]
    fn rcp_pos_seed_bits(self) -> Self {
        Self(self.0.rcp_pos_seed_bits())
    }
    #[inline(always)]
    fn rsqrt_pos_seed_bits(self) -> Self {
        Self(self.0.rsqrt_pos_seed_bits())
    }
    #[inline(always)]
    fn pow2_from_biased_int_bits(self) -> Self {
        Self(self.0.pow2_from_biased_int_bits())
    }
}

pub(super) fn read_checkpoint_backend<V: KernelVec4>(
    ckpts: &[[f32; 4]],
    tile: usize,
) -> CoreQuadV4Block0StateStereo8<InterleavedStereo8<V>> {
    let base = tile * TILE_CKPT_VEC4_STRIDE;
    CoreQuadV4Block0StateStereo8 {
        block: SonaBlockStateStereo8 {
            svf_s1: InterleavedStereo8::from_lr(V::load(&ckpts[base]), V::load(&ckpts[base + 1])),
            svf_s2: InterleavedStereo8::from_lr(
                V::load(&ckpts[base + 2]),
                V::load(&ckpts[base + 3]),
            ),
            lru_v: InterleavedStereo8::from_lr(
                V::load(&ckpts[base + 4]),
                V::load(&ckpts[base + 5]),
            ),
            adaa_prev: InterleavedStereo8::from_lr(
                V::load(&ckpts[base + 6]),
                V::load(&ckpts[base + 7]),
            ),
        },
        svf_lin_s1: InterleavedStereo8::from_lr(
            V::load(&ckpts[base + 8]),
            V::load(&ckpts[base + 9]),
        ),
        svf_lin_s2: InterleavedStereo8::from_lr(
            V::load(&ckpts[base + 10]),
            V::load(&ckpts[base + 11]),
        ),
    }
}

pub(crate) fn write_checkpoint(
    ckpts: &mut [[f32; 4]],
    q_global: usize,
    num_tiles: usize,
    tile: usize,
    state: &CoreQuadV4Block0StateStereo8<InterleavedStereo8<GpuVec4>>,
) {
    let base = (q_global * num_tiles + tile) * TILE_CKPT_VEC4_STRIDE;
    let (s1_l, s1_r) = state.block.svf_s1.into_lr();
    let (s2_l, s2_r) = state.block.svf_s2.into_lr();
    let (v_l, v_r) = state.block.lru_v.into_lr();
    let (ap_l, ap_r) = state.block.adaa_prev.into_lr();
    let (sl1_l, sl1_r) = state.svf_lin_s1.into_lr();
    let (sl2_l, sl2_r) = state.svf_lin_s2.into_lr();
    ckpts[base] = canon_vec4(s1_l);
    ckpts[base + 1] = canon_vec4(s1_r);
    ckpts[base + 2] = canon_vec4(s2_l);
    ckpts[base + 3] = canon_vec4(s2_r);
    ckpts[base + 4] = canon_vec4(v_l);
    ckpts[base + 5] = canon_vec4(v_r);
    ckpts[base + 6] = canon_vec4(ap_l);
    ckpts[base + 7] = canon_vec4(ap_r);
    ckpts[base + 8] = canon_vec4(sl1_l);
    ckpts[base + 9] = canon_vec4(sl1_r);
    ckpts[base + 10] = canon_vec4(sl2_l);
    ckpts[base + 11] = canon_vec4(sl2_r);
}

#[inline(always)]
pub(super) fn write_vec4_canon<V: KernelVec4>(dst: &mut [f32; 4], v: V) {
    v.flush_recursive_state().store(dst);
}

pub(super) fn write_checkpoint_backend<V: KernelVec4>(
    ckpts: &mut [[f32; 4]],
    tile: usize,
    state: &CoreQuadV4Block0StateStereo8<InterleavedStereo8<V>>,
) {
    let base = tile * TILE_CKPT_VEC4_STRIDE;
    let (s1_l, s1_r) = state.block.svf_s1.into_lr();
    let (s2_l, s2_r) = state.block.svf_s2.into_lr();
    let (v_l, v_r) = state.block.lru_v.into_lr();
    let (ap_l, ap_r) = state.block.adaa_prev.into_lr();
    let (sl1_l, sl1_r) = state.svf_lin_s1.into_lr();
    let (sl2_l, sl2_r) = state.svf_lin_s2.into_lr();
    write_vec4_canon(&mut ckpts[base], s1_l);
    write_vec4_canon(&mut ckpts[base + 1], s1_r);
    write_vec4_canon(&mut ckpts[base + 2], s2_l);
    write_vec4_canon(&mut ckpts[base + 3], s2_r);
    write_vec4_canon(&mut ckpts[base + 4], v_l);
    write_vec4_canon(&mut ckpts[base + 5], v_r);
    write_vec4_canon(&mut ckpts[base + 6], ap_l);
    write_vec4_canon(&mut ckpts[base + 7], ap_r);
    write_vec4_canon(&mut ckpts[base + 8], sl1_l);
    write_vec4_canon(&mut ckpts[base + 9], sl1_r);
    write_vec4_canon(&mut ckpts[base + 10], sl2_l);
    write_vec4_canon(&mut ckpts[base + 11], sl2_r);
}

pub(super) fn unpack_all_quads(
    quad_params: &[[f32; 4]],
    total_q: usize,
) -> Result<Vec<CoreQuadV4ParamsStereo4<GpuVec4>>, TrainError> {
    let needed = total_q * QUAD_PARAMS_VEC4_STRIDE;
    if quad_params.len() < needed {
        return Err(TrainError::InvalidDimensions {
            context: "quad_params",
            expected: needed,
            actual: quad_params.len(),
        });
    }
    let mut out = Vec::with_capacity(total_q);
    for q in 0..total_q {
        out.push(unpack_core_quad_params(
            &quad_params[q * QUAD_PARAMS_VEC4_STRIDE..(q + 1) * QUAD_PARAMS_VEC4_STRIDE],
        )?);
    }
    Ok(out)
}

pub(crate) fn write_lane_param_grads(
    out_grads: &mut [[f32; 4]],
    pg_base: usize,
    c: usize,
    lp: &QuadLaneParams,
    acc: &TileGradAccum,
    is_phs: bool,
) {
    for slot in 0..QUAD_PARAMS_VEC4_STRIDE {
        out_grads[pg_base + slot][c] = acc.slots[slot];
    }
    let (g_svf_k, g_svf_k_nl, g_svf_g) = if is_phs {
        (
            if lp.k >= 0.0 {
                acc.slots[quad_param_slots::SVF_K]
            } else {
                0.0
            },
            if lp.svf_k_nl >= 0.0 {
                acc.slots[quad_param_slots::SVF_K_NL]
            } else {
                0.0
            },
            (if lp.svf_g >= MIN_TPT_G {
                acc.slots[quad_param_slots::SVF_G]
            } else {
                0.0
            }) + 2.0 * acc.duhem_two_svf_g,
        )
    } else {
        let r0 = [acc.slots[0], acc.slots[1], acc.slots[2]];
        let g_k = acc.svf_k_tone - lp.a2 * (r0[0] * lp.a1 + r0[1] * lp.a2 + r0[2] * lp.a3);
        let g_g_tpt = if lp.svf_g >= MIN_TPT_G {
            let denom_g_term = 2.0 * lp.a2 + lp.k * lp.a1;
            let da1_dg = -lp.a1 * denom_g_term;
            let da2_dg = lp.a1 - lp.a2 * denom_g_term;
            let da3_dg = (lp.a2 + lp.a2) - lp.a3 * denom_g_term;
            r0[0] * da1_dg + r0[1] * da2_dg + r0[2] * da3_dg
        } else {
            0.0
        };
        (g_k, 0.0, g_g_tpt + 2.0 * acc.duhem_two_svf_g)
    };
    out_grads[pg_base + quad_param_slots::SVF_K][c] = g_svf_k;
    out_grads[pg_base + quad_param_slots::SVF_G][c] = g_svf_g;
    out_grads[pg_base + quad_param_slots::SVF_K_NL][c] = g_svf_k_nl;
}

#[cfg(not(target_arch = "wasm32"))]
std::thread_local! {
    static PARALLEL_TIER_DEPTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct ParallelTierGuard;

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ParallelTierGuard {
    fn drop(&mut self) {
        PARALLEL_TIER_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub(crate) fn enter_parallel_tier() -> ParallelTierGuard {
    PARALLEL_TIER_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    ParallelTierGuard
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
#[must_use]
pub(crate) fn inner_quad_threads_allowed() -> bool {
    PARALLEL_TIER_DEPTH.with(|d| d.get() == 0)
}
