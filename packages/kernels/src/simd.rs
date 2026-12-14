//! Portable `#![no_std]` 4-lane (`KernelVec4` / `GpuVec4`) and 8-lane stereo (`StereoVec8`)
//! SIMD abstractions, compile-time mathematical constants, and `fp16` codecs
//! (`ref[arch.simd.two-level-traits]`, `ref[sdk.rust.shared-nostd-kernels]`).
//!
//! All runtime primitives execute with zero `FDIV`, zero `FSQRT`, zero `libm` calls, and zero
//! `u64`/`f64` types so CPU SIMD backends and 32-bit `spirv-unknown-naga-wgsl` shaders evaluate
//! bit-aligned arithmetic.

pub mod const_eval;
pub mod fp16;
pub mod gpu_vec4;
pub mod log_vca;
pub mod op_constants;
pub mod stereo8;

pub use const_eval::{
    BIASED_INT_MAGIC_F32, DC_BLOCKER_5HZ_48K_F32, DC_BLOCKER_10HZ_48K_BITS, DECIM47_CENTER_TAPS,
    DECIM47_EVEN_PAIR_COUNT, DECIM47_EVEN_PAIRS_OUTER, DECIM47_HALF_ORDER, DECIM47_ODD_PAIR_COUNT,
    DECIM47_ODD_PAIRS_OUTER, DECIM47_SIDE_TAPS, DECIM47_TABLE_COUNT, DECIM63_CENTER_TAPS,
    DECIM63_EVEN_PAIR_COUNT, DECIM63_EVEN_PAIRS_OUTER, DECIM63_HALF_ORDER, DECIM63_ODD_PAIR_COUNT,
    DECIM63_ODD_PAIRS_OUTER, DECIM63_SIDE_TAPS, DECIM63_TABLE_COUNT, F32_INT_EXACT_THRESHOLD,
    FP16_FINITE_MAX_F32, FULL_SPEC, FULL_V4_SPEC, FULL_V5_SPEC, G_PRE_E_MAX, G_PRE_MAX,
    HB15_DN_ODD_TAPS_OUTER, HB15_ODD_TAPS_OUTER, HB23_DN_ODD_TAPS_OUTER, HB23_HALF_ORDER,
    HB23_ODD_TAP_COUNT, HB23_ODD_TAPS_OUTER, HB31_DN_ODD_TAPS_OUTER, HB31_HALF_ORDER,
    HB31_ODD_TAP_COUNT, HB31_ODD_TAPS_OUTER, HB63_DN_ODD_TAPS_OUTER, HB63_HALF_ORDER,
    HB63_KAISER_BETA, HB63_ODD_TAP_COUNT, HB63_ODD_TAPS_OUTER, IEEE754_F32_ABS_MASK,
    IEEE754_F32_EXP_ALL_ONES, IEEE754_F32_EXP_BIAS, IEEE754_F32_EXP_MASK, IEEE754_F32_IMPLICIT_BIT,
    IEEE754_F32_MANTISSA_BITS, IEEE754_F32_MANTISSA_MASK, IEEE754_F32_MIN_NORMAL_EXP,
    IEEE754_F32_MIN_SUBNORMAL_EXP, IEEE754_F32_NORMAL_MANTISSA_EXP_OFFSET, IEEE754_F32_ONE_BITS,
    IEEE754_F32_RCP_SEED, IEEE754_F32_RSQRT_SEED, IEEE754_F32_SIGN_MASK,
    IEEE754_F32_SIGNIFICAND_BITS, IEEE754_F32_TO_FP16_MANTISSA_SHIFT, IEEE754_F64_EXP_ALL_ONES,
    IEEE754_F64_EXP_BIAS, IEEE754_F64_MANTISSA_BITS, IEEE754_F64_MAX_NORMAL_BIASED_EXP,
    IEEE754_FP16_ABS_MASK, IEEE754_FP16_EXP_ALL_ONES, IEEE754_FP16_EXP_BIAS, IEEE754_FP16_EXP_MASK,
    IEEE754_FP16_MANTISSA_BITS, IEEE754_FP16_MANTISSA_MASK, IEEE754_FP16_MAX_FINITE_BITS,
    IEEE754_FP16_SIGN_MASK, LITE_SPEC, LITE_V4_SPEC, LITE_V5_SPEC, MAX_ALG_R, MAX_CORE_QUADS_V4,
    MAX_DUHEM_FLUX_ABS, MAX_FRONT_SVF_QUADS_V4, MAX_LOOP_GAIN_F32, MAX_OUTGOING_PER_QUAD_V4,
    MAX_PARALRU_R_F32, MAX_SONA_TILES_V4, MAX_TOTAL_SONA_LANES_V4, NUM_SONA_BLOCKS_V4,
    OS_RATE_THRESH_44K1_48K_HZ, OS_RATE_THRESH_48K_88K2_HZ, OS_RATE_THRESH_96K_176K4_HZ,
    OS_RATE_THRESH_192K_352K8_HZ, OS_RATE_THRESH_352K8_384K_HZ, PRO_SPEC, PRO_V4_SPEC, PRO_V5_SPEC,
    SE_BUS_ABS_MAX, SHARP3_ALPHA_TABLES, SHARP3_TABLE_COUNT, SONA_V4_BLOCK_QUAD_SLOTS,
    SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, SONA_V4_FRONT_SVF_QUADS, SONA_V4_FRONT_SVF_SLOTS,
    SONA_V4_INTERBLOCK_TILES, SONA_V4_TILE_COUNTS, SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER,
    SONA_V5_BYPASS_1X_PDC, SONA_V5_CELLS_PER_STRIP, SONA_V5_DRY_COLUMNS,
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_HOT_L1D_BYTES, SONA_V5_HOT_L1D_CEILINGS,
    SONA_V5_L2_READOUT_OFFSET, SONA_V5_L2_READOUT_TAPS, SONA_V5_L4_READOUT_OFFSET,
    SONA_V5_L4_READOUT_TAPS, SONA_V5_L5_READOUT_OFFSET, SONA_V5_L5_READOUT_TAPS,
    SONA_V5_LANES_PER_CHANNEL, SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_2X_PDC, SONA_V5_MASTER_4X_PDC,
    SONA_V5_MAX_STRIPS, SONA_V5_STAGES_D, SONA_V5_STAGES_L, SONA_V5_STAGES_M, SONA_V5_STAGES_S,
    SONA_V5_STAT_MAX_COLUMNS, SONA_V5_STEREO_LANES_PER_STRIP, SONA_V5_STRIPS_PER_TIER,
    SONA_V5_T_MOD_QUADS, SONA_V5_T_REFLECTION_TAPS, SONA_V5_TIER_COUNT, SONA_V5_VARPRO_COLUMNS,
    SonaTierSpec, SonaV5TierSpec, ULTRA_SPEC, ULTRA_V4_SPEC, ULTRA_V5_SPEC, const_abs_f32,
    const_dc_blocker_pole_bits, const_decim_zero_phase_response_f32, const_f32_pow2,
    const_hb15_zero_phase_response_f32, const_hb23_zero_phase_response_f32,
    const_hb31_zero_phase_response_f32, const_hb63_odd_taps_outer,
    const_hb63_zero_phase_response_f32, const_sharp3_zero_phase_response_f32,
    const_symmetric_center_tap_f32, const_taylor_inv_fact_f32, decim47_live_table_index,
    decim63_master_table_index, is_matryoshka_monotonic, is_v5_matryoshka_monotonic,
    os_rate_bracket_from_sr_hz, sharp3_table_index, verify_tier_spec,
};
pub use fp16::{
    f32_to_fp16, f32_to_fp16_u32, fp16_to_f32, fp16_u32_to_f32, pack_fp16x2_u32,
    pack_wf_mix_and_rect_sign_fp16, unpack_fp16x2_u32, unpack_wf_mix_and_rect_sign_fp16,
};
pub use gpu_vec4::GpuVec4;
pub use log_vca::{
    FAST_LOG2_CEIL, FAST_LOG2_FLOOR, LOG_VCA_MAX_C_KNEE, LOG_VCA_MAX_ENV, LOG_VCA_MAX_OCT,
    LOG_VCA_MIN_C_KNEE, LOG_VCA_MIN_OCT, LOG2_MINIMAX_A0, LOG2_MINIMAX_A1, LOG2_MINIMAX_A2,
    UnifiedLogKneeVcaParams, apply_stereo_log_knee_vca_stereo8, eval_unified_log_knee_vca_f32,
    eval_unified_log_knee_vca_vec4, exp2_clamped5_f32, fast_log2_f32, fast_log2_vec4,
};
pub use op_constants::{
    HERMITE5_SIN_C1_F32, HERMITE5_SIN_C3_F32, HERMITE5_SIN_C5_F32, Q32_INV_2POW31_F32,
    Q32_INV_2POW32_F32, TANK_MAX_G_LIN_BITS, TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32,
    TANK_MAX_SIGMA_SAT_FP16, TANK_MAX_V_CEIL_BITS, TANK_MAX_V_CEIL_F32, exp2_clamped16_f32,
    os2x_midpoint_f32x4, os2x_midpoint_vec4,
};
pub use stereo8::{InterleavedStereo8, StereoVec8};

/// Chebyshev-economized degree-5 coefficients for `2^f` on `f in [-0.5, 0.5]` (`< 2.5e-7` error;
/// `C1 = ln(2)`, `C2..C5` minimax-adjusted around `ln(2)^k / k!`,
/// `ref[repo.code.constant-eval-and-derivations]`).
pub(crate) const EXP2_C2: f32 = 0.240_221_09;
pub(crate) const EXP2_C3: f32 = 0.055_504_11;
pub(crate) const EXP2_C4: f32 = 0.009_675_892;
pub(crate) const EXP2_C5: f32 = 0.001_333_355_8;

#[inline(always)]
const fn const_exp2_poly_f32(f: f32) -> f32 {
    let p = EXP2_C4 + EXP2_C5 * f;
    let p = EXP2_C3 + p * f;
    let p = EXP2_C2 + p * f;
    let p = core::f32::consts::LN_2 + p * f;
    1.0 + p * f
}

#[inline(always)]
const fn const_rcp_nr2_f32(d: f32) -> f32 {
    let y0 = f32::from_bits(IEEE754_F32_RCP_SEED.wrapping_sub(d.to_bits()));
    let y1 = y0 + y0 * (1.0 - d * y0);
    y1 + y1 * (1.0 - d * y1)
}

#[inline(always)]
const fn const_rcp_nr3_f32(d: f32) -> f32 {
    let y2 = const_rcp_nr2_f32(d);
    y2 + y2 * (1.0 - d * y2)
}

#[inline(always)]
const fn const_rsqrt_nr2_f32(d: f32) -> f32 {
    let half_d = 0.5 * d;
    let y0 = f32::from_bits(IEEE754_F32_RSQRT_SEED.wrapping_sub(d.to_bits() >> 1));
    let y1 = y0 * (1.5 - half_d * (y0 * y0));
    y1 * (1.5 - half_d * (y1 * y1))
}

#[inline(always)]
const fn const_rsqrt_nr3_f32(d: f32) -> f32 {
    let half_d = 0.5 * d;
    let y2 = const_rsqrt_nr2_f32(d);
    y2 * (1.5 - half_d * (y2 * y2))
}

/// Pure-scalar positive reciprocal `1.0 / d` (`d >= 1.0`, 2 NR steps, `0-ULP` parity with
/// `GpuVec4::splat(d).rcp_ge1_nr2()`).
#[inline(always)]
#[must_use]
pub const fn scalar_rcp_ge1_nr2_f32(d: f32) -> f32 {
    const_rcp_nr2_f32(d)
}

/// Pure-scalar positive reciprocal `1.0 / d` (`d >= 1.0`, 3 NR steps, `0-ULP` parity with
/// `GpuVec4::splat(d).rcp_ge1_nr3()`).
#[inline(always)]
#[must_use]
pub const fn scalar_rcp_ge1_nr3_f32(d: f32) -> f32 {
    const_rcp_nr3_f32(d)
}

/// Pure-scalar clamped positive reciprocal `1.0 / max(d, 1e-6)` (2 NR steps, `0-ULP` parity with
/// `GpuVec4::splat(d).rcp_pos_nr2()`).
#[inline(always)]
#[must_use]
pub fn scalar_rcp_pos_nr2_f32(d: f32) -> f32 {
    const_rcp_nr2_f32(d.max(1.0e-6))
}

/// Pure-scalar clamped positive reciprocal `1.0 / max(d, 1e-6)` (3 NR steps, `0-ULP` parity with
/// `GpuVec4::splat(d).rcp_pos_nr3()`).
#[inline(always)]
#[must_use]
pub fn scalar_rcp_pos_nr3_f32(d: f32) -> f32 {
    const_rcp_nr3_f32(d.max(1.0e-6))
}

/// Pure-scalar clamped inverse square root `1.0 / sqrt(max(d, 1e-12))` (3 NR steps, `0-ULP`
/// parity with `GpuVec4::splat(d).rsqrt_pos_nr3()`).
#[inline(always)]
#[must_use]
pub fn scalar_rsqrt_pos_nr3_f32(d: f32) -> f32 {
    const_rsqrt_nr3_f32(d.max(1.0e-12))
}

const _: () = assert!(EXP2_C2 > 0.240 && EXP2_C2 < 0.241);
const _: () = assert!(EXP2_C3 > 0.055 && EXP2_C3 < 0.056);
const _: () = assert!(EXP2_C4 > 0.009 && EXP2_C4 < 0.010);
const _: () = assert!(EXP2_C5 > 0.001 && EXP2_C5 < 0.0014);
const _: () =
    assert!(const_abs_f32(const_exp2_poly_f32(-0.5) - core::f32::consts::FRAC_1_SQRT_2) < 2.5e-7);
const _: () = assert!(const_exp2_poly_f32(0.0) == 1.0);
const _: () = assert!(const_abs_f32(const_exp2_poly_f32(0.5) - core::f32::consts::SQRT_2) < 2.5e-7);
const _: () = assert!(const_abs_f32(const_rcp_nr2_f32(3.0) * 3.0 - 1.0) < 1.0e-5);
const _: () = assert!(const_abs_f32(const_rcp_nr3_f32(3.0) * 3.0 - 1.0) < 1.0e-6);
const _: () =
    assert!(const_abs_f32(const_rsqrt_nr2_f32(2.0) - core::f32::consts::FRAC_1_SQRT_2) < 2.5e-3);
const _: () =
    assert!(const_abs_f32(const_rsqrt_nr3_f32(2.0) - core::f32::consts::FRAC_1_SQRT_2) < 1.0e-6);
const _: () = assert!(const_abs_f32(const_rsqrt_nr3_f32(4.0) - 0.5) < 1.0e-6);
const _: () = assert!(const_abs_f32(3.0 * const_rsqrt_nr3_f32(9.0) - 1.0) < 1.0e-6);

/// Flushes `f32` subnormals to signed zero without changing any other bit pattern.
#[inline(always)]
#[must_use]
pub const fn flush_subnormal_f32_bits(value: f32) -> f32 {
    let bits = value.to_bits();
    let mask = if (bits & IEEE754_F32_EXP_MASK) == 0 {
        IEEE754_F32_SIGN_MASK
    } else {
        u32::MAX
    };
    f32::from_bits(bits & mask)
}

/// Scrubs `NaN` / `±Inf` (`(bits & 0x7F80_0000) == 0x7F80_0000`) to `+0.0` and flushes
/// `f32` subnormals (`(bits & 0x7F80_0000) == 0`) to signed zero (`bits & 0x8000_0000`).
#[inline(always)]
#[must_use]
pub const fn scrub_and_flush_f32_bits(value: f32) -> f32 {
    let bits = value.to_bits();
    let exp = bits & IEEE754_F32_EXP_MASK;
    let out_bits = if exp == IEEE754_F32_EXP_MASK {
        0
    } else if exp == 0 {
        bits & IEEE754_F32_SIGN_MASK
    } else {
        bits
    };
    f32::from_bits(out_bits)
}

/// Scrubs `NaN`/`±Inf`, flushes subnormals, and canonicalizes `-0.0` (`0x8000_0000`) to
/// bit-exact `+0.0` (`0x0000_0000`) via integer bitmasking (immune to GPU `+ 0.0` elision).
#[inline(always)]
#[must_use]
pub const fn canonicalize_zero_f32_bits(value: f32) -> f32 {
    let bits = value.to_bits();
    let exp = bits & IEEE754_F32_EXP_MASK;
    let out_bits = if exp == IEEE754_F32_EXP_MASK || exp == 0 {
        0
    } else {
        bits
    };
    f32::from_bits(out_bits)
}

/// Level 1 Portable 4-Lane `f32` SIMD Register Abstraction (`f32x4` / `GpuVec4`).
pub trait KernelVec4: Copy + Clone + core::fmt::Debug + Send + Sync + 'static {
    /// Broadcasts `val` across all 4 lanes.
    fn splat(val: f32) -> Self;

    /// Returns a 4-lane vector of zeros (`0.0`).
    #[inline(always)]
    fn zero() -> Self {
        Self::splat(0.0)
    }

    /// Broadcasts the stereo pair `(a, b)` into `[a, b, a, b]`.
    #[inline(always)]
    fn splat_pair(a: f32, b: f32) -> Self {
        Self::from_array([a, b, a, b])
    }

    /// Constructs a 4-lane vector from `[f32; 4]`.
    #[inline(always)]
    fn from_array(arr: [f32; 4]) -> Self {
        Self::load(&arr)
    }

    /// Converts this 4-lane vector into `[f32; 4]`.
    #[inline(always)]
    fn to_array(self) -> [f32; 4] {
        let mut dst = [0.0; 4];
        self.store(&mut dst);
        dst
    }

    /// Loads 4 `f32` lanes from `src`.
    fn load(src: &[f32; 4]) -> Self;

    /// Stores 4 `f32` lanes into `dst`.
    fn store(self, dst: &mut [f32; 4]);

    /// Lane-wise addition (`self + rhs`).
    fn add(self, rhs: Self) -> Self;

    /// Lane-wise subtraction (`self - rhs`).
    fn sub(self, rhs: Self) -> Self;

    /// Lane-wise multiplication (`self * rhs`).
    fn mul(self, rhs: Self) -> Self;

    /// Fused multiply-add (`self + a * b`).
    fn fma(self, a: Self, b: Self) -> Self;

    /// Fused multiply-subtract (`self - a * b`).
    fn fms(self, a: Self, b: Self) -> Self;

    /// Fused multiply-add with indexed scalar lane broadcast (`self + a * v[LANE]`, `LANE < 4`).
    #[inline(always)]
    fn fma_lane<const LANE: usize>(self, a: Self, v: Self) -> Self {
        const { assert!(LANE < 4) };
        self.fma(a, Self::splat(v.to_array()[LANE]))
    }

    /// Multiplies `self` by an indexed scalar lane broadcast (`self * v[LANE]`, `LANE < 4`).
    #[inline(always)]
    fn mul_lane<const LANE: usize>(self, v: Self) -> Self {
        const { assert!(LANE < 4) };
        self.mul(Self::splat(v.to_array()[LANE]))
    }

    /// Lane-wise maximum (`max(self, rhs)`).
    fn max(self, rhs: Self) -> Self;

    /// Lane-wise minimum (`min(self, rhs)`).
    fn min(self, rhs: Self) -> Self;

    /// Branchless lane-wise clamp to `[lo, hi]`.
    #[inline(always)]
    fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }

    /// Lane-wise absolute value (`|self|`).
    fn abs(self) -> Self;

    /// Lane-wise arithmetic negation (`-self`).
    #[inline(always)]
    fn neg(self) -> Self {
        let a = self.to_array();
        Self::from_array([-a[0], -a[1], -a[2], -a[3]])
    }

    /// Lane-wise branchless select: `if lhs <= rhs { if_true } else { if_false }`.
    #[inline(always)]
    fn select_le(lhs: Self, rhs: Self, if_true: Self, if_false: Self) -> Self {
        let l = lhs.to_array();
        let r = rhs.to_array();
        let t = if_true.to_array();
        let f = if_false.to_array();
        Self::from_array([
            if l[0] <= r[0] { t[0] } else { f[0] },
            if l[1] <= r[1] { t[1] } else { f[1] },
            if l[2] <= r[2] { t[2] } else { f[2] },
            if l[3] <= r[3] { t[3] } else { f[3] },
        ])
    }

    /// Returns `true` iff all 4 lanes satisfy `self[i] <= rhs[i]` (returns `false` on `NaN`).
    #[inline(always)]
    fn all_le(self, rhs: Self) -> bool {
        let a = self.to_array();
        let b = rhs.to_array();
        a[0] <= b[0] && a[1] <= b[1] && a[2] <= b[2] && a[3] <= b[3]
    }

    /// Swaps adjacent pairs and negates even lanes (`[-a[1], a[0], -a[3], a[2]]`).
    #[inline(always)]
    fn pair_swap_neg(self) -> Self {
        let a = self.to_array();
        Self::from_array([-a[1], a[0], -a[3], a[2]])
    }

    /// Reverses lane order across outer/inner pairs and negates odd lanes (`[a[3], -a[2], a[1], -a[0]]`).
    #[inline(always)]
    fn odd_pair_swap_neg(self) -> Self {
        let a = self.to_array();
        Self::from_array([a[3], -a[2], a[1], -a[0]])
    }

    /// Rotates all 4 lanes cyclically left by 1 (`[a[1], a[2], a[3], a[0]]`).
    #[inline(always)]
    fn rotate_left_1(self) -> Self {
        let a = self.to_array();
        Self::from_array([a[1], a[2], a[3], a[0]])
    }

    /// Flushes subnormal lanes to signed zero without changing normal/special bit patterns.
    #[inline(always)]
    fn flush_subnormal(self) -> Self {
        let a = self.to_array();
        Self::from_array([
            flush_subnormal_f32_bits(a[0]),
            flush_subnormal_f32_bits(a[1]),
            flush_subnormal_f32_bits(a[2]),
            flush_subnormal_f32_bits(a[3]),
        ])
    }

    /// Scrubs non-finite lanes (`NaN`/`±Inf`) and subnormals/signed-zero (`-0.0`) to `+0.0`.
    #[inline(always)]
    fn flush_recursive_state(self) -> Self {
        let a = self.to_array();
        Self::from_array([
            canonicalize_zero_f32_bits(a[0]),
            canonicalize_zero_f32_bits(a[1]),
            canonicalize_zero_f32_bits(a[2]),
            canonicalize_zero_f32_bits(a[3]),
        ])
    }

    /// Horizontal pairwise sum `(a[0] + a[1]) + (a[2] + a[3])` for `0-ULP` cross-ISA tree parity.
    fn horizontal_sum(self) -> f32;

    /// Simultaneously reduces two 4-lane vectors into `(self.horizontal_sum(), rhs.horizontal_sum())`.
    #[inline(always)]
    fn horizontal_sum_pair(self, rhs: Self) -> (f32, f32) {
        (self.horizontal_sum(), rhs.horizontal_sum())
    }

    /// 4-lane dot product (`(self * rhs).horizontal_sum()`).
    #[inline(always)]
    fn dot(self, rhs: Self) -> f32 {
        self.mul(rhs).horizontal_sum()
    }

    /// IEEE-754 integer-sub reciprocal seed (`IEEE754_F32_RCP_SEED - bits(self)`).
    #[inline(always)]
    fn rcp_pos_seed_bits(self) -> Self {
        let a = self.to_array();
        Self::from_array([
            f32::from_bits(IEEE754_F32_RCP_SEED.wrapping_sub(a[0].to_bits())),
            f32::from_bits(IEEE754_F32_RCP_SEED.wrapping_sub(a[1].to_bits())),
            f32::from_bits(IEEE754_F32_RCP_SEED.wrapping_sub(a[2].to_bits())),
            f32::from_bits(IEEE754_F32_RCP_SEED.wrapping_sub(a[3].to_bits())),
        ])
    }

    /// IEEE-754 integer-sub inverse-sqrt seed (`IEEE754_F32_RSQRT_SEED - (bits(self) >> 1)`).
    #[inline(always)]
    fn rsqrt_pos_seed_bits(self) -> Self {
        let a = self.to_array();
        Self::from_array([
            f32::from_bits(IEEE754_F32_RSQRT_SEED.wrapping_sub(a[0].to_bits() >> 1)),
            f32::from_bits(IEEE754_F32_RSQRT_SEED.wrapping_sub(a[1].to_bits() >> 1)),
            f32::from_bits(IEEE754_F32_RSQRT_SEED.wrapping_sub(a[2].to_bits() >> 1)),
            f32::from_bits(IEEE754_F32_RSQRT_SEED.wrapping_sub(a[3].to_bits() >> 1)),
        ])
    }

    /// Converts `k + 12_582_912.0` biased integer bits into exact `2^k` (`k in [-126, 127]`).
    #[inline(always)]
    fn pow2_from_biased_int_bits(self) -> Self {
        let a = self.to_array();
        Self::from_array([
            f32::from_bits(
                a[0].to_bits().wrapping_add(IEEE754_F32_EXP_BIAS) << IEEE754_F32_MANTISSA_BITS,
            ),
            f32::from_bits(
                a[1].to_bits().wrapping_add(IEEE754_F32_EXP_BIAS) << IEEE754_F32_MANTISSA_BITS,
            ),
            f32::from_bits(
                a[2].to_bits().wrapping_add(IEEE754_F32_EXP_BIAS) << IEEE754_F32_MANTISSA_BITS,
            ),
            f32::from_bits(
                a[3].to_bits().wrapping_add(IEEE754_F32_EXP_BIAS) << IEEE754_F32_MANTISSA_BITS,
            ),
        ])
    }

    /// Fast positive reciprocal `1.0 / self` (`self >= 1.0`) via Chebyshev seed + 2 FMA/FMS NR steps.
    #[inline(always)]
    fn rcp_ge1_nr2(self) -> Self {
        let one = Self::splat(1.0);
        let y0 = self.rcp_pos_seed_bits();
        let err0 = one.fms(self, y0);
        let y1 = y0.fma(y0, err0);
        let err1 = one.fms(self, y1);
        y1.fma(y1, err1)
    }

    /// Accurate positive reciprocal `1.0 / self` (`self >= 1.0`) via Chebyshev seed + 3 FMA/FMS NR steps (`< 1 ULP`).
    #[inline(always)]
    fn rcp_ge1_nr3(self) -> Self {
        let one = Self::splat(1.0);
        let y0 = self.rcp_pos_seed_bits();
        let y1 = y0.fma(y0, one.fms(self, y0));
        let y2 = y1.fma(y1, one.fms(self, y1));
        y2.fma(y2, one.fms(self, y2))
    }

    /// Clamped positive reciprocal `1.0 / max(self, 1.0e-6)` via seed + 2 FMA/FMS NR steps.
    #[inline(always)]
    fn rcp_pos_nr2(self) -> Self {
        let d_safe = self.max(Self::splat(1.0e-6));
        let one = Self::splat(1.0);
        let y0 = d_safe.rcp_pos_seed_bits();
        let y1 = y0.fma(y0, one.fms(d_safe, y0));
        y1.fma(y1, one.fms(d_safe, y1))
    }

    /// Evaluates four independent `rcp_pos_nr2` vectors simultaneously across SIMD pipes.
    #[inline(always)]
    fn rcp_pos_quad_nr2(d: [Self; 4]) -> [Self; 4] {
        let eps = Self::splat(1.0e-6);
        let one = Self::splat(1.0);
        let d0 = d[0].max(eps);
        let d1 = d[1].max(eps);
        let d2 = d[2].max(eps);
        let d3 = d[3].max(eps);
        let mut y0 = d0.rcp_pos_seed_bits();
        let mut y1 = d1.rcp_pos_seed_bits();
        let mut y2 = d2.rcp_pos_seed_bits();
        let mut y3 = d3.rcp_pos_seed_bits();
        y0 = y0.fma(y0, one.fms(d0, y0));
        y1 = y1.fma(y1, one.fms(d1, y1));
        y2 = y2.fma(y2, one.fms(d2, y2));
        y3 = y3.fma(y3, one.fms(d3, y3));
        [
            y0.fma(y0, one.fms(d0, y0)),
            y1.fma(y1, one.fms(d1, y1)),
            y2.fma(y2, one.fms(d2, y2)),
            y3.fma(y3, one.fms(d3, y3)),
        ]
    }

    /// Clamped positive reciprocal `1.0 / max(self, 1.0e-6)` via seed + 3 FMA/FMS NR steps (`< 1 ULP`).
    #[inline(always)]
    fn rcp_pos_nr3(self) -> Self {
        let d_safe = self.max(Self::splat(1.0e-6));
        let one = Self::splat(1.0);
        let y0 = d_safe.rcp_pos_seed_bits();
        let y1 = y0.fma(y0, one.fms(d_safe, y0));
        let y2 = y1.fma(y1, one.fms(d_safe, y1));
        y2.fma(y2, one.fms(d_safe, y2))
    }

    /// Clamped inverse square root `1.0 / sqrt(max(self, 1.0e-12))` via seed + 2 NR steps.
    #[inline(always)]
    fn rsqrt_pos_nr2(self) -> Self {
        let d_safe = self.max(Self::splat(1.0e-12));
        let half_d = d_safe.mul(Self::splat(0.5));
        let three_halves = Self::splat(1.5);
        let mut y = d_safe.rsqrt_pos_seed_bits();
        y = y.mul(three_halves.fms(half_d, y.mul(y)));
        y.mul(three_halves.fms(half_d, y.mul(y)))
    }

    /// Evaluates `(rsqrt_pos_nr2(a), rsqrt_pos_nr2(b))` for dual-stream interleaving.
    #[inline(always)]
    fn rsqrt_pos_pair_nr2(a: Self, b: Self) -> (Self, Self) {
        let eps = Self::splat(1.0e-12);
        let half = Self::splat(0.5);
        let three_halves = Self::splat(1.5);
        let da = a.max(eps);
        let db = b.max(eps);
        let ha = da.mul(half);
        let hb = db.mul(half);
        let mut ya = da.rsqrt_pos_seed_bits();
        let mut yb = db.rsqrt_pos_seed_bits();
        ya = ya.mul(three_halves.fms(ha, ya.mul(ya)));
        yb = yb.mul(three_halves.fms(hb, yb.mul(yb)));
        (
            ya.mul(three_halves.fms(ha, ya.mul(ya))),
            yb.mul(three_halves.fms(hb, yb.mul(yb))),
        )
    }

    /// Clamped inverse square root `1.0 / sqrt(max(self, 1.0e-12))` via seed + 3 NR steps.
    #[inline(always)]
    fn rsqrt_pos_nr3(self) -> Self {
        let d_safe = self.max(Self::splat(1.0e-12));
        let half_d = d_safe.mul(Self::splat(0.5));
        let three_halves = Self::splat(1.5);
        let mut y = d_safe.rsqrt_pos_seed_bits();
        y = y.mul(three_halves.fms(half_d, y.mul(y)));
        y = y.mul(three_halves.fms(half_d, y.mul(y)));
        y.mul(three_halves.fms(half_d, y.mul(y)))
    }

    /// Evaluates `2^x` for an already clamped input `x` via biased-integer splitting and
    /// degree-5 minimax Horner polynomial (`ref[dsp.op-n.polyadaa.midpoint]`).
    #[inline(always)]
    fn exp2_from_clamped(self) -> Self {
        let magic = Self::splat(BIASED_INT_MAGIC_F32);
        let k_biased = self.add(magic);
        let k = k_biased.sub(magic);
        let f = self.sub(k);
        let pow2_k = k_biased.pow2_from_biased_int_bits();
        let poly = Self::splat(EXP2_C4).fma(Self::splat(EXP2_C5), f);
        let poly = Self::splat(EXP2_C3).fma(poly, f);
        let poly = Self::splat(EXP2_C2).fma(poly, f);
        let poly = Self::splat(core::f32::consts::LN_2).fma(poly, f);
        let poly = Self::splat(1.0).fma(poly, f);
        pow2_k.mul(poly)
    }

    /// Fast base-2 exponential `2^clamp(self, -5.0, 5.0)` (`< 2.5e-7`, `ref[dsp.op-n.polyadaa.midpoint]`).
    #[inline(always)]
    fn exp2_clamped5(self) -> Self {
        self.clamp(Self::splat(-5.0), Self::splat(5.0))
            .exp2_from_clamped()
    }

    /// Wide-range base-2 exponential `2^clamp(self, -16.0, 16.0)` (`ref[dsp.op-n.bitcrusher.quantizer]`).
    #[inline(always)]
    fn exp2_clamped16(self) -> Self {
        self.clamp(Self::splat(-16.0), Self::splat(16.0))
            .exp2_from_clamped()
    }

    /// Constrained degree-4 minimax IEEE-754 `log2` across 4 lanes (`0-ULP` parity with
    /// [`fast_log2_f32`]; overridden by hardware SIMD backends; `ref[dsp.op-n.polyadaa.midpoint]`).
    #[inline(always)]
    fn fast_log2(self) -> Self {
        let lanes = self.to_array();
        Self::from_array([
            fast_log2_f32(lanes[0]),
            fast_log2_f32(lanes[1]),
            fast_log2_f32(lanes[2]),
            fast_log2_f32(lanes[3]),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[derive(Copy, Clone, Debug, PartialEq)]
    struct DefaultTraitVec4([f32; 4]);

    impl KernelVec4 for DefaultTraitVec4 {
        fn splat(val: f32) -> Self {
            Self([val; 4])
        }
        fn load(src: &[f32; 4]) -> Self {
            Self(*src)
        }
        fn store(self, dst: &mut [f32; 4]) {
            *dst = self.0;
        }
        fn add(self, rhs: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
        }
        fn sub(self, rhs: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
        }
        fn mul(self, rhs: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i] * rhs.0[i]))
        }
        fn fma(self, a: Self, b: Self) -> Self {
            self.add(a.mul(b))
        }
        fn fms(self, a: Self, b: Self) -> Self {
            self.sub(a.mul(b))
        }
        fn max(self, rhs: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i].max(rhs.0[i])))
        }
        fn min(self, rhs: Self) -> Self {
            Self(core::array::from_fn(|i| self.0[i].min(rhs.0[i])))
        }
        fn abs(self) -> Self {
            Self(self.0.map(f32::abs))
        }
        fn horizontal_sum(self) -> f32 {
            (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
        }
    }

    #[test]
    fn test_scrub_flush_const_bounds_and_default_trait_vec4() {
        let sub_bits = [
            0x0000_0000_u32,
            0x8000_0000,
            0x0000_0001,
            0x807F_FFFF,
            0x0080_0000,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_0000,
            0xFF80_0001,
        ];
        let flush_expected = [
            0x0000_0000_u32,
            0x8000_0000,
            0x0000_0000,
            0x8000_0000,
            0x0080_0000,
            0x7F80_0000,
            0xFF80_0000,
            0x7FC0_0000,
            0xFF80_0001,
        ];
        let scrub_expected = [
            0x0000_0000_u32,
            0x8000_0000,
            0x0000_0000,
            0x8000_0000,
            0x0080_0000,
            0x0000_0000,
            0x0000_0000,
            0x0000_0000,
            0x0000_0000,
        ];
        for (i, &b) in sub_bits.iter().enumerate() {
            let f = f32::from_bits(b);
            assert_eq!(flush_subnormal_f32_bits(f).to_bits(), flush_expected[i]);
            assert_eq!(scrub_and_flush_f32_bits(f).to_bits(), scrub_expected[i]);
        }

        assert!(
            const_abs_f32(const_exp2_poly_f32(-0.5) - core::f32::consts::FRAC_1_SQRT_2) < 2.5e-7
        );
        assert_eq!(const_exp2_poly_f32(0.0), 1.0);
        assert!(const_abs_f32(const_exp2_poly_f32(0.5) - core::f32::consts::SQRT_2) < 2.5e-7);
        assert!(const_abs_f32(const_rcp_nr2_f32(3.0) * 3.0 - 1.0) < 1.0e-5);
        assert!(const_abs_f32(const_rcp_nr3_f32(3.0) * 3.0 - 1.0) < 1.0e-6);
        assert!(
            const_abs_f32(const_rsqrt_nr2_f32(2.0) - core::f32::consts::FRAC_1_SQRT_2) < 2.5e-3
        );
        assert!(
            const_abs_f32(const_rsqrt_nr3_f32(2.0) - core::f32::consts::FRAC_1_SQRT_2) < 1.0e-6
        );

        let dv = DefaultTraitVec4::from_array([1.0, -2.0, 3.0, -4.0]);
        assert_eq!(DefaultTraitVec4::zero().to_array(), [0.0; 4]);
        assert_eq!(
            DefaultTraitVec4::splat_pair(1.5, -2.5).to_array(),
            [1.5, -2.5, 1.5, -2.5]
        );
        assert_eq!(
            dv.clamp(DefaultTraitVec4::splat(-2.5), DefaultTraitVec4::splat(2.0))
                .to_array(),
            [1.0, -2.0, 2.0, -2.5]
        );
        assert_eq!(dv.neg().to_array(), [-1.0, 2.0, -3.0, 4.0]);
        assert_eq!(dv.pair_swap_neg().to_array(), [2.0, 1.0, 4.0, 3.0]);
        assert_eq!(dv.dot(dv), 30.0);
        assert_eq!(dv.horizontal_sum_pair(dv), (-2.0, -2.0));
        assert_eq!(
            dv.mul_lane::<2>(DefaultTraitVec4::splat(2.0)).to_array(),
            [2.0, -4.0, 6.0, -8.0]
        );
        assert_eq!(
            dv.fma_lane::<1>(DefaultTraitVec4::splat(10.0), dv)
                .to_array(),
            [-19.0, -22.0, -17.0, -24.0]
        );
        assert_eq!(
            DefaultTraitVec4::select_le(
                dv,
                DefaultTraitVec4::zero(),
                DefaultTraitVec4::splat(1.0),
                DefaultTraitVec4::splat(-1.0)
            )
            .to_array(),
            [-1.0, 1.0, -1.0, 1.0]
        );
        assert!(dv.all_le(dv));
        assert!(!dv.all_le(DefaultTraitVec4::from_array([1.0, -2.5, 3.0, -4.0])));
        assert!(!DefaultTraitVec4::from_array([1.0, f32::NAN, 3.0, -4.0]).all_le(dv));

        let dirty = DefaultTraitVec4::from_array([
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::NAN,
            f32::INFINITY,
        ]);
        assert_eq!(
            dirty.flush_subnormal().to_array().map(f32::to_bits),
            [0, 0x8000_0000, f32::NAN.to_bits(), f32::INFINITY.to_bits()]
        );
        assert_eq!(
            dirty.flush_recursive_state().to_array().map(f32::to_bits),
            [0, 0, 0, 0]
        );
        assert_eq!(
            DefaultTraitVec4::from_array([-0.0, f32::from_bits(0x807F_FFFF), -1.25, 2.5])
                .flush_recursive_state()
                .to_array()
                .map(f32::to_bits),
            [0, 0, (-1.25_f32).to_bits(), 2.5_f32.to_bits()]
        );
        assert_eq!(canonicalize_zero_f32_bits(-0.0).to_bits(), 0);
        assert_eq!(canonicalize_zero_f32_bits(0.0).to_bits(), 0);
        assert_eq!(
            canonicalize_zero_f32_bits(f32::from_bits(0x8000_0001)).to_bits(),
            0
        );
        assert_eq!(canonicalize_zero_f32_bits(f32::from_bits(1)).to_bits(), 0);
        assert_eq!(canonicalize_zero_f32_bits(f32::NAN).to_bits(), 0);
        assert_eq!(canonicalize_zero_f32_bits(f32::INFINITY).to_bits(), 0);
        assert_eq!(canonicalize_zero_f32_bits(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(
            canonicalize_zero_f32_bits(-1.5).to_bits(),
            (-1.5_f32).to_bits()
        );

        let quad = DefaultTraitVec4::rcp_pos_quad_nr2([
            DefaultTraitVec4::splat(1.0),
            DefaultTraitVec4::splat(2.0),
            DefaultTraitVec4::splat(4.0),
            DefaultTraitVec4::splat(8.0),
        ]);
        assert!((quad[2].0[0] - 0.25).abs() < 1.0e-5);
        let (ra, rb) = DefaultTraitVec4::rsqrt_pos_pair_nr2(
            DefaultTraitVec4::splat(4.0),
            DefaultTraitVec4::splat(9.0),
        );
        assert!((ra.0[0] - 0.5).abs() < 2.5e-3);
        assert!((rb.0[0] - 1.0 / 3.0).abs() < 2.5e-3);
        assert_eq!(
            DefaultTraitVec4::from_array([-5.0, -1.0, 0.0, 5.0].map(|k| k + BIASED_INT_MAGIC_F32))
                .pow2_from_biased_int_bits()
                .to_array(),
            [0.03125, 0.5, 1.0, 32.0]
        );
        assert_eq!(
            dv.exp2_clamped5().to_array(),
            GpuVec4::from_array(dv.0).exp2_clamped5().to_array()
        );
        let nan_in = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -0.0];
        assert_eq!(
            DefaultTraitVec4::from_array(nan_in)
                .exp2_clamped5()
                .to_array()
                .map(f32::to_bits),
            GpuVec4::from_array(nan_in)
                .exp2_clamped5()
                .to_array()
                .map(f32::to_bits)
        );
        assert_eq!(
            GpuVec4::from_array(nan_in).exp2_clamped5().to_array(),
            [0.03125, 0.03125, 32.0, 1.0]
        );
    }

    proptest! {
        #[test]
        fn prop_default_trait_vec4_matches_gpu_vec4(
            xs in prop::array::uniform4(1.0e-5_f32..1.0e5_f32),
            exps in prop::array::uniform4(-8.0_f32..8.0_f32),
            rhs in prop::array::uniform4(-10.0_f32..10.0_f32),
        ) {
            let dv = DefaultTraitVec4::from_array(xs);
            let gv = GpuVec4::from_array(xs);
            prop_assert_eq!(dv.rcp_pos_nr2().to_array(), gv.rcp_pos_nr2().to_array());
            prop_assert_eq!(dv.rcp_pos_nr3().to_array(), gv.rcp_pos_nr3().to_array());
            prop_assert_eq!(
                dv.add(DefaultTraitVec4::splat(1.0)).rcp_ge1_nr2().to_array(),
                gv.add(GpuVec4::splat(1.0)).rcp_ge1_nr2().to_array()
            );
            prop_assert_eq!(
                dv.add(DefaultTraitVec4::splat(1.0)).rcp_ge1_nr3().to_array(),
                gv.add(GpuVec4::splat(1.0)).rcp_ge1_nr3().to_array()
            );
            prop_assert_eq!(dv.rsqrt_pos_nr2().to_array(), gv.rsqrt_pos_nr2().to_array());
            prop_assert_eq!(dv.rsqrt_pos_nr3().to_array(), gv.rsqrt_pos_nr3().to_array());

            let ed = DefaultTraitVec4::from_array(exps).exp2_clamped5().to_array();
            let eg = GpuVec4::from_array(exps).exp2_clamped5().to_array();
            prop_assert_eq!(ed, eg);
            prop_assert_eq!(
                DefaultTraitVec4::from_array(exps).all_le(DefaultTraitVec4::from_array(rhs)),
                GpuVec4::from_array(exps).all_le(GpuVec4::from_array(rhs))
            );
            prop_assert_eq!(
                DefaultTraitVec4::from_array(exps).rotate_left_1().to_array(),
                GpuVec4::from_array(exps).rotate_left_1().to_array()
            );
            prop_assert_eq!(
                DefaultTraitVec4::from_array(exps).odd_pair_swap_neg().to_array(),
                GpuVec4::from_array(exps).odd_pair_swap_neg().to_array()
            );
        }
    }
}
