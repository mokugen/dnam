//! `SONA v5.0` cache-locked `4`-tier L1D hot prefix/delta layouts (`4,032 / 6,528 / 11,520 /
//! 20,480 B`, `align(64)`) and highest-`Q` active strip `L_0..L_5` `DNPR` `modal_poles_q8[16]`
//! exporter (`ADR-0030`, `ref[arch.tiers.state-ram]`, `ref[dsp.op-m.kautz.tier-allocation]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    MAX_LTV_TPT_K_BASE, PhasorQ32Bank4, SONA_V5_HOT_L1D_BYTES, SONA_V5_HOT_L1D_CEILINGS,
    SONA_V5_L2_READOUT_OFFSET, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
    SONA_V5_LANES_PER_CHANNEL, SONA_V5_MAX_STRIPS, SONA_V5_STAGES_L, Sharpener3Stereo,
    prewarp_tan_pi_f_over_fs_f32, scalar_rcp_ge1_nr3_f32, scalar_rsqrt_pos_nr3_f32,
};

use crate::graph::d0_front::D0FrontHot;
use crate::graph::oversample::CoreOversamplerLiveHotV5;
use crate::graph::pooled_bus::{PooledBusPHot, PooledBusQHot};
use crate::graph::t_reflections::TransportReflBank16Hot;
use crate::graph::transport::TransportQuadHotCompact;
use crate::graph::transport::ring::TRANSPORT_INLINE_QUAD0_CAP;
use crate::math::{clamp_finite_f32, exp2_signed_oct_f32, f32_to_fp16, fp16_to_f32, rcp_nr6_f64};
use crate::types::Tier;

use super::strip_hot::{AtomicStripParamsHot, AtomicStripStateHot, StripColdMeta};

/// Maximum number of `1x` `T` `TransportReflBank16Hot` (`16`-tap) reflection banks (`4` = `64` taps).
pub const MAX_T_REFL_BANKS: usize = 4;

/// Maximum number of active strip `L` (`TPT-SVF`) biquads per channel across `Ultra` (`8 * 6 * 4 = 192`).
pub const MAX_STRIP_MODAL_BIQUADS: usize =
    SONA_V5_MAX_STRIPS * SONA_V5_STAGES_L * SONA_V5_LANES_PER_CHANNEL;

/// Exact `Tier::Lite` hot L1D prefix footprint (`4,032 B == 63 CL <= 4,608 B`).
pub const SONA_V5_LITE_HOT_BYTES: usize = SONA_V5_HOT_L1D_BYTES[0];
/// Exact `Tier::Full` hot L1D delta footprint (`2,496 B == 39 CL`; cumulative `6,528 B <= 8,192 B`).
pub const SONA_V5_FULL_HOT_DELTA_BYTES: usize = SONA_V5_HOT_L1D_BYTES[1] - SONA_V5_HOT_L1D_BYTES[0];
/// Exact `Tier::Pro` hot L1D delta footprint (`4,992 B == 78 CL`; cumulative `11,520 B <= 16,384 B`).
pub const SONA_V5_PRO_HOT_DELTA_BYTES: usize = SONA_V5_HOT_L1D_BYTES[2] - SONA_V5_HOT_L1D_BYTES[1];
/// Exact `Tier::Ultra` hot L1D delta footprint (`8,960 B == 140 CL`; cumulative `20,480 B <= 32,768 B`).
pub const SONA_V5_ULTRA_HOT_DELTA_BYTES: usize =
    SONA_V5_HOT_L1D_BYTES[3] - SONA_V5_HOT_L1D_BYTES[2];

const LOG2_20_HZ_F32: f32 = 1.0 + core::f32::consts::LOG2_10;
const LOG2_20000_HZ_F32: f32 = 1.0 + 4.0 * core::f32::consts::LOG2_10;
const INV_LOG2_1000_F32: f32 = 1.0 / (LOG2_20000_HZ_F32 - LOG2_20_HZ_F32);

const _: () = assert!(SONA_V5_LITE_HOT_BYTES == 4_032);
const _: () = assert!(SONA_V5_FULL_HOT_DELTA_BYTES == 2_496);
const _: () = assert!(SONA_V5_PRO_HOT_DELTA_BYTES == 4_992);
const _: () = assert!(SONA_V5_ULTRA_HOT_DELTA_BYTES == 8_960);
const _: () = assert!(SONA_V5_LITE_HOT_BYTES <= SONA_V5_HOT_L1D_CEILINGS[0]);
const _: () =
    assert!(SONA_V5_LITE_HOT_BYTES + SONA_V5_FULL_HOT_DELTA_BYTES <= SONA_V5_HOT_L1D_CEILINGS[1]);
const _: () = assert!(
    SONA_V5_LITE_HOT_BYTES + SONA_V5_FULL_HOT_DELTA_BYTES + SONA_V5_PRO_HOT_DELTA_BYTES
        <= SONA_V5_HOT_L1D_CEILINGS[2]
);
const _: () = assert!(
    SONA_V5_LITE_HOT_BYTES
        + SONA_V5_FULL_HOT_DELTA_BYTES
        + SONA_V5_PRO_HOT_DELTA_BYTES
        + SONA_V5_ULTRA_HOT_DELTA_BYTES
        <= SONA_V5_HOT_L1D_CEILINGS[3]
);

/// Contiguous `4,032 B` (`63 CL <= 4,608 B`, `align(64)`) L1D hot prefix holding every
/// `Tier::Lite` audio state and parameter (`ref[arch.tiers.state-ram]`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaLiteHotPrefixV5 {
    /// Strip 0 recursive state (`784 B`, off `0..784`).
    pub strip0_state: AtomicStripStateHot,
    /// Strip 0 compact hot parameters (`1,264 B`, off `784..2,048`).
    pub strip0_params: AtomicStripParamsHot,
    /// `Lite` `16`-tap continuous-lag damped `1x` `T` reflection bank (`160 B`, off `2,048..2,208`).
    pub t_refl_lite: TransportReflBank16Hot,
    /// `Lite` `4`-line unified `1x` `T` transport quad (`216 B`, `align(8)`, off `2,208..2,424`).
    pub transport_quad0: TransportQuadHotCompact,
    /// Inline Quad 0 `fp16[4]` delay ring (`512 B`, off `2,424..2,936`).
    pub transport0_ring: [[u16; 4]; TRANSPORT_INLINE_QUAD0_CAP],
    /// `Live 2x` `HB31_LIVE` up / `DECIM47_LIVE` down `2Ch` oversampler (`488 B`, off `2,936..3,424`).
    pub live_os: CoreOversamplerLiveHotV5,
    /// Pooled Atom `P` (`H1` + `T1` DC + `T1+`, `328 B`, off `3,424..3,752`).
    pub pooled_p: PooledBusPHot,
    /// Front `1x` `D_0` sensory detector & VCA (`48 B`, off `3,752..3,800`).
    pub d0_front: D0FrontHot,
    /// Pooled Atom `Q` (`OpNPreV4HotState`, `36 B`, off `3,800..3,836`).
    pub pooled_q: PooledBusQHot,
    /// `4x Q0.32` quadrature phasor bank (`32 B`, off `3,836..3,868`).
    pub phasors: PhasorQ32Bank4,
    /// `352.8..384 kHz` `1x` post-core `3`-tap sinc sharpener (`16 B`, off `3,868..3,884`).
    pub sharpener_1x: Sharpener3Stereo,
    /// Direct dry bypass gains `G_di[L, R]` (`8 B`, off `3,884..3,892`).
    pub g_di_lr: [f32; 2],
    /// Deterministic host sample counter (`4 B`, off `3,892..3,896`).
    pub sample_tick: u32,
    /// `3 x 4` pooled `P` carrier basis weights (`24 B` `fp16`, off `3,896..3,920`).
    pub carrier_basis_w_fp16: [[u16; 4]; 3],
    /// Stereo carrier phase offset cosines (`8 B` `fp16`, off `3,920..3,928`).
    pub phasor_st_cos_fp16: [u16; 4],
    /// Stereo carrier phase offset sines (`8 B` `fp16`, off `3,928..3,936`).
    pub phasor_st_sin_fp16: [u16; 4],
    /// `Lite` Quad 0 `opt_to_lr` `v_T` crossbar taps (`16 B` `fp16`, off `3,936..3,952`).
    pub opt_to_lr_lite_fp16: [[u16; 2]; 4],
    /// Pooled `P` carrier output gain (`2 B` `fp16`, off `3,952..3,954`).
    pub op_p_gain_fp16: u16,
    /// Pooled `T` `v_T` crossbar tap gain (`2 B` `fp16`, off `3,954..3,956`).
    pub op_t_gain_fp16: u16,
    /// Modulated `1x` `T` reflection output gain multiplier (`slot 22`, `2 B` `fp16`, off `3,956..3,958`).
    pub t_refl_gain_eff_fp16: u16,
    /// Direct `1x` `u_in -> TransportQuad` injection weight (`2 B` `fp16`, off `3,958..3,960`).
    pub quad_uin_send_fp16: u16,
    /// `slot 31 L/R` stereo differential AM linear gains (`4 B` `fp16`, off `3,960..3,964`).
    pub slot31_lr_gain_fp16: [u16; 2],
    /// Pre-core `1x` `Q` blend mix (`2 B` `fp16`, off `3,964..3,966`).
    pub q_pre_mix_fp16: u16,
    /// Post-sum `1x` `Q` blend mix (`2 B` `fp16`, off `3,966..3,968`).
    pub q_post_mix_fp16: u16,
    /// Active runtime tier (`1 B`, off `3,968..3,969`).
    pub tier: Tier,
    /// Active runtime flags (`FLAG_*`, `1 B`, off `3,969..3,970`).
    pub flags: u8,
    /// Cold-hydrated host sample-rate bracket (`0..=5`, `os_rate_bracket_from_sr_hz`, `1 B`, off `3,970..3,971`).
    pub os_rate_idx: u8,
    /// Bitmask of tiers `t in 0..4` that actively upsample `v_T[t]` (`0` => `0` cycles upsampling `v_T`).
    pub vt_tier_active_mask: u8,
    /// Bitmask of `TransportQuad`s `q in 0..4` exporting `v_T` taps (fed by tier-causal `y_strips_<=q`).
    pub quad_vt_causal_mask: u8,
    /// Explicit zero padding aligning `SonaLiteHotPrefixV5` to `4,032 B` (`63 CL`, off `3,973..4,032`).
    pub _pad_tail: [u8; 59],
}

impl SonaLiteHotPrefixV5 {
    /// Zero-initialized `Tier::Lite` hot prefix (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        let one = f32_to_fp16(1.0);
        Self {
            strip0_state: AtomicStripStateHot::zero(),
            strip0_params: AtomicStripParamsHot::identity_silent(),
            t_refl_lite: TransportReflBank16Hot::zero(),
            transport_quad0: TransportQuadHotCompact::default(),
            transport0_ring: [[0; 4]; TRANSPORT_INLINE_QUAD0_CAP],
            live_os: CoreOversamplerLiveHotV5::new(),
            pooled_p: PooledBusPHot::new_48k(),
            d0_front: D0FrontHot::idle(),
            pooled_q: PooledBusQHot::zero(),
            phasors: PhasorQ32Bank4::new([0; 4], [0; 4]),
            sharpener_1x: Sharpener3Stereo::new(),
            g_di_lr: [0.0; 2],
            sample_tick: 0,
            carrier_basis_w_fp16: [[0; 4]; 3],
            phasor_st_cos_fp16: [one; 4],
            phasor_st_sin_fp16: [0; 4],
            opt_to_lr_lite_fp16: [[0; 2]; 4],
            op_p_gain_fp16: 0,
            op_t_gain_fp16: 0,
            t_refl_gain_eff_fp16: one,
            quad_uin_send_fp16: 0,
            slot31_lr_gain_fp16: [one; 2],
            q_pre_mix_fp16: 0,
            q_post_mix_fp16: 0,
            tier: Tier::Lite,
            flags: 0,
            os_rate_idx: 1,
            vt_tier_active_mask: 0,
            quad_vt_causal_mask: 0,
            _pad_tail: [0; 59],
        }
    }
}

/// `Tier::Full` hot delta (`2,496 B == 39 CL`, cumulative `6,528 B <= 8,192 B`, `align(64)`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaFullHotDeltaV5 {
    pub strip1_state: AtomicStripStateHot,
    pub strip1_params: AtomicStripParamsHot,
    pub t_refl_full: TransportReflBank16Hot,
    pub transport_quad1: TransportQuadHotCompact,
    pub opt_to_lr_full_fp16: [[u16; 2]; 4],
    pub _pad_tail: [u8; 56],
}

impl SonaFullHotDeltaV5 {
    /// Zero-initialized `Tier::Full` hot delta (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            strip1_state: AtomicStripStateHot::zero(),
            strip1_params: AtomicStripParamsHot::identity_silent(),
            t_refl_full: TransportReflBank16Hot::zero(),
            transport_quad1: TransportQuadHotCompact::default(),
            opt_to_lr_full_fp16: [[0; 2]; 4],
            _pad_tail: [0; 56],
        }
    }
}

/// `Tier::Pro` hot delta (`4,992 B == 78 CL`, cumulative `11,520 B <= 16,384 B`, `align(64)`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaProHotDeltaV5 {
    pub strips_pro_state: [AtomicStripStateHot; 2],
    pub strips_pro_params: [AtomicStripParamsHot; 2],
    pub t_refl_pro: TransportReflBank16Hot,
    pub transport_quad2: TransportQuadHotCompact,
    pub opt_to_lr_pro_fp16: [[u16; 2]; 4],
    pub _pad_tail: [u8; 504],
}

impl SonaProHotDeltaV5 {
    /// Zero-initialized `Tier::Pro` hot delta (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            strips_pro_state: [AtomicStripStateHot::zero(); 2],
            strips_pro_params: [AtomicStripParamsHot::identity_silent(); 2],
            t_refl_pro: TransportReflBank16Hot::zero(),
            transport_quad2: TransportQuadHotCompact::default(),
            opt_to_lr_pro_fp16: [[0; 2]; 4],
            _pad_tail: [0; 504],
        }
    }
}

/// `Tier::Ultra` hot delta (`8,960 B == 140 CL`, cumulative `20,480 B <= 32,768 B`, `align(64)`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaUltraHotDeltaV5 {
    pub strips_ultra_state: [AtomicStripStateHot; 4],
    pub strips_ultra_params: [AtomicStripParamsHot; 4],
    pub t_refl_ultra: TransportReflBank16Hot,
    pub transport_quad3: TransportQuadHotCompact,
    pub opt_to_lr_ultra_fp16: [[u16; 2]; 4],
    pub _pad_tail: [u8; 376],
}

impl SonaUltraHotDeltaV5 {
    /// Zero-initialized `Tier::Ultra` hot delta (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            strips_ultra_state: [AtomicStripStateHot::zero(); 4],
            strips_ultra_params: [AtomicStripParamsHot::identity_silent(); 4],
            t_refl_ultra: TransportReflBank16Hot::zero(),
            transport_quad3: TransportQuadHotCompact::default(),
            opt_to_lr_ultra_fp16: [[0; 2]; 4],
            _pad_tail: [0; 376],
        }
    }
}

const _: () = assert!(size_of::<SonaLiteHotPrefixV5>() == SONA_V5_LITE_HOT_BYTES);
const _: () = assert!(size_of::<SonaFullHotDeltaV5>() == SONA_V5_FULL_HOT_DELTA_BYTES);
const _: () = assert!(size_of::<SonaProHotDeltaV5>() == SONA_V5_PRO_HOT_DELTA_BYTES);
const _: () = assert!(size_of::<SonaUltraHotDeltaV5>() == SONA_V5_ULTRA_HOT_DELTA_BYTES);
const _: () = assert!(align_of::<SonaLiteHotPrefixV5>() == 64);
const _: () = assert!(align_of::<SonaFullHotDeltaV5>() == 64);
const _: () = assert!(align_of::<SonaProHotDeltaV5>() == 64);
const _: () = assert!(align_of::<SonaUltraHotDeltaV5>() == 64);

#[inline]
fn stage_lane_activity_weight(
    hot_w_ro: &[[f32; 28]; 2],
    hot_l_tone: &[[[u16; 4]; 3]; 5],
    stage: usize,
    lane: usize,
) -> f32 {
    match stage {
        2 => {
            let lp = SONA_V5_L2_READOUT_OFFSET + lane;
            let bp = SONA_V5_L2_READOUT_OFFSET + 4 + lane;
            let ro = hot_w_ro[0][lp].abs()
                + hot_w_ro[1][lp].abs()
                + hot_w_ro[0][bp].abs()
                + hot_w_ro[1][bp].abs();
            let tone = fp16_to_f32(hot_l_tone[2][0][lane]).abs()
                + fp16_to_f32(hot_l_tone[2][1][lane]).abs()
                + fp16_to_f32(hot_l_tone[2][2][lane]).abs();
            ro + 0.1 * tone
        }
        4 => {
            let lp = SONA_V5_L4_READOUT_OFFSET + lane;
            let bp = SONA_V5_L4_READOUT_OFFSET + 4 + lane;
            let ro = hot_w_ro[0][lp].abs()
                + hot_w_ro[1][lp].abs()
                + hot_w_ro[0][bp].abs()
                + hot_w_ro[1][bp].abs();
            let tone = fp16_to_f32(hot_l_tone[4][0][lane]).abs()
                + fp16_to_f32(hot_l_tone[4][1][lane]).abs()
                + fp16_to_f32(hot_l_tone[4][2][lane]).abs();
            ro + 0.1 * tone
        }
        5 => {
            let lp = SONA_V5_L5_READOUT_OFFSET + lane;
            let bp = SONA_V5_L5_READOUT_OFFSET + 4 + lane;
            let hp = SONA_V5_L5_READOUT_OFFSET + 8 + lane;
            hot_w_ro[0][lp].abs()
                + hot_w_ro[1][lp].abs()
                + hot_w_ro[0][bp].abs()
                + hot_w_ro[1][bp].abs()
                + hot_w_ro[0][hp].abs()
                + hot_w_ro[1][hp].abs()
        }
        s => {
            0.1 * (fp16_to_f32(hot_l_tone[s][0][lane]).abs()
                + fp16_to_f32(hot_l_tone[s][1][lane]).abs()
                + fp16_to_f32(hot_l_tone[s][2][lane]).abs())
        }
    }
}

/// Exports Top-16 `(r_u8, f_u8)` quantized biquad poles directly from the highest-`Q` active
/// strip `L_0..L_5` stages across `0..active_strips` (`24..192` biquads/ch) for `DNPR` telemetry
/// (`r_u8 = round(clamp((r - 0.5)/0.5, 0, 1) * 255)`,
/// `f_u8 = round(clamp(ln(fc / 20) / ln(1000), 0, 1) * 255)`; `0 FDIV`, `0 FSQRT`, `!libm`,
/// `ref[dsp.op-m.kautz.tier-allocation]`, `ref[dsp.zoh.op-m-poles]`).
#[must_use]
pub fn compute_strip_modal_poles_q8(
    strip_metas: &[StripColdMeta; SONA_V5_MAX_STRIPS],
    strip_hots: &[&AtomicStripParamsHot; SONA_V5_MAX_STRIPS],
    active_strips: usize,
    stage_t: &[f32; 32],
    z_stage: &[f32; 16],
    f_s_core_hz: f64,
) -> [(u8, u8); 16] {
    let strips = active_strips.min(SONA_V5_MAX_STRIPS);
    let fs = if f_s_core_hz.is_finite() && f_s_core_hz >= 44_100.0 {
        f_s_core_hz
    } else {
        96_000.0
    };
    let inv_fs = rcp_nr6_f64(fs);
    let max_fc = (0.48 * fs) as f32;
    let t_svf_g = stage_t[0];
    let t_svf_k = stage_t[1];

    // Candidate tuple: `(is_active_u8, q_score, activity_weight, r_u8, f_u8)`.
    let mut candidates = [(0_u8, 0.0_f32, 0.0_f32, 0_u8, 0_u8); MAX_STRIP_MODAL_BIQUADS];
    let mut count = 0_usize;

    for s_idx in 0..strips {
        let cold = &strip_metas[s_idx];
        let hot = strip_hots[s_idx];
        let g_strip_abs = hot.g_strip.abs();
        let ingress_nonzero = hot.w_in_mid_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
            || hot.w_in_side_fp16.iter().any(|&w| (w & 0x7FFF) != 0)
            || hot.hwy_active != 0
            || hot.vt_active != 0;

        for stg in 0..SONA_V5_STAGES_L {
            let cell_base = if stg < 4 { stg * 4 } else { 12 };
            for lane in 0..SONA_V5_LANES_PER_CHANNEL {
                let z_val = z_stage[cell_base + lane];
                let g_oct = clamp_finite_f32(
                    t_svf_g + fp16_to_f32(cold.z_stage_l_g_fp16[stg][lane]) * z_val,
                    -4.0,
                    4.0,
                    0.0,
                );
                let log2_fc = (cold.base_l_log2_fc_hz[stg][lane] + g_oct)
                    .clamp(core::f32::consts::LOG2_10, 18.0);
                let fc_raw = if g_oct == 0.0 {
                    cold.base_l_fc_hz[stg][lane]
                } else {
                    cold.base_l_fc_hz[stg][lane] * exp2_signed_oct_f32(g_oct)
                };
                let fc = fc_raw.clamp(10.0, max_fc.max(10.0));
                let g = prewarp_tan_pi_f_over_fs_f32((f64::from(fc) * inv_fs) as f32);

                let k_delta = clamp_finite_f32(
                    t_svf_k + fp16_to_f32(cold.z_stage_l_k_fp16[stg][lane]) * z_val,
                    -0.8,
                    2.0,
                    0.0,
                );
                let k = (cold.base_l_k[stg][lane] + k_delta).clamp(0.01, MAX_LTV_TPT_K_BASE);

                let g2 = g * g;
                let kg = k * g;
                let num = (1.0 - kg + g2).max(0.0);
                let den = (1.0 + kg + g2).max(1.0);
                let ratio = (num * scalar_rcp_ge1_nr3_f32(den)).clamp(0.0, 1.0);
                let r = if ratio <= 0.0 {
                    0.0
                } else {
                    (ratio * scalar_rsqrt_pos_nr3_f32(ratio)).clamp(0.0, 1.0)
                };
                let r_norm = ((r - 0.5) * 2.0).clamp(0.0, 1.0);
                let r_u8 = (r_norm * 255.0 + 0.5).clamp(0.0, 255.0) as u8;

                let log2_clamped = log2_fc.clamp(LOG2_20_HZ_F32, LOG2_20000_HZ_F32);
                let f_norm = ((log2_clamped - LOG2_20_HZ_F32) * INV_LOG2_1000_F32).clamp(0.0, 1.0);
                let f_u8 = (f_norm * 255.0 + 0.5).clamp(0.0, 255.0) as u8;

                let act = g_strip_abs
                    * stage_lane_activity_weight(&hot.w_ro_eff, &hot.l_tone_fp16, stg, lane);
                let is_active = u8::from(ingress_nonzero && act > 0.0);
                // Q = 1 / k_eff; store negative `-k_eff` as monotonic `Q` ordering score (`0 FDIV`).
                let q_score = -k;

                candidates[count] = (is_active, q_score, act, r_u8, f_u8);
                count += 1;
            }
        }
    }

    // Stable insertion sort descending by `(is_active, Q = 1/k_eff, activity_weight)` (`!alloc`).
    let mut i = 1_usize;
    while i < count {
        let key = candidates[i];
        let mut j = i;
        while j > 0
            && (
                candidates[j - 1].0,
                candidates[j - 1].1,
                candidates[j - 1].2,
            ) < (key.0, key.1, key.2)
        {
            candidates[j] = candidates[j - 1];
            j -= 1;
        }
        candidates[j] = key;
        i += 1;
    }

    let mut out = [(0_u8, 0_u8); 16];
    let limit = count.min(16);
    let mut idx = 0_usize;
    while idx < limit {
        out[idx] = (candidates[idx].3, candidates[idx].4);
        idx += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::SonaV5AtomicStripWire;
    use crate::graph::slab::strip_hot::hydrate_strip_from_wire;
    use zerocopy::byteorder::little_endian::{F32, U16};

    /// verify[dsp.op-m.kautz.radial-gate]
    /// verify[dsp.op-m.kautz.rate-convert]
    /// verify[dsp.op-m.kautz.tier-allocation]
    /// verify[dsp.zoh.op-m-poles]
    /// verify[dsp.op-m.ctrl.engine]
    /// verify[dsp.op-m.init.log-octave-h2]
    /// verify[dsp.head.tier-equivalence]
    #[test]
    fn test_v5_hot_slab_tier_footprints_and_strip_modal_poles_q8() {
        assert_eq!(size_of::<SonaLiteHotPrefixV5>(), 4_032);
        assert_eq!(size_of::<SonaFullHotDeltaV5>(), 2_496);
        assert_eq!(size_of::<SonaProHotDeltaV5>(), 4_992);
        assert_eq!(size_of::<SonaUltraHotDeltaV5>(), 8_960);
        assert_eq!(
            size_of::<SonaLiteHotPrefixV5>() + size_of::<SonaFullHotDeltaV5>(),
            6_528
        );
        assert_eq!(
            size_of::<SonaLiteHotPrefixV5>()
                + size_of::<SonaFullHotDeltaV5>()
                + size_of::<SonaProHotDeltaV5>(),
            11_520
        );
        assert_eq!(
            size_of::<SonaLiteHotPrefixV5>()
                + size_of::<SonaFullHotDeltaV5>()
                + size_of::<SonaProHotDeltaV5>()
                + size_of::<SonaUltraHotDeltaV5>(),
            20_480
        );

        let mut sw = SonaV5AtomicStripWire::identity();
        sw.w_in_mid_fp16[0] = U16::new(f32_to_fp16(1.0));
        // Configure L_5 lanes 0..3 with distinct high-Q (small k) resonances at 20 Hz, 1 kHz, 20 kHz, 200 Hz.
        sw.stages_l[5].log2_fc_hz = [
            F32::new(4.321_928),  // 20 Hz -> f_u8 == 0
            F32::new(9.965_784),  // 1000 Hz -> ~145
            F32::new(14.287_712), // 20 kHz -> f_u8 == 255
            F32::new(7.643_856),  // 200 Hz -> ~85
        ];
        sw.stages_l[5].k_fp16 = [
            U16::new(f32_to_fp16(0.02)),
            U16::new(f32_to_fp16(0.04)),
            U16::new(f32_to_fp16(0.06)),
            U16::new(f32_to_fp16(0.08)),
        ];
        sw.w_ro_lr_f32[0][16] = F32::new(1.0);
        sw.w_ro_lr_f32[0][17] = F32::new(0.8);
        sw.w_ro_lr_f32[0][18] = F32::new(0.6);
        sw.w_ro_lr_f32[0][19] = F32::new(0.4);

        let (hot0, cold0) = hydrate_strip_from_wire(&sw, 96_000.0);
        let idle_hot = AtomicStripParamsHot::identity_silent();
        let mut metas = [StripColdMeta::identity_silent(); SONA_V5_MAX_STRIPS];
        metas[0] = cold0;
        let hots = [
            &hot0, &idle_hot, &idle_hot, &idle_hot, &idle_hot, &idle_hot, &idle_hot, &idle_hot,
        ];

        let poles =
            compute_strip_modal_poles_q8(&metas, &hots, 1, &[0.0; 32], &[0.0; 16], 96_000.0);
        // Highest Q is lane 0 (k=0.02, 20 Hz -> f_u8 == 0), then lane 1 (1 kHz), lane 2 (20 kHz -> 255), lane 3 (200 Hz).
        assert_eq!(poles[0].1, 0);
        assert!(poles[0].0 >= 250);
        assert!((143..=147).contains(&poles[1].1));
        assert_eq!(poles[2].1, 255);
        assert!((83..=87).contains(&poles[3].1));
    }
}
