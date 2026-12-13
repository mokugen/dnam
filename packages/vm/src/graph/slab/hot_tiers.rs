//! `SONA v5.0` cache-locked `4`-tier L1D hot prefix/delta layouts (`4,032 / 6,528 / 11,136 /
//! 19,136 B`, `align(64)`), continuous-time `L_modal` (`ApModalBank8`) hydrator / `3 kHz` retuner,
//! and `DNPR` `modal_poles_q8[16]` exporter (`ADR-0030`, `ref[arch.tiers.state-ram]`,
//! `ref[dsp.op-m.kautz.tier-allocation]`).
//!
//! Strictly `#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`.

#![forbid(unsafe_code)]

use core::mem::{align_of, size_of};

use dnam_kernels::{
    AP_MODAL_BANK_BIQUADS, ApModalBank8, L_MODAL_MAX_K, L_MODAL_MIN_K, MIN_TPT_G, PhasorQ32Bank4,
    SONA_V5_HOT_L1D_BYTES, SONA_V5_HOT_L1D_CEILINGS, Sharpener3Stereo,
    prewarp_tan_pi_f_over_fs_f32,
};

use crate::bin::LModalSvfQuadWire;
use crate::graph::oversample::CoreOversamplerLiveHotV5;
use crate::graph::pooled_bus::{PooledBusPHot, PooledBusQHot, SparseErBank8Hot};
use crate::graph::transport::TransportQuadHotCompact;
use crate::graph::transport::ring::TRANSPORT_INLINE_QUAD0_CAP;
use crate::math::{
    clamp_finite_f32, exp2_signed_oct_f32, f32_to_fp16, fp16_to_f32, powf_f64, rcp_nr6_f64,
    round_half_away_f64, sqrt_f64,
};
use crate::types::Tier;

use super::strip_hot::{AtomicStripParamsHot, AtomicStripStateHot};

/// Maximum number of `ApModalBank8` (`8`-biquad) banks across `Ultra` (`4` banks = `32` biquads).
pub const MAX_L_MODAL_BANKS: usize = 4;

/// Maximum number of `L_modal` biquads across `Ultra` (`32`).
pub const MAX_L_MODAL_BIQUADS: usize = MAX_L_MODAL_BANKS * AP_MODAL_BANK_BIQUADS;

/// Exact `Tier::Lite` hot L1D prefix footprint (`4,032 B == 63 CL <= 4,608 B`).
pub const SONA_V5_LITE_HOT_BYTES: usize = SONA_V5_HOT_L1D_BYTES[0];
/// Exact `Tier::Full` hot L1D delta footprint (`2,496 B == 39 CL`; cumulative `6,528 B <= 8,192 B`).
pub const SONA_V5_FULL_HOT_DELTA_BYTES: usize = SONA_V5_HOT_L1D_BYTES[1] - SONA_V5_HOT_L1D_BYTES[0];
/// Exact `Tier::Pro` hot L1D delta footprint (`4,608 B == 72 CL`; cumulative `11,136 B <= 16,384 B`).
pub const SONA_V5_PRO_HOT_DELTA_BYTES: usize = SONA_V5_HOT_L1D_BYTES[2] - SONA_V5_HOT_L1D_BYTES[1];
/// Exact `Tier::Ultra` hot L1D delta footprint (`8,000 B == 125 CL`; cumulative `19,136 B <= 32,768 B`).
pub const SONA_V5_ULTRA_HOT_DELTA_BYTES: usize =
    SONA_V5_HOT_L1D_BYTES[3] - SONA_V5_HOT_L1D_BYTES[2];

const LOG2_20_HZ: f64 = 1.0 + core::f64::consts::LOG2_10;
const LOG2_20000_HZ: f64 = 1.0 + 4.0 * core::f64::consts::LOG2_10;
const LOG2_1000_F32: f32 = 3.0 * core::f32::consts::LOG2_10;
const INV_LOG2_1000: f64 = 1.0 / (LOG2_20000_HZ - LOG2_20_HZ);

const _: () = assert!(SONA_V5_LITE_HOT_BYTES == 4_032);
const _: () = assert!(SONA_V5_FULL_HOT_DELTA_BYTES == 2_496);
const _: () = assert!(SONA_V5_PRO_HOT_DELTA_BYTES == 4_608);
const _: () = assert!(SONA_V5_ULTRA_HOT_DELTA_BYTES == 8_000);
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
    /// Strip 0 recursive state (`720 B`, off `0..720`).
    pub strip0_state: AtomicStripStateHot,
    /// Strip 0 compact hot parameters (`1,072 B`, off `720..1792`).
    pub strip0_params: AtomicStripParamsHot,
    /// `Lite` `8`-biquad All-Pass-Chained `L_modal` bank (`320 B`, off `1792..2112`).
    pub l_modal_lite: ApModalBank8,
    /// `Lite` `32`-tap `T_dense` Left FIR weights (`fp16`, `64 B`, off `2112..2176`).
    pub t_dense_l_lite_fp16: [u16; 32],
    /// `Lite` `32`-tap `T_dense` Right FIR weights (`fp16`, `64 B`, off `2176..2240`).
    pub t_dense_r_lite_fp16: [u16; 32],
    /// `Lite` `8`-tap `T_sparse_ER` early-reflection bank (`64 B`, off `2240..2304`).
    pub er_sparse_lite: SparseErBank8Hot,
    /// `Lite` `4`-line `T_sparse_Mod` transport quad (`216 B`, `align(8)`, off `2304..2520`).
    pub transport_quad0: TransportQuadHotCompact,
    /// Inline Quad 0 `fp16[4]` delay ring (`512 B`, off `2520..3032`).
    pub transport0_ring: [[u16; 4]; TRANSPORT_INLINE_QUAD0_CAP],
    /// `Live 2x` `HB31_LIVE` up / `DECIM47_LIVE` down `2Ch` oversampler (`488 B`, off `3032..3520`).
    pub live_os: CoreOversamplerLiveHotV5,
    /// Pooled Atom `P` (`H1` + `T1` DC + `T1+`, `328 B`, off `3520..3848`).
    pub pooled_p: PooledBusPHot,
    /// Pooled Atom `Q` (`OpNPreV4HotState`, `36 B`, off `3848..3884`).
    pub pooled_q: PooledBusQHot,
    /// `4x Q0.32` quadrature phasor bank (`32 B`, off `3884..3916`).
    pub phasors: PhasorQ32Bank4,
    /// `352.8..384 kHz` `1x` post-core `3`-tap sinc sharpener (`16 B`, off `3916..3932`).
    pub sharpener_1x: Sharpener3Stereo,
    /// Direct dry bypass gains `G_di[L, R]` (`8 B`, off `3932..3940`).
    pub g_di_lr: [f32; 2],
    /// Deterministic host sample counter (`4 B`, off `3940..3944`).
    pub sample_tick: u32,
    /// `3 x 4` pooled `P` carrier basis weights (`24 B` `fp16`, off `3944..3968`).
    pub carrier_basis_w_fp16: [[u16; 4]; 3],
    /// Stereo carrier phase offset cosines (`8 B` `fp16`, off `3968..3976`).
    pub phasor_st_cos_fp16: [u16; 4],
    /// Stereo carrier phase offset sines (`8 B` `fp16`, off `3976..3984`).
    pub phasor_st_sin_fp16: [u16; 4],
    /// `Node 0` pre-core temporal send/return `[send_l, send_r, ret_l, ret_r]` (`8 B` `fp16`, off `3984..3992`).
    pub node0_t_route_fp16: [u16; 4],
    /// `Lite` Quad 0 `opt_to_lr` crossbar taps (`16 B` `fp16`, off `3992..4008`).
    pub opt_to_lr_lite_fp16: [[u16; 2]; 4],
    /// Pooled `P` carrier output gain (`2 B` `fp16`, off `4008..4010`).
    pub op_p_gain_fp16: u16,
    /// Pooled `T` crossbar tap gain (`2 B` `fp16`, off `4010..4012`).
    pub op_t_gain_fp16: u16,
    /// Tank dry mix scale (`2 B` `fp16`, off `4012..4014`).
    pub tank_dry_mix_eff_fp16: u16,
    /// `slot 31 L/R` stereo differential AM linear gains (`4 B` `fp16`, off `4014..4018`).
    pub slot31_lr_gain_fp16: [u16; 2],
    /// `Node 0` pre-core `Q` blend mix (`2 B` `fp16`, off `4018..4020`).
    pub q_node0_mix_fp16: u16,
    /// `Node 2` post-core `Q` blend mix (`2 B` `fp16`, off `4020..4022`).
    pub q_node2_mix_fp16: u16,
    /// Active runtime tier (`1 B`, off `4022..4023`).
    pub tier: Tier,
    /// Active runtime flags (`FLAG_*`, `1 B`, off `4023..4024`).
    pub flags: u8,
    /// Cold-hydrated host sample-rate bracket (`0..=5`, `os_rate_bracket_from_sr_hz`, `1 B`, off `4024..4025`).
    pub os_rate_idx: u8,
    /// Explicit zero padding aligning `SonaLiteHotPrefixV5` to `4,032 B` (`63 CL`, off `4025..4032`).
    pub _pad_tail: [u8; 7],
}

impl SonaLiteHotPrefixV5 {
    /// Zero-initialized `Tier::Lite` hot prefix (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        let one = f32_to_fp16(1.0);
        Self {
            strip0_state: AtomicStripStateHot::zero(),
            strip0_params: AtomicStripParamsHot::identity_silent(),
            l_modal_lite: ApModalBank8::new(),
            t_dense_l_lite_fp16: [0; 32],
            t_dense_r_lite_fp16: [0; 32],
            er_sparse_lite: SparseErBank8Hot::zero(),
            transport_quad0: TransportQuadHotCompact::default(),
            transport0_ring: [[0; 4]; TRANSPORT_INLINE_QUAD0_CAP],
            live_os: CoreOversamplerLiveHotV5::new(),
            pooled_p: PooledBusPHot::new_48k(),
            pooled_q: PooledBusQHot::zero(),
            phasors: PhasorQ32Bank4::new([0; 4], [0; 4]),
            sharpener_1x: Sharpener3Stereo::new(),
            g_di_lr: [0.0; 2],
            sample_tick: 0,
            carrier_basis_w_fp16: [[0; 4]; 3],
            phasor_st_cos_fp16: [one; 4],
            phasor_st_sin_fp16: [0; 4],
            node0_t_route_fp16: [0; 4],
            opt_to_lr_lite_fp16: [[0; 2]; 4],
            op_p_gain_fp16: 0,
            op_t_gain_fp16: 0,
            tank_dry_mix_eff_fp16: one,
            slot31_lr_gain_fp16: [one; 2],
            q_node0_mix_fp16: 0,
            q_node2_mix_fp16: 0,
            tier: Tier::Lite,
            flags: 0,
            os_rate_idx: 1,
            _pad_tail: [0; 7],
        }
    }
}

/// `Tier::Full` hot delta (`2,496 B == 39 CL`, cumulative `6,400 B <= 8,192 B`, `align(64)`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaFullHotDeltaV5 {
    pub strip1_state: AtomicStripStateHot,
    pub strip1_params: AtomicStripParamsHot,
    pub l_modal_full: ApModalBank8,
    pub t_dense_l_full_fp16: [u16; 16],
    pub t_dense_r_full_fp16: [u16; 16],
    pub er_sparse_full: SparseErBank8Hot,
    pub transport_quad1: TransportQuadHotCompact,
    pub opt_to_lr_full_fp16: [[u16; 2]; 4],
    pub _pad_tail: [u8; 24],
}

impl SonaFullHotDeltaV5 {
    /// Zero-initialized `Tier::Full` hot delta (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            strip1_state: AtomicStripStateHot::zero(),
            strip1_params: AtomicStripParamsHot::identity_silent(),
            l_modal_full: ApModalBank8::new(),
            t_dense_l_full_fp16: [0; 16],
            t_dense_r_full_fp16: [0; 16],
            er_sparse_full: SparseErBank8Hot::zero(),
            transport_quad1: TransportQuadHotCompact::default(),
            opt_to_lr_full_fp16: [[0; 2]; 4],
            _pad_tail: [0; 24],
        }
    }
}

/// `Tier::Pro` hot delta (`4,608 B == 72 CL`, cumulative `11,008 B <= 16,384 B`, `align(64)`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaProHotDeltaV5 {
    pub strips_pro_state: [AtomicStripStateHot; 2],
    pub strips_pro_params: [AtomicStripParamsHot; 2],
    pub l_modal_pro: ApModalBank8,
    pub t_dense_l_pro_fp16: [u16; 48],
    pub t_dense_r_pro_fp16: [u16; 48],
    pub er_sparse_pro: SparseErBank8Hot,
    pub transport_quad2: TransportQuadHotCompact,
    pub opt_to_lr_pro_fp16: [[u16; 2]; 4],
    pub _pad_tail: [u8; 216],
}

impl SonaProHotDeltaV5 {
    /// Zero-initialized `Tier::Pro` hot delta (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            strips_pro_state: [AtomicStripStateHot::zero(); 2],
            strips_pro_params: [AtomicStripParamsHot::identity_silent(); 2],
            l_modal_pro: ApModalBank8::new(),
            t_dense_l_pro_fp16: [0; 48],
            t_dense_r_pro_fp16: [0; 48],
            er_sparse_pro: SparseErBank8Hot::zero(),
            transport_quad2: TransportQuadHotCompact::default(),
            opt_to_lr_pro_fp16: [[0; 2]; 4],
            _pad_tail: [0; 216],
        }
    }
}

/// `Tier::Ultra` hot delta (`8,000 B == 125 CL`, cumulative `19,008 B <= 32,768 B`, `align(64)`).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq)]
pub struct SonaUltraHotDeltaV5 {
    pub strips_ultra_state: [AtomicStripStateHot; 4],
    pub strips_ultra_params: [AtomicStripParamsHot; 4],
    pub l_modal_ultra: ApModalBank8,
    pub t_dense_l_ultra_fp16: [u16; 32],
    pub t_dense_r_ultra_fp16: [u16; 32],
    pub er_sparse_ultra: SparseErBank8Hot,
    pub transport_quad3: TransportQuadHotCompact,
    pub opt_to_lr_ultra_fp16: [[u16; 2]; 4],
    pub _pad_tail: [u8; 88],
}

impl SonaUltraHotDeltaV5 {
    /// Zero-initialized `Tier::Ultra` hot delta (`!alloc`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            strips_ultra_state: [AtomicStripStateHot::zero(); 4],
            strips_ultra_params: [AtomicStripParamsHot::identity_silent(); 4],
            l_modal_ultra: ApModalBank8::new(),
            t_dense_l_ultra_fp16: [0; 32],
            t_dense_r_ultra_fp16: [0; 32],
            er_sparse_ultra: SparseErBank8Hot::zero(),
            transport_quad3: TransportQuadHotCompact::default(),
            opt_to_lr_ultra_fp16: [[0; 2]; 4],
            _pad_tail: [0; 88],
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

/// Cold continuous-time metadata for up to `4` `ApModalBank8` (`32` biquad) `L_modal` banks,
/// supporting `44.1..384 kHz` hydration, `3 kHz` `0-FDIV` retuning, and `DNPR` `modal_poles_q8`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LModalColdMeta {
    pub log2_fc_hz: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub base_fc_hz: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub base_k: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub w_lp_l: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub w_bp_l: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub w_lp_r: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub w_bp_r: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub active_energy: [[f32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
    pub last_oct_mod: f32,
    pub last_damp_mod: f32,
}

impl Default for LModalColdMeta {
    fn default() -> Self {
        Self::neutral()
    }
}

impl LModalColdMeta {
    /// Zero-output neutral `L_modal` cold metadata (`fc = 1 kHz`, `k = 1/sqrt(2)`).
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            log2_fc_hz: [[LOG2_1000_F32; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            base_fc_hz: [[1_000.0; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            base_k: [[core::f32::consts::FRAC_1_SQRT_2; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            w_lp_l: [[0.0; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            w_bp_l: [[0.0; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            w_lp_r: [[0.0; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            w_bp_r: [[0.0; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            active_energy: [[0.0; AP_MODAL_BANK_BIQUADS]; MAX_L_MODAL_BANKS],
            last_oct_mod: 0.0,
            last_damp_mod: 0.0,
        }
    }

    /// Loads one tier bank (`2` `LModalSvfQuadWire` quads = `8` biquads) into `bank_idx` (`0..4`)
    /// and hydrates `dst` at `1x` host rate `f_s_vm_hz` (`44.1..384 kHz`, `0 FDIV`).
    pub fn load_bank_from_wire(
        &mut self,
        bank_idx: usize,
        quads: &[LModalSvfQuadWire; 2],
        f_s_vm_hz: f64,
        dst: &mut ApModalBank8,
    ) {
        if bank_idx >= MAX_L_MODAL_BANKS {
            return;
        }
        for (q, qw) in quads.iter().enumerate() {
            for j in 0..4 {
                let idx = q * 4 + j;
                let log2_fc = clamp_finite_f32(
                    qw.log2_fc_hz[j].get(),
                    core::f32::consts::LOG2_10,
                    18.0,
                    LOG2_1000_F32,
                );
                let fc = powf_f64(2.0, f64::from(log2_fc)) as f32;
                let k = clamp_finite_f32(
                    fp16_to_f32(qw.k_fp16[j].get()),
                    L_MODAL_MIN_K,
                    L_MODAL_MAX_K,
                    core::f32::consts::FRAC_1_SQRT_2,
                );
                let bg = clamp_finite_f32(qw.b_gamma[j].get(), -64.0, 64.0, 0.0);
                let wll = clamp_finite_f32(bg * qw.w_lp_l[j].get(), -64.0, 64.0, 0.0);
                let wbl = clamp_finite_f32(bg * qw.w_bp_l[j].get(), -64.0, 64.0, 0.0);
                let wlr = clamp_finite_f32(bg * qw.w_lp_r[j].get(), -64.0, 64.0, 0.0);
                let wbr = clamp_finite_f32(bg * qw.w_bp_r[j].get(), -64.0, 64.0, 0.0);
                self.log2_fc_hz[bank_idx][idx] = log2_fc;
                self.base_fc_hz[bank_idx][idx] = fc;
                self.base_k[bank_idx][idx] = k;
                self.w_lp_l[bank_idx][idx] = wll;
                self.w_bp_l[bank_idx][idx] = wbl;
                self.w_lp_r[bank_idx][idx] = wlr;
                self.w_bp_r[bank_idx][idx] = wbr;
                self.active_energy[bank_idx][idx] = wll.abs() + wbl.abs() + wlr.abs() + wbr.abs();
            }
        }
        self.hydrate_bank(bank_idx, f_s_vm_hz, 0.0, 0.0, dst);
    }

    /// Hydrates or `3 kHz`-retunes one `ApModalBank8` at `f_s_vm_hz` (`0 FDIV`).
    pub fn hydrate_bank(
        &self,
        bank_idx: usize,
        f_s_vm_hz: f64,
        oct_mod: f32,
        damp_mod: f32,
        dst: &mut ApModalBank8,
    ) {
        if bank_idx >= MAX_L_MODAL_BANKS {
            return;
        }
        let fs = if f_s_vm_hz.is_finite() && f_s_vm_hz >= 44_100.0 {
            f_s_vm_hz
        } else {
            48_000.0
        };
        let inv_fs = rcp_nr6_f64(fs);
        let max_fc = (0.48 * fs) as f32;
        let oct_scale = if oct_mod == 0.0 {
            1.0
        } else {
            exp2_signed_oct_f32(clamp_finite_f32(oct_mod, -4.0, 4.0, 0.0))
        };
        let damp_delta = clamp_finite_f32(damp_mod, -0.8, 2.0, 0.0);

        let mut g = [MIN_TPT_G; AP_MODAL_BANK_BIQUADS];
        let mut k = [L_MODAL_MIN_K; AP_MODAL_BANK_BIQUADS];
        for j in 0..AP_MODAL_BANK_BIQUADS {
            let fc = (self.base_fc_hz[bank_idx][j] * oct_scale).clamp(10.0, max_fc.max(10.0));
            g[j] = prewarp_tan_pi_f_over_fs_f32((f64::from(fc) * inv_fs) as f32);
            k[j] = (self.base_k[bank_idx][j] + damp_delta).clamp(L_MODAL_MIN_K, L_MODAL_MAX_K);
        }
        dst.set_params(
            g,
            k,
            self.w_lp_l[bank_idx],
            self.w_bp_l[bank_idx],
            self.w_lp_r[bank_idx],
            self.w_bp_r[bank_idx],
        );
    }

    /// Exports Top-16 `(r_u8, f_u8)` quantized biquad poles across `active_banks` (`1..=4`) for
    /// `DNPR` telemetry (`r_u8 = round(clamp((r - 0.5)/0.5, 0, 1) * 255)`,
    /// `f_u8 = round(clamp(ln(fc / 20) / ln(1000), 0, 1) * 255)`; `0 FDIV`, `0 FSQRT`, `!libm`).
    #[must_use]
    pub fn compute_modal_poles_q8(&self, active_banks: usize, f_s_vm_hz: f64) -> [(u8, u8); 16] {
        let banks = active_banks.min(MAX_L_MODAL_BANKS);
        let fs = if f_s_vm_hz.is_finite() && f_s_vm_hz >= 44_100.0 {
            f_s_vm_hz
        } else {
            48_000.0
        };
        let inv_fs = rcp_nr6_f64(fs);
        let max_fc = (0.48 * fs) as f32;
        let oct_mod = clamp_finite_f32(self.last_oct_mod, -4.0, 4.0, 0.0);
        let damp_mod = clamp_finite_f32(self.last_damp_mod, -0.8, 2.0, 0.0);

        let mut candidates = [(0.0_f32, 0_u8, 0_u8); MAX_L_MODAL_BIQUADS];
        let mut count = 0_usize;
        for b in 0..banks {
            for j in 0..AP_MODAL_BANK_BIQUADS {
                let log2_fc =
                    (self.log2_fc_hz[b][j] + oct_mod).clamp(core::f32::consts::LOG2_10, 18.0);
                let fc = (powf_f64(2.0, f64::from(log2_fc)) as f32).clamp(10.0, max_fc.max(10.0));
                let g = f64::from(prewarp_tan_pi_f_over_fs_f32(
                    (f64::from(fc) * inv_fs) as f32,
                ));
                let k =
                    f64::from((self.base_k[b][j] + damp_mod).clamp(L_MODAL_MIN_K, L_MODAL_MAX_K));
                let g2 = g * g;
                let kg = k * g;
                let num = (1.0 - kg + g2).max(0.0);
                let den = 1.0 + kg + g2;
                let r = sqrt_f64((num * rcp_nr6_f64(den)).clamp(0.0, 1.0));
                let r_norm = ((r - 0.5) * 2.0).clamp(0.0, 1.0);
                let r_u8 = round_half_away_f64(r_norm * 255.0).clamp(0.0, 255.0) as u8;

                let log2_clamped = f64::from(log2_fc).clamp(LOG2_20_HZ, LOG2_20000_HZ);
                let f_norm = ((log2_clamped - LOG2_20_HZ) * INV_LOG2_1000).clamp(0.0, 1.0);
                let f_u8 = round_half_away_f64(f_norm * 255.0).clamp(0.0, 255.0) as u8;

                candidates[count] = (self.active_energy[b][j], r_u8, f_u8);
                count += 1;
            }
        }

        // Stable insertion sort descending by readout energy to select Top-16 poles (`!alloc`).
        let mut i = 1_usize;
        while i < count {
            let key = candidates[i];
            let mut j = i;
            while j > 0 && candidates[j - 1].0 < key.0 {
                candidates[j] = candidates[j - 1];
                j -= 1;
            }
            candidates[j] = key;
            i += 1;
        }

        let mut out = [(0_u8, 0_u8); 16];
        let limit = count.min(16);
        let mut k = 0_usize;
        while k < limit {
            out[k] = (candidates[k].1, candidates[k].2);
            k += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::byteorder::little_endian::{F32, U16};

    /// verify[dsp.op-m.kautz.radial-gate]
    /// verify[dsp.op-m.kautz.rate-convert]
    /// verify[dsp.op-m.kautz.tier-allocation]
    /// verify[dsp.zoh.op-m-poles]
    /// verify[dsp.op-m.ctrl.engine]
    /// verify[dsp.op-m.init.log-octave-h2]
    /// verify[dsp.head.tier-equivalence]
    #[test]
    fn test_v5_hot_slab_tier_footprints_and_l_modal_hydration_and_poles_q8() {
        assert_eq!(size_of::<SonaLiteHotPrefixV5>(), 4_032);
        assert_eq!(size_of::<SonaFullHotDeltaV5>(), 2_496);
        assert_eq!(size_of::<SonaProHotDeltaV5>(), 4_608);
        assert_eq!(size_of::<SonaUltraHotDeltaV5>(), 8_000);
        assert_eq!(
            size_of::<SonaLiteHotPrefixV5>() + size_of::<SonaFullHotDeltaV5>(),
            6_528
        );
        assert_eq!(
            size_of::<SonaLiteHotPrefixV5>()
                + size_of::<SonaFullHotDeltaV5>()
                + size_of::<SonaProHotDeltaV5>(),
            11_136
        );
        assert_eq!(
            size_of::<SonaLiteHotPrefixV5>()
                + size_of::<SonaFullHotDeltaV5>()
                + size_of::<SonaProHotDeltaV5>()
                + size_of::<SonaUltraHotDeltaV5>(),
            19_136
        );

        let mut q0 = LModalSvfQuadWire::neutral();
        q0.log2_fc_hz = [
            F32::new(4.321_928),  // 20 Hz -> f_u8 == 0
            F32::new(9.965_784),  // 1000 Hz -> ~145
            F32::new(14.287_712), // 20 kHz -> f_u8 == 255
            F32::new(7.643_856),  // 200 Hz -> ~85
        ];
        q0.k_fp16 = [U16::new(f32_to_fp16(0.05)); 4];
        q0.b_gamma = [F32::new(1.0); 4];
        q0.w_lp_l = [F32::new(1.0), F32::new(0.8), F32::new(0.6), F32::new(0.4)];
        let q1 = LModalSvfQuadWire::neutral();

        let mut meta = LModalColdMeta::neutral();
        let mut bank = ApModalBank8::new();
        meta.load_bank_from_wire(0, &[q0, q1], 48_000.0, &mut bank);
        let poles = meta.compute_modal_poles_q8(1, 48_000.0);
        // Highest energy is 20 Hz (f_u8 == 0), then 1 kHz, then 20 kHz (f_u8 == 255).
        assert_eq!(poles[0].1, 0);
        assert!(poles[0].0 >= 250);
        assert!((143..=147).contains(&poles[1].1));
        assert_eq!(poles[2].1, 255);
        assert_eq!(poles[8], (0, 0));

        // Re-hydrating at 384 kHz preserves finite passive coefficients and produces smaller g.
        let mut bank_384 = ApModalBank8::new();
        meta.hydrate_bank(0, 384_000.0, 0.0, 0.0, &mut bank_384);
        assert!(bank_384.a2[1] < bank.a2[1]);
    }
}
