//! Stack-safe double-precision (`f64`) universal `SONA v5.0` model container ([`SonaV5ModelF64`]),
//! homogeneous `[1, 2, 4, 8]` `StereoVec8` strips, AP-chained `L_modal`, `T_dense`, `T_sparse_ER`,
//! `Node 0..2` pooled `{T, P, Q}`, unified Arena 0 `ControlBusV5Wire`, and exact `.dnam-bin` v5.0
//! wire round-trip (`ADR-0030`, `ref[container.dnam.tensor-directory]`).

pub mod pooled;
pub mod strip;
pub mod wire;

use dnam_kernels::SONA_V5_STRIPS_PER_TIER;
use dnam_vm::Tier;
use dnam_vm::bin::{
    ControlBusV5Wire, ControlClampDescriptorWire, DNBN_FLAG_STEREO_OUT, TempoSyncEntryWire,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;

pub use pooled::{
    LModalBiquadF64, NUM_L_MODAL_BIQUADS_ULTRA, NUM_SPARSE_ER_TAPS_ULTRA, NUM_T_DENSE_TAPS_ULTRA,
    NUM_TRANSPORT_QUADS_ULTRA, PooledBusPF64, PooledQuantizerF64, SparseErTapF64,
    StageTemporalRouteF64, TransportQuadF64,
};
pub use strip::{
    DEFAULT_LOG2_FC_1KHZ, MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5StripF64, StripDStageF64,
    StripLStageF64, StripMStageF64, StripSStageF64,
};
pub use wire::{
    SonaV5WireArenas, decode_dnam_bin_to_v5_model, encode_v5_model_to_arenas,
    encode_v5_model_to_dnam_bin,
};

use strip::clamp_finite;

/// Maximum number of homogeneous atomic strips in `Tier::Ultra` (`8`).
pub const SONA_V5_STRIPS_ULTRA: usize = SONA_V5_STRIPS_PER_TIER[3];
/// Maximum stack footprint (`16 KiB`) allowed for [`SonaV5ModelF64`] so multi-core worker pools
/// execute safely inside `2 MiB` stacks.
pub const SONA_V5_MODEL_MAX_STACK_BYTES: usize = 16_384;

/// Cumulative `T_dense` early FIR tap counts across `[Lite, Full, Pro, Ultra]`.
pub const T_DENSE_TAPS_PER_TIER: [usize; 4] = [32, 48, 96, 128];
/// Cumulative AP-chained `L_modal` biquad counts across `[Lite, Full, Pro, Ultra]`.
pub const L_MODAL_BIQUADS_PER_TIER: [usize; 4] = [8, 16, 24, 32];
/// Cumulative `T_sparse_ER` reflection tap counts across `[Lite, Full, Pro, Ultra]`.
pub const SPARSE_ER_TAPS_PER_TIER: [usize; 4] = [8, 16, 24, 32];
/// Cumulative `Op-T` `TransportQuad` counts across `[Lite, Full, Pro, Ultra]`.
pub const TRANSPORT_QUADS_PER_TIER: [usize; 4] = [1, 2, 3, 4];

/// Complete stack-safe `SONA v5.0` 4-tier causally nested model in host `binary64`.
///
/// All large parameter arrays (`strips[8]`, `t_dense[128]`, `l_modal[32]`, `t_sparse_er[32]`,
/// `transport_quads[4]`, `control_bus`) are heap-boxed so `size_of::<SonaV5ModelF64>() <= 16 KiB`.
#[derive(Clone, Debug)]
pub struct SonaV5ModelF64 {
    /// Reference training sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// Canonical core oversampling base factor (`2` live `HB31_LIVE`; `4` Master; `1` bypass).
    pub oversample_factor: u16,
    /// Binary header flags (`DNBN_FLAG_STEREO_OUT`, `DNBN_FLAG_SINGLE_INPUT`,
    /// `DNBN_FLAG_WET_POLARITY_INV`, `DNBN_FLAG_AUTO_UNITY`).
    pub header_flags: u16,
    /// Active metadata flags (`SONA_META_*`).
    pub sona_meta_flags: u32,
    /// Per-tier output loudness calibration scalars `[Lite, Full, Pro, Ultra]`.
    pub tier_gain_trim: [f64; 4],
    /// Direct dry bypass gains `G_di[L, R]`.
    pub g_di_lr: [f64; 2],
    /// `Op-T` `48 kHz` stereo wet DC blocker pole (`5 Hz` default).
    pub dc_blocker_pole_5hz: f64,
    /// Control-plane anti-zipper ramp scale (`(0.0, 1.0]`, default `0.0625`).
    pub anti_zipper_ramp_scale: f64,
    /// Declared tail decay time in milliseconds.
    pub tail_time_ms: f64,
    /// Switch crossfade length in samples.
    pub switch_xfade_samples: u16,
    /// Declared maximum delay in `48 kHz` samples.
    pub declared_max_delay_48k: u32,
    /// 8-byte content hash prefix embedded in the `.dnam-bin` header.
    pub content_hash_prefix: [u8; 8],
    /// Pooled `P` carrier & sub-octave bus parameters (`Node 0..2`).
    pub pooled_p: PooledBusPF64,
    /// Pooled `Q` quantizer + clocked ZOH parameters (`Node 0` / `Node 2`).
    pub pooled_q: PooledQuantizerF64,
    /// Stage-addressable pooled `T` routing (`Node 0`, `Node 1` `tau_fb >= 64`, `Node 2`).
    pub temporal_route: StageTemporalRouteF64,
    /// Eight homogeneous `[L -> M -> D -> S] x 4 + L_4` strips (`[1, 2, 4, 8]` across tiers).
    pub strips: Box<[SonaV5StripF64; SONA_V5_STRIPS_ULTRA]>,
    /// Left `T_dense` monic early FIR taps (`[32, 48, 96, 128]` across tiers).
    pub t_dense_l: Box<[f64; NUM_T_DENSE_TAPS_ULTRA]>,
    /// Right `T_dense` monic early FIR taps (`[32, 48, 96, 128]` across tiers).
    pub t_dense_r: Box<[f64; NUM_T_DENSE_TAPS_ULTRA]>,
    /// AP-chained `L_modal` biquads (`[8, 16, 24, 32]` across tiers).
    pub l_modal: Box<[LModalBiquadF64; NUM_L_MODAL_BIQUADS_ULTRA]>,
    /// Cascaded `T_sparse_ER` reflection taps (`[8, 16, 24, 32]` across tiers).
    pub t_sparse_er: Box<[SparseErTapF64; NUM_SPARSE_ER_TAPS_ULTRA]>,
    /// Pooled `T_sparse_Mod` `Op-T` transport quads (`[1, 2, 3, 4]` across tiers).
    pub transport_quads: Box<[TransportQuadF64; NUM_TRANSPORT_QUADS_ULTRA]>,
    /// Unified all-tier Arena 0 `D = 16` `ControlBusV5Wire` (`11,968 B`, heap-boxed).
    pub control_bus: Box<ControlBusV5Wire>,
    /// Phase-1 audited `64 B` control clamp wire descriptors.
    pub controls: Vec<ControlClampDescriptorWire>,
    /// Pure-binary `"TSYN"` tempo-sync table entries.
    pub tsyn: Vec<TempoSyncEntryWire>,
}

const _: () = assert!(core::mem::size_of::<SonaV5ModelF64>() <= SONA_V5_MODEL_MAX_STACK_BYTES);

impl Default for SonaV5ModelF64 {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SonaV5ModelF64 {
    /// Initializes a zero-DC resting-identity `SonaV5ModelF64` at `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: f64) -> Self {
        let sr = clamp_finite(sample_rate_hz, 44_100.0, 192_000.0, 48_000.0);
        Self {
            sample_rate_hz: sr,
            oversample_factor: 2,
            header_flags: DNBN_FLAG_STEREO_OUT,
            sona_meta_flags: 0,
            tier_gain_trim: [1.0; 4],
            g_di_lr: [0.0; 2],
            dc_blocker_pole_5hz: f64::from(TANK_DC_BLOCKER_48K_F32),
            anti_zipper_ramp_scale: 0.0625,
            tail_time_ms: 10.0,
            switch_xfade_samples: 64,
            declared_max_delay_48k: 128,
            content_hash_prefix: [0; 8],
            pooled_p: PooledBusPF64::default(),
            pooled_q: PooledQuantizerF64::default(),
            temporal_route: StageTemporalRouteF64::default(),
            strips: Box::new([SonaV5StripF64::identity(); SONA_V5_STRIPS_ULTRA]),
            t_dense_l: Box::new([0.0; NUM_T_DENSE_TAPS_ULTRA]),
            t_dense_r: Box::new([0.0; NUM_T_DENSE_TAPS_ULTRA]),
            l_modal: Box::new([LModalBiquadF64::neutral(); NUM_L_MODAL_BIQUADS_ULTRA]),
            t_sparse_er: Box::new([SparseErTapF64::default(); NUM_SPARSE_ER_TAPS_ULTRA]),
            transport_quads: Box::new([TransportQuadF64::default(); NUM_TRANSPORT_QUADS_ULTRA]),
            control_bus: Box::new(ControlBusV5Wire::inactive_default()),
            controls: Vec::new(),
            tsyn: Vec::new(),
        }
    }

    /// Returns the cumulative active strip count for `tier` (`[1, 2, 4, 8]`).
    #[inline]
    #[must_use]
    pub const fn tier_strip_count(tier: Tier) -> usize {
        SONA_V5_STRIPS_PER_TIER[tier.index()]
    }

    /// Returns the cumulative active `T_dense` tap count for `tier` (`[32, 48, 96, 128]`).
    #[inline]
    #[must_use]
    pub const fn tier_t_dense_taps(tier: Tier) -> usize {
        T_DENSE_TAPS_PER_TIER[tier.index()]
    }

    /// Returns the cumulative active `L_modal` biquad count for `tier` (`[8, 16, 24, 32]`).
    #[inline]
    #[must_use]
    pub const fn tier_l_modal_count(tier: Tier) -> usize {
        L_MODAL_BIQUADS_PER_TIER[tier.index()]
    }

    /// Returns the cumulative active `T_sparse_ER` tap count for `tier` (`[8, 16, 24, 32]`).
    #[inline]
    #[must_use]
    pub const fn tier_t_sparse_er_count(tier: Tier) -> usize {
        SPARSE_ER_TAPS_PER_TIER[tier.index()]
    }

    /// Returns the cumulative active `Op-T` transport quad count for `tier` (`[1, 2, 3, 4]`).
    #[inline]
    #[must_use]
    pub const fn tier_transport_quad_count(tier: Tier) -> usize {
        TRANSPORT_QUADS_PER_TIER[tier.index()]
    }

    /// Returns `true` when `Node 0` or `Node 1` temporal feedback routes couple back into the core.
    #[inline]
    #[must_use]
    pub fn is_temporal_crossbar_coupled(&self) -> bool {
        self.temporal_route
            .node0_ret_lr
            .iter()
            .chain(&self.temporal_route.node1_ret_lr)
            .any(|&v| v.abs() > 1.0e-12)
            || self
                .temporal_route
                .opt_to_lr
                .iter()
                .flatten()
                .any(|&v| v.abs() > 1.0e-12)
    }

    /// Returns `true` when every active strip at `tier` satisfies the `1->1` 4-lane mono fast-path.
    #[must_use]
    pub fn is_mono_4lane_eligible(&self, tier: Tier) -> bool {
        let count = Self::tier_strip_count(tier);
        self.strips[..count]
            .iter()
            .all(SonaV5StripF64::is_mono_4lane_eligible)
    }

    /// Clamps all model parameters onto admissible `dnam-vm` stability and contract bounds.
    pub fn clamp_stability_bounds(&mut self) {
        self.sample_rate_hz = clamp_finite(self.sample_rate_hz, 44_100.0, 192_000.0, 48_000.0);
        self.oversample_factor = self.oversample_factor.clamp(1, 4);
        for t in &mut self.tier_gain_trim {
            *t = clamp_finite(*t, 0.0625, 16.0, 1.0);
        }
        for g in &mut self.g_di_lr {
            *g = clamp_finite(*g, -16.0, 16.0, 0.0);
        }
        self.dc_blocker_pole_5hz = clamp_finite(
            self.dc_blocker_pole_5hz,
            0.8,
            f64::from(dnam_kernels::MAX_PARALRU_R_F32),
            f64::from(TANK_DC_BLOCKER_48K_F32),
        );
        self.anti_zipper_ramp_scale =
            clamp_finite(self.anti_zipper_ramp_scale, 1.0e-4, 1.0, 0.0625);
        self.tail_time_ms = clamp_finite(self.tail_time_ms, 0.0, 60_000.0, 10.0);

        self.pooled_p.clamp_stability_bounds();
        self.pooled_q.clamp_stability_bounds();
        self.temporal_route.clamp_stability_bounds();
        let coupled = self.is_temporal_crossbar_coupled();

        for strip in self.strips.iter_mut() {
            strip.clamp_stability_bounds();
        }
        for i in 0..NUM_T_DENSE_TAPS_ULTRA {
            self.t_dense_l[i] = clamp_finite(self.t_dense_l[i], -16.0, 16.0, 0.0);
            self.t_dense_r[i] = clamp_finite(self.t_dense_r[i], -16.0, 16.0, 0.0);
        }
        for modal in self.l_modal.iter_mut() {
            modal.clamp_stability_bounds();
        }
        for tap in self.t_sparse_er.iter_mut() {
            tap.clamp_stability_bounds();
        }
        for quad in self.transport_quads.iter_mut() {
            quad.clamp_stability_bounds(coupled);
        }
    }

    /// Snaps all model parameters in-place to their exact `.dnam-bin` v5.0 wire precision.
    pub fn snap_to_v5_wire_precision(&mut self) {
        if let Ok(bytes) = encode_v5_model_to_dnam_bin(self, Tier::Ultra)
            && let Ok(decoded) = decode_dnam_bin_to_v5_model(&bytes)
        {
            *self = decoded;
        }
    }
}

/// Borrowed stereo training input/target slice bundle (`in_l, in_r, target_l, target_r`).
#[derive(Clone, Copy, Debug)]
pub struct StereoTrainingPairs<'a> {
    /// Dry Left channel input excitation.
    pub in_l: &'a [f64],
    /// Dry Right channel input excitation.
    pub in_r: &'a [f64],
    /// Aligned Left wet target waveform.
    pub target_l: &'a [f64],
    /// Aligned Right wet target waveform.
    pub target_r: &'a [f64],
}

impl<'a> StereoTrainingPairs<'a> {
    /// Returns the common aligned frame count across all 4 channels.
    #[inline]
    #[must_use]
    pub fn aligned_len(&self) -> usize {
        self.in_l
            .len()
            .min(self.in_r.len())
            .min(self.target_l.len())
            .min(self.target_r.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sona_v5_model_stack_footprint_tier_counts_and_clamps() {
        assert!(core::mem::size_of::<SonaV5ModelF64>() <= SONA_V5_MODEL_MAX_STACK_BYTES);
        assert_eq!(SonaV5ModelF64::tier_strip_count(Tier::Lite), 1);
        assert_eq!(SonaV5ModelF64::tier_strip_count(Tier::Full), 2);
        assert_eq!(SonaV5ModelF64::tier_strip_count(Tier::Pro), 4);
        assert_eq!(SonaV5ModelF64::tier_strip_count(Tier::Ultra), 8);
        assert_eq!(SonaV5ModelF64::tier_l_modal_count(Tier::Ultra), 32);
        assert_eq!(SonaV5ModelF64::tier_t_dense_taps(Tier::Pro), 96);
        assert_eq!(SonaV5ModelF64::tier_t_sparse_er_count(Tier::Full), 16);
        assert_eq!(SonaV5ModelF64::tier_transport_quad_count(Tier::Lite), 1);

        let mut model = SonaV5ModelF64::default();
        assert!(model.is_mono_4lane_eligible(Tier::Ultra));
        model.strips[0].stages_m[0].ms_couple = 0.5;
        assert!(!model.is_mono_4lane_eligible(Tier::Lite));

        model.temporal_route.node1_tau_fb_48k = 12.0; // below 64 -> clamped to 64
        model.clamp_stability_bounds();
        assert_eq!(model.temporal_route.node1_tau_fb_48k, 64.0);

        let mut tq = TransportQuadF64::default();
        assert_eq!(
            TransportQuadF64::sanitize_lfo_lane_src_packed(0xF543),
            0x0043
        );
        tq.set_lfo_lane_src(0, 1);
        tq.set_lfo_lane_src(2, 9);
        assert_eq!(tq.lfo_lane_src(0), 1);
        assert_eq!(tq.lfo_lane_src(2), 0);
        tq.lfo_rate_hz = 4.0;
        tq.lfo_rate_ratio = [1.0, 0.5, 2.0, 0.0];
        let cb = [2.5, 0.0, 0.0, 0.0];
        assert!((tq.effective_lane_lfo_hz(0, &cb) - 2.5).abs() < 1.0e-12);
        assert!((tq.effective_lane_lfo_hz(2, &cb) - 8.0).abs() < 1.0e-12);
        tq.canonicalize_lfo_rate_and_ratios();
        assert!((tq.lfo_rate_hz - 8.0).abs() < 1.0e-12);

        let pairs = StereoTrainingPairs {
            in_l: &[0.0; 10],
            in_r: &[0.0; 8],
            target_l: &[0.0; 9],
            target_r: &[0.0; 12],
        };
        assert_eq!(pairs.aligned_len(), 8);
    }
}
