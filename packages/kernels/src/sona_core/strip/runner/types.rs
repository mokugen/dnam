//! State, parameter, mode, and causal 3-source Mid/Side Strip-Highway ingress types for
//! `SONA v5.0` homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strips (`ADR-0030`,
//! `ref[arch.tiers.state-ram]`, `ref[arch.topology.io-router]`,
//! `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-m.kautz.coupled-form]`).
//!
//! Active-hot state layout (`StripHotStateStereo8<InterleavedStereo8<GpuVec4>>` == `912 B` exact):
//! - `6 x (s1, s2)` for `L_0..L_5` (`4` cell stages + coupled `[L_4 -> M_4 -> L_5]`): `384 B`
//! - `4 x e` for `D_0..D_3`: `128 B`
//! - `4 x (adaa_prev, d_prev, play_prev)` for `S_0..S_3`: `384 B`
//! - `l2_ro_delay: [[f32; 2]; 2]` (`z^-1@1x/2x` or `z^-2@4x` pre-contracted `L_2` readout): `16 B`
//!
//! Total = `912 B`. Mono `StripHotStateMono4<GpuVec4>` = `456 B`. Base `W_ro[2][28]` = `224 B`.

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, SONA_V5_BYPASS_1X_PDC, SONA_V5_CELLS_PER_STRIP,
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_L5_READOUT_OFFSET, SONA_V5_LANES_PER_CHANNEL,
    SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_4X_PDC, SONA_V5_STAGES_D, SONA_V5_STAGES_L,
    SONA_V5_STAGES_S, SONA_V5_STEREO_LANES_PER_STRIP, StereoVec8, canonicalize_zero_f32_bits,
    exp2_clamped5_f32,
};
use crate::sona_core::strip::dyn_d::DynDParams4;
use crate::sona_core::strip::mix_m::MixMParams;
use crate::sona_core::strip::shape_s::{
    ShapeSMasterBox2StateMono4, ShapeSMasterBox2StateStereo8, ShapeSParams4,
};
use crate::sona_core::tpt_svf::{MAX_LTV_TPT_G, MIN_TPT_G, SonaToneFolded3, TptSvfLtvParams4};

const STEREO_VEC8_BYTES: usize = SONA_V5_STEREO_LANES_PER_STRIP * 4;
const MONO_VEC4_BYTES: usize = SONA_V5_LANES_PER_CHANNEL * 4;

/// Active-hot stereo strip state footprint in bytes (`912 B` exact, `ref[arch.tiers.state-ram]`).
pub const SONA_V5_STRIP_HOT_STATE_BYTES: usize = 2 * SONA_V5_STAGES_L * STEREO_VEC8_BYTES
    + SONA_V5_STAGES_D * STEREO_VEC8_BYTES
    + 3 * SONA_V5_STAGES_S * STEREO_VEC8_BYTES
    + 16;

/// Active-hot mono `1 -> 1` strip state footprint in bytes (`456 B` exact).
pub const SONA_V5_STRIP_HOT_STATE_MONO_BYTES: usize = 2 * SONA_V5_STAGES_L * MONO_VEC4_BYTES
    + SONA_V5_STAGES_D * MONO_VEC4_BYTES
    + 3 * SONA_V5_STAGES_S * MONO_VEC4_BYTES
    + 8;

/// Base `f32` strip linear readout `W_ro[2][28]` footprint in bytes (`224 B` exact).
pub const SONA_V5_STRIP_W_RO_BYTES: usize = 2 * SONA_V5_FEATURES_PER_STRIP * 4;

/// Core oversampling execution mode for a `SONA v5.0` homogeneous strip (`ref[arch.tiers.efficiency]`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum StripCoreMode {
    /// `1x` direct core (`352.8..384 kHz` host bypass + `SHARP3`, `Box2` off, `L_2` binomial `[1,2,1]/4`, `PDC = 3`).
    Bypass1x,
    /// `Live 2x` (`HB31_LIVE` + `DECIM47_LIVE`, `Box2` off, `L_2` binomial `[1,2,1]/4`, `PDC = 20`).
    Live2x,
    /// `Master 4x` (`HB63 + z^-1 + HB23 + DECIM63_MASTER + Box2`, `L_2` binomial `[1,4,6,4,1]/16`, `PDC = 38`).
    Master4x,
}

impl StripCoreMode {
    /// Core subsamples per host frame (`1`, `2`, or `4`).
    #[inline]
    #[must_use]
    pub const fn subsamples_per_frame(self) -> usize {
        match self {
            Self::Bypass1x => 1,
            Self::Live2x => 2,
            Self::Master4x => 4,
        }
    }

    /// Core subsamples per 4-frame causal micro-chunk (`4`, `8`, or `16`).
    #[inline]
    #[must_use]
    pub const fn subsamples_per_chunk4(self) -> usize {
        4 * self.subsamples_per_frame()
    }

    /// Exact integer host-rate latency `PDC` in `1x` samples (`3`, `20`, or `38`).
    #[inline]
    #[must_use]
    pub const fn core_pdc_1x(self) -> usize {
        match self {
            Self::Bypass1x => SONA_V5_BYPASS_1X_PDC,
            Self::Live2x => SONA_V5_LIVE_2X_PDC,
            Self::Master4x => SONA_V5_MASTER_4X_PDC,
        }
    }
}

/// Three-source causal voltage-normalized Mid/Side projection weights for Strip-Highway ingress
/// `(u_in, s_core_<t, v_T)` (`ADR-0030`, `ref[arch.topology.io-router]`, `ref[dsp.crossbar.top-of-frame]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripHighwayWeights<V: KernelVec4> {
    /// Per-lane Mid projection weights for host input `u_in` at `f_{s,core}`.
    pub w_in_mid: V,
    /// Per-lane Side projection weights for host input `u_in` at `f_{s,core}`.
    pub w_in_side: V,
    /// Per-lane Mid projection weights for frozen lower-tier core output `s_core_<t` at `f_{s,core}`.
    pub w_hwy_mid: V,
    /// Per-lane Side projection weights for frozen lower-tier core output `s_core_<t` at `f_{s,core}`.
    pub w_hwy_side: V,
    /// Per-lane Mid projection weights for causal `1x` `T` return `v_T` upsampled to `f_{s,core}`.
    pub w_vt_mid: V,
    /// Per-lane Side projection weights for causal `1x` `T` return `v_T` upsampled to `f_{s,core}`.
    pub w_vt_side: V,
}

impl<V: KernelVec4> StripHighwayWeights<V> {
    /// Unity lane-0 ingress on `u_in` (`w_in_mid = w_in_side = [1, 0, 0, 0]`, `s_core_<t` and `v_T` zeroed).
    #[inline]
    #[must_use]
    pub fn identity_u_in_lane0() -> Self {
        let lane0 = V::from_array([1.0, 0.0, 0.0, 0.0]);
        let zero = V::zero();
        Self {
            w_in_mid: lane0,
            w_in_side: lane0,
            w_hwy_mid: zero,
            w_hwy_side: zero,
            w_vt_mid: zero,
            w_vt_side: zero,
        }
    }
}

/// Three-source causal stereo `[L, R]` Strip-Highway ingress signals at core rate `f_{s,core}`
/// (`ref[arch.topology.io-router]`, `ref[dsp.crossbar.top-of-frame]`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StripHighwayInStereo {
    /// Host core-rate stereo input `[u_L, u_R]`.
    pub u_in: [f32; 2],
    /// Frozen lower-tier core output sum `[s_core_L, s_core_R]` at `f_{s,core}` (`[0.0; 2]` on `Lite`).
    pub s_core_lt: [f32; 2],
    /// Causal top-of-frame temporal return `[v_T_L, v_T_R]` upsampled to `f_{s,core}`.
    pub v_t: [f32; 2],
}

impl StripHighwayInStereo {
    /// Constructs a silent `+0.0` ingress frame across all three sources.
    #[inline(always)]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            u_in: [0.0; 2],
            s_core_lt: [0.0; 2],
            v_t: [0.0; 2],
        }
    }

    /// Constructs a host-only ingress frame with `s_core_lt = [0.0; 2]` and `v_t = [0.0; 2]`.
    #[inline(always)]
    #[must_use]
    pub const fn from_u_in(u_in: [f32; 2]) -> Self {
        Self {
            u_in,
            s_core_lt: [0.0; 2],
            v_t: [0.0; 2],
        }
    }
}

/// Three-source causal `1 -> 1` mono Strip-Highway ingress signals at core rate `f_{s,core}` (`REQ-7.4`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct StripHighwayInMono {
    /// Host core-rate mono input `u_in`.
    pub u_in: f32,
    /// Frozen lower-tier mono core output sum `s_core_<t` at `f_{s,core}` (`0.0` on `Lite`).
    pub s_core_lt: f32,
    /// Causal top-of-frame mono temporal return `v_T` upsampled to `f_{s,core}`.
    pub v_t: f32,
}

impl StripHighwayInMono {
    /// Constructs a silent `+0.0` mono ingress frame across all three sources.
    #[inline(always)]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            u_in: 0.0,
            s_core_lt: 0.0,
            v_t: 0.0,
        }
    }

    /// Constructs a host-only mono ingress frame with `s_core_lt = 0.0` and `v_t = 0.0`.
    #[inline(always)]
    #[must_use]
    pub const fn from_u_in(u_in: f32) -> Self {
        Self {
            u_in,
            s_core_lt: 0.0,
            v_t: 0.0,
        }
    }
}

/// Zero-copy `M`-subsample stereo Strip-Highway ingress slices for stage-major micro-chunk runners.
#[derive(Copy, Clone, Debug)]
pub struct StripHighwayChunkStereo<'a, const M: usize> {
    pub u_in: &'a [[f32; 2]; M],
    pub s_core_lt: &'a [[f32; 2]; M],
    pub v_t: &'a [[f32; 2]; M],
}

impl<'a, const M: usize> StripHighwayChunkStereo<'a, M> {
    /// Constructs a host-only `M`-subsample chunk with `s_core_lt` and `v_t` bound to `+0.0`.
    #[inline(always)]
    #[must_use]
    pub const fn from_u_in(u_in: &'a [[f32; 2]; M]) -> Self {
        Self {
            u_in,
            s_core_lt: &[[0.0; 2]; M],
            v_t: &[[0.0; 2]; M],
        }
    }
}

/// Zero-copy `M`-subsample mono Strip-Highway ingress slices for stage-major micro-chunk runners.
#[derive(Copy, Clone, Debug)]
pub struct StripHighwayChunkMono<'a, const M: usize> {
    pub u_in: &'a [f32; M],
    pub s_core_lt: &'a [f32; M],
    pub v_t: &'a [f32; M],
}

impl<'a, const M: usize> StripHighwayChunkMono<'a, M> {
    /// Constructs a host-only `M`-subsample mono chunk with `s_core_lt` and `v_t` bound to `+0.0`.
    #[inline(always)]
    #[must_use]
    pub const fn from_u_in(u_in: &'a [f32; M]) -> Self {
        Self {
            u_in,
            s_core_lt: &[0.0; M],
            v_t: &[0.0; M],
        }
    }
}

/// Parameters for one homogeneous `[L -> M -> D -> S]` cell inside a `SONA v5.0` strip.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripCellParams4<V: KernelVec4> {
    pub l: TptSvfLtvParams4<V>,
    pub l_tone: SonaToneFolded3<V>,
    pub m: MixMParams,
    pub d: DynDParams4<V>,
    pub s: ShapeSParams4<V>,
}

impl<V: KernelVec4> StripCellParams4<V> {
    /// Transparent delay-matched linear identity cell (`L = direct`, `M = I`, `D = I`, `S = lin_mix 1`).
    #[inline]
    #[must_use]
    pub fn identity_bypass() -> Self {
        Self {
            l: TptSvfLtvParams4::lti(V::splat(0.25), V::splat(2.0)),
            l_tone: SonaToneFolded3::direct_only(),
            m: MixMParams::identity(),
            d: DynDParams4::identity(),
            s: ShapeSParams4::identity_bypass(),
        }
    }
}

/// Complete hoisted parameters for one `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip
/// (`ref[dsp.op-n.core.interblock-tiles]`, `ref[arch.tiers.state-ram]`, `ref[dsp.op-m.kautz.coupled-form]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripParamsV5<V: KernelVec4> {
    /// Voltage-normalized Mid projection weights `[4]` for host input `u_in`.
    pub w_in_mid: V,
    /// Voltage-normalized Side projection weights `[4]` for host input `u_in`.
    pub w_in_side: V,
    /// Voltage-normalized Mid projection weights `[4]` for frozen lower-tier `s_core_<t`.
    pub w_hwy_mid: V,
    /// Voltage-normalized Side projection weights `[4]` for frozen lower-tier `s_core_<t`.
    pub w_hwy_side: V,
    /// Voltage-normalized Mid projection weights `[4]` for causal `1x` `T` return `v_T`.
    pub w_vt_mid: V,
    /// Voltage-normalized Side projection weights `[4]` for causal `1x` `T` return `v_T`.
    pub w_vt_side: V,
    /// Four homogeneous `[L_c -> M_c -> D_c -> S_c]` cells (`c in 0..4`).
    pub cells: [StripCellParams4<V>; SONA_V5_CELLS_PER_STRIP],
    /// Post-`S_3` modal stage `L_4` (`TPT-SVF`, `0 B` completion delay, `8` `[LP, BP]` readout taps).
    pub l4: TptSvfLtvParams4<V>,
    /// Folded 3-tap combination `y_{L_4} = c_u * u + c_lp * LP_4 + c_bp * BP_4` feeding `M_4`
    /// (realizing unitary all-pass `u - 2 * k_4 * BP_4` when `c_u = 1, c_lp = 0, c_bp = -2 * k_4`).
    pub l4_tone: SonaToneFolded3<V>,
    /// Post-`S_3` contractive `4x4` + `ms_couple` modal coupling mixer `M_4` (`u_{L_5} = M_4 y_{L_4}`).
    pub m4: MixMParams,
    /// Terminal post-`S_3` modal stage `L_5` (`TPT-SVF`, `0 B` completion delay, `12` `[LP, BP, HP]` taps).
    pub l5: TptSvfLtvParams4<V>,
    /// Base `f32` linear readout `W_ro[ch][28]` (`224 B` exact: `0..8` = `L_2 [LP, BP]`,
    /// `8..16` = `L_4 [LP, BP]`, `16..28` = `L_5 [LP, BP, HP]`, `ch = 0` Left, `ch = 1` Right).
    pub w_ro: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Scalar strip routing gate `g_strip[s]` (`0.0` at step-0 wire-snapped boosting).
    pub g_strip: f32,
}

#[inline(always)]
fn scale_g_base_octaves<V: KernelVec4>(g_base: V, z_oct: V) -> V {
    let g_a = g_base.to_array();
    let z_a = z_oct.to_array();
    let mut out = [0.0_f32; 4];
    let mut i = 0_usize;
    while i < 4 {
        let base = if g_a[i].is_nan() { MIN_TPT_G } else { g_a[i] };
        let oct = if z_a[i].is_nan() { 0.0 } else { z_a[i] };
        out[i] = (base * exp2_clamped5_f32(oct)).clamp(MIN_TPT_G, MAX_LTV_TPT_G);
        i += 1;
    }
    V::from_array(out)
}

impl<V: KernelVec4> StripParamsV5<V> {
    /// Transparent stereo identity bypass strip with lane 0 unity readout on `L_5`
    /// (`LP_5 + 2*BP_5 + HP_5 == u` for `k = 2.0` at `L_5`).
    #[inline]
    #[must_use]
    pub fn identity_bypass() -> Self {
        let mut w_ro = [[0.0_f32; SONA_V5_FEATURES_PER_STRIP]; 2];
        w_ro[0][SONA_V5_L5_READOUT_OFFSET] = 1.0;
        w_ro[0][SONA_V5_L5_READOUT_OFFSET + 4] = 2.0;
        w_ro[0][SONA_V5_L5_READOUT_OFFSET + 8] = 1.0;
        w_ro[1][SONA_V5_L5_READOUT_OFFSET] = 1.0;
        w_ro[1][SONA_V5_L5_READOUT_OFFSET + 4] = 2.0;
        w_ro[1][SONA_V5_L5_READOUT_OFFSET + 8] = 1.0;
        let hwy = StripHighwayWeights::identity_u_in_lane0();
        Self {
            w_in_mid: hwy.w_in_mid,
            w_in_side: hwy.w_in_side,
            w_hwy_mid: hwy.w_hwy_mid,
            w_hwy_side: hwy.w_hwy_side,
            w_vt_mid: hwy.w_vt_mid,
            w_vt_side: hwy.w_vt_side,
            cells: [StripCellParams4::identity_bypass(); SONA_V5_CELLS_PER_STRIP],
            l4: TptSvfLtvParams4::lti(V::splat(0.25), V::splat(2.0)),
            l4_tone: SonaToneFolded3::direct_only(),
            m4: MixMParams::identity(),
            l5: TptSvfLtvParams4::lti(V::splat(0.25), V::splat(2.0)),
            w_ro,
            g_strip: 1.0,
        }
    }

    /// Bundles the 6 Mid/Side Strip-Highway ingress weight vectors.
    #[inline(always)]
    #[must_use]
    pub fn highway_weights(&self) -> StripHighwayWeights<V> {
        StripHighwayWeights {
            w_in_mid: self.w_in_mid,
            w_in_side: self.w_in_side,
            w_hwy_mid: self.w_hwy_mid,
            w_hwy_side: self.w_hwy_side,
            w_vt_mid: self.w_vt_mid,
            w_vt_side: self.w_vt_side,
        }
    }

    /// Applies `3 kHz` `z_stage` octave offsets across all `6` `L` stages (`L_0..L_5`, including
    /// coupled `[L_4 -> M_4 -> L_5]`) at `0 B` extra hot state (`0 FDIV`, `ref[dsp.op-n.core.control-sensitivity]`).
    #[inline]
    pub fn apply_l_z_stage_octaves(&mut self, z_oct_l0_to_l5: &[V; SONA_V5_STAGES_L]) {
        let mut c = 0_usize;
        while c < SONA_V5_CELLS_PER_STRIP {
            self.cells[c].l.g_base =
                scale_g_base_octaves(self.cells[c].l.g_base, z_oct_l0_to_l5[c]);
            c += 1;
        }
        self.l4.g_base = scale_g_base_octaves(self.l4.g_base, z_oct_l0_to_l5[4]);
        self.l5.g_base = scale_g_base_octaves(self.l5.g_base, z_oct_l0_to_l5[5]);
    }
}

/// Active-hot recursive state for one stereo `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip
/// (`912 B` exact for `InterleavedStereo8<GpuVec4>`, `ref[arch.tiers.state-ram]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripHotStateStereo8<S: StereoVec8> {
    pub l_s1: [S; SONA_V5_STAGES_L],
    pub l_s2: [S; SONA_V5_STAGES_L],
    pub d_env: [S; SONA_V5_STAGES_D],
    pub s_adaa_prev: [S; SONA_V5_STAGES_S],
    pub s_d_prev: [S; SONA_V5_STAGES_S],
    pub s_play_prev: [S; SONA_V5_STAGES_S],
    /// Pre-contracted `L_2` readout delay (`[0] = m - 1`, `[1] = m - 2`; `16 B` via Theorem 1).
    pub l2_ro_delay: [[f32; 2]; 2],
}

impl<S: StereoVec8> StripHotStateStereo8<S> {
    /// Initializes all integrators, envelopes, endpoints, play states, and readout delays at exact `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            l_s1: [S::zero(); SONA_V5_STAGES_L],
            l_s2: [S::zero(); SONA_V5_STAGES_L],
            d_env: [S::zero(); SONA_V5_STAGES_D],
            s_adaa_prev: [S::zero(); SONA_V5_STAGES_S],
            s_d_prev: [S::zero(); SONA_V5_STAGES_S],
            s_play_prev: [S::zero(); SONA_V5_STAGES_S],
            l2_ro_delay: [[0.0; 2]; 2],
        }
    }
}

/// Active-hot recursive state for one 4-lane mono `1 -> 1` strip (`456 B` exact for `GpuVec4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripHotStateMono4<V: KernelVec4> {
    pub l_s1: [V; SONA_V5_STAGES_L],
    pub l_s2: [V; SONA_V5_STAGES_L],
    pub d_env: [V; SONA_V5_STAGES_D],
    pub s_adaa_prev: [V; SONA_V5_STAGES_S],
    pub s_d_prev: [V; SONA_V5_STAGES_S],
    pub s_play_prev: [V; SONA_V5_STAGES_S],
    /// Pre-contracted `L_2` mono readout delay (`[0] = m - 1`, `[1] = m - 2`; `8 B`).
    pub l2_ro_delay: [f32; 2],
}

impl<V: KernelVec4> StripHotStateMono4<V> {
    /// Initializes all mono strip states at exact `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            l_s1: [V::zero(); SONA_V5_STAGES_L],
            l_s2: [V::zero(); SONA_V5_STAGES_L],
            d_env: [V::zero(); SONA_V5_STAGES_D],
            s_adaa_prev: [V::zero(); SONA_V5_STAGES_S],
            s_d_prev: [V::zero(); SONA_V5_STAGES_S],
            s_play_prev: [V::zero(); SONA_V5_STAGES_S],
            l2_ro_delay: [0.0; 2],
        }
    }
}

/// Cold `Master 4x` `Box2` quadrature and `L_2` binomial delay state (`272 B`, zero L1D cost in `Live 2x`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripMasterBox2StateStereo8<S: StereoVec8> {
    pub s_box2: [ShapeSMasterBox2StateStereo8<S>; SONA_V5_STAGES_S],
    /// Extended `L_2` readout history `[m - 3, m - 4]` for 5-tap binomial `[1, 4, 6, 4, 1] / 16` (`16 B`).
    pub l2_ro_delay_ext: [[f32; 2]; 2],
}

impl<S: StereoVec8> StripMasterBox2StateStereo8<S> {
    /// Initializes cold `Master 4x` `Box2` registers to `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            s_box2: [ShapeSMasterBox2StateStereo8::zero(); SONA_V5_STAGES_S],
            l2_ro_delay_ext: [[0.0; 2]; 2],
        }
    }
}

/// Cold `Master 4x` `Box2` quadrature and `L_2` binomial delay state for mono fast path (`136 B`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripMasterBox2StateMono4<V: KernelVec4> {
    pub s_box2: [ShapeSMasterBox2StateMono4<V>; SONA_V5_STAGES_S],
    /// Extended `L_2` mono readout history `[m - 3, m - 4]` for 5-tap binomial `[1, 4, 6, 4, 1] / 16` (`8 B`).
    pub l2_ro_delay_ext: [f32; 2],
}

impl<V: KernelVec4> StripMasterBox2StateMono4<V> {
    /// Initializes cold `Master 4x` mono `Box2` registers to `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            s_box2: [ShapeSMasterBox2StateMono4::zero(); SONA_V5_STAGES_S],
            l2_ro_delay_ext: [0.0; 2],
        }
    }
}

/// Per-subsample outputs of stereo strip step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripStepOutStereo8<V: KernelVec4> {
    /// Core-rate (`f_{s,core}`) stereo strip readout `[L, R]` scaled by `g_strip`, emitted into
    /// both frozen upper-tier Strip-Highway `s_core_<t` accumulation and `CoreOversampler` decimation.
    pub s_core_out: [f32; 2],
    /// Symmetric `D_0` stereo envelope `0.5 * (e_L + e_R)` exported to ControlBus `q_env[0..4]`.
    pub d0_sym_env: V,
}

/// Per-subsample outputs of mono strip step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripStepOutMono4<V: KernelVec4> {
    /// Core-rate (`f_{s,core}`) mono strip readout scaled by `g_strip`, emitted into both
    /// frozen upper-tier Strip-Highway `s_core_<t` accumulation and `CoreOversampler` decimation.
    pub s_core_out: f32,
    /// `D_0` envelope exported to ControlBus `q_env[0..4]`.
    pub d0_env: V,
}

const _: () = assert!(SONA_V5_STRIP_HOT_STATE_BYTES == 912);
const _: () = assert!(SONA_V5_STRIP_HOT_STATE_MONO_BYTES == 456);
const _: () = assert!(SONA_V5_STRIP_W_RO_BYTES == 224);
const _: () = assert!(
    core::mem::size_of::<StripHotStateStereo8<InterleavedStereo8<GpuVec4>>>()
        == SONA_V5_STRIP_HOT_STATE_BYTES
);
const _: () = assert!(
    core::mem::size_of::<StripHotStateMono4<GpuVec4>>() == SONA_V5_STRIP_HOT_STATE_MONO_BYTES
);
const _: () = assert!(
    core::mem::size_of::<[[f32; SONA_V5_FEATURES_PER_STRIP]; 2]>() == SONA_V5_STRIP_W_RO_BYTES
);

/// Single-source voltage-normalized Mid/Side strip input projection (`ref[arch.topology.io-router]`):
/// `u_mid = 0.5 * (L + R)`, `u_side = 0.5 * (L - R)`,
/// `x_L = w_in_mid * u_mid + w_in_side * u_side`, `x_R = w_in_mid * u_mid - w_in_side * u_side`.
#[inline(always)]
#[must_use]
pub fn project_ms_strip_input_stereo8<S: StereoVec8>(
    u_lr: [f32; 2],
    w_in_mid: S::Half,
    w_in_side: S::Half,
) -> S {
    let u_l = canonicalize_zero_f32_bits(u_lr[0]);
    let u_r = canonicalize_zero_f32_bits(u_lr[1]);
    let u_mid = S::Half::splat(0.5 * (u_l + u_r));
    let u_side = S::Half::splat(0.5 * (u_l - u_r));
    let base = w_in_mid.mul(u_mid);
    let x_l = base.fma(w_in_side, u_side).flush_recursive_state();
    let x_r = base.fms(w_in_side, u_side).flush_recursive_state();
    S::from_lr(x_l, x_r)
}

/// Single-source mono `1 -> 1` strip input projection (`x = w_in_mid * u`, `0-ULP` centered-stereo parity).
#[inline(always)]
#[must_use]
pub fn project_mono_strip_input_vec4<V: KernelVec4>(u: f32, w_in_mid: V) -> V {
    w_in_mid
        .mul(V::splat(canonicalize_zero_f32_bits(u)))
        .flush_recursive_state()
}

/// Causal 3-source voltage-normalized Mid/Side Strip-Highway ingress projection
/// (`(u_in, s_core_<t, v_T) -> 4L + 4R`, `ADR-0030`, `ref[arch.topology.io-router]`,
/// `ref[dsp.crossbar.top-of-frame]`):
/// - `mid_sum = w_in_mid * u_mid + w_hwy_mid * s_mid + w_vt_mid * v_mid`
/// - `side_sum = w_in_side * u_side + w_hwy_side * s_side + w_vt_side * v_side`
/// - `x_L = mid_sum + side_sum`, `x_R = mid_sum - side_sum`
///
/// Guarantees `0-ULP` bit-identity with [`project_mono_strip_highway_vec4`] whenever
/// `u_in[0] == u_in[1]`, `s_core_lt[0] == s_core_lt[1]`, and `v_t[0] == v_t[1]` (`REQ-7.4`).
#[inline(always)]
#[must_use]
pub fn project_ms_strip_highway_stereo8<S: StereoVec8>(
    hwy: StripHighwayInStereo,
    weights: &StripHighwayWeights<S::Half>,
) -> S {
    let u_l = canonicalize_zero_f32_bits(hwy.u_in[0]);
    let u_r = canonicalize_zero_f32_bits(hwy.u_in[1]);
    let s_l = canonicalize_zero_f32_bits(hwy.s_core_lt[0]);
    let s_r = canonicalize_zero_f32_bits(hwy.s_core_lt[1]);
    let v_l = canonicalize_zero_f32_bits(hwy.v_t[0]);
    let v_r = canonicalize_zero_f32_bits(hwy.v_t[1]);

    let u_mid = S::Half::splat(0.5 * (u_l + u_r));
    let u_side = S::Half::splat(0.5 * (u_l - u_r));
    let s_mid = S::Half::splat(0.5 * (s_l + s_r));
    let s_side = S::Half::splat(0.5 * (s_l - s_r));
    let v_mid = S::Half::splat(0.5 * (v_l + v_r));
    let v_side = S::Half::splat(0.5 * (v_l - v_r));

    let mid_sum = weights
        .w_in_mid
        .mul(u_mid)
        .fma(weights.w_hwy_mid, s_mid)
        .fma(weights.w_vt_mid, v_mid);
    let side_sum = weights
        .w_in_side
        .mul(u_side)
        .fma(weights.w_hwy_side, s_side)
        .fma(weights.w_vt_side, v_side);
    let x_l = mid_sum.add(side_sum).flush_recursive_state();
    let x_r = mid_sum.sub(side_sum).flush_recursive_state();
    S::from_lr(x_l, x_r)
}

/// Causal 3-source mono `1 -> 1` Strip-Highway ingress projection (`0-ULP` parity with centered
/// [`project_ms_strip_highway_stereo8`], `REQ-7.4`).
#[inline(always)]
#[must_use]
pub fn project_mono_strip_highway_vec4<V: KernelVec4>(
    hwy: StripHighwayInMono,
    weights: &StripHighwayWeights<V>,
) -> V {
    let u = V::splat(canonicalize_zero_f32_bits(hwy.u_in));
    let s = V::splat(canonicalize_zero_f32_bits(hwy.s_core_lt));
    let v = V::splat(canonicalize_zero_f32_bits(hwy.v_t));
    weights
        .w_in_mid
        .mul(u)
        .fma(weights.w_hwy_mid, s)
        .fma(weights.w_vt_mid, v)
        .flush_recursive_state()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[arch.tiers.state-ram]
    #[test]
    fn test_strip_v5_types_sizes_modes_and_highway_ms_projection_0ulp() {
        assert_eq!(
            core::mem::size_of::<StripHotStateStereo8<InterleavedStereo8<GpuVec4>>>(),
            912
        );
        assert_eq!(core::mem::size_of::<StripHotStateMono4<GpuVec4>>(), 456);
        assert_eq!(SONA_V5_STRIP_W_RO_BYTES, 224);
        assert_eq!(
            core::mem::size_of::<StripMasterBox2StateStereo8<InterleavedStereo8<GpuVec4>>>(),
            272
        );
        assert_eq!(
            core::mem::size_of::<StripMasterBox2StateMono4<GpuVec4>>(),
            136
        );
        assert_eq!(StripCoreMode::Bypass1x.core_pdc_1x(), 3);
        assert_eq!(StripCoreMode::Live2x.core_pdc_1x(), 20);
        assert_eq!(StripCoreMode::Master4x.core_pdc_1x(), 38);
        assert_eq!(StripCoreMode::Bypass1x.subsamples_per_chunk4(), 4);
        assert_eq!(StripCoreMode::Live2x.subsamples_per_chunk4(), 8);
        assert_eq!(StripCoreMode::Master4x.subsamples_per_chunk4(), 16);

        let w = StripHighwayWeights {
            w_in_mid: GpuVec4::from_array([0.8, -0.5, 1.2, 0.3]),
            w_in_side: GpuVec4::from_array([-0.4, 0.9, -0.7, 0.6]),
            w_hwy_mid: GpuVec4::from_array([-0.35, 0.65, -0.25, 0.5]),
            w_hwy_side: GpuVec4::from_array([0.55, -0.45, 0.3, -0.8]),
            w_vt_mid: GpuVec4::from_array([0.25, 0.4, -0.6, 0.15]),
            w_vt_side: GpuVec4::from_array([-0.3, -0.2, 0.5, -0.35]),
        };

        for &(u, s, v) in &[
            (0.0_f32, 0.0_f32, 0.0_f32),
            (-0.0, -0.0, -0.0),
            (0.73, -0.41, 0.19),
            (-1.25e6, 3.4e5, -8.1e4),
        ] {
            let xm = project_mono_strip_highway_vec4(
                StripHighwayInMono {
                    u_in: u,
                    s_core_lt: s,
                    v_t: v,
                },
                &w,
            );
            let xs = project_ms_strip_highway_stereo8::<InterleavedStereo8<GpuVec4>>(
                StripHighwayInStereo {
                    u_in: [u, u],
                    s_core_lt: [s, s],
                    v_t: [v, v],
                },
                &w,
            );
            assert_eq!(
                xm.to_array().map(f32::to_bits),
                xs.left.to_array().map(f32::to_bits)
            );
            assert_eq!(
                xm.to_array().map(f32::to_bits),
                xs.right.to_array().map(f32::to_bits)
            );
        }

        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.apply_l_z_stage_octaves(&[
            GpuVec4::zero(),
            GpuVec4::zero(),
            GpuVec4::zero(),
            GpuVec4::zero(),
            GpuVec4::splat(1.0),
            GpuVec4::splat(-1.0),
        ]);
        assert!((p.l4.g_base.to_array()[0] - 0.5).abs() < 1.0e-5);
        assert!((p.l5.g_base.to_array()[0] - 0.125).abs() < 1.0e-5);
    }
}
