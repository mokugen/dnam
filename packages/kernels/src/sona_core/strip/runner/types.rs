//! State, parameter, mode, and Mid/Side input-projection types for `SONA v5.0` homogeneous
//! `[L -> M -> D -> S] x 4 + L_4` strips (`ADR-0030`, `ref[arch.tiers.state-ram]`,
//! `ref[arch.topology.io-router]`, `ref[dsp.op-n.core.interblock-tiles]`).
//!
//! Active-hot state layout (`StripHotStateStereo8<InterleavedStereo8<GpuVec4>>` == `720 B` exact):
//! - `5 x (s1, s2)` for `L_0..L_4`: `320 B`
//! - `4 x e` for `D_0..D_3`: `128 B`
//! - `4 x (adaa_prev, d_prev)` for `S_0..S_3`: `256 B`
//! - `l2_ro_delay: [[f32; 2]; 2]` (`z^-1@1x/2x` or `z^-2@4x` pre-contracted `L_2` readout): `16 B`
//!
//! Total = `720 B`. Mono `StripHotStateMono4<GpuVec4>` = `360 B`. Base `W_ro[2][24]` = `192 B`.

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, SONA_V5_BYPASS_1X_PDC, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_LIVE_2X_PDC, SONA_V5_MASTER_4X_PDC, StereoVec8, canonicalize_zero_f32_bits,
};
use crate::sona_core::strip::dyn_d::DynDParams4;
use crate::sona_core::strip::mix_m::MixMParams;
use crate::sona_core::strip::shape_s::{
    ShapeSMasterBox2StateMono4, ShapeSMasterBox2StateStereo8, ShapeSParams4,
};
use crate::sona_core::tpt_svf::{SonaToneFolded3, TptSvfLtvParams4};

/// Active-hot stereo strip state footprint in bytes (`720 B` exact, `ref[arch.tiers.state-ram]`).
pub const SONA_V5_STRIP_HOT_STATE_BYTES: usize = 720;
/// Base `f32` strip linear readout `W_ro[2][24]` footprint in bytes (`192 B` exact).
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

/// Complete hoisted parameters for one `[L -> M -> D -> S] x 4 + L_4` strip
/// (`ref[dsp.op-n.core.interblock-tiles]`, `ref[arch.tiers.state-ram]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripParamsV5<V: KernelVec4> {
    /// Voltage-normalized Mid input projection weights `[4]` (`x_L/R = w_in_mid * u_mid +- w_in_side * u_side`).
    pub w_in_mid: V,
    /// Voltage-normalized Side input projection weights `[4]`.
    pub w_in_side: V,
    /// Four homogeneous `[L_c -> M_c -> D_c -> S_c]` cells (`c in 0..4`).
    pub cells: [StripCellParams4<V>; 4],
    /// Terminal `L_4` (`TPT-SVF` post-shaper stage, `0 B` completion delay).
    pub l4: TptSvfLtvParams4<V>,
    /// Base `f32` linear readout `W_ro[ch][24]` (`192 B` exact: `0..12` = `L_2 [LP, BP, HP]`,
    /// `12..24` = `L_4 [LP, BP, HP]`, `ch = 0` Left, `ch = 1` Right).
    pub w_ro: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Scalar strip routing gate `g_strip[s]` (`0.0` at step-0 wire-snapped boosting).
    pub g_strip: f32,
}

impl<V: KernelVec4> StripParamsV5<V> {
    /// Transparent stereo identity bypass strip with lane 0 unity readout on `L_4`
    /// (`LP + 2*BP + HP == u` for `k = 2.0` at `L_4`).
    #[inline]
    #[must_use]
    pub fn identity_bypass() -> Self {
        let mut w_ro = [[0.0_f32; SONA_V5_FEATURES_PER_STRIP]; 2];
        w_ro[0][12] = 1.0;
        w_ro[0][16] = 2.0;
        w_ro[0][20] = 1.0;
        w_ro[1][12] = 1.0;
        w_ro[1][16] = 2.0;
        w_ro[1][20] = 1.0;
        Self {
            w_in_mid: V::from_array([1.0, 0.0, 0.0, 0.0]),
            w_in_side: V::from_array([1.0, 0.0, 0.0, 0.0]),
            cells: [StripCellParams4::identity_bypass(); 4],
            l4: TptSvfLtvParams4::lti(V::splat(0.25), V::splat(2.0)),
            w_ro,
            g_strip: 1.0,
        }
    }
}

/// Active-hot recursive state for one stereo `[L -> M -> D -> S] x 4 + L_4` strip
/// (`720 B` exact for `InterleavedStereo8<GpuVec4>`, `ref[arch.tiers.state-ram]`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripHotStateStereo8<S: StereoVec8> {
    pub l_s1: [S; 5],
    pub l_s2: [S; 5],
    pub d_env: [S; 4],
    pub s_adaa_prev: [S; 4],
    pub s_d_prev: [S; 4],
    /// Pre-contracted `L_2` readout delay (`[0] = m - 1`, `[1] = m - 2`; `16 B` via Theorem 1).
    pub l2_ro_delay: [[f32; 2]; 2],
}

impl<S: StereoVec8> StripHotStateStereo8<S> {
    /// Initializes all integrators, envelopes, endpoints, and readout delays at exact `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            l_s1: [S::zero(); 5],
            l_s2: [S::zero(); 5],
            d_env: [S::zero(); 4],
            s_adaa_prev: [S::zero(); 4],
            s_d_prev: [S::zero(); 4],
            l2_ro_delay: [[0.0; 2]; 2],
        }
    }
}

/// Active-hot recursive state for one 4-lane mono `1 -> 1` strip (`360 B` exact for `GpuVec4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripHotStateMono4<V: KernelVec4> {
    pub l_s1: [V; 5],
    pub l_s2: [V; 5],
    pub d_env: [V; 4],
    pub s_adaa_prev: [V; 4],
    pub s_d_prev: [V; 4],
    /// Pre-contracted `L_2` mono readout delay (`[0] = m - 1`, `[1] = m - 2`; `8 B`).
    pub l2_ro_delay: [f32; 2],
}

impl<V: KernelVec4> StripHotStateMono4<V> {
    /// Initializes all mono strip states at exact `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            l_s1: [V::zero(); 5],
            l_s2: [V::zero(); 5],
            d_env: [V::zero(); 4],
            s_adaa_prev: [V::zero(); 4],
            s_d_prev: [V::zero(); 4],
            l2_ro_delay: [0.0; 2],
        }
    }
}

/// Cold `Master 4x` `Box2` quadrature and `L_2` binomial delay state (`272 B`, zero L1D cost in `Live 2x`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripMasterBox2StateStereo8<S: StereoVec8> {
    pub s_box2: [ShapeSMasterBox2StateStereo8<S>; 4],
    /// Extended `L_2` readout history `[m - 3, m - 4]` for 5-tap binomial `[1, 4, 6, 4, 1] / 16` (`16 B`).
    pub l2_ro_delay_ext: [[f32; 2]; 2],
}

impl<S: StereoVec8> StripMasterBox2StateStereo8<S> {
    /// Initializes cold `Master 4x` `Box2` registers to `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            s_box2: [ShapeSMasterBox2StateStereo8::zero(); 4],
            l2_ro_delay_ext: [[0.0; 2]; 2],
        }
    }
}

/// Cold `Master 4x` `Box2` quadrature and `L_2` binomial delay state for mono fast path (`136 B`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripMasterBox2StateMono4<V: KernelVec4> {
    pub s_box2: [ShapeSMasterBox2StateMono4<V>; 4],
    /// Extended `L_2` mono readout history `[m - 3, m - 4]` for 5-tap binomial `[1, 4, 6, 4, 1] / 16` (`8 B`).
    pub l2_ro_delay_ext: [f32; 2],
}

impl<V: KernelVec4> StripMasterBox2StateMono4<V> {
    /// Initializes cold `Master 4x` mono `Box2` registers to `+0.0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            s_box2: [ShapeSMasterBox2StateMono4::zero(); 4],
            l2_ro_delay_ext: [0.0; 2],
        }
    }
}

/// Per-subsample outputs of stereo strip step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripStepOutStereo8<S: StereoVec8> {
    /// Stereo strip output `[L, R]` scaled by `g_strip`.
    pub out: [f32; 2],
    /// Output of `Cell 1` (`S_1`) tapped before `Node 1` injection (`tau_fb >= 64`).
    pub s1_out: S,
    /// Symmetric `D_0` stereo envelope `0.5 * (e_L + e_R)` exported to ControlBus `q_env[0..4]`.
    pub d0_sym_env: S::Half,
}

/// Per-subsample outputs of mono strip step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripStepOutMono4<V: KernelVec4> {
    /// Mono strip output scaled by `g_strip`.
    pub out: f32,
    /// Output of `Cell 1` (`S_1`) tapped before `Node 1` injection.
    pub s1_out: V,
    /// `D_0` envelope exported to ControlBus `q_env[0..4]`.
    pub d0_env: V,
}

const _: () = assert!(
    core::mem::size_of::<StripHotStateStereo8<InterleavedStereo8<GpuVec4>>>()
        == SONA_V5_STRIP_HOT_STATE_BYTES
);
const _: () = assert!(core::mem::size_of::<StripHotStateMono4<GpuVec4>>() == 360);
const _: () = assert!(
    core::mem::size_of::<[[f32; SONA_V5_FEATURES_PER_STRIP]; 2]>() == SONA_V5_STRIP_W_RO_BYTES
);

/// Voltage-normalized Mid/Side strip input projection (`ref[arch.topology.io-router]`):
/// `u_mid = 0.5 * (L + R)`, `u_side = 0.5 * (L - R)`,
/// `x_L = w_in_mid * u_mid + w_in_side * u_side`, `x_R = w_in_mid * u_mid - w_in_side * u_side`.
///
/// Guarantees `0-ULP` parity with [`project_mono_strip_input_vec4`] whenever `u_l == u_r` (`REQ-7.4`).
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
    let x_l = base.fma(w_in_side, u_side);
    let x_r = base.fms(w_in_side, u_side);
    S::from_lr(x_l, x_r)
}

/// Mono `1 -> 1` strip input projection (`x = w_in_mid * u`, `0-ULP` parity with centered stereo).
#[inline(always)]
#[must_use]
pub fn project_mono_strip_input_vec4<V: KernelVec4>(u: f32, w_in_mid: V) -> V {
    w_in_mid.mul(V::splat(canonicalize_zero_f32_bits(u)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_v5_types_sizes_modes_and_ms_projection_0ulp() {
        assert_eq!(
            core::mem::size_of::<StripHotStateStereo8<InterleavedStereo8<GpuVec4>>>(),
            720
        );
        assert_eq!(core::mem::size_of::<StripHotStateMono4<GpuVec4>>(), 360);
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

        let wm = GpuVec4::from_array([0.8, -0.5, 1.2, 0.3]);
        let ws = GpuVec4::from_array([0.4, 0.9, -0.7, 0.6]);
        let xm = project_mono_strip_input_vec4(0.73, wm);
        let xs =
            project_ms_strip_input_stereo8::<InterleavedStereo8<GpuVec4>>([0.73, 0.73], wm, ws);
        assert_eq!(
            xm.to_array().map(f32::to_bits),
            xs.left.to_array().map(f32::to_bits)
        );
        assert_eq!(
            xm.to_array().map(f32::to_bits),
            xs.right.to_array().map(f32::to_bits)
        );
    }
}
