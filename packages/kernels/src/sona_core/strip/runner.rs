//! `SONA v5.0` homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip single-subsample
//! step and Strip-Major 4-frame micro-chunk runners (`StereoVec8` 8-lane stereo + `KernelVec4`
//! 4-lane mono `1 -> 1` fast path; `ADR-0030`, `ref[dsp.op-n.core.matryoshka-blocks]`,
//! `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-n.core.stereo-simd]`,
//! `ref[arch.topology.io-router]`, `ref[dsp.op-m.kautz.coupled-form]`).
//!
//! Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero `FDIV`/`FSQRT`/`IDIV`/`libm`, and
//! `spirv-unknown-naga-wgsl`-clean.

mod chunk_fast;
mod chunk_fast_mono;
mod step;
pub mod types;

pub use step::{step_strip_v5_mono4, step_strip_v5_stereo8};
pub use types::{
    SONA_V5_STRIP_HOT_STATE_BYTES, SONA_V5_STRIP_HOT_STATE_MONO_BYTES, SONA_V5_STRIP_W_RO_BYTES,
    StripCellParams4, StripCoreMode, StripHighwayChunkMono, StripHighwayChunkStereo,
    StripHighwayInMono, StripHighwayInStereo, StripHighwayWeights, StripHotStateMono4,
    StripHotStateStereo8, StripMasterBox2StateMono4, StripMasterBox2StateStereo8, StripParamsV5,
    StripStepOutMono4, StripStepOutStereo8, project_mono_strip_highway_vec4,
    project_mono_strip_input_vec4, project_ms_strip_highway_stereo8,
    project_ms_strip_input_stereo8,
};

use crate::simd::{KernelVec4, StereoVec8};

/// Strip-Major register-pinned micro-chunk runner across `M` core subsamples (`M = 4` @ `1x`,
/// `M = 8` @ `Live 2x`, `M = 16` @ `Master 4x`), pinning each stage's state in local registers
/// across all `M` subsamples and returning `(s_core_out, last_d0_sym_env)`
/// (`ref[dsp.op-n.core.stereo-simd]`).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_stereo8<S: StereoVec8, const M: usize>(
    highway: StripHighwayChunkStereo<'_, M>,
    p_carrier: &[S; M],
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> ([[f32; 2]; M], S::Half) {
    let (out, last_d0, _) = chunk_fast::run_strip_v5_chunk_stereo8_inner(
        highway,
        p_carrier,
        mode,
        state,
        master_box2,
        params,
    );
    (out, last_d0)
}

/// Stage-Major register-pinned stereo micro-chunk runner returning `(s_core_out, sum_d0_sym_env)`
/// for `Strip 0` CIC envelope accumulation (`0-ULP` parity with `M` sequential [`step_strip_v5_stereo8`]).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_stereo8_d0_sum<S: StereoVec8, const M: usize>(
    highway: StripHighwayChunkStereo<'_, M>,
    p_carrier: &[S; M],
    mode: StripCoreMode,
    state: &mut StripHotStateStereo8<S>,
    master_box2: Option<&mut StripMasterBox2StateStereo8<S>>,
    params: &StripParamsV5<S::Half>,
) -> ([[f32; 2]; M], S::Half) {
    let (out, _, sum_d0) = chunk_fast::run_strip_v5_chunk_stereo8_inner(
        highway,
        p_carrier,
        mode,
        state,
        master_box2,
        params,
    );
    (out, sum_d0)
}

/// Strip-Major register-pinned 4-lane mono `1 -> 1` micro-chunk runner (`0-ULP` parity with
/// [`run_strip_v5_chunk_stereo8`] when all 3 highway inputs are centered and `ms_couple == 0`,
/// `REQ-7.4`).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_mono4<V: KernelVec4, const M: usize>(
    highway: StripHighwayChunkMono<'_, M>,
    p_carrier: &[V; M],
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> ([f32; M], V) {
    let (out, last_d0, _) = chunk_fast_mono::run_strip_v5_chunk_mono4_inner(
        highway,
        p_carrier,
        mode,
        state,
        master_box2,
        params,
    );
    (out, last_d0)
}

/// Stage-Major register-pinned mono micro-chunk runner returning `(s_core_out, sum_d0_env)` for
/// `Strip 0` CIC envelope accumulation (`0-ULP` parity with `M` sequential [`step_strip_v5_mono4`]).
#[inline]
#[must_use]
pub fn run_strip_v5_chunk_mono4_d0_sum<V: KernelVec4, const M: usize>(
    highway: StripHighwayChunkMono<'_, M>,
    p_carrier: &[V; M],
    mode: StripCoreMode,
    state: &mut StripHotStateMono4<V>,
    master_box2: Option<&mut StripMasterBox2StateMono4<V>>,
    params: &StripParamsV5<V>,
) -> ([f32; M], V) {
    let (out, _, sum_d0) = chunk_fast_mono::run_strip_v5_chunk_mono4_inner(
        highway,
        p_carrier,
        mode,
        state,
        master_box2,
        params,
    );
    (out, sum_d0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{
        DECIM47_TABLE_COUNT, GpuVec4, InterleavedStereo8, SONA_V5_FEATURES_PER_STRIP,
        SONA_V5_L2_READOUT_OFFSET, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
        UnifiedLogKneeVcaParams, decim47_live_table_index, decim63_master_table_index,
        os_rate_bracket_from_sr_hz, sharp3_table_index,
    };
    use crate::sona_core::os2x_hbfir::{
        Decim47Downsampler2Ch, Decim63Downsampler2Ch, HbFir23Downsampler2Ch,
        HbFir23UpsamplerStereo, HbFir31UpsamplerStereo, HbFir63UpsamplerStereo, Sharpener3Stereo,
    };
    use crate::sona_core::strip::dyn_d::{DynDParams4, UnifiedLogKneeVcaParamsVec4};
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::shape_s::ShapeSParams4;
    use crate::sona_core::tpt_svf::{SonaToneFolded3, prewarp_tan_pi_f_over_fs_f32};
    use proptest::prelude::*;

    fn measure_group_delay_phase_err_deg(
        mode: StripCoreMode,
        lin_mix: f32,
        readout_branch: u8,
    ) -> f64 {
        let mut params = StripParamsV5::<GpuVec4>::identity_bypass();
        for c in 0..4 {
            params.cells[c].s = ShapeSParams4 {
                drive: GpuVec4::splat(2.0 / 3.0),
                g_even: GpuVec4::zero(),
                wf_mix: GpuVec4::zero(),
                lin_mix: GpuVec4::splat(lin_mix),
                hyst_rho: GpuVec4::zero(),
                hyst_eta: GpuVec4::zero(),
                alpha_demag: 0.0,
            };
        }
        // Match L_2 and L_4 SVF coefficients so binomial L_2 [LP, BP] vs 0-delay L_4 [LP, BP]
        // share identical complex phase and group delay across 1x, Live 2x, and Master 4x.
        let g_svf = GpuVec4::splat(0.35);
        let k_svf = GpuVec4::splat(1.4);
        params.cells[2].l.g_base = g_svf;
        params.cells[2].l.k_base = k_svf;
        params.l4.g_base = g_svf;
        params.l4.k_base = k_svf;

        if readout_branch == 1 {
            // Pure L_4 [LP, BP] readout.
            params.w_ro = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
            params.w_ro[0][SONA_V5_L4_READOUT_OFFSET] = 1.0;
            params.w_ro[0][SONA_V5_L4_READOUT_OFFSET + 4] = 0.5;
            params.w_ro[1] = params.w_ro[0];
        } else if readout_branch == 2 {
            // Pure L_2 binomial [LP, BP] readout (compared against L_4 SVF phase below).
            params.w_ro = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
            params.w_ro[0][SONA_V5_L2_READOUT_OFFSET] = 1.0;
            params.w_ro[0][SONA_V5_L2_READOUT_OFFSET + 4] = 0.5;
            params.w_ro[1] = params.w_ro[0];
        }

        let n = 128_usize;
        let omega = 2.0 * core::f64::consts::PI * 3.0 / (n as f64);
        let amp = 1.0e-3_f32;

        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2 = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut up31 = HbFir31UpsamplerStereo::new();
        let mut dn47 = Decim47Downsampler2Ch::new();
        let mut up63 = HbFir63UpsamplerStereo::new();
        let mut up23 = HbFir23UpsamplerStereo::new();
        let mut dn23 = HbFir23Downsampler2Ch::new();
        let mut dn63 = Decim63Downsampler2Ch::new();
        let mut sharp3 = Sharpener3Stereo::new();
        let mut z1_2x = [0.0_f32; 2];

        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for m in 0..(3 * n) {
            let x = amp * (omega * (m as f64)).cos() as f32;
            let y_lr = match mode {
                StripCoreMode::Bypass1x => {
                    let y = step_strip_v5_stereo8(
                        StripHighwayInStereo::from_u_in([x, x]),
                        InterleavedStereo8::zero(),
                        mode,
                        &mut st,
                        None,
                        &params,
                    )
                    .s_core_out;
                    sharp3.step_with_table(y, 1)
                }
                StripCoreMode::Live2x => {
                    let subs = up31.step([x, x]);
                    let o0 = step_strip_v5_stereo8(
                        StripHighwayInStereo::from_u_in(subs[0]),
                        InterleavedStereo8::zero(),
                        mode,
                        &mut st,
                        None,
                        &params,
                    )
                    .s_core_out;
                    let o1 = step_strip_v5_stereo8(
                        StripHighwayInStereo::from_u_in(subs[1]),
                        InterleavedStereo8::zero(),
                        mode,
                        &mut st,
                        None,
                        &params,
                    )
                    .s_core_out;
                    dn47.step_with_table(o0, o1, 1)
                }
                StripCoreMode::Master4x => {
                    let s2 = up63.step([x, x]);
                    let d2_0 = z1_2x;
                    let d2_1 = s2[0];
                    z1_2x = s2[1];
                    let s4_a = up23.step(d2_0);
                    let s4_b = up23.step(d2_1);
                    let mut step4 = |sub: [f32; 2]| {
                        step_strip_v5_stereo8(
                            StripHighwayInStereo::from_u_in(sub),
                            InterleavedStereo8::zero(),
                            mode,
                            &mut st,
                            Some(&mut b2),
                            &params,
                        )
                        .s_core_out
                    };
                    let o0 = step4(s4_a[0]);
                    let o1 = step4(s4_a[1]);
                    let o2 = step4(s4_b[0]);
                    let o3 = step4(s4_b[1]);
                    let d2_out0 = dn23.step(o0, o1);
                    let d2_out1 = dn23.step(o2, o3);
                    dn63.step_with_table(d2_out0, d2_out1, 1)
                }
            };
            if m >= 2 * n {
                let ang = omega * (m as f64);
                re += f64::from(y_lr[0]) * ang.cos();
                im -= f64::from(y_lr[0]) * ang.sin();
            }
        }
        im.atan2(re)
    }

    /// verify[dsp.op-n.polyadaa.linear-residual]
    /// verify[dsp.op-n.core.interblock-tiles]
    /// verify[dsp.op-n.commuted.causality]
    #[test]
    fn test_strip_v5_0deg_group_delay_across_lin_mix_l2_l4_l5_1x_live2x_master4x() {
        let n = 128_usize;
        let omega = 2.0 * core::f64::consts::PI * 3.0 / (n as f64);
        for mode in [
            StripCoreMode::Bypass1x,
            StripCoreMode::Live2x,
            StripCoreMode::Master4x,
        ] {
            let expected = -(mode.core_pdc_1x() as f64) * omega;
            for &lin_mix in &[0.0_f32, 0.5, 1.0] {
                let ph_l5 = measure_group_delay_phase_err_deg(mode, lin_mix, 0);
                let diff_l5 = (ph_l5 - expected + core::f64::consts::PI)
                    .rem_euclid(2.0 * core::f64::consts::PI)
                    - core::f64::consts::PI;
                assert!(
                    diff_l5.abs().to_degrees() < 1.0e-3,
                    "L5 group-delay skew mode={mode:?} lin_mix={lin_mix}: {} deg",
                    diff_l5.abs().to_degrees()
                );

                // Binomial L_2 [LP, BP] and 0-delay L_4 [LP, BP] must align to < 1e-3 deg.
                let ph_l4 = measure_group_delay_phase_err_deg(mode, lin_mix, 1);
                let ph_l2 = measure_group_delay_phase_err_deg(mode, lin_mix, 2);
                let skew_l2_l4 = (ph_l2 - ph_l4 + core::f64::consts::PI)
                    .rem_euclid(2.0 * core::f64::consts::PI)
                    - core::f64::consts::PI;
                assert!(
                    skew_l2_l4.abs().to_degrees() < 1.0e-3,
                    "L2 vs L4 phase skew mode={mode:?} lin_mix={lin_mix}: {} deg",
                    skew_l2_l4.abs().to_degrees()
                );
            }
        }
    }

    fn measure_strip_tone_gain_db(
        is_master: bool,
        host_sr_hz: f32,
        freq_hz: f32,
        lin_mix: f32,
        branch: u8,
    ) -> f64 {
        let f_s_core = if host_sr_hz >= 300_000.0 {
            host_sr_hz
        } else if !is_master || host_sr_hz > 100_000.0 {
            2.0 * host_sr_hz
        } else {
            4.0 * host_sr_hz
        };
        let mut params = StripParamsV5::<GpuVec4>::identity_bypass();
        // AlgADAA1 small-signal slope is 1.5 * drive; drive = 2/3 gives exact 0 dB unity slope.
        for c in 0..4 {
            params.cells[c].s.drive = GpuVec4::splat(2.0 / 3.0);
            params.cells[c].s.lin_mix = GpuVec4::splat(lin_mix);
        }
        let g_8k = GpuVec4::splat(prewarp_tan_pi_f_over_fs_f32(8_000.0 / f_s_core));
        let k_svf = GpuVec4::splat(core::f32::consts::SQRT_2);
        params.cells[2].l.g_base = g_8k;
        params.cells[2].l.k_base = k_svf;
        params.l4.g_base = g_8k;
        params.l4.k_base = k_svf;

        if branch == 1 {
            params.w_ro = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
            params.w_ro[0][SONA_V5_L4_READOUT_OFFSET] = 1.0;
            params.w_ro[0][SONA_V5_L4_READOUT_OFFSET + 4] = 0.8;
            params.w_ro[1] = params.w_ro[0];
        } else if branch == 2 {
            params.w_ro = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
            params.w_ro[0][SONA_V5_L2_READOUT_OFFSET] = 1.0;
            params.w_ro[0][SONA_V5_L2_READOUT_OFFSET + 4] = 0.8;
            params.w_ro[1] = params.w_ro[0];
        } else {
            let _ = SONA_V5_L5_READOUT_OFFSET;
        }
        let bracket = os_rate_bracket_from_sr_hz(host_sr_hz);
        let live_tbl = decim47_live_table_index(bracket).min(DECIM47_TABLE_COUNT - 1);
        let master_tbl = decim63_master_table_index(bracket);
        let sharp_tbl = sharp3_table_index(bracket);

        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2 = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut up31 = HbFir31UpsamplerStereo::new();
        let mut dn47 = Decim47Downsampler2Ch::new();
        let mut up63 = HbFir63UpsamplerStereo::new();
        let mut up23 = HbFir23UpsamplerStereo::new();
        let mut dn23 = HbFir23Downsampler2Ch::new();
        let mut dn63 = Decim63Downsampler2Ch::new();
        let mut sharp3 = Sharpener3Stereo::new();
        let mut z1_2x = [0.0_f32; 2];

        let warmup = 192_usize;
        let meas = 1024_usize;
        let k_bin = (f64::from(freq_hz) * (meas as f64) / f64::from(host_sr_hz))
            .floor()
            .max(1.0);
        let omega = 2.0 * core::f64::consts::PI * k_bin / (meas as f64);
        let amp = 1.0e-3_f32;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for m in 0..(warmup + meas) {
            let x = amp * (omega * (m as f64)).cos() as f32;
            let y_lr = if host_sr_hz >= 300_000.0 {
                let y = step_strip_v5_stereo8(
                    StripHighwayInStereo::from_u_in([x, x]),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Bypass1x,
                    &mut st,
                    None,
                    &params,
                )
                .s_core_out;
                sharp3.step_with_table(y, sharp_tbl)
            } else if !is_master {
                let subs = up31.step([x, x]);
                let o0 = step_strip_v5_stereo8(
                    StripHighwayInStereo::from_u_in(subs[0]),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .s_core_out;
                let o1 = step_strip_v5_stereo8(
                    StripHighwayInStereo::from_u_in(subs[1]),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .s_core_out;
                dn47.step_with_table(o0, o1, live_tbl)
            } else if host_sr_hz <= 100_000.0 {
                let s2 = up63.step([x, x]);
                let d2_0 = z1_2x;
                let d2_1 = s2[0];
                z1_2x = s2[1];
                let s4_a = up23.step(d2_0);
                let s4_b = up23.step(d2_1);
                let mut step4 = |sub: [f32; 2]| {
                    step_strip_v5_stereo8(
                        StripHighwayInStereo::from_u_in(sub),
                        InterleavedStereo8::zero(),
                        StripCoreMode::Master4x,
                        &mut st,
                        Some(&mut b2),
                        &params,
                    )
                    .s_core_out
                };
                let o0 = step4(s4_a[0]);
                let o1 = step4(s4_a[1]);
                let o2 = step4(s4_b[0]);
                let o3 = step4(s4_b[1]);
                dn63.step_with_table(dn23.step(o0, o1), dn23.step(o2, o3), master_tbl)
            } else {
                let s2 = up63.step([x, x]);
                let o0 = step_strip_v5_stereo8(
                    StripHighwayInStereo::from_u_in(s2[0]),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .s_core_out;
                let o1 = step_strip_v5_stereo8(
                    StripHighwayInStereo::from_u_in(s2[1]),
                    InterleavedStereo8::zero(),
                    StripCoreMode::Live2x,
                    &mut st,
                    None,
                    &params,
                )
                .s_core_out;
                dn63.step_with_table(o0, o1, master_tbl)
            };
            if m >= warmup {
                let ang = omega * (m as f64);
                re += f64::from(y_lr[0]) * ang.cos();
                im -= f64::from(y_lr[0]) * ang.sin();
            }
        }
        let mag = (2.0 * re.hypot(im)) / ((meas as f64) * f64::from(amp));
        20.0 * mag.log10()
    }

    /// verify[arch.bounce.oversampling]
    /// verify[dsp.op-n.polyadaa.linear-residual]
    #[test]
    fn test_active_strip_single_weight_multirate_passband_parity_under_0_06_db() {
        let rates = [
            44_100.0_f32,
            48_000.0,
            88_200.0,
            96_000.0,
            176_400.0,
            192_000.0,
            352_800.0,
            384_000.0,
        ];
        let freqs = [1_000.0_f32, 8_000.0, 14_000.0, 18_000.0, 19_500.0, 20_000.0];
        for &freq in &freqs {
            let mut min_db = f64::INFINITY;
            let mut max_db = f64::NEG_INFINITY;
            for &sr in &rates {
                for &is_master in &[false, true] {
                    let g_l5_lin0 = measure_strip_tone_gain_db(is_master, sr, freq, 0.0, 0);
                    let g_l5_lin05 = measure_strip_tone_gain_db(is_master, sr, freq, 0.5, 0);
                    let g_l5_lin1 = measure_strip_tone_gain_db(is_master, sr, freq, 1.0, 0);
                    let g_l4_lin0 = measure_strip_tone_gain_db(is_master, sr, freq, 0.0, 1);
                    let g_l2_lin0 = measure_strip_tone_gain_db(is_master, sr, freq, 0.0, 2);
                    assert!(
                        (g_l5_lin0 - g_l5_lin1).abs() < 0.005
                            && (g_l5_lin0 - g_l5_lin05).abs() < 0.005,
                        "lin_mix mismatch sr={sr} master={is_master} f={freq}: {g_l5_lin0:.4} vs {g_l5_lin05:.4} vs {g_l5_lin1:.4}"
                    );
                    assert!(
                        (g_l4_lin0 - g_l2_lin0).abs() < 0.005,
                        "L2 binomial vs L4 0-delay mismatch sr={sr} master={is_master} f={freq}: L4={g_l4_lin0:.4} L2={g_l2_lin0:.4}"
                    );
                    for g in [g_l5_lin0, g_l5_lin05, g_l5_lin1] {
                        assert!(
                            g.abs() < 0.035,
                            "passband flatness exceeded 0.035 dB sr={sr} master={is_master} f={freq}: {g:.4} dB"
                        );
                        min_db = min_db.min(g);
                        max_db = max_db.max(g);
                    }
                }
            }
            assert!(
                (max_db - min_db) < 0.055,
                "pairwise multirate delta at {freq} Hz exceeded 0.055 dB: {:.5} dB",
                max_db - min_db
            );
        }

        // Active demagnetized Play-ADAA1 hysteresis inside coercive floor |r| < rho also preserves
        // REQ-5.5 < 0.06 dB single-weight parity across all 8 rates (44.1..384 kHz) & Live/Master.
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        for &sr in &rates {
            for &is_master in &[false, true] {
                let f_s_core = if sr >= 300_000.0 {
                    sr
                } else if !is_master || sr > 100_000.0 {
                    2.0 * sr
                } else {
                    4.0 * sr
                };
                let mut params = StripParamsV5::<GpuVec4>::identity_bypass();
                let adem = (-1.0_f64 / (0.025 * f64::from(f_s_core))).exp() as f32;
                for c in 0..4 {
                    // (1 - eta) * 1.5 * drive = 0.5 * 1.5 * (4/3) = 1.0 (0 dB unity slope).
                    params.cells[c].s.drive = GpuVec4::splat(4.0 / 3.0);
                    params.cells[c].s.lin_mix = GpuVec4::zero();
                    params.cells[c].s.hyst_rho = GpuVec4::splat(0.25);
                    params.cells[c].s.hyst_eta = GpuVec4::splat(0.5);
                    params.cells[c].s.alpha_demag = adem;
                }
                let bracket = os_rate_bracket_from_sr_hz(sr);
                let live_tbl = decim47_live_table_index(bracket).min(DECIM47_TABLE_COUNT - 1);
                let master_tbl = decim63_master_table_index(bracket);
                let sharp_tbl = sharp3_table_index(bracket);
                let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut b2 = StripMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
                let mut up31 = HbFir31UpsamplerStereo::new();
                let mut dn47 = Decim47Downsampler2Ch::new();
                let mut up63 = HbFir63UpsamplerStereo::new();
                let mut up23 = HbFir23UpsamplerStereo::new();
                let mut dn23 = HbFir23Downsampler2Ch::new();
                let mut dn63 = Decim63Downsampler2Ch::new();
                let mut sharp3 = Sharpener3Stereo::new();
                let mut z1_2x = [0.0_f32; 2];
                let (warmup, meas) = (128_usize, 512_usize);
                let k_bin = (14_000.0_f64 * (meas as f64) / f64::from(sr))
                    .floor()
                    .max(1.0);
                let omega = core::f64::consts::TAU * k_bin / (meas as f64);
                let amp = 1.0e-3_f32;
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for m in 0..(warmup + meas) {
                    let x = amp * (omega * (m as f64)).cos() as f32;
                    let y = if sr >= 300_000.0 {
                        let o = step_strip_v5_stereo8(
                            StripHighwayInStereo::from_u_in([x, x]),
                            InterleavedStereo8::zero(),
                            StripCoreMode::Bypass1x,
                            &mut st,
                            None,
                            &params,
                        )
                        .s_core_out;
                        sharp3.step_with_table(o, sharp_tbl)
                    } else if !is_master {
                        let s = up31.step([x, x]);
                        let o0 = step_strip_v5_stereo8(
                            StripHighwayInStereo::from_u_in(s[0]),
                            InterleavedStereo8::zero(),
                            StripCoreMode::Live2x,
                            &mut st,
                            None,
                            &params,
                        )
                        .s_core_out;
                        let o1 = step_strip_v5_stereo8(
                            StripHighwayInStereo::from_u_in(s[1]),
                            InterleavedStereo8::zero(),
                            StripCoreMode::Live2x,
                            &mut st,
                            None,
                            &params,
                        )
                        .s_core_out;
                        dn47.step_with_table(o0, o1, live_tbl)
                    } else if sr <= 100_000.0 {
                        let s2 = up63.step([x, x]);
                        let (d0, d1) = (z1_2x, s2[0]);
                        z1_2x = s2[1];
                        let (sa, sb) = (up23.step(d0), up23.step(d1));
                        let mut step4 = |sub: [f32; 2]| {
                            step_strip_v5_stereo8(
                                StripHighwayInStereo::from_u_in(sub),
                                InterleavedStereo8::zero(),
                                StripCoreMode::Master4x,
                                &mut st,
                                Some(&mut b2),
                                &params,
                            )
                            .s_core_out
                        };
                        let (o0, o1, o2, o3) =
                            (step4(sa[0]), step4(sa[1]), step4(sb[0]), step4(sb[1]));
                        dn63.step_with_table(dn23.step(o0, o1), dn23.step(o2, o3), master_tbl)
                    } else {
                        let s2 = up63.step([x, x]);
                        let o0 = step_strip_v5_stereo8(
                            StripHighwayInStereo::from_u_in(s2[0]),
                            InterleavedStereo8::zero(),
                            StripCoreMode::Live2x,
                            &mut st,
                            None,
                            &params,
                        )
                        .s_core_out;
                        let o1 = step_strip_v5_stereo8(
                            StripHighwayInStereo::from_u_in(s2[1]),
                            InterleavedStereo8::zero(),
                            StripCoreMode::Live2x,
                            &mut st,
                            None,
                            &params,
                        )
                        .s_core_out;
                        dn63.step_with_table(o0, o1, master_tbl)
                    };
                    if m >= warmup {
                        let ang = omega * (m as f64);
                        re += f64::from(y[0]) * ang.cos();
                        im -= f64::from(y[0]) * ang.sin();
                    }
                }
                let db = 20.0 * ((2.0 * re.hypot(im)) / ((meas as f64) * f64::from(amp))).log10();
                h_min = h_min.min(db);
                h_max = h_max.max(db);
            }
        }
        assert!(
            (h_max - h_min) < 0.055,
            "active Play-ADAA1 8-rate parity exceeded 0.055 dB: {:.5} dB",
            h_max - h_min
        );
    }

    /// verify[arch.topology.io-router]
    /// verify[dsp.router.stereo-link-detector]
    /// verify[dsp.op-n.commuted.dc-equilibrium]
    #[test]
    fn test_strip_v5_highway_ms_projection_stereo_link_aux_key_ducking_and_zero_dc() {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.cells[0].s.drive = GpuVec4::splat(3.5);
        p.cells[0].s.g_even = GpuVec4::splat(0.5);
        p.cells[0].s.lin_mix = GpuVec4::splat(0.2);
        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let step0 = step_strip_v5_stereo8(
            StripHighwayInStereo::zero(),
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut st,
            None,
            &p,
        );
        assert_eq!(step0.s_core_out[0].to_bits(), 0);
        assert_eq!(step0.s_core_out[1].to_bits(), 0);

        // Tier-0 -> Tier-1 causal Strip-Highway chaining via s_core_lt + v_t.
        let mut p_tier1 = StripParamsV5::<GpuVec4>::identity_bypass();
        p_tier1.w_in_mid = GpuVec4::zero();
        p_tier1.w_in_side = GpuVec4::zero();
        p_tier1.w_hwy_mid = GpuVec4::from_array([0.5, 0.0, 0.0, 0.0]);
        p_tier1.w_hwy_side = GpuVec4::from_array([0.5, 0.0, 0.0, 0.0]);
        p_tier1.w_vt_mid = GpuVec4::from_array([0.25, 0.0, 0.0, 0.0]);
        p_tier1.w_vt_side = GpuVec4::from_array([-0.25, 0.0, 0.0, 0.0]);
        let mut st_t0 = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut st_t1 = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut s_core_1 = [0.0_f32; 2];
        for _ in 0..8 {
            let s0 = step_strip_v5_stereo8(
                StripHighwayInStereo::from_u_in([0.6, -0.2]),
                InterleavedStereo8::zero(),
                StripCoreMode::Live2x,
                &mut st_t0,
                None,
                &StripParamsV5::identity_bypass(),
            )
            .s_core_out;
            s_core_1 = step_strip_v5_stereo8(
                StripHighwayInStereo {
                    u_in: [0.6, -0.2],
                    s_core_lt: s0,
                    v_t: [0.1, 0.3],
                },
                InterleavedStereo8::zero(),
                StripCoreMode::Live2x,
                &mut st_t1,
                None,
                &p_tier1,
            )
            .s_core_out;
        }
        assert!(s_core_1[0].abs() > 1.0e-3 && s_core_1[1].abs() > 1.0e-3);

        // Stereo-link (w_in_side == w_in_mid, stereo_link == 1.0): L-only input -> 0 ULP R output.
        let mut p_link = StripParamsV5::<GpuVec4>::identity_bypass();
        p_link.cells[0].d = DynDParams4 {
            alpha: GpuVec4::splat(0.5),
            delta_alpha: GpuVec4::zero(),
            beta_signed: GpuVec4::zero(),
            beta_rect: GpuVec4::splat(1.0),
            stereo_link: GpuVec4::splat(1.0),
            vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&UnifiedLogKneeVcaParams {
                theta_lin: 0.01,
                c_knee: 0.01,
                l_scale: -4.0,
                slope: 1.5,
                b_makeup: 0.0,
            }),
            w_p: GpuVec4::zero(),
            b_dyn: GpuVec4::zero(),
        };
        let mut st_link = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        for _ in 0..16 {
            let out = step_strip_v5_stereo8(
                StripHighwayInStereo::from_u_in([0.9, 0.0]),
                InterleavedStereo8::zero(),
                StripCoreMode::Live2x,
                &mut st_link,
                None,
                &p_link,
            );
            assert_eq!(
                out.s_core_out[1].to_bits(),
                0,
                "0-ULP L->R crosstalk required"
            );
        }

        // R -> L Aux-Key sidechain ducking via w_in_side == -w_in_mid + stereo_link == 1.0.
        let mut p_aux = p_link;
        p_aux.w_in_mid = GpuVec4::from_array([1.0, 0.0, 0.0, 0.0]);
        p_aux.w_in_side = GpuVec4::from_array([-1.0, 0.0, 0.0, 0.0]);
        let mut st_quiet = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut st_keyed = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut y_quiet = 0.0_f32;
        let mut y_keyed = 0.0_f32;
        for _ in 0..32 {
            y_quiet = step_strip_v5_stereo8(
                StripHighwayInStereo::from_u_in([0.2, 0.0]),
                InterleavedStereo8::zero(),
                StripCoreMode::Bypass1x,
                &mut st_quiet,
                None,
                &p_aux,
            )
            .s_core_out[1];
            y_keyed = step_strip_v5_stereo8(
                StripHighwayInStereo::from_u_in([0.2, 2.0]),
                InterleavedStereo8::zero(),
                StripCoreMode::Bypass1x,
                &mut st_keyed,
                None,
                &p_aux,
            )
            .s_core_out[1];
        }
        assert!(
            y_keyed.abs() < 0.5 * y_quiet.abs(),
            "R->L Aux-Key ducking must attenuate program: quiet={y_quiet}, keyed={y_keyed}"
        );
    }

    proptest! {
        #[test]
        fn prop_strip_v5_chunk_0ulp_mono_stereo_parity_and_extreme_rails(
            u_chunk in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            s_chunk in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            v_chunk in prop::array::uniform8(-1.0e9_f32..1.0e9_f32),
            link in 0.0_f32..=1.0_f32,
        ) {
            let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
            p.w_in_mid = GpuVec4::from_array([0.8, -0.4, 0.6, 0.3]);
            p.w_in_side = GpuVec4::from_array([-0.5, 0.2, -0.7, 0.4]);
            p.w_hwy_mid = GpuVec4::from_array([0.35, 0.25, -0.45, 0.15]);
            p.w_hwy_side = GpuVec4::from_array([-0.3, 0.6, -0.2, -0.5]);
            p.w_vt_mid = GpuVec4::from_array([-0.25, 0.45, 0.2, -0.35]);
            p.w_vt_side = GpuVec4::from_array([0.4, -0.35, 0.25, -0.15]);
            for c in 0..4 {
                p.cells[c].m = MixMParams::from_delta_contractive(
                    [
                        [0.05, -0.02, 0.01, 0.0],
                        [0.02, 0.04, -0.01, 0.02],
                        [-0.01, 0.02, 0.03, -0.02],
                        [0.0, -0.02, 0.02, 0.04],
                    ],
                    0.0,
                );
                p.cells[c].d.stereo_link = GpuVec4::splat(link);
                p.cells[c].d.alpha = GpuVec4::splat(0.75);
                p.cells[c].d.beta_rect = GpuVec4::splat(0.5);
                p.cells[c].s.drive = GpuVec4::splat(2.0);
                p.cells[c].s.g_even = GpuVec4::splat(0.25);
                p.cells[c].s.lin_mix = GpuVec4::splat(0.35);
            }
            p.l4_tone = SonaToneFolded3::allpass_from_k(p.l4.k_base);
            p.m4 = MixMParams::from_delta_contractive(
                [
                    [-0.08, 0.03, -0.02, 0.01],
                    [0.02, -0.06, 0.01, -0.02],
                    [-0.01, 0.02, -0.07, 0.03],
                    [0.01, -0.01, 0.02, -0.05],
                ],
                0.0,
            );
            p.g_strip = 0.85;

            let u_st = u_chunk.map(|v| [v, v]);
            let s_st = s_chunk.map(|v| [v, v]);
            let v_st = v_chunk.map(|v| [v, v]);
            let p_m = [GpuVec4::splat(0.1); 8];
            let p_s = [InterleavedStereo8::<GpuVec4>::splat(0.1); 8];

            let mut stm = StripHotStateMono4::<GpuVec4>::zero();
            let mut sts = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
            let (out_m, d0_m) = run_strip_v5_chunk_mono4_d0_sum(
                StripHighwayChunkMono {
                    u_in: &u_chunk,
                    s_core_lt: &s_chunk,
                    v_t: &v_chunk,
                },
                &p_m,
                StripCoreMode::Live2x,
                &mut stm,
                None,
                &p,
            );
            let (out_s, d0_s) = run_strip_v5_chunk_stereo8_d0_sum(
                StripHighwayChunkStereo {
                    u_in: &u_st,
                    s_core_lt: &s_st,
                    v_t: &v_st,
                },
                &p_s,
                StripCoreMode::Live2x,
                &mut sts,
                None,
                &p,
            );
            for i in 0..8 {
                prop_assert!(out_m[i].is_finite());
                prop_assert_eq!(out_m[i].to_bits(), out_s[i][0].to_bits());
                prop_assert_eq!(out_m[i].to_bits(), out_s[i][1].to_bits());
            }
            prop_assert_eq!(d0_m.to_array().map(f32::to_bits), d0_s.to_array().map(f32::to_bits));
        }
    }
}
