//! Precomputed buffer-invariant per-strip transcendental tables (`PreparedStripF64`) and compact
//! `28`-feature readout tap sink (`StripReadoutTapsF64`) for `0-ULP` bit-exact zero-overhead
//! forward, basis-extraction, and reverse-mode BPTT strip evaluation (`ADR-0030`,
//! `ref[arch.operators.differentiability]`).

use dnam_kernels::{
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P,
    MAX_LTV_MOD_INPUT, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K, MAX_SHAPE_S_DRIVE,
    MAX_SHAPE_S_G_EVEN, MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO,
    SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L,
};
use dnam_vm::bin::STRIP_POST_S3_MODAL_BIQUADS;

use crate::solver::model::SonaV5StripF64;

use super::cell_math::{LtvCoeffsF64, eval_ltv_coeffs_f64};
use super::{
    DAsymPolesF64, StripStepTapeF64, demag_alpha_f64, effective_w_ro_and_scale,
    hydrate_d_asym_poles_and_derivs, prewarp_g_and_dlog2,
};

/// Precomputed buffer-invariant `TPT-SVF` base coefficients for one `L` stage (`4` lanes).
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedLStageF64 {
    pub g_base: [f64; 4],
    pub dg_dlog2: [f64; 4],
    pub k_base: [f64; 4],
    pub w_g: [f64; 4],
    pub w_p: [f64; 4],
    pub w_k: [f64; 4],
    pub is_lti: [bool; 4],
    pub cc_lti: [LtvCoeffsF64; 4],
}

/// Precomputed buffer-invariant `D_c` + `S_c` parameters and hydrated poles for one cell (`4` lanes).
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedCellDSF64 {
    pub poles: [DAsymPolesF64; 4],
    pub beta_s: [f64; 4],
    pub beta_r: [f64; 4],
    pub link: [f64; 4],
    pub wp: [f64; 4],
    pub b_dyn: [f64; 4],
    pub vca_is_const: [bool; 4],
    pub vca_const_g: [f64; 4],
    pub drv: [f64; 4],
    pub g_ev: [f64; 4],
    pub wf_m: [f64; 4],
    pub lin_m: [f64; 4],
    pub hyst_active: [bool; 4],
    pub hyst_rho: [f64; 4],
    pub hyst_eta: [f64; 4],
}

/// Complete buffer-invariant precomputed tables for one `SONA v5.0` strip at core rate `f_s_core_hz`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedStripF64 {
    pub(super) l: [PreparedLStageF64; SONA_V5_STAGES_L],
    pub(super) ds: [PreparedCellDSF64; SONA_V5_CELLS_PER_STRIP],
    pub(super) alpha_demag: f64,
    pub(super) w_ro_eff: [[f64; SONA_V5_FEATURES_PER_STRIP]; 2],
    pub(super) w_ro_scale: [[f64; SONA_V5_FEATURES_PER_STRIP]; 2],
}

impl PreparedStripF64 {
    /// Precomputes all buffer-invariant `TPT-SVF` prewarp tangents, LTI filter coefficients,
    /// asymmetric `ParaLRU` exponential poles, constant-VCA gains, Play-ADAA1 demagnetization pole,
    /// and effective `W_ro` readout scales once per strip per buffer (`0-ULP` bit-exact).
    #[must_use]
    pub(crate) fn new(strip: &SonaV5StripF64, f_s_core_hz: f64) -> Self {
        let max_k = f64::from(MAX_LTV_TPT_K_BASE);
        let max_oct = f64::from(MAX_LTV_OCT_WEIGHT);
        let max_wk = f64::from(MAX_LTV_TPT_W_K);

        let l = core::array::from_fn(|stage| {
            let ls = &strip.stages_l[stage];
            let mut g_base = [0.0_f64; 4];
            let mut dg_dlog2 = [0.0_f64; 4];
            let mut k_base = [0.0_f64; 4];
            let mut w_g = [0.0_f64; 4];
            let mut w_p = [0.0_f64; 4];
            let mut w_k = [0.0_f64; 4];
            let mut is_lti = [false; 4];
            let cc_zero = eval_ltv_coeffs_f64(0.1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cc_lti = [cc_zero; 4];

            for lane in 0..4 {
                let (gb, dg) = prewarp_g_and_dlog2(ls.log2_fc_hz[lane], f_s_core_hz);
                let kb = ls.k[lane].clamp(0.01, max_k);
                let wg = if stage == 0 {
                    0.0
                } else {
                    ls.env_w_g[lane].clamp(-max_oct, max_oct)
                };
                let wp = ls.p_w_g[lane].clamp(-max_oct, max_oct);
                let wk = if stage == 0 {
                    0.0
                } else {
                    ls.env_w_k[lane].clamp(0.0, max_wk)
                };
                let lti = wg == 0.0 && wp == 0.0 && wk == 0.0;
                g_base[lane] = gb;
                dg_dlog2[lane] = dg;
                k_base[lane] = kb;
                w_g[lane] = wg;
                w_p[lane] = wp;
                w_k[lane] = wk;
                is_lti[lane] = lti;
                if lti {
                    cc_lti[lane] = eval_ltv_coeffs_f64(gb, kb, 0.0, 0.0, 0.0, 0.0, 0.0);
                }
            }

            PreparedLStageF64 {
                g_base,
                dg_dlog2,
                k_base,
                w_g,
                w_p,
                w_k,
                is_lti,
                cc_lti,
            }
        });

        let max_beta = f64::from(MAX_DYN_D_BETA);
        let max_wp = f64::from(MAX_DYN_D_W_P);
        let max_bdyn = f64::from(MAX_DYN_D_B_DYN);
        let max_drv = f64::from(MAX_SHAPE_S_DRIVE);
        let max_gev = f64::from(MAX_SHAPE_S_G_EVEN);
        let min_rho = f64::from(MIN_SHAPE_S_ACTIVE_HYST_RHO);
        let max_rho = f64::from(MAX_SHAPE_S_HYST_RHO);
        let max_eta = f64::from(MAX_SHAPE_S_HYST_ETA);
        let min_oct = f64::from(LOG_VCA_MIN_OCT);
        let max_vca_oct = f64::from(LOG_VCA_MAX_OCT);

        let ds = core::array::from_fn(|c| {
            let d = &strip.stages_d[c];
            let s = &strip.stages_s[c];
            let mut poles = [DAsymPolesF64 {
                alpha: 0.0,
                delta_alpha: 0.0,
                d_alpha_dtatk: 0.0,
                d_alpha_dtrel: 0.0,
                d_delta_dtatk: 0.0,
                d_delta_dtrel: 0.0,
            }; 4];
            let mut beta_s = [0.0_f64; 4];
            let mut beta_r = [0.0_f64; 4];
            let mut link = [0.0_f64; 4];
            let mut wp = [0.0_f64; 4];
            let mut b_dyn = [0.0_f64; 4];
            let mut vca_is_const = [false; 4];
            let mut vca_const_g = [1.0_f64; 4];
            let mut drv = [0.0_f64; 4];
            let mut g_ev = [0.0_f64; 4];
            let mut wf_m = [0.0_f64; 4];
            let mut lin_m = [0.0_f64; 4];
            let mut hyst_active = [false; 4];
            let mut hyst_rho = [0.0_f64; 4];
            let mut hyst_eta = [0.0_f64; 4];

            for lane in 0..4 {
                poles[lane] = hydrate_d_asym_poles_and_derivs(
                    d.tau_atk_inv_hz[lane],
                    d.tau_rel_inv_hz[lane],
                    f_s_core_hz,
                );
                beta_s[lane] = d.beta_signed[lane].clamp(-max_beta, max_beta);
                beta_r[lane] = d.beta_rect[lane].clamp(0.0, max_beta);
                link[lane] = d.stereo_link[lane].clamp(0.0, 1.0);
                wp[lane] = d.w_p[lane].clamp(-max_wp, max_wp);
                b_dyn[lane] = d.b_dyn[lane].clamp(-max_bdyn, max_bdyn);
                let sl = d.vca_slope[lane].clamp(-32.0, 32.0);
                let bm = d.vca_b_makeup[lane].clamp(min_oct, max_vca_oct);
                if sl == 0.0 {
                    vca_is_const[lane] = true;
                    vca_const_g[lane] = if bm == 0.0 { 1.0 } else { 2.0_f64.powf(bm) };
                }
                drv[lane] = s.drive[lane].clamp(0.0, max_drv);
                g_ev[lane] = s.g_even[lane].clamp(-max_gev, max_gev);
                wf_m[lane] = s.wf_mix[lane].clamp(0.0, 1.0);
                lin_m[lane] = s.lin_mix[lane].clamp(0.0, 1.0);
                let he = s.hyst_eta[lane].clamp(0.0, max_eta);
                let ha = s.hyst_rho[lane] >= min_rho && he > 0.0;
                hyst_active[lane] = ha;
                hyst_rho[lane] = if ha {
                    s.hyst_rho[lane].min(max_rho)
                } else {
                    0.0
                };
                hyst_eta[lane] = he;
            }

            PreparedCellDSF64 {
                poles,
                beta_s,
                beta_r,
                link,
                wp,
                b_dyn,
                vca_is_const,
                vca_const_g,
                drv,
                g_ev,
                wf_m,
                lin_m,
                hyst_active,
                hyst_rho,
                hyst_eta,
            }
        });

        let alpha_demag = demag_alpha_f64(f_s_core_hz);
        let mut w_ro_eff = [[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2];
        let mut w_ro_scale = [[0.0_f64; SONA_V5_FEATURES_PER_STRIP]; 2];
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let (e, s) = effective_w_ro_and_scale(strip, ch, f);
                w_ro_eff[ch][f] = e;
                w_ro_scale[ch][f] = s;
            }
        }

        Self {
            l,
            ds,
            alpha_demag,
            w_ro_eff,
            w_ro_scale,
        }
    }
}

/// Evaluates `LtvCoeffsF64` from precomputed `PreparedLStageF64`, skipping `2^x` and division
/// whenever `is_lti[l]` is true while still populating `(e_c, p_c, e_pos, e_pos_open)` for exact
/// `0-ULP` reverse-mode BPTT gradients (`env_w_g`, `p_w_g`, `env_w_k`).
#[inline]
pub(super) fn eval_ltv_coeffs_prepared_f64(
    p: &PreparedLStageF64,
    l: usize,
    e_prev: f64,
    p_carrier: f64,
) -> LtvCoeffsF64 {
    if p.is_lti[l] {
        let mod_lim = f64::from(MAX_LTV_MOD_INPUT);
        let e_c = e_prev.clamp(-mod_lim, mod_lim);
        let p_c = p_carrier.clamp(-mod_lim, mod_lim);
        let e_pos_open = e_c > 0.0;
        let e_pos = if e_pos_open { e_c } else { 0.0 };
        let mut cc = p.cc_lti[l];
        cc.e_c = e_c;
        cc.p_c = p_c;
        cc.e_pos = e_pos;
        cc.e_pos_open = e_pos_open;
        cc
    } else {
        eval_ltv_coeffs_f64(
            p.g_base[l],
            p.k_base[l],
            p.w_g[l],
            p.w_p[l],
            p.w_k[l],
            e_prev,
            p_carrier,
        )
    }
}

/// Compact `28`-feature readout tap buffer (`448 B` vs `4.8 KiB` `StripStepTapeF64`) populated
/// during basis extraction (`extract_v5_basis_matrix_*`, `LowerTierStripCache`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StripReadoutTapsF64 {
    pub l2_lp: [[f64; 4]; 2],
    pub l2_bp: [[f64; 4]; 2],
    pub l4_lp: [[f64; 4]; 2],
    pub l4_bp: [[f64; 4]; 2],
    pub l5_lp: [[f64; 4]; 2],
    pub l5_bp: [[f64; 4]; 2],
    pub l5_hp: [[f64; 4]; 2],
}

impl StripReadoutTapsF64 {
    /// Extracts the `8`-D `L_2 [LP, BP]`, `8`-D `L_4 [LP, BP]`, and `12`-D `L_5 [LP, BP, HP]`
    /// readout taps per stereo channel with `post_s3_b_modal` gauge applied (`0-ULP` bit-identical
    /// to full-tape readout).
    #[inline]
    pub(crate) fn readout_28_taps_with_modal_gauge(
        &self,
        b_modal: &[f64; STRIP_POST_S3_MODAL_BIQUADS],
    ) -> ([[f64; 8]; 2], [[f64; 20]; 2]) {
        let mut l2 = [[0.0_f64; 8]; 2];
        let mut post = [[0.0_f64; 20]; 2];
        for ch in 0..2 {
            for l in 0..4 {
                l2[ch][l] = self.l2_lp[ch][l];
                l2[ch][4 + l] = self.l2_bp[ch][l];
                let bm4 = b_modal[l];
                let bm5 = b_modal[4 + l];
                post[ch][l] = self.l4_lp[ch][l] * bm4;
                post[ch][4 + l] = self.l4_bp[ch][l] * bm4;
                post[ch][8 + l] = self.l5_lp[ch][l] * bm5;
                post[ch][12 + l] = self.l5_bp[ch][l] * bm5;
                post[ch][16 + l] = self.l5_hp[ch][l] * bm5;
            }
        }
        (l2, post)
    }
}

/// Zero-copy output sink for [`super::step_strip_forward_prepared_f64`], eliding full `4.8 KiB`
/// `StripStepTapeF64` stack initialization and memcpy on forward-only and basis-extraction passes.
pub(crate) enum StripFwdTapSink<'a> {
    None,
    ReadoutTaps(&'a mut StripReadoutTapsF64),
    FullTape(&'a mut StripStepTapeF64),
}

#[cfg(test)]
mod tests {
    use super::super::{
        SonaV5StripGradsF64, StripHighwayInF64, StripMasterBox2F64, StripStateF64,
        step_strip_forward_prepared_f64, step_strip_forward_with_mode_f64,
        step_strip_reverse_prepared_with_s3_adj_f64, step_strip_reverse_with_s3_adj_f64,
    };
    use super::*;

    #[test]
    fn test_prepared_strip_and_readout_taps_match_reference_0ulp_across_modes() {
        let fs = 96_000.0;
        let mut s = SonaV5StripF64::identity();
        s.w_in_mid = [0.55, -0.35, 0.28, 0.21];
        s.w_in_side = [0.18, 0.22, -0.14, 0.09];
        s.post_s3_b_modal = [1.15, 0.85, 1.05, 0.92, 0.98, 1.12, 0.88, 1.03];
        // Mix active LTV/VCA/nonlinear lanes with dormant LTI/const-VCA/linear-bypass lanes.
        for i in 0..SONA_V5_STAGES_L {
            s.stages_l[i].log2_fc_hz = [8.5, 9.6, 10.9, 12.2];
            s.stages_l[i].k = [0.60, 0.90, 1.25, 0.70];
            s.stages_l[i].env_w_g = [0.30, 0.0, -0.20, 0.0];
            s.stages_l[i].p_w_g = [0.18, 0.0, 0.0, 0.22];
            s.stages_l[i].env_w_k = [0.25, 0.0, 0.15, 0.0];
            s.stages_l[i].c_lp = [0.50, 0.45, 0.35, 0.40];
            s.stages_l[i].c_bp = [0.20, -0.15, 0.25, -0.10];
            s.stages_l[i].c_u = [0.25, 0.30, 0.20, 0.35];
        }
        for c in 0..4 {
            s.stages_d[c].tau_atk_inv_hz = [16_000.0, 0.0, 12_000.0, 20_000.0];
            s.stages_d[c].tau_rel_inv_hz = [4_000.0, 0.0, 3_000.0, 6_000.0];
            s.stages_d[c].beta_rect = [0.55, 0.0, 0.60, 0.35];
            s.stages_d[c].vca_slope = [-0.45, 0.0, 0.0, -0.35];
            s.stages_d[c].vca_b_makeup = [0.10, 0.0, 0.25, -0.05];
            s.stages_s[c].drive = [1.9, 1.0, 2.2, 1.5];
            s.stages_s[c].g_even = [0.14, 0.0, -0.18, 0.12];
            s.stages_s[c].wf_mix = [0.30, 0.0, 0.0, 0.45];
            s.stages_s[c].lin_mix = [0.20, 1.0, 0.0, 0.35];
            s.stages_s[c].hyst_rho = [0.16, 0.0, 0.20, 0.0];
            s.stages_s[c].hyst_eta = [0.38, 0.0, 0.44, 0.0];
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            s.w_ro_lr[0][f] = 0.22 * ((f as f64) * 0.41 + 0.5).sin();
            s.w_ro_lr[1][f] = 0.22 * ((f as f64) * 0.63 - 0.7).cos();
        }
        let prep = PreparedStripF64::new(&s, fs);
        let n = 48_usize;
        for &mono in &[false, true] {
            for &use_box2 in &[false, true] {
                let (mut st_ref, mut st_none, mut st_rt, mut st_full) = (
                    StripStateF64::default(),
                    StripStateF64::default(),
                    StripStateF64::default(),
                    StripStateF64::default(),
                );
                let (mut b_ref, mut b_none, mut b_rt, mut b_full) = (
                    StripMasterBox2F64::default(),
                    StripMasterBox2F64::default(),
                    StripMasterBox2F64::default(),
                    StripMasterBox2F64::default(),
                );
                let mut ref_tapes = vec![StripStepTapeF64::default(); n];
                let mut prep_tapes = vec![StripStepTapeF64::default(); n];
                let mut rt = StripReadoutTapsF64::default();
                for t in 0..n {
                    let u = [
                        0.45 * ((t as f64) * 0.19).sin(),
                        if mono {
                            0.45 * ((t as f64) * 0.19).sin()
                        } else {
                            0.38 * ((t as f64) * 0.27).cos()
                        },
                    ];
                    let hwy = StripHighwayInF64::from_u_in(u);
                    let p_car = core::array::from_fn(|ch| {
                        core::array::from_fn(|l| {
                            0.25 * ((t as f64) * 0.11 + (ch * 4 + l) as f64).sin()
                        })
                    });
                    let o_ref = step_strip_forward_with_mode_f64(
                        &s,
                        0.92,
                        hwy,
                        p_car,
                        fs,
                        mono,
                        &mut st_ref,
                        use_box2.then_some(&mut b_ref),
                        Some(&mut ref_tapes[t]),
                    );
                    let o_none = step_strip_forward_prepared_f64(
                        &s,
                        &prep,
                        0.92,
                        hwy,
                        p_car,
                        mono,
                        &mut st_none,
                        use_box2.then_some(&mut b_none),
                        StripFwdTapSink::None,
                    );
                    let o_rt = step_strip_forward_prepared_f64(
                        &s,
                        &prep,
                        0.92,
                        hwy,
                        p_car,
                        mono,
                        &mut st_rt,
                        use_box2.then_some(&mut b_rt),
                        StripFwdTapSink::ReadoutTaps(&mut rt),
                    );
                    let o_full = step_strip_forward_prepared_f64(
                        &s,
                        &prep,
                        0.92,
                        hwy,
                        p_car,
                        mono,
                        &mut st_full,
                        use_box2.then_some(&mut b_full),
                        StripFwdTapSink::FullTape(&mut prep_tapes[t]),
                    );
                    for ch in 0..2 {
                        assert_eq!(o_none.out_lr[ch].to_bits(), o_ref.out_lr[ch].to_bits());
                        assert_eq!(o_rt.out_lr[ch].to_bits(), o_ref.out_lr[ch].to_bits());
                        assert_eq!(o_full.out_lr[ch].to_bits(), o_ref.out_lr[ch].to_bits());
                    }
                    let (l2_ref, p_ref) =
                        ref_tapes[t].readout_28_taps_with_modal_gauge(&s.post_s3_b_modal);
                    let (l2_rt, p_rt) = rt.readout_28_taps_with_modal_gauge(&s.post_s3_b_modal);
                    assert_eq!(l2_rt, l2_ref);
                    assert_eq!(p_rt, p_ref);
                }
                if !use_box2 {
                    let (mut ast_ref, mut ast_prep) =
                        (StripStateF64::default(), StripStateF64::default());
                    let (mut g_ref, mut g_prep) =
                        (SonaV5StripGradsF64::zero(), SonaV5StripGradsF64::zero());
                    for t in (0..n).rev() {
                        let ao = [((t as f64) * 0.21).cos(), -0.8 * ((t as f64) * 0.13).sin()];
                        let r0 = step_strip_reverse_with_s3_adj_f64(
                            &s,
                            0.92,
                            &ref_tapes[t],
                            ao,
                            None,
                            fs,
                            mono,
                            &mut ast_ref,
                            &mut g_ref,
                        );
                        let r1 = step_strip_reverse_prepared_with_s3_adj_f64(
                            &s,
                            &prep,
                            0.92,
                            &prep_tapes[t],
                            ao,
                            None,
                            mono,
                            &mut ast_prep,
                            &mut g_prep,
                        );
                        assert_eq!(r1, r0);
                    }
                    assert_eq!(g_prep, g_ref);
                }
            }
        }
    }
}
