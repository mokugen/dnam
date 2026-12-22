//! Forward core-subsample evaluator for one `SONA v5.0` Strip-Highway strip (`[L -> M -> D -> S] x 4 +
//! [L_4 -> M_4 -> L_5]`, `28` readout taps, `Live 2x` / `1x` + `Master 4x` `Box2`; `ADR-0030`,
//! `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-m.kautz.coupled-form]`).

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_CARRIER, MAX_MIX_M_MS_COUPLE, SHAPE_S_SAFETY_RAIL,
    SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET,
    SONA_V5_L5_READOUT_OFFSET,
};

use crate::solver::model::{SonaV5StripF64, StripMStageF64};

use super::cell_math::{
    eval_alg_adaa1_f64_val_only, eval_c2_wf_odd_f64_val_only, eval_ltv_coeffs_f64, eval_vca_f64,
    soft_rect_quartic_f64,
};
use super::prepared::{PreparedStripF64, StripFwdTapSink};
use super::simd_f64x4::SimdF64x4;
use super::{
    StripFwdStepOutF64, StripHighwayInF64, StripMasterBox2F64, StripStateF64, StripStepTapeF64,
};

#[inline]
fn dot8_prepared_f64(
    lp: [f64; 4],
    bp: [f64; 4],
    w_ro: &[f64; SONA_V5_FEATURES_PER_STRIP],
    base: usize,
) -> f64 {
    let wl = SimdF64x4::from_array([w_ro[base], w_ro[base + 1], w_ro[base + 2], w_ro[base + 3]]);
    let wb = SimdF64x4::from_array([
        w_ro[base + 4],
        w_ro[base + 5],
        w_ro[base + 6],
        w_ro[base + 7],
    ]);
    (SimdF64x4::from_array(lp) * wl + SimdF64x4::from_array(bp) * wb).hsum()
}

#[inline]
fn dot12_prepared_f64(
    lp: [f64; 4],
    bp: [f64; 4],
    hp: [f64; 4],
    w_ro: &[f64; SONA_V5_FEATURES_PER_STRIP],
    base: usize,
) -> f64 {
    let wl = SimdF64x4::from_array([w_ro[base], w_ro[base + 1], w_ro[base + 2], w_ro[base + 3]]);
    let wb = SimdF64x4::from_array([
        w_ro[base + 4],
        w_ro[base + 5],
        w_ro[base + 6],
        w_ro[base + 7],
    ]);
    let wh = SimdF64x4::from_array([
        w_ro[base + 8],
        w_ro[base + 9],
        w_ro[base + 10],
        w_ro[base + 11],
    ]);
    (SimdF64x4::from_array(lp) * wl
        + SimdF64x4::from_array(bp) * wb
        + SimdF64x4::from_array(hp) * wh)
        .hsum()
}

#[inline]
pub(in crate::solver::eval) fn step_mix_m_f64(
    ms: &StripMStageF64,
    yl: &[[f64; 4]; 2],
    num_ch: usize,
    mono_4lane: bool,
) -> [[f64; 4]; 2] {
    let ym_l = SimdF64x4::matvec4(&ms.cols, SimdF64x4::from_array(yl[0]));
    if mono_4lane || num_ch == 1 {
        return [ym_l.to_array(), [0.0; 4]];
    }
    let ym_r = SimdF64x4::matvec4(&ms.cols, SimdF64x4::from_array(yl[1]));
    let coup = ms.ms_couple.clamp(0.0, f64::from(MAX_MIX_M_MS_COUPLE));
    if coup > 0.0 {
        let mid = (ym_l + ym_r).scale(0.5);
        let c = SimdF64x4::splat(coup);
        [
            (mid - ym_l).mul_add(c, ym_l).to_array(),
            (mid - ym_r).mul_add(c, ym_r).to_array(),
        ]
    } else {
        [ym_l.to_array(), ym_r.to_array()]
    }
}

/// Steps one `SONA v5.0` Strip-Highway strip forward by one core subsample in `f64`, optionally
/// recording a [`StripStepTapeF64`] for exact reverse BPTT (`mono_4lane` evaluates only Left and
/// mirrors Right with `0-ULP` parity when inputs are centered and `strip.is_mono_4lane_eligible()`).
#[allow(clippy::too_many_arguments)]
pub fn step_strip_forward_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    hwy_in: StripHighwayInF64,
    p_car: [[f64; 4]; 2],
    f_s_core_hz: f64,
    mono_4lane: bool,
    state: &mut StripStateF64,
    tape_out: Option<&mut StripStepTapeF64>,
) -> StripFwdStepOutF64 {
    let prep = PreparedStripF64::new(strip, f_s_core_hz);
    let sink = match tape_out {
        Some(t) => StripFwdTapSink::FullTape(t),
        None => StripFwdTapSink::None,
    };
    step_strip_forward_prepared_f64(
        strip, &prep, g_strip, hwy_in, p_car, mono_4lane, state, None, sink,
    )
}

/// Mode-aware strip forward step supporting both `Live 2x` (`master_box2 = None`) and `Master 4x`
/// (`master_box2 = Some(...)`, applying `Box2(nonlin)`, binomial `[1, 2, 1]/4` `d_aligned`, and
/// binomial `[1, 4, 6, 4, 1]/16` `L_2` readout matching `dnam_kernels::step_strip_v5_stereo8`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_strip_forward_with_mode_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    hwy_in: StripHighwayInF64,
    p_car: [[f64; 4]; 2],
    f_s_core_hz: f64,
    mono_4lane: bool,
    state: &mut StripStateF64,
    master_box2: Option<&mut StripMasterBox2F64>,
    tape_out: Option<&mut StripStepTapeF64>,
) -> StripFwdStepOutF64 {
    let prep = PreparedStripF64::new(strip, f_s_core_hz);
    let sink = match tape_out {
        Some(t) => StripFwdTapSink::FullTape(t),
        None => StripFwdTapSink::None,
    };
    step_strip_forward_prepared_f64(
        strip,
        &prep,
        g_strip,
        hwy_in,
        p_car,
        mono_4lane,
        state,
        master_box2,
        sink,
    )
}

/// Zero-overhead hoisted strip forward step consuming precomputed [`PreparedStripF64`] tables and
/// writing directly into [`StripFwdTapSink`] without `4.8 KiB` stack zero-init or memcpy (`0-ULP`
/// bit-identical to [`step_strip_forward_f64`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_strip_forward_prepared_f64(
    strip: &SonaV5StripF64,
    prep: &PreparedStripF64,
    g_strip: f64,
    hwy_in: StripHighwayInF64,
    p_car: [[f64; 4]; 2],
    mono_4lane: bool,
    state: &mut StripStateF64,
    mut master_box2: Option<&mut StripMasterBox2F64>,
    mut tap_sink: StripFwdTapSink<'_>,
) -> StripFwdStepOutF64 {
    let num_ch = if mono_4lane { 1 } else { 2 };
    let mut x = if mono_4lane {
        let x0 = SimdF64x4::from_array(strip.w_in_mid).scale(hwy_in.u_in[0])
            + SimdF64x4::from_array(strip.w_hwy_mid).scale(hwy_in.s_core_lt[0])
            + SimdF64x4::from_array(strip.w_vt_mid).scale(hwy_in.v_t[0]);
        [x0.to_array(), [0.0; 4]]
    } else {
        let u_mid = 0.5 * (hwy_in.u_in[0] + hwy_in.u_in[1]);
        let u_side = 0.5 * (hwy_in.u_in[0] - hwy_in.u_in[1]);
        let h_mid = 0.5 * (hwy_in.s_core_lt[0] + hwy_in.s_core_lt[1]);
        let h_side = 0.5 * (hwy_in.s_core_lt[0] - hwy_in.s_core_lt[1]);
        let v_mid = 0.5 * (hwy_in.v_t[0] + hwy_in.v_t[1]);
        let v_side = 0.5 * (hwy_in.v_t[0] - hwy_in.v_t[1]);
        let base = SimdF64x4::from_array(strip.w_in_mid).scale(u_mid)
            + SimdF64x4::from_array(strip.w_hwy_mid).scale(h_mid)
            + SimdF64x4::from_array(strip.w_vt_mid).scale(v_mid);
        let side = SimdF64x4::from_array(strip.w_in_side).scale(u_side)
            + SimdF64x4::from_array(strip.w_hwy_side).scale(h_side)
            + SimdF64x4::from_array(strip.w_vt_side).scale(v_side);
        [(base + side).to_array(), (base - side).to_array()]
    };

    if let StripFwdTapSink::FullTape(ref mut tape) = tap_sink {
        tape.hwy_in = hwy_in;
        tape.p_car = p_car;
    }

    let mut e_prev = [[0.0_f64; 4]; 2];
    let mut l2_ro_curr = [0.0_f64; 2];
    let d_rail = f64::from(DYN_D_SAFETY_RAIL);
    let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
    let r_lim = f64::from(MAX_ALG_R);
    let max_d_car = f64::from(MAX_DYN_D_CARRIER);
    let alpha_demag = prep.alpha_demag;
    let d_rail_v = SimdF64x4::splat(d_rail);

    for c in 0..SONA_V5_CELLS_PER_STRIP {
        if let StripFwdTapSink::FullTape(ref mut tape) = tap_sink {
            tape.l_in[c] = x;
            tape.l_s1_prev[c] = state.l_s1[c];
            tape.l_s2_prev[c] = state.l_s2[c];
            tape.l_e_prev[c] = e_prev;
        }

        let ls = &strip.stages_l[c];
        let pl = &prep.l[c];
        let mut yl = [[0.0_f64; 4]; 2];
        let mut lp_c = [[0.0_f64; 4]; 2];
        let mut bp_c = [[0.0_f64; 4]; 2];
        for l in 0..4 {
            let is_lti = pl.is_lti[l];
            let cc_lti = pl.cc_lti[l];
            for ch in 0..num_ch {
                let cc = if is_lti {
                    cc_lti
                } else {
                    eval_ltv_coeffs_f64(
                        pl.g_base[l],
                        pl.k_base[l],
                        pl.w_g[l],
                        pl.w_p[l],
                        pl.w_k[l],
                        e_prev[ch][l],
                        p_car[ch][l],
                    )
                };
                let u = x[ch][l];
                let s1 = state.l_s1[c][ch][l];
                let s2 = state.l_s2[c][ch][l];
                let v3 = u - s2;
                let v1 = cc.a1 * s1 + cc.a2 * v3;
                let v2 = s2 + cc.a2 * s1 + cc.a3 * v3;
                state.l_s1[c][ch][l] = 2.0 * v1 - s1;
                state.l_s2[c][ch][l] = 2.0 * v2 - s2;
                lp_c[ch][l] = v2;
                bp_c[ch][l] = v1;
                yl[ch][l] = ls.c_u[l] * u + ls.c_lp[l] * v2 + ls.c_bp[l] * v1;
            }
        }
        match tap_sink {
            StripFwdTapSink::FullTape(ref mut tape) => {
                tape.l_lp[c] = lp_c;
                tape.l_bp[c] = bp_c;
                tape.y_l[c] = yl;
            }
            StripFwdTapSink::ReadoutTaps(ref mut rt) if c == 2 => {
                rt.l2_lp = lp_c;
                rt.l2_bp = bp_c;
            }
            _ => {}
        }
        if c == 2 {
            for ch in 0..num_ch {
                l2_ro_curr[ch] = dot8_prepared_f64(lp_c[ch], bp_c[ch], &prep.w_ro_eff[ch], 0);
            }
            if mono_4lane {
                l2_ro_curr[1] = l2_ro_curr[0];
            }
        }

        let ym = step_mix_m_f64(&strip.stages_m[c], &yl, num_ch, mono_4lane);
        let ds = &strip.stages_d[c];
        let pds = &prep.ds[c];

        if let StripFwdTapSink::FullTape(ref mut tape) = tap_sink {
            tape.y_m[c] = ym;
            tape.d_e_prev[c] = state.d_env[c];
            tape.s_r_prev[c] = state.s_r_prev[c];
            tape.s_d_prev[c] = state.s_d_prev[c];
            tape.s_play_prev[c] = state.s_play_prev[c];
        }

        let mut e_cur = [[0.0_f64; 4]; 2];
        let mut d_out = [[0.0_f64; 4]; 2];
        let mut ys = [[0.0_f64; 4]; 2];
        let mut play_cur = [[0.0_f64; 4]; 2];

        let ul_v = SimdF64x4::from_array(ym[0]).clamp(-d_rail_v, d_rail_v);
        let ur_v = if mono_4lane {
            SimdF64x4::ZERO
        } else {
            SimdF64x4::from_array(ym[1]).clamp(-d_rail_v, d_rail_v)
        };
        let (rl_v, _) = ul_v.smooth_full_wave();
        let (r_link_l_v, r_link_r_v) = if mono_4lane {
            (rl_v, SimdF64x4::ZERO)
        } else {
            let (rr_v, _) = ur_v.smooth_full_wave();
            let rm_v = (rl_v + rr_v).scale(0.5);
            let link_v = SimdF64x4::from_array(pds.link);
            (
                (rm_v - rl_v).mul_add(link_v, rl_v),
                (rm_v - rr_v).mul_add(link_v, rr_v),
            )
        };

        for l in 0..4 {
            let poles = pds.poles[l];
            let beta_s = pds.beta_s[l];
            let beta_r = pds.beta_r[l];
            let wp = pds.wp[l];
            let b_dyn = pds.b_dyn[l];
            let vca_const = pds.vca_is_const[l];
            let vca_g0 = pds.vca_const_g[l];
            let drv = pds.drv[l];
            let g_ev = pds.g_ev[l];
            let wf_m = pds.wf_m[l];
            let lin_m = pds.lin_m[l];
            let hyst_active = pds.hyst_active[l];
            let hyst_rho = pds.hyst_rho[l];
            let hyst_eta = pds.hyst_eta[l];

            let u_ch = [ul_v.0[l], ur_v.0[l]];
            let r_link = [r_link_l_v.0[l], r_link_r_v.0[l]];

            for ch in 0..num_ch {
                let e_prev_c = state.d_env[c][ch][l];
                let drive_e = beta_s * u_ch[ch] + beta_r * r_link[ch];
                let e_lin = poles.alpha * e_prev_c + (1.0 - poles.alpha) * drive_e;
                let e_raw = if poles.delta_alpha > 0.0 {
                    let (phi, _) = soft_rect_quartic_f64(drive_e - e_prev_c);
                    poles.delta_alpha * phi + e_lin
                } else {
                    e_lin
                };
                let e_new = e_raw.clamp(-d_rail, d_rail);
                state.d_env[c][ch][l] = e_new;
                e_cur[ch][l] = e_new;

                let p_c = p_car[ch][l].clamp(-max_d_car, max_d_car);
                let g_vca = if vca_const {
                    vca_g0
                } else {
                    eval_vca_f64(
                        e_new,
                        ds.vca_theta_lin[l],
                        ds.vca_c_knee[l],
                        ds.vca_l_scale[l],
                        ds.vca_slope[l],
                        ds.vca_b_makeup[l],
                    )
                    .g
                };
                let dv =
                    (g_vca * (1.0 + wp * p_c) * u_ch[ch] + b_dyn * e_new).clamp(-d_rail, d_rail);
                d_out[ch][l] = dv;

                let dc = dv.clamp(-s_rail, s_rail);
                let r_raw = (dc * drv).clamp(-r_lim, r_lim);
                let (p_new, rc) = if hyst_active {
                    let p_prev = state.s_play_prev[c][ch][l];
                    let diff = r_raw - alpha_demag * p_prev;
                    let pn = r_raw - diff.clamp(-hyst_rho, hyst_rho);
                    let r_eff = (r_raw + hyst_eta * (pn - r_raw)).clamp(-r_lim, r_lim);
                    (pn, r_eff)
                } else {
                    (0.0, r_raw)
                };
                state.s_play_prev[c][ch][l] = p_new;
                play_cur[ch][l] = p_new;

                let rp = state.s_r_prev[c][ch][l];
                let dp = state.s_d_prev[c][ch][l];
                let nonlin = if lin_m >= 1.0 {
                    0.0
                } else {
                    let (ao, ae) = eval_alg_adaa1_f64_val_only(rp, rc);
                    let odd_wf = if wf_m > 0.0 {
                        let wo = eval_c2_wf_odd_f64_val_only(rp, rc);
                        (1.0 - wf_m) * ao + wf_m * wo
                    } else {
                        ao
                    };
                    odd_wf + g_ev * ae
                };
                let (nonlin_eff, d_al) = if let Some(b2) = master_box2.as_deref_mut() {
                    let prev = b2.nonlin_prev[c][ch][l];
                    let dp2 = b2.d_prev2[c][ch][l];
                    b2.nonlin_prev[c][ch][l] = nonlin;
                    b2.d_prev2[c][ch][l] = dp;
                    (0.5 * (nonlin + prev), 0.25 * ((dc + dp2) + 2.0 * dp))
                } else {
                    (nonlin, 0.5 * (dc + dp))
                };
                ys[ch][l] = if lin_m >= 1.0 {
                    d_al
                } else {
                    (1.0 - lin_m) * nonlin_eff + lin_m * d_al
                };
                state.s_r_prev[c][ch][l] = rc;
                state.s_d_prev[c][ch][l] = dc;
            }
        }
        if let StripFwdTapSink::FullTape(ref mut tape) = tap_sink {
            tape.d_e_cur[c] = e_cur;
            tape.d_out[c] = d_out;
            tape.s_play_cur[c] = play_cur;
        }
        x = ys;
        e_prev = e_cur;
    }

    // Coupled post-S_3 modal tail: L_4 -> M_4 -> L_5 (both L_4 and L_5 modulated by e_3).
    if let StripFwdTapSink::FullTape(ref mut tape) = tap_sink {
        tape.l_in[4] = x;
        tape.l_s1_prev[4] = state.l_s1[4];
        tape.l_s2_prev[4] = state.l_s2[4];
        tape.l_e_prev[4] = e_prev;
    }
    let l4 = &strip.stages_l[4];
    let pl4 = &prep.l[4];
    let mut y_l4 = [[0.0_f64; 4]; 2];
    let mut l4_lp = [[0.0_f64; 4]; 2];
    let mut l4_bp = [[0.0_f64; 4]; 2];
    for l in 0..4 {
        let is_lti = pl4.is_lti[l];
        let cc_lti = pl4.cc_lti[l];
        for ch in 0..num_ch {
            let cc = if is_lti {
                cc_lti
            } else {
                eval_ltv_coeffs_f64(
                    pl4.g_base[l],
                    pl4.k_base[l],
                    pl4.w_g[l],
                    pl4.w_p[l],
                    pl4.w_k[l],
                    e_prev[ch][l],
                    p_car[ch][l],
                )
            };
            let u = x[ch][l];
            let s1 = state.l_s1[4][ch][l];
            let s2 = state.l_s2[4][ch][l];
            let v3 = u - s2;
            let v1 = cc.a1 * s1 + cc.a2 * v3;
            let v2 = s2 + cc.a2 * s1 + cc.a3 * v3;
            state.l_s1[4][ch][l] = 2.0 * v1 - s1;
            state.l_s2[4][ch][l] = 2.0 * v2 - s2;
            l4_lp[ch][l] = v2;
            l4_bp[ch][l] = v1;
            y_l4[ch][l] = l4.c_u[l] * u + l4.c_lp[l] * v2 + l4.c_bp[l] * v1;
        }
    }

    let mut l4_ro = [0.0_f64; 2];
    for ch in 0..num_ch {
        l4_ro[ch] = dot8_prepared_f64(
            l4_lp[ch],
            l4_bp[ch],
            &prep.w_ro_eff[ch],
            SONA_V5_L4_READOUT_OFFSET,
        );
    }
    if mono_4lane {
        l4_ro[1] = l4_ro[0];
    }
    match tap_sink {
        StripFwdTapSink::FullTape(ref mut tape) => {
            tape.l_lp[4] = l4_lp;
            tape.l_bp[4] = l4_bp;
            tape.y_l[4] = y_l4;
            tape.l4_ro = l4_ro;
        }
        StripFwdTapSink::ReadoutTaps(ref mut rt) => {
            rt.l4_lp = l4_lp;
            rt.l4_bp = l4_bp;
        }
        StripFwdTapSink::None => {}
    }

    let u_l5 = step_mix_m_f64(&strip.stages_m[4], &y_l4, num_ch, mono_4lane);
    if let StripFwdTapSink::FullTape(ref mut tape) = tap_sink {
        tape.l_in[5] = u_l5;
        tape.l_s1_prev[5] = state.l_s1[5];
        tape.l_s2_prev[5] = state.l_s2[5];
        tape.l_e_prev[5] = e_prev;
    }
    let pl5 = &prep.l[5];
    let mut l5_lp = [[0.0_f64; 4]; 2];
    let mut l5_bp = [[0.0_f64; 4]; 2];
    let mut l5_hp = [[0.0_f64; 4]; 2];
    for l in 0..4 {
        let is_lti = pl5.is_lti[l];
        let cc_lti = pl5.cc_lti[l];
        for ch in 0..num_ch {
            let cc = if is_lti {
                cc_lti
            } else {
                eval_ltv_coeffs_f64(
                    pl5.g_base[l],
                    pl5.k_base[l],
                    pl5.w_g[l],
                    pl5.w_p[l],
                    pl5.w_k[l],
                    e_prev[ch][l],
                    p_car[ch][l],
                )
            };
            let u = u_l5[ch][l];
            let s1 = state.l_s1[5][ch][l];
            let s2 = state.l_s2[5][ch][l];
            let v3 = u - s2;
            let v1 = cc.a1 * s1 + cc.a2 * v3;
            let v2 = s2 + cc.a2 * s1 + cc.a3 * v3;
            let hp = u - cc.k * v1 - v2;
            state.l_s1[5][ch][l] = 2.0 * v1 - s1;
            state.l_s2[5][ch][l] = 2.0 * v2 - s2;
            l5_lp[ch][l] = v2;
            l5_bp[ch][l] = v1;
            l5_hp[ch][l] = hp;
        }
    }

    let mut l5_ro = [0.0_f64; 2];
    for ch in 0..num_ch {
        l5_ro[ch] = dot12_prepared_f64(
            l5_lp[ch],
            l5_bp[ch],
            l5_hp[ch],
            &prep.w_ro_eff[ch],
            SONA_V5_L5_READOUT_OFFSET,
        );
    }
    if mono_4lane {
        l5_ro[1] = l5_ro[0];
    }

    let d0 = state.l2_ro_delay[0];
    let d1 = state.l2_ro_delay[1];
    let l2_delayed = if let Some(b2) = master_box2 {
        let d2 = b2.l2_ro_delay_ext[0];
        let d3 = b2.l2_ro_delay_ext[1];
        b2.l2_ro_delay_ext[1] = d2;
        b2.l2_ro_delay_ext[0] = d1;
        [
            0.0625 * ((l2_ro_curr[0] + d3[0]) + 4.0 * (d0[0] + d2[0]) + 6.0 * d1[0]),
            0.0625 * ((l2_ro_curr[1] + d3[1]) + 4.0 * (d0[1] + d2[1]) + 6.0 * d1[1]),
        ]
    } else {
        [
            0.25 * ((l2_ro_curr[0] + d1[0]) + 2.0 * d0[0]),
            0.25 * ((l2_ro_curr[1] + d1[1]) + 2.0 * d0[1]),
        ]
    };
    state.l2_ro_delay[1] = d0;
    state.l2_ro_delay[0] = l2_ro_curr;

    match tap_sink {
        StripFwdTapSink::FullTape(ref mut tape) => {
            tape.l_lp[5] = l5_lp;
            tape.l_bp[5] = l5_bp;
            tape.l5_hp = l5_hp;
            tape.l5_ro = l5_ro;
            tape.l2_ro_delayed = l2_delayed;
        }
        StripFwdTapSink::ReadoutTaps(ref mut rt) => {
            rt.l5_lp = l5_lp;
            rt.l5_bp = l5_bp;
            rt.l5_hp = l5_hp;
        }
        StripFwdTapSink::None => {}
    }

    let g = g_strip.clamp(0.0, 4.0);
    let out_lr = if mono_4lane {
        let y = g * ((l2_delayed[0] + l4_ro[0]) + l5_ro[0]);
        [y, y]
    } else {
        [
            g * ((l2_delayed[0] + l4_ro[0]) + l5_ro[0]),
            g * ((l2_delayed[1] + l4_ro[1]) + l5_ro[1]),
        ]
    };
    StripFwdStepOutF64 { out_lr }
}
