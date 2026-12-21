//! Algebraic origin shifting of the shared SIMO Circuit-Union board (`Theta_board`) to the
//! declared default pose `(s_0, u_0)` so `AFARS(s_0, u_0) === 0` (`0` idle MACs, `0-ULP` origin
//! invariance) while keeping every modulated multiplicative base strictly positive (`ADR-0030`,
//! `ref[dsp.ctrl.accum.afars-scaling]`, `ref[train.pipeline.control-projection-fit]`).

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE,
    MAX_LTV_TPT_W_K, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, OP_N_PRE_MAX_BETA_Q,
    OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_STAGES_L, TANK_MAX_G_LIN_F32,
};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsTargetKind, OpTQuadParam, PooledQParam, ReflTapParam, StripDParam,
    StripLParam, StripSParam, T_REFL_BANK_TAPS,
};

mod linear_mute;

pub use linear_mute::ensure_strip_linear_mute_head_span;

use crate::control::clamp::dynamic::{DYNAMIC_ALLPASS_G_MAX, DYNAMIC_DAMP_POLE_MAX};
use crate::solver::model::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5ModelF64};
use linear_mute::{LINEAR_MUTE_NORM_RATIO_THRESHOLD, propagate_linear_mute_to_upper_strips};

/// Minimum strictly positive `S_c.drive` retained after origin shift whenever `Log2Drive` is active
/// (prevents `0 * 2^delta == 0` multiplicative dead-zone at clean `ReferencePivot`).
pub const ORIGIN_SHIFT_MIN_POSITIVE_DRIVE: f64 = 0.25;
/// Minimum strictly positive `D_c.tau_{atk,rel}_inv_hz` retained after origin shift when modulated.
pub const ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ: f64 = 0.5;
/// Minimum strictly positive `Op-T` base delay in `48 kHz` samples retained after origin shift.
pub const ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K: f64 = 6.0;

/// Output of [`shift_board_origin_to_default_pose`].
#[derive(Clone, Debug)]
pub struct OriginShiftResult {
    /// Origin-shifted board model `Theta_board'` absorbing `(delta_0, z_head_0)`.
    pub shifted_board: SonaV5ModelF64,
    /// Exact absorbed natural-coordinate offsets subtracted from every setting's `theta_hat_delta`.
    pub absorbed_deltas: Vec<f64>,
    /// Exact absorbed `Strip 0` `z_head[0..8]` offsets subtracted from every setting's `z_head`.
    pub absorbed_z_head: [f64; AFARS_Z_HEAD_DIM],
    /// Absorbed `LfoRateDelta[0..4]` offsets for `ControlBusAfarsV5Wire.hdr.lfo_base_hz`.
    pub lfo_rate_offset_hz: [f32; 4],
    /// Absorbed `LfoSkewDelta[0..4]` offsets for `ControlBusAfarsV5Wire.hdr.lfo_skew_fp16`.
    pub lfo_skew_offset: [f32; 4],
    /// Absorbed `DynGateCh[0..12]` offsets for `ControlBusAfarsV5Wire.hdr.dyn_gate_base_fp16`.
    pub dyn_gate_offset: [f32; 12],
}

#[inline]
fn clean_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Absorbs `(delta_0, z_head_0)` solved at the declared default pose `(s_0, u_0)` algebraically
/// into `board_model` so `AFARS(s_0, u_0) === 0` with `0` idle MACs while guaranteeing every
/// modulated multiplicative base remains strictly positive.
#[must_use]
pub fn shift_board_origin_to_default_pose(
    board_model: &SonaV5ModelF64,
    tier: Tier,
    target_kinds: &[AfarsTargetKind],
    delta_0: &[f64],
    z_head_0: &[f64; AFARS_Z_HEAD_DIM],
) -> OriginShiftResult {
    let mut model = board_model.clone();
    let active_strips = SonaV5ModelF64::tier_strip_count(tier);
    let active_quads = SonaV5ModelF64::tier_transport_quad_count(tier);
    let n_refl = SonaV5ModelF64::tier_t_refl_count(tier);
    let n = target_kinds.len().min(delta_0.len());
    let mut absorbed = vec![0.0_f64; n];
    let mut lfo_rate_offset_hz = [0.0_f32; 4];
    let mut lfo_skew_offset = [0.0_f32; 4];
    let mut dyn_gate_offset = [0.0_f32; 12];

    // Step 1: Absorb `z_head_0[0..8]` algebraically into `Strip 0`'s `w_ro_lr` (0-ULP identity).
    let pre_ro_norm: f64 = model.strips[0]
        .w_ro_lr
        .iter()
        .flatten()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    let mut absorbed_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    for k in 0..AFARS_Z_HEAD_DIM {
        let zk = clean_f64(z_head_0[k]).clamp(-15.5, 15.5);
        absorbed_z[k] = zk;
        if zk != 0.0 {
            for ch in 0..2 {
                for f in 0..SONA_V5_FEATURES_PER_STRIP {
                    model.strips[0].w_ro_lr[ch][f] += zk * model.strips[0].w_ro_head[k][ch][f];
                }
            }
        }
    }
    let post_ro_norm: f64 = model.strips[0]
        .w_ro_lr
        .iter()
        .flatten()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    let strip0_linear_mute =
        pre_ro_norm > 1.0e-6 && post_ro_norm < LINEAR_MUTE_NORM_RATIO_THRESHOLD * pre_ro_norm;
    if strip0_linear_mute && post_ro_norm < 1.0e-3 * pre_ro_norm {
        model.strips[0].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
        propagate_linear_mute_to_upper_strips(&mut model.strips, &absorbed_z);
    }

    // Step 2: Absorb each natural target delta `delta_0[i]` into `model`, returning the exact
    // absorbed delta `absorbed[i]` (which equals `delta_0[i]` unless clamped by safety bounds).
    for i in 0..n {
        let d = clean_f64(delta_0[i]);
        if d == 0.0 {
            continue;
        }
        match target_kinds[i] {
            AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param,
            } => {
                let (s, st, l) = (usize::from(strip), usize::from(stage), usize::from(lane));
                if s >= active_strips || st >= SONA_V5_STAGES_L || l >= 4 {
                    continue;
                }
                let ls = &mut model.strips[s].stages_l[st];
                match param {
                    StripLParam::Log2Fc => {
                        let old = ls.log2_fc_hz[l];
                        let new = (old + d.clamp(-4.0, 4.0)).clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                        ls.log2_fc_hz[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::K => {
                        let max_k = f64::from(MAX_LTV_TPT_K_BASE);
                        let old = ls.k[l];
                        let new = (old + d.clamp(-max_k, max_k)).clamp(0.01, max_k);
                        ls.k[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::CLp if st < 5 => {
                        let old = ls.c_lp[l];
                        let new = (old + d.clamp(-16.0, 16.0)).clamp(-16.0, 16.0);
                        ls.c_lp[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::CBp if st < 5 => {
                        let old = ls.c_bp[l];
                        let new = (old + d.clamp(-16.0, 16.0)).clamp(-16.0, 16.0);
                        ls.c_bp[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::CU if st < 5 => {
                        let old = ls.c_u[l];
                        let new = (old + d.clamp(-16.0, 16.0)).clamp(-16.0, 16.0);
                        ls.c_u[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::EnvWG if st >= 1 => {
                        let lim = f64::from(MAX_LTV_OCT_WEIGHT);
                        let old = ls.env_w_g[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ls.env_w_g[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::EnvWK if st >= 1 => {
                        let lim = f64::from(MAX_LTV_TPT_W_K);
                        let old = ls.env_w_k[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(0.0, lim);
                        ls.env_w_k[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripLParam::PWG => {
                        let lim = f64::from(MAX_LTV_OCT_WEIGHT);
                        let old = ls.p_w_g[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ls.p_w_g[l] = new;
                        absorbed[i] = new - old;
                    }
                    _ => {}
                }
            }
            AfarsTargetKind::StripS {
                strip,
                cell,
                lane,
                param,
            } => {
                let (s, c, l) = (usize::from(strip), usize::from(cell), usize::from(lane));
                if s >= active_strips || c >= SONA_V5_CELLS_PER_STRIP || l >= 4 {
                    continue;
                }
                let ss = &mut model.strips[s].stages_s[c];
                match param {
                    StripSParam::Log2Drive => {
                        let old = ss.drive[l].max(ORIGIN_SHIFT_MIN_POSITIVE_DRIVE);
                        let max_d = f64::from(MAX_SHAPE_S_DRIVE);
                        let new = (old * d.clamp(-3.0, 3.0).exp2())
                            .clamp(ORIGIN_SHIFT_MIN_POSITIVE_DRIVE, max_d);
                        ss.drive[l] = new;
                        absorbed[i] = (new / old).log2();
                    }
                    StripSParam::GEven => {
                        let lim = f64::from(MAX_SHAPE_S_G_EVEN);
                        let old = ss.g_even[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ss.g_even[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripSParam::WfMix => {
                        let old = ss.wf_mix[l];
                        let new = (old + d.clamp(-1.0, 1.0)).clamp(0.0, 1.0);
                        ss.wf_mix[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripSParam::LinMix => {
                        let old = ss.lin_mix[l];
                        let new = (old + d.clamp(-1.0, 1.0)).clamp(0.0, 1.0);
                        ss.lin_mix[l] = new;
                        absorbed[i] = new - old;
                    }
                }
            }
            AfarsTargetKind::StripD {
                strip,
                cell,
                lane,
                param,
            } => {
                let (s, c, l) = (usize::from(strip), usize::from(cell), usize::from(lane));
                if s >= active_strips || c >= SONA_V5_CELLS_PER_STRIP || l >= 4 {
                    continue;
                }
                let ds = &mut model.strips[s].stages_d[c];
                match param {
                    StripDParam::VcaSlope => {
                        let old = ds.vca_slope[l];
                        let new = (old + d.clamp(-4.0, 4.0)).clamp(-4.0, 4.0);
                        ds.vca_slope[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::VcaThreshold => {
                        let old = ds.vca_theta_lin[l];
                        let new = (old + d.clamp(-16.0, 16.0)).clamp(0.0, 16.0);
                        ds.vca_theta_lin[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::VcaBMakeup => {
                        let old = ds.vca_b_makeup[l];
                        let new = (old + d.clamp(-8.0, 8.0)).clamp(-8.0, 8.0);
                        ds.vca_b_makeup[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::BDyn => {
                        let lim = f64::from(MAX_DYN_D_B_DYN);
                        let old = ds.b_dyn[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ds.b_dyn[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::BetaSigned => {
                        let lim = f64::from(MAX_DYN_D_BETA);
                        let old = ds.beta_signed[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ds.beta_signed[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::BetaRect => {
                        let lim = f64::from(MAX_DYN_D_BETA);
                        let old = ds.beta_rect[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ds.beta_rect[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::StereoLink => {
                        let old = ds.stereo_link[l];
                        let new = (old + d.clamp(-1.0, 1.0)).clamp(0.0, 1.0);
                        ds.stereo_link[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::WP => {
                        let lim = f64::from(MAX_DYN_D_W_P);
                        let old = ds.w_p[l];
                        let new = (old + d.clamp(-lim, lim)).clamp(-lim, lim);
                        ds.w_p[l] = new;
                        absorbed[i] = new - old;
                    }
                    StripDParam::Log2TauAtk => {
                        if ds.tau_atk_inv_hz[l] > 0.0 {
                            let old =
                                ds.tau_atk_inv_hz[l].max(ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ);
                            let new = (old * (-d.clamp(-4.0, 4.0)).exp2())
                                .clamp(ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ, 10_000.0);
                            ds.tau_atk_inv_hz[l] = new;
                            absorbed[i] = -(new / old).log2();
                        }
                    }
                    StripDParam::Log2TauRel => {
                        if ds.tau_rel_inv_hz[l] > 0.0 {
                            let old =
                                ds.tau_rel_inv_hz[l].max(ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ);
                            let new = (old * (-d.clamp(-4.0, 4.0)).exp2())
                                .clamp(ORIGIN_SHIFT_MIN_POSITIVE_TAU_INV_HZ, 10_000.0);
                            ds.tau_rel_inv_hz[l] = new;
                            absorbed[i] = -(new / old).log2();
                        }
                    }
                }
            }
            AfarsTargetKind::StripLog2Gain { strip } => {
                let s = usize::from(strip);
                if s < active_strips {
                    // Under linear-mute origin shifting (`w_ro_lr[0] -> 0` via `z_head[0]`), hold
                    // `StripLog2Gain` at `0.0` so `w_ro_head` retains full wake-up authority.
                    if s == 0 && strip0_linear_mute {
                        continue;
                    }
                    let oct = d.clamp(-3.0, 3.0);
                    let scale = oct.exp2();
                    for ch in 0..2 {
                        for f in 0..SONA_V5_FEATURES_PER_STRIP {
                            model.strips[s].w_ro_lr[ch][f] *= scale;
                            for k in 0..AFARS_Z_HEAD_DIM {
                                model.strips[s].w_ro_head[k][ch][f] *= scale;
                            }
                        }
                    }
                    absorbed[i] = oct;
                }
            }
            AfarsTargetKind::GDi { ch } => {
                let c = usize::from(ch);
                if c < 2 {
                    let old = model.g_di_lr[c];
                    let new = (old + d.clamp(-2.0, 2.0)).clamp(-2.0, 2.0);
                    model.g_di_lr[c] = new;
                    absorbed[i] = new - old;
                }
            }
            AfarsTargetKind::D0SenseVcaLogBias => {
                let old = model.temporal_route.sense_vca_params[4];
                let new = (old + d.clamp(-4.0, 4.0)).clamp(-8.0, 8.0);
                model.temporal_route.sense_vca_params[4] = new;
                absorbed[i] = new - old;
            }
            AfarsTargetKind::GlobalReflGainMod => {
                let oct = d.clamp(-3.0, 3.0);
                let scale = oct.exp2();
                for tap in model.t_reflections.iter_mut().take(n_refl) {
                    tap.gain_l = (tap.gain_l * scale).clamp(-8.0, 8.0);
                    tap.gain_r = (tap.gain_r * scale).clamp(-8.0, 8.0);
                }
                absorbed[i] = oct;
            }
            AfarsTargetKind::ReflBankGain { bank } => {
                let b = usize::from(bank);
                let start = b * T_REFL_BANK_TAPS;
                let end = (start + T_REFL_BANK_TAPS).min(n_refl);
                if start < end {
                    let oct = d.clamp(-3.0, 3.0);
                    let scale = oct.exp2();
                    for tap in &mut model.t_reflections[start..end] {
                        tap.gain_l = (tap.gain_l * scale).clamp(-8.0, 8.0);
                        tap.gain_r = (tap.gain_r * scale).clamp(-8.0, 8.0);
                    }
                    absorbed[i] = oct;
                }
            }
            AfarsTargetKind::ReflTap { bank, tap, param } => {
                let idx = usize::from(bank) * T_REFL_BANK_TAPS + usize::from(tap);
                if idx < n_refl {
                    let t = &mut model.t_reflections[idx];
                    match param {
                        ReflTapParam::GainL => {
                            let old = t.gain_l;
                            let new = (old + d).clamp(-8.0, 8.0);
                            t.gain_l = new;
                            absorbed[i] = new - old;
                        }
                        ReflTapParam::GainR => {
                            let old = t.gain_r;
                            let new = (old + d).clamp(-8.0, 8.0);
                            t.gain_r = new;
                            absorbed[i] = new - old;
                        }
                        ReflTapParam::DampLog2Fc => {
                            let old = t.damp_log2_fc_hz;
                            let new =
                                (old + d.clamp(-4.0, 4.0)).clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                            t.damp_log2_fc_hz = new;
                            absorbed[i] = new - old;
                        }
                    }
                }
            }
            AfarsTargetKind::OpTQuad { quad, param } => {
                let q = usize::from(quad);
                if q < active_quads {
                    let tq = &mut model.transport_quads[q];
                    match param {
                        OpTQuadParam::DelayOct => {
                            let old = tq.delay_samples[0].max(ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K);
                            let scale = d.clamp(-3.0, 3.0).exp2();
                            let new0 =
                                (old * scale).clamp(ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K, 96_000.0);
                            let eff_scale = new0 / old;
                            for lane in &mut tq.delay_samples {
                                *lane = (*lane * eff_scale)
                                    .clamp(ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K, 96_000.0);
                            }
                            absorbed[i] = eff_scale.log2();
                        }
                        OpTQuadParam::DelaySamp => {
                            let old = tq.delay_samples[0];
                            let new0 =
                                (old + d).clamp(ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K, 96_000.0);
                            let eff = new0 - old;
                            for lane in &mut tq.delay_samples {
                                *lane = (*lane + eff)
                                    .clamp(ORIGIN_SHIFT_MIN_POSITIVE_DELAY_48K, 96_000.0);
                            }
                            absorbed[i] = eff;
                        }
                        OpTQuadParam::GLoop => {
                            let lim = f64::from(TANK_MAX_G_LIN_F32);
                            let old = tq.g_loop;
                            let new = (old + d).clamp(-lim, lim);
                            tq.g_loop = new;
                            absorbed[i] = new - old;
                        }
                        OpTQuadParam::FbPsi => {
                            let lim = core::f64::consts::PI;
                            let old = tq.fb_psi;
                            let new = (old + d).clamp(-lim, lim);
                            tq.fb_psi = new;
                            absorbed[i] = new - old;
                        }
                        OpTQuadParam::DampPole => {
                            let lim = DYNAMIC_DAMP_POLE_MAX;
                            let old = tq.damp_pole;
                            let new = (old + d).clamp(0.0, lim);
                            tq.damp_pole = new;
                            absorbed[i] = new - old;
                        }
                        OpTQuadParam::AllpassG => {
                            let lim = DYNAMIC_ALLPASS_G_MAX;
                            let old = tq.allpass_g[0];
                            let new0 = (old + d).clamp(-lim, lim);
                            let eff = new0 - old;
                            for lane in &mut tq.allpass_g {
                                *lane = (*lane + eff).clamp(-lim, lim);
                            }
                            absorbed[i] = eff;
                        }
                        OpTQuadParam::FreezeMix => {
                            let old = tq.freeze_mix;
                            let new = (old + d).clamp(0.0, 1.0);
                            tq.freeze_mix = new;
                            absorbed[i] = new - old;
                        }
                        OpTQuadParam::LfoRateHz => {
                            let old = tq.lfo_rate_hz;
                            let new = (old + d).clamp(0.0, 16.0);
                            tq.lfo_rate_hz = new;
                            absorbed[i] = new - old;
                        }
                        OpTQuadParam::InputGainOct => {
                            let oct = d.clamp(-3.0, 3.0);
                            let scale = oct.exp2();
                            for lane in &mut tq.input_gains {
                                *lane = (*lane * scale).clamp(-4.0, 4.0);
                            }
                            absorbed[i] = oct;
                        }
                        OpTQuadParam::WetScale => {
                            let eff_ws = (1.0 + d.clamp(-0.875, 1.0)).clamp(0.125, 2.0);
                            for k in 0..4 {
                                model.temporal_route.opt_to_lr[q * 4 + k][0] =
                                    (model.temporal_route.opt_to_lr[q * 4 + k][0] * eff_ws)
                                        .clamp(-4.0, 4.0);
                                model.temporal_route.opt_to_lr[q * 4 + k][1] =
                                    (model.temporal_route.opt_to_lr[q * 4 + k][1] * eff_ws)
                                        .clamp(-4.0, 4.0);
                            }
                            absorbed[i] = eff_ws - 1.0;
                        }
                        _ => {}
                    }
                }
            }
            AfarsTargetKind::PooledQ { param } => match param {
                PooledQParam::GammaBc => {
                    let old = model.pooled_q.gamma_bc;
                    let new = (old + d).clamp(0.0, 1.0);
                    model.pooled_q.gamma_bc = new;
                    absorbed[i] = new - old;
                }
                PooledQParam::ZohHoldDepth => {
                    let lim = f64::from(OP_N_PRE_V4_MAX_ZOH_HOLD_DEPTH);
                    let old = model.pooled_q.zoh_hold_depth_48k();
                    let new = (old + d).clamp(0.0, lim);
                    model.pooled_q.zoh_rate_hz = if new <= 0.0 {
                        0.0
                    } else {
                        ((1.0 - new) * 48_000.0).clamp(1.0, 48_000.0)
                    };
                    absorbed[i] = new - old;
                }
                PooledQParam::BetaQ => {
                    let lim = f64::from(OP_N_PRE_MAX_BETA_Q);
                    let old = model.pooled_q.beta_q;
                    let new = (old + d).clamp(0.0, lim);
                    model.pooled_q.beta_q = new;
                    absorbed[i] = new - old;
                }
            },
            AfarsTargetKind::PooledPPhasorRateOct => {
                if model.pooled_p.phasor_freq_hz.iter().any(|&f| f > 0.0) {
                    let oct = d.clamp(-3.0, 3.0);
                    let sc = oct.exp2();
                    let max_f = 0.49 * model.sample_rate_hz.max(44_100.0);
                    for f in &mut model.pooled_p.phasor_freq_hz {
                        *f = (*f * sc).clamp(-max_f, max_f);
                    }
                    absorbed[i] = oct;
                }
            }
            AfarsTargetKind::LfoRateDelta { lfo } if lfo < 4 => {
                lfo_rate_offset_hz[usize::from(lfo)] = d as f32;
                absorbed[i] = d;
            }
            AfarsTargetKind::LfoSkewDelta { lfo } if lfo < 4 => {
                lfo_skew_offset[usize::from(lfo)] = d.clamp(-1.0, 1.0) as f32;
                absorbed[i] = f64::from(lfo_skew_offset[usize::from(lfo)]);
            }
            AfarsTargetKind::DynGateCh { ch } if ch < 12 => {
                dyn_gate_offset[usize::from(ch)] = d as f32;
                absorbed[i] = d;
            }
            _ => {}
        }
    }

    OriginShiftResult {
        shifted_board: model,
        absorbed_deltas: absorbed,
        absorbed_z_head: absorbed_z,
        lfo_rate_offset_hz,
        lfo_skew_offset,
        dyn_gate_offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shift_board_origin_covers_all_target_kinds_and_positive_base_clamps() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.strips[0].w_ro_lr[0][0] = 0.5;
        model.strips[0].w_ro_head[0][0][0] = 0.25;
        model.strips[0].stages_s[0].drive[0] = 0.0;
        model.strips[0].stages_d[0].tau_atk_inv_hz[0] = 20.0;
        model.strips[0].stages_d[0].tau_rel_inv_hz[0] = 10.0;
        model.t_reflections[0].gain_l = 0.25;
        model.t_reflections[0].gain_r = 0.25;
        model.t_reflections[0].damp_log2_fc_hz = 12.0;
        model.transport_quads[0].delay_samples = [120.0; 4];
        model.transport_quads[0].input_gains = [0.5; 4];
        model.pooled_p.phasor_freq_hz = [1.5, 2.0, 0.0, 0.0];

        let kinds = [
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::K,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::CLp,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::CBp,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::CU,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::EnvWG,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 1,
                lane: 0,
                param: StripLParam::EnvWK,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::PWG,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 5,
                lane: 0,
                param: StripLParam::CLp,
            },
            AfarsTargetKind::StripL {
                strip: 7,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::GEven,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::WfMix,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::LinMix,
            },
            AfarsTargetKind::StripS {
                strip: 7,
                cell: 0,
                lane: 0,
                param: StripSParam::GEven,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaSlope,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaThreshold,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::VcaBMakeup,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BetaSigned,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::BetaRect,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::StereoLink,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::WP,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauAtk,
            },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripDParam::Log2TauRel,
            },
            AfarsTargetKind::StripD {
                strip: 7,
                cell: 0,
                lane: 0,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::D0SenseVcaLogBias,
            AfarsTargetKind::GlobalReflGainMod,
            AfarsTargetKind::ReflBankGain { bank: 0 },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainL,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::GainR,
            },
            AfarsTargetKind::ReflTap {
                bank: 0,
                tap: 0,
                param: ReflTapParam::DampLog2Fc,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelaySamp,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FbPsi,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DampPole,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::AllpassG,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FreezeMix,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::LfoRateHz,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::InputGainOct,
            },
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::WetScale,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            },
            AfarsTargetKind::PooledPPhasorRateOct,
            AfarsTargetKind::LfoRateDelta { lfo: 1 },
            AfarsTargetKind::LfoSkewDelta { lfo: 2 },
            AfarsTargetKind::DynGateCh { ch: 3 },
            AfarsTargetKind::Slot31 { ch: 0 },
        ];
        let mut deltas = vec![0.25_f64; kinds.len()];
        deltas[0] = f64::NAN;
        deltas[1] = 0.0;
        let mut z0 = [0.0_f64; AFARS_Z_HEAD_DIM];
        z0[0] = 1.5;

        let res = shift_board_origin_to_default_pose(&model, Tier::Lite, &kinds, &deltas, &z0);
        assert!((res.absorbed_z_head[0] - 1.5).abs() < 1.0e-12);
        assert!(
            res.shifted_board.strips[0].stages_s[0].drive[0] >= ORIGIN_SHIFT_MIN_POSITIVE_DRIVE
        );
        assert!((res.lfo_rate_offset_hz[1] - 0.25).abs() < 1.0e-6);
        assert!((res.lfo_skew_offset[2] - 0.25).abs() < 1.0e-6);
        assert!((res.dyn_gate_offset[3] - 0.25).abs() < 1.0e-6);
        assert!(res.shifted_board.pooled_q.zoh_rate_hz > 0.0);
        assert!(res.shifted_board.pooled_p.phasor_freq_hz[0] > 1.5);

        // Zero ZOH reset path when negative delta drives hold depth to 0.
        let mut m2 = res.shifted_board.clone();
        m2.pooled_q.zoh_rate_hz = 24_000.0;
        let res2 = shift_board_origin_to_default_pose(
            &m2,
            Tier::Lite,
            &[AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            }],
            &[-0.95],
            &[0.0; AFARS_Z_HEAD_DIM],
        );
        assert_eq!(res2.shifted_board.pooled_q.zoh_rate_hz, 0.0);
    }
}
