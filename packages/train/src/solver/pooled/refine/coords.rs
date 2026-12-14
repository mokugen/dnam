//! Smooth interior coordinate packing and unpacking across active pooled `{T_mod, P, Q}` and
//! front-end `D_0` continuous parameters (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[dsp.op-n.bitcrusher.quantizer]`, `ref[dsp.op-t.ring.declaration]`).

use core::f64::consts::PI;

use dnam_kernels::OP_N_PRE_BETA_BYPASS_EPS;
use dnam_vm::Tier;

use crate::control::stability::MIN_DELAY_CROSSBAR_V4_SAMP;
use crate::linalg::coords::{ParamBoundSpec, U_SATURATION_LIMIT};
use crate::solver::eval::{D0FrontParamsF64, PooledPParamsF64};
use crate::solver::model::{MIN_LOG2_FC_HZ, SonaV5ModelF64};
use crate::solver::pooled::op_t_quad::is_op_t_quad_active;

pub(super) const TANH_LIMIT: f64 = 6.5;
/// Dimensionless logarithmic coordinate scale (`u = 4 * ln(v)`, so `du = 0.25` is a `~6.45%`
/// relative step uniformly across Hz rates and sample delays).
pub(super) const LOG_COORD_SCALE: f64 = 4.0;
pub(super) const PHASOR_ASINH_SCALE_HZ: f64 = 4.0;
pub(super) const RAMP_ASINH_SCALE_HZ: f64 = 2.0;
pub(super) const ASINH_U_LIMIT: f64 = U_SATURATION_LIMIT - 1.0;

/// Strict interior `PooledBusP` pitch-tracker cutoff `log2(Hz)` lower bound (`> LOG2_10`).
pub(super) const OP_P_FC_TRK_LOG2_MIN: f64 = MIN_LOG2_FC_HZ + 0.05;
/// Strict interior `PooledBusP` pitch-tracker cutoff `log2(Hz)` upper bound (`< 14.0`, matching VM hydration).
pub(super) const OP_P_FC_TRK_LOG2_MAX: f64 = 13.95;
/// Strict interior `PooledBusP` dual-octave sub-harmonic blend lower bound (`> 0.0`, matching VM `[0.0, 2.0]`).
pub(super) const OP_P_OCT_GAIN_MIN: f64 = 1.0e-3;
/// Strict interior `PooledBusP` dual-octave sub-harmonic blend upper bound (`< 2.0`, matching VM `[0.0, 2.0]`).
pub(super) const OP_P_OCT_GAIN_MAX: f64 = 1.999;

const _: () = assert!(OP_P_FC_TRK_LOG2_MIN > MIN_LOG2_FC_HZ && OP_P_FC_TRK_LOG2_MAX < 14.0);
const _: () = assert!(OP_P_FC_TRK_LOG2_MIN < OP_P_FC_TRK_LOG2_MAX);
const _: () = assert!(OP_P_OCT_GAIN_MIN > 0.0 && OP_P_OCT_GAIN_MAX < 2.0);
const _: () = assert!(OP_P_OCT_GAIN_MIN < OP_P_OCT_GAIN_MAX);

/// Semantic role of a packed `{T_mod, P, Q}` coordinate used to target finite-step oscillatory /
/// staircase probes selectively before joint `L-BFGS` gradient refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpqCoordKind {
    /// Oscillatory frequency or fractional transport lag (`phasor_freq_hz`, `lfo_rate_hz`,
    /// `delay_samples`, `zoh_rate_hz`, `ramp_rate_hz`).
    OscillatoryRateOrLag,
    /// Staircase bit-depth exponent (`pooled_q.beta_q`).
    QuantizerBitDepth,
    /// Smooth continuous gain, cutoff, pole, angle, or wet blend.
    SmoothContinuous,
}

/// Fixed active-coordinate descriptor for pooled `{T_mod, P, Q}` and front-end `D_0` parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PooledTpqMask {
    /// Active quality tier (`determines tier_transport_quad_count`).
    pub tier: Tier,
    /// Stereo channel independence flag.
    pub is_stereo: bool,
    /// Upper bound on `Op-T` `delay_samples` (`48 kHz` frames, kept `< max_tau` of evaluation buffer).
    pub max_delay_samples_48k: f64,
    /// Include `PooledBusP` tracker & octave parameters.
    pub opt_p: bool,
    /// Include `pooled_p.crossbar_op_gains[0]` (`0 < gain < 4`).
    pub has_op_p_gain: bool,
    /// Bitmask (`bits 0..4`) of active `PooledBusP` quadrature phasors.
    pub active_phasors_mask: u8,
    /// Bitmask (`bits 0..4`) of active `Op-T` transport quads (`q < tier_transport_quad_count`).
    pub active_quads_mask: u8,
    /// Bitmask (`bits 0..4`) of active quads with `lfo_rate_hz > 0` or `lfo_depths > 0`.
    pub quad_lfo_mask: u8,
    /// Bitmask (`bits 0..4`) of active quads with `damp_pole > 0`.
    pub quad_damp_mask: u8,
    /// Bitmask (`bits 0..4`) of active quads with active pitch/grain ramp.
    pub quad_ramp_mask: u8,
    /// Include `model.g_di_lr` jointly when `Op-T` wet quads are active (`Psi` excludes `Op-T`).
    pub opt_g_di_with_t: bool,
    /// Include `pooled_p.crossbar_op_gains[1]` (`0 < gain < 4`) when a strip reads `v_T`.
    pub has_op_t_gain: bool,
    /// `16`-bit mask of active `temporal_route.opt_to_lr[0..16]` rows feeding `v_T`.
    pub active_opt_to_lr_mask: u16,
    /// Include `temporal_route.quad_uin_send` when `Op-T` quads are active and `quad_uin_send != 0`.
    pub has_quad_uin_send: bool,
    /// Include front-end `D_0` sensing & Log-Knee VCA parameters when active.
    pub has_d0_front: bool,
    /// Bitmask (`bits 0..4`) of active front-end `D_0` sensing lanes.
    pub d0_sense_mask: u8,
    /// Include `pooled_q.pre_mix` (`0 < mix < 1`).
    pub q_has_pre_mix: bool,
    /// Include `pooled_q.post_mix` (`0 < mix < 1`).
    pub q_has_post_mix: bool,
    /// Include `pooled_q.zoh_rate_hz` (`10 < rate < 48_000`).
    pub q_has_zoh_rate: bool,
    /// Include `pooled_q.beta_q` (`> bypass_eps`).
    pub q_has_beta_q: bool,
    /// Include `pooled_q.gamma_bc` (`0 < gamma < 1`).
    pub q_has_gamma_bc: bool,
    /// Include `pooled_q.kappa_h` (`0 < kappa < 1`).
    pub q_has_kappa_h: bool,
}

impl PooledTpqMask {
    /// Auto-detects all active `{T_mod, P, Q}` continuous coordinates on `model` for `num_frames`.
    #[must_use]
    pub fn from_model(
        model: &SonaV5ModelF64,
        tier: Tier,
        is_stereo: bool,
        num_frames: usize,
    ) -> Self {
        let m_core = usize::from(model.oversample_factor.max(1));
        let sr = model.sample_rate_hz.max(44_100.0);
        let p_res = PooledPParamsF64::from_model(&model.pooled_p, sr, m_core);
        let mut active_phasors_mask = 0_u8;
        for j in 0..4 {
            if model.pooled_p.phasor_freq_hz[j].abs() > 1.0e-9
                || model
                    .pooled_p
                    .carrier_basis_w
                    .iter()
                    .any(|r| r[j].abs() > 1.0e-9)
            {
                active_phasors_mask |= 1 << j;
            }
        }
        let has_op_p_gain =
            model.pooled_p.crossbar_op_gains[0] > 0.0 && model.pooled_p.crossbar_op_gains[0] < 4.0;
        let opt_p = p_res.active;

        let n_q = SonaV5ModelF64::tier_transport_quad_count(tier);
        let n_strips = SonaV5ModelF64::tier_strip_count(tier);
        let mut active_quads_mask = 0_u8;
        let mut quad_lfo_mask = 0_u8;
        let mut quad_damp_mask = 0_u8;
        let mut quad_ramp_mask = 0_u8;
        for q in 0..n_q {
            let tq = &model.transport_quads[q];
            if is_op_t_quad_active(tq) {
                active_quads_mask |= 1 << q;
                if tq.lfo_rate_hz > 0.0 || tq.lfo_depths.iter().any(|&d| d > 0.0) {
                    quad_lfo_mask |= 1 << q;
                }
                if tq.damp_pole > 0.0 && tq.damp_pole < 0.9995 {
                    quad_damp_mask |= 1 << q;
                }
                if tq.ramp_rate_hz.abs() > 1.0e-9 || tq.ramp_spans_samples.iter().any(|&s| s > 0.0)
                {
                    quad_ramp_mask |= 1 << q;
                }
            }
        }
        let any_vt_reader = model.strips[..n_strips].iter().any(|st| st.has_vt_return());
        let mut active_opt_to_lr_mask = 0_u16;
        if any_vt_reader && model.pooled_p.crossbar_op_gains[1] > 0.0 {
            for q in 0..n_q {
                if (active_quads_mask & (1 << q)) == 0 {
                    continue;
                }
                for k in 0..4 {
                    let idx = q * 4 + k;
                    if model.temporal_route.opt_to_lr[idx] != [0.0; 2] {
                        active_opt_to_lr_mask |= 1 << idx;
                    }
                }
            }
        }
        let has_op_t_gain = active_opt_to_lr_mask != 0
            && model.pooled_p.crossbar_op_gains[1] > 0.0
            && model.pooled_p.crossbar_op_gains[1] < 4.0;
        let has_quad_uin_send = active_quads_mask != 0
            && model.temporal_route.quad_uin_send.abs() > 1.0e-9
            && model.temporal_route.quad_uin_send.abs() < 4.0;

        let d0_p = D0FrontParamsF64::from_route(&model.temporal_route, sr);
        let mut d0_sense_mask = 0_u8;
        for k in 0..4 {
            if model.temporal_route.sense_in_l[k] != 0.0
                || model.temporal_route.sense_in_r[k] != 0.0
            {
                d0_sense_mask |= 1 << k;
            }
        }
        let has_d0_front = d0_p.active
            && d0_sense_mask != 0
            && (d0_p.slope != 0.0 || d0_p.b_makeup != 0.0)
            && d0_p.tau_grad_open;

        let q = &model.pooled_q;
        let q_active = q.pre_mix > 0.0 || q.post_mix > 0.0;
        let scale = sr / 48_000.0;
        let max_d = (((num_frames as f64) / scale) - 4.0).clamp(64.0, 120_000.0);

        Self {
            tier,
            is_stereo,
            max_delay_samples_48k: max_d,
            opt_p,
            has_op_p_gain,
            active_phasors_mask,
            active_quads_mask,
            quad_lfo_mask,
            quad_damp_mask,
            quad_ramp_mask,
            opt_g_di_with_t: active_quads_mask != 0,
            has_op_t_gain,
            active_opt_to_lr_mask,
            has_quad_uin_send,
            has_d0_front,
            d0_sense_mask,
            q_has_pre_mix: q_active && q.pre_mix > 0.0 && q.pre_mix < 1.0,
            q_has_post_mix: q_active && q.post_mix > 0.0 && q.post_mix < 1.0,
            q_has_zoh_rate: q_active && q.zoh_rate_hz > 10.0 && q.zoh_rate_hz < 48_000.0,
            q_has_beta_q: q_active && q.beta_q > f64::from(OP_N_PRE_BETA_BYPASS_EPS),
            q_has_gamma_bc: q_active && q.gamma_bc > 0.0 && q.gamma_bc < 1.0,
            q_has_kappa_h: q_active && q.kappa_h > 0.0 && q.kappa_h < 1.0,
        }
    }
}

#[inline]
pub(super) fn enc_tanh(v: f64, lo: f64, hi: f64) -> f64 {
    let mid = 0.5 * (lo + hi);
    let half = (0.5 * (hi - lo)).max(1.0e-12);
    let vf = if v.is_finite() { v } else { mid };
    let t_lim = TANH_LIMIT.tanh();
    let t = ((vf - mid) / half).clamp(-t_lim, t_lim);
    t.atanh().clamp(-TANH_LIMIT, TANH_LIMIT)
}

#[inline]
pub(super) fn dec_tanh(u: f64, lo: f64, hi: f64) -> (f64, f64) {
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let uc = if u.is_finite() {
        u.clamp(-TANH_LIMIT, TANH_LIMIT)
    } else {
        0.0
    };
    let th = uc.tanh();
    (mid + half * th, half * (1.0 - th * th))
}

#[inline]
pub(super) fn pull_tanh(v: f64, gv: f64, lo: f64, hi: f64) -> f64 {
    gv * dec_tanh(enc_tanh(v, lo, hi), lo, hi).1
}

#[inline]
pub(super) fn enc_log(v: f64, lo: f64, hi: f64) -> (f64, f64, f64) {
    let lu = LOG_COORD_SCALE * lo.ln();
    let hu = LOG_COORD_SCALE * hi.ln();
    let vc = if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        (lo * hi).sqrt()
    };
    ((LOG_COORD_SCALE * vc.ln()).clamp(lu, hu), lu, hu)
}

#[inline]
pub(super) fn dec_log(u: f64, lo: f64, hi: f64) -> (f64, f64) {
    let lu = LOG_COORD_SCALE * lo.ln();
    let hu = LOG_COORD_SCALE * hi.ln();
    let uc = if u.is_finite() {
        u.clamp(lu, hu)
    } else {
        0.5 * (lu + hu)
    };
    let v = (uc / LOG_COORD_SCALE).exp().clamp(lo, hi);
    (v, v / LOG_COORD_SCALE)
}

#[inline]
pub(super) fn pull_log(v: f64, gv: f64, lo: f64, hi: f64) -> f64 {
    let (u, _, _) = enc_log(v, lo, hi);
    gv * dec_log(u, lo, hi).1
}

#[inline]
pub(super) fn enc_asinh_sym(v: f64, scale: f64, limit: f64) -> f64 {
    ParamBoundSpec::AsinhBoxSym { scale, limit }
        .to_unconstrained(v)
        .clamp(-ASINH_U_LIMIT, ASINH_U_LIMIT)
}

#[inline]
pub(super) fn dec_asinh_sym(u: f64, scale: f64, limit: f64) -> (f64, f64) {
    let uc = if u.is_finite() {
        u.clamp(-ASINH_U_LIMIT, ASINH_U_LIMIT)
    } else {
        0.0
    };
    ParamBoundSpec::AsinhBoxSym { scale, limit }.to_physical_and_deriv(uc)
}

#[inline]
pub(super) fn pull_asinh_sym(v: f64, gv: f64, scale: f64, limit: f64) -> f64 {
    gv * dec_asinh_sym(enc_asinh_sym(v, scale, limit), scale, limit).1
}

struct TpqPacker {
    x: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    kinds: Vec<TpqCoordKind>,
}

impl TpqPacker {
    fn new() -> Self {
        Self {
            x: Vec::with_capacity(64),
            lo: Vec::with_capacity(64),
            hi: Vec::with_capacity(64),
            kinds: Vec::with_capacity(64),
        }
    }

    fn push_tanh(&mut self, v: f64, l: f64, h: f64, kind: TpqCoordKind) {
        self.x.push(enc_tanh(v, l, h));
        self.lo.push(-TANH_LIMIT);
        self.hi.push(TANH_LIMIT);
        self.kinds.push(kind);
    }

    fn push_log(&mut self, v: f64, l: f64, h: f64, kind: TpqCoordKind) {
        let (u, lu, hu) = enc_log(v, l, h);
        self.x.push(u);
        self.lo.push(lu);
        self.hi.push(hu);
        self.kinds.push(kind);
    }

    fn push_asinh_sym(&mut self, v: f64, scale: f64, limit: f64, kind: TpqCoordKind) {
        self.x.push(enc_asinh_sym(v, scale, limit));
        self.lo.push(-ASINH_U_LIMIT);
        self.hi.push(ASINH_U_LIMIT);
        self.kinds.push(kind);
    }
}

/// Packs active `{T_mod, P, Q}` and front-end `D_0` parameters into smooth interior coordinates.
#[must_use]
pub fn pack_pooled_tpq_params(
    model: &SonaV5ModelF64,
    mask: PooledTpqMask,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<TpqCoordKind>) {
    let mut p = TpqPacker::new();
    let max_f = 0.48 * model.sample_rate_hz.max(44_100.0);

    if mask.opt_p {
        let pp = &model.pooled_p;
        if mask.has_op_p_gain {
            p.push_tanh(
                pp.crossbar_op_gains[0],
                1.0e-4,
                3.999,
                TpqCoordKind::SmoothContinuous,
            );
        }
        p.push_tanh(
            pp.op_p_fc_trk_log2_hz,
            OP_P_FC_TRK_LOG2_MIN,
            OP_P_FC_TRK_LOG2_MAX,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_tanh(
            pp.op_p_alpha_oct,
            OP_P_OCT_GAIN_MIN,
            OP_P_OCT_GAIN_MAX,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_tanh(
            pp.op_p_beta_oc2,
            OP_P_OCT_GAIN_MIN,
            OP_P_OCT_GAIN_MAX,
            TpqCoordKind::SmoothContinuous,
        );
        for j in 0..4 {
            if (mask.active_phasors_mask & (1 << j)) != 0 {
                p.push_asinh_sym(
                    pp.phasor_freq_hz[j],
                    PHASOR_ASINH_SCALE_HZ,
                    max_f,
                    TpqCoordKind::OscillatoryRateOrLag,
                );
                if mask.is_stereo {
                    p.push_tanh(
                        pp.phasor_stereo_phase[j],
                        -PI + 1.0e-3,
                        PI - 1.0e-3,
                        TpqCoordKind::SmoothContinuous,
                    );
                }
                for r in 0..3 {
                    p.push_tanh(
                        pp.carrier_basis_w[r][j],
                        -8.0,
                        8.0,
                        TpqCoordKind::SmoothContinuous,
                    );
                }
            }
        }
    }

    let min_d = MIN_DELAY_CROSSBAR_V4_SAMP + 0.5;
    let max_d = mask.max_delay_samples_48k.max(min_d + 8.0);
    for q in 0..4 {
        if (mask.active_quads_mask & (1 << q)) == 0 {
            continue;
        }
        let tq = &model.transport_quads[q];
        for k in 0..4 {
            p.push_log(
                tq.delay_samples[k],
                min_d,
                max_d,
                TpqCoordKind::OscillatoryRateOrLag,
            );
        }
        if (mask.quad_lfo_mask & (1 << q)) != 0 {
            p.push_log(
                tq.lfo_rate_hz,
                1.0e-2,
                15.95,
                TpqCoordKind::OscillatoryRateOrLag,
            );
            for k in 0..4 {
                p.push_log(
                    tq.lfo_depths[k],
                    1.0e-2,
                    250.0,
                    TpqCoordKind::SmoothContinuous,
                );
            }
        }
        p.push_tanh(tq.g_loop, -0.985, 0.985, TpqCoordKind::SmoothContinuous);
        if (mask.quad_damp_mask & (1 << q)) != 0 {
            p.push_tanh(tq.damp_pole, 1.0e-3, 0.995, TpqCoordKind::SmoothContinuous);
        }
        for k in 0..4 {
            p.push_tanh(
                tq.input_gains[k],
                -3.95,
                3.95,
                TpqCoordKind::SmoothContinuous,
            );
            p.push_tanh(tq.wet_tap_l[k], -3.95, 3.95, TpqCoordKind::SmoothContinuous);
            if mask.is_stereo {
                p.push_tanh(tq.wet_tap_r[k], -3.95, 3.95, TpqCoordKind::SmoothContinuous);
            }
        }
        p.push_tanh(
            tq.fb_psi,
            -PI + 1.0e-3,
            PI - 1.0e-3,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_tanh(
            tq.scat_psi,
            -PI + 1.0e-3,
            PI - 1.0e-3,
            TpqCoordKind::SmoothContinuous,
        );
        if (mask.quad_ramp_mask & (1 << q)) != 0 {
            p.push_asinh_sym(
                tq.ramp_rate_hz,
                RAMP_ASINH_SCALE_HZ,
                63.0,
                TpqCoordKind::OscillatoryRateOrLag,
            );
            for k in 0..4 {
                p.push_tanh(
                    tq.ramp_spans_samples[k],
                    1.0e-2,
                    (max_d - min_d).max(1.0),
                    TpqCoordKind::SmoothContinuous,
                );
            }
        }
    }

    if mask.opt_g_di_with_t {
        p.push_tanh(
            model.g_di_lr[0],
            -3.95,
            3.95,
            TpqCoordKind::SmoothContinuous,
        );
        if mask.is_stereo {
            p.push_tanh(
                model.g_di_lr[1],
                -3.95,
                3.95,
                TpqCoordKind::SmoothContinuous,
            );
        }
    }
    if mask.has_op_t_gain {
        p.push_tanh(
            model.pooled_p.crossbar_op_gains[1],
            1.0e-4,
            3.999,
            TpqCoordKind::SmoothContinuous,
        );
    }
    for idx in 0..16 {
        if (mask.active_opt_to_lr_mask & (1 << idx)) != 0 {
            p.push_tanh(
                model.temporal_route.opt_to_lr[idx][0],
                -3.95,
                3.95,
                TpqCoordKind::SmoothContinuous,
            );
            if mask.is_stereo {
                p.push_tanh(
                    model.temporal_route.opt_to_lr[idx][1],
                    -3.95,
                    3.95,
                    TpqCoordKind::SmoothContinuous,
                );
            }
        }
    }
    if mask.has_quad_uin_send {
        p.push_tanh(
            model.temporal_route.quad_uin_send,
            -3.95,
            3.95,
            TpqCoordKind::SmoothContinuous,
        );
    }
    if mask.has_d0_front {
        let tr = &model.temporal_route;
        for k in 0..4 {
            if (mask.d0_sense_mask & (1 << k)) != 0 {
                p.push_tanh(
                    tr.sense_in_l[k],
                    -3.95,
                    3.95,
                    TpqCoordKind::SmoothContinuous,
                );
                if mask.is_stereo {
                    p.push_tanh(
                        tr.sense_in_r[k],
                        -3.95,
                        3.95,
                        TpqCoordKind::SmoothContinuous,
                    );
                }
            }
        }
        p.push_log(
            tr.sense_vca_params[0],
            1.0e-4,
            16.0,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_log(
            tr.sense_vca_params[1],
            1.0e-3,
            16.0,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_tanh(
            tr.sense_vca_params[2],
            -16.0,
            16.0,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_tanh(
            tr.sense_vca_params[3],
            -3.95,
            3.95,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_tanh(
            tr.sense_vca_params[4],
            -4.95,
            3.95,
            TpqCoordKind::SmoothContinuous,
        );
        p.push_log(
            tr.sense_vca_params[5],
            0.25,
            2_048.0,
            TpqCoordKind::SmoothContinuous,
        );
    }

    let pq = &model.pooled_q;
    if mask.q_has_pre_mix {
        p.push_tanh(pq.pre_mix, 1.0e-3, 0.999, TpqCoordKind::SmoothContinuous);
    }
    if mask.q_has_post_mix {
        p.push_tanh(pq.post_mix, 1.0e-3, 0.999, TpqCoordKind::SmoothContinuous);
    }
    if mask.q_has_zoh_rate {
        p.push_log(
            pq.zoh_rate_hz,
            20.0,
            47_500.0,
            TpqCoordKind::OscillatoryRateOrLag,
        );
    }
    if mask.q_has_beta_q {
        p.push_tanh(pq.beta_q, 0.05, 15.95, TpqCoordKind::QuantizerBitDepth);
    }
    if mask.q_has_gamma_bc {
        p.push_tanh(pq.gamma_bc, 1.0e-3, 0.999, TpqCoordKind::SmoothContinuous);
    }
    if mask.q_has_kappa_h {
        p.push_tanh(pq.kappa_h, 1.0e-3, 0.999, TpqCoordKind::SmoothContinuous);
    }

    (p.x, p.lo, p.hi, p.kinds)
}

/// Unpacks `{T_mod, P, Q}` and front-end `D_0` smooth interior coordinates `x` back into `model`.
pub fn unpack_pooled_tpq_params(model: &mut SonaV5ModelF64, mask: PooledTpqMask, x: &[f64]) {
    let mut idx = 0_usize;
    let mut next = || {
        let v = x[idx];
        idx += 1;
        v
    };
    let max_f = 0.48 * model.sample_rate_hz.max(44_100.0);

    if mask.opt_p {
        let pp = &mut model.pooled_p;
        if mask.has_op_p_gain {
            pp.crossbar_op_gains[0] = dec_tanh(next(), 1.0e-4, 3.999).0;
        }
        pp.op_p_fc_trk_log2_hz = dec_tanh(next(), OP_P_FC_TRK_LOG2_MIN, OP_P_FC_TRK_LOG2_MAX).0;
        pp.op_p_alpha_oct = dec_tanh(next(), OP_P_OCT_GAIN_MIN, OP_P_OCT_GAIN_MAX).0;
        pp.op_p_beta_oc2 = dec_tanh(next(), OP_P_OCT_GAIN_MIN, OP_P_OCT_GAIN_MAX).0;
        for j in 0..4 {
            if (mask.active_phasors_mask & (1 << j)) != 0 {
                pp.phasor_freq_hz[j] = dec_asinh_sym(next(), PHASOR_ASINH_SCALE_HZ, max_f).0;
                pp.phasor_stereo_phase[j] = if mask.is_stereo {
                    dec_tanh(next(), -PI + 1.0e-3, PI - 1.0e-3).0
                } else {
                    0.0
                };
                for r in 0..3 {
                    pp.carrier_basis_w[r][j] = dec_tanh(next(), -8.0, 8.0).0;
                }
            }
        }
    }

    let min_d = MIN_DELAY_CROSSBAR_V4_SAMP + 0.5;
    let max_d = mask.max_delay_samples_48k.max(min_d + 8.0);
    for q in 0..4 {
        if (mask.active_quads_mask & (1 << q)) == 0 {
            continue;
        }
        let tq = &mut model.transport_quads[q];
        for k in 0..4 {
            tq.delay_samples[k] = dec_log(next(), min_d, max_d).0;
        }
        if (mask.quad_lfo_mask & (1 << q)) != 0 {
            tq.lfo_rate_hz = dec_log(next(), 1.0e-2, 15.95).0;
            for k in 0..4 {
                tq.lfo_depths[k] = dec_log(next(), 1.0e-2, 250.0).0;
            }
        }
        tq.g_loop = dec_tanh(next(), -0.985, 0.985).0;
        if (mask.quad_damp_mask & (1 << q)) != 0 {
            tq.damp_pole = dec_tanh(next(), 1.0e-3, 0.995).0;
        }
        for k in 0..4 {
            tq.input_gains[k] = dec_tanh(next(), -3.95, 3.95).0;
            tq.wet_tap_l[k] = dec_tanh(next(), -3.95, 3.95).0;
            tq.wet_tap_r[k] = if mask.is_stereo {
                dec_tanh(next(), -3.95, 3.95).0
            } else {
                tq.wet_tap_l[k]
            };
        }
        tq.fb_psi = dec_tanh(next(), -PI + 1.0e-3, PI - 1.0e-3).0;
        tq.scat_psi = dec_tanh(next(), -PI + 1.0e-3, PI - 1.0e-3).0;
        if (mask.quad_ramp_mask & (1 << q)) != 0 {
            tq.ramp_rate_hz = dec_asinh_sym(next(), RAMP_ASINH_SCALE_HZ, 63.0).0;
            for k in 0..4 {
                tq.ramp_spans_samples[k] = dec_tanh(next(), 1.0e-2, (max_d - min_d).max(1.0)).0;
            }
        }
    }

    if mask.opt_g_di_with_t {
        let gl = dec_tanh(next(), -3.95, 3.95).0;
        let gr = if mask.is_stereo {
            dec_tanh(next(), -3.95, 3.95).0
        } else {
            gl
        };
        model.g_di_lr = [gl, gr];
    }
    if mask.has_op_t_gain {
        model.pooled_p.crossbar_op_gains[1] = dec_tanh(next(), 1.0e-4, 3.999).0;
    }
    for idx in 0..16 {
        if (mask.active_opt_to_lr_mask & (1 << idx)) != 0 {
            let wl = dec_tanh(next(), -3.95, 3.95).0;
            let wr = if mask.is_stereo {
                dec_tanh(next(), -3.95, 3.95).0
            } else {
                wl
            };
            model.temporal_route.opt_to_lr[idx] = [wl, wr];
        }
    }
    if mask.has_quad_uin_send {
        model.temporal_route.quad_uin_send = dec_tanh(next(), -3.95, 3.95).0;
    }
    if mask.has_d0_front {
        let tr = &mut model.temporal_route;
        for k in 0..4 {
            if (mask.d0_sense_mask & (1 << k)) != 0 {
                let sl = dec_tanh(next(), -3.95, 3.95).0;
                let sr = if mask.is_stereo {
                    dec_tanh(next(), -3.95, 3.95).0
                } else {
                    sl
                };
                tr.sense_in_l[k] = sl;
                tr.sense_in_r[k] = sr;
            }
        }
        tr.sense_vca_params[0] = dec_log(next(), 1.0e-4, 16.0).0;
        tr.sense_vca_params[1] = dec_log(next(), 1.0e-3, 16.0).0;
        tr.sense_vca_params[2] = dec_tanh(next(), -16.0, 16.0).0;
        tr.sense_vca_params[3] = dec_tanh(next(), -3.95, 3.95).0;
        tr.sense_vca_params[4] = dec_tanh(next(), -4.95, 3.95).0;
        tr.sense_vca_params[5] = dec_log(next(), 0.25, 2_048.0).0;
    }

    let pq = &mut model.pooled_q;
    if mask.q_has_pre_mix {
        pq.pre_mix = dec_tanh(next(), 1.0e-3, 0.999).0;
    }
    if mask.q_has_post_mix {
        pq.post_mix = dec_tanh(next(), 1.0e-3, 0.999).0;
    }
    if mask.q_has_zoh_rate {
        pq.zoh_rate_hz = dec_log(next(), 20.0, 47_500.0).0;
    }
    if mask.q_has_beta_q {
        pq.beta_q = dec_tanh(next(), 0.05, 15.95).0;
    }
    if mask.q_has_gamma_bc {
        pq.gamma_bc = dec_tanh(next(), 1.0e-3, 0.999).0;
    }
    if mask.q_has_kappa_h {
        pq.kappa_h = dec_tanh(next(), 1.0e-3, 0.999).0;
    }
    debug_assert_eq!(idx, x.len());
}
