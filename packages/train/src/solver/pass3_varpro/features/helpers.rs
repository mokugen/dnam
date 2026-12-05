//! Stateless Pass-3 high-pass shelf, `Op-T` bank filtering, and tier prefix unpacking helpers.

mod off48k;

use crate::control::stability::MAX_RO_POLE_48K_F64;

use super::super::super::model::cascade::sanitize_unit_f64;
use super::super::super::model::{SonaModelF64, TierReadoutPrefixF64};
use super::super::super::pass2_opt::op_t_quad::forward::{
    OpTForwardWorkspace, OpTModSchedule, OpTOutTarget, OpTResolvedParams,
    eval_op_t_quad_forward_into,
};
use super::super::super::pass2_opt::op_t_quad::has_wet_op_t_output;
use super::fir_basis::{HostFirLinearBasis, tier_prep_len};

#[cfg(test)]
use super::super::super::pass2_opt::op_t_quad::{
    OpTBankEvalSpec, eval_op_t_bank_stereo_with_cb_lfo_and_adjoint,
};

/// Borrowed Ultra and optional prefix [`HostFirLinearBasis`] tables for nested Pass-3 FIR extraction.
pub(super) struct FirTierBases<'a> {
    pub ultra: &'a HostFirLinearBasis,
    pub prefixes: &'a [Option<HostFirLinearBasis>; 3],
}

/// Evaluates the scalar 1-pole high-pass branch `u[t] - lp(u; pole)[t]`.
#[must_use]
pub(in super::super) fn eval_highpass_pole(sig: &[f64], pole: f64) -> Vec<f64> {
    let mut hp = vec![0.0_f64; sig.len()];
    if pole <= 0.0 || !pole.is_finite() {
        return hp;
    }
    let p = pole.clamp(0.0, MAX_RO_POLE_48K_F64);
    let one_m_p = 1.0 - p;
    let mut lp = 0.0_f64;
    for (i, &u) in sig.iter().enumerate() {
        lp = p * lp + one_m_p * u;
        hp[i] = u - lp;
    }
    hp
}

#[inline]
pub(super) fn is_op_t_active_up_to(model: &SonaModelF64, active_opt: usize) -> bool {
    model.transport_quads[..active_opt.min(model.transport_quads.len())]
        .iter()
        .any(has_wet_op_t_output)
}

#[cfg(test)]
#[inline]
pub(super) fn is_op_t_strictly_lti_up_to(model: &SonaModelF64, active_opt: usize) -> bool {
    model.transport_quads[..active_opt.min(model.transport_quads.len())]
        .iter()
        .all(|tq| {
            tq.g_loop.abs() <= 1.0e-12
                && tq.lfo_rate_hz.abs() <= 1.0e-12
                && tq.ramp_rate_hz.abs() <= 1.0e-12
                && tq.freeze_mix.abs() <= 1.0e-12
                && tq.lfo_depths.iter().all(|&v| v.abs() <= 1.0e-12)
                && tq.ramp_spans_samples.iter().all(|&v| v.abs() <= 1.0e-12)
        })
}

pub(in super::super) fn apply_op_t_series_channel_bank(
    model: &SonaModelF64,
    sig: &[f64],
    is_right: bool,
    active_opt: usize,
) -> Vec<f64> {
    let n = sig.len();
    let dry = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let q_opt = active_opt.clamp(1, model.transport_quads.len());
    if !is_op_t_active_up_to(model, q_opt) {
        return sig.iter().map(|&v| dry * v).collect();
    }
    let cb_lfo_ctx = model.extract_cb_lfo_context();
    let mut out = vec![0.0_f64; n];
    let mut ws = OpTForwardWorkspace::default();
    let inputs = if is_right {
        (None, Some(sig))
    } else {
        (Some(sig), None)
    };
    for q in 0..q_opt {
        if has_wet_op_t_output(&model.transport_quads[q]) {
            let resolved = OpTResolvedParams::from_quad_with_os_and_cb(
                &model.transport_quads[q],
                model.sample_rate_hz,
                n,
                model.dc_blocker_pole_5hz,
                (0, [0.0; 4], &cb_lfo_ctx),
            );
            eval_op_t_quad_forward_into(
                &resolved,
                inputs,
                n,
                None,
                &mut ws,
                OpTOutTarget::SingleChannel {
                    out: &mut out,
                    is_right,
                    add: true,
                },
            );
        }
    }
    for (dst, &s) in out.iter_mut().zip(sig) {
        *dst += dry * s;
    }
    out
}

#[cfg(test)]
pub(super) fn apply_op_t_stereo_bank(
    model: &SonaModelF64,
    sig_l: &[f64],
    sig_r: &[f64],
    active_opt: usize,
) -> (Vec<f64>, Vec<f64>) {
    let dry = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let q_opt = active_opt.clamp(1, model.transport_quads.len());
    if !is_op_t_active_up_to(model, q_opt) {
        return (
            sig_l.iter().map(|&v| dry * v).collect(),
            sig_r.iter().map(|&v| dry * v).collect(),
        );
    }
    let cb_lfo_ctx = model.extract_cb_lfo_context();
    let (tl, tr, _) = eval_op_t_bank_stereo_with_cb_lfo_and_adjoint(
        (sig_l, sig_r),
        &model.transport_quads,
        OpTBankEvalSpec {
            active_quads: q_opt,
            sample_rate_hz: model.sample_rate_hz,
            wet_dc_pole_48k: model.dc_blocker_pole_5hz,
            cb_lfo: &cb_lfo_ctx,
        },
        None,
    );
    let out_l = sig_l.iter().zip(&tl).map(|(&s, &w)| dry * s + w).collect();
    let out_r = sig_r.iter().zip(&tr).map(|(&s, &w)| dry * s + w).collect();
    (out_l, out_r)
}

/// Reusable multi-column `Op-T` evaluator plan hoisting resolved quad parameters, modulation
/// schedules, and delay-ring scratch storage across Pass-3 feature matrix construction.
pub(super) struct OpTSeriesPlan {
    dry: f64,
    n: usize,
    any_active: bool,
    all_shift_invariant: bool,
    quads: [Option<OpTResolvedParams>; 4],
    scheds: [Option<OpTModSchedule>; 4],
    ws: OpTForwardWorkspace,
    acc: Vec<f64>,
}

/// Destination tier matrices and geometry for writing one post-warmup feature column.
pub(super) struct TierColTarget<'a, 'b> {
    pub is_right: bool,
    pub tier_dims: [usize; 4],
    pub tier_mats: &'a mut [Option<&'b mut [f32]>; 4],
    pub w: usize,
}

impl OpTSeriesPlan {
    pub(super) fn new(model: &SonaModelF64, n: usize) -> Self {
        let dry = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
        let cb_lfo_ctx = model.extract_cb_lfo_context();
        let mut quads = [None, None, None, None];
        let mut scheds = [None, None, None, None];
        let mut any_active = false;
        let mut all_shift_invariant = true;
        for q in 0..4 {
            if has_wet_op_t_output(&model.transport_quads[q]) {
                let p = OpTResolvedParams::from_quad_with_os_and_cb(
                    &model.transport_quads[q],
                    model.sample_rate_hz,
                    n,
                    model.dc_blocker_pole_5hz,
                    (0, [0.0; 4], &cb_lfo_ctx),
                );
                if !p.all_tau_const {
                    all_shift_invariant = false;
                    let mut sched = OpTModSchedule::default();
                    sched.build_into(&p, n);
                    scheds[q] = Some(sched);
                }
                quads[q] = Some(p);
                any_active = true;
            }
        }
        Self {
            dry,
            n,
            any_active,
            all_shift_invariant,
            quads,
            scheds,
            ws: OpTForwardWorkspace::default(),
            acc: vec![0.0_f64; n],
        }
    }

    /// Evaluates `col` across all requested nested tiers (`[Lite, Full, Pro, Ultra]`) in a single
    /// incremental pass over `q = 0..4` and writes post-warmup `f32` samples at `col_idx`.
    pub(super) fn eval_col_into_tiers(
        &mut self,
        col: &[f64],
        col_idx: usize,
        dst_tiers: &mut TierColTarget<'_, '_>,
    ) {
        let n = self.n;
        let m = n - dst_tiers.w;
        if col[..n].iter().all(|&v| v == 0.0) {
            return;
        }
        if !self.any_active {
            let unit_dry = (self.dry - 1.0).abs() <= 1.0e-12;
            for ti in 0..4 {
                if let Some(ref mut mat) = dst_tiers.tier_mats[ti]
                    && col_idx < dst_tiers.tier_dims[ti]
                {
                    let dst = &mut mat[col_idx * m..(col_idx + 1) * m];
                    if unit_dry {
                        for t in 0..m {
                            dst[t] = col[dst_tiers.w + t] as f32;
                        }
                    } else {
                        for t in 0..m {
                            dst[t] = (self.dry * col[dst_tiers.w + t]) as f32;
                        }
                    }
                }
            }
            return;
        }

        self.acc.fill(0.0);
        let inputs = if dst_tiers.is_right {
            (None, Some(&col[..n]))
        } else {
            (Some(&col[..n]), None)
        };
        for q in 0..4 {
            if let Some(ref p) = self.quads[q] {
                eval_op_t_quad_forward_into(
                    p,
                    inputs,
                    n,
                    self.scheds[q].as_ref(),
                    &mut self.ws,
                    OpTOutTarget::SingleChannel {
                        out: &mut self.acc,
                        is_right: dst_tiers.is_right,
                        add: true,
                    },
                );
            }
            if let Some(ref mut mat) = dst_tiers.tier_mats[q]
                && col_idx < dst_tiers.tier_dims[q]
            {
                let dst = &mut mat[col_idx * m..(col_idx + 1) * m];
                for t in 0..m {
                    dst[t] = (self.dry * col[dst_tiers.w + t] + self.acc[dst_tiers.w + t]) as f32;
                }
            }
        }
    }

    /// Evaluates `sig` once per shift-invariant quad (`p.all_tau_const`) for fast FIR tap shifts.
    pub(super) fn eval_channel_per_quad_on_signal(
        &mut self,
        sig: &[f64],
        is_right: bool,
    ) -> [Option<Vec<f64>>; 4] {
        let n = self.n;
        let inputs = if is_right {
            (None, Some(&sig[..n]))
        } else {
            (Some(&sig[..n]), None)
        };
        let mut out: [Option<Vec<f64>>; 4] = [None, None, None, None];
        if !self.any_active {
            return out;
        }
        for q in 0..4 {
            if let Some(ref p) = self.quads[q]
                && p.all_tau_const
            {
                let mut buf = vec![0.0_f64; n];
                eval_op_t_quad_forward_into(
                    p,
                    inputs,
                    n,
                    None,
                    &mut self.ws,
                    OpTOutTarget::SingleChannel {
                        out: &mut buf,
                        is_right,
                        add: false,
                    },
                );
                out[q] = Some(buf);
            }
        }
        out
    }

    /// Evaluates all FIR tap columns in `fir_range` across requested nested tiers, reusing
    /// shift-invariant quad responses (`0-ULP` exact) and precomputed LFO/ramp schedules.
    pub(super) fn fill_fir_taps_into_tiers(
        &mut self,
        pre_conv_chan: &[f64],
        pre_quad: &[Option<Vec<f64>>; 4],
        fir_range: core::ops::Range<usize>,
        start_col: usize,
        dst_tiers: &mut TierColTarget<'_, '_>,
        fir_bases: &FirTierBases<'_>,
    ) -> usize {
        let n = self.n;
        let m = n - dst_tiers.w;
        if fir_range.is_empty() {
            return start_col;
        }
        if !fir_bases.ultra.is_native_48k() {
            return self.fill_off48k_fir_taps_into_tiers(
                pre_conv_chan,
                pre_quad,
                fir_range,
                start_col,
                dst_tiers,
                fir_bases,
            );
        }
        if !self.any_active {
            let unit_dry = (self.dry - 1.0).abs() <= 1.0e-12;
            let mut col = start_col;
            for k in fir_range {
                for ti in 0..4 {
                    if let Some(ref mut mat) = dst_tiers.tier_mats[ti]
                        && col < dst_tiers.tier_dims[ti]
                    {
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            let t_abs = dst_tiers.w + t;
                            dst[t] = if t_abs >= k {
                                let v = pre_conv_chan[t_abs - k];
                                (if unit_dry { v } else { self.dry * v }) as f32
                            } else {
                                0.0_f32
                            };
                        }
                    }
                }
                col += 1;
            }
            return col;
        }

        if self.all_shift_invariant {
            let mut tier_sum: [Option<Vec<f64>>; 4] = [None, None, None, None];
            let mut acc_pre = vec![0.0_f64; n];
            for q in 0..4 {
                if let Some(ref pq) = pre_quad[q] {
                    for t in 0..n {
                        acc_pre[t] += pq[t];
                    }
                }
                if dst_tiers.tier_mats[q].is_some() {
                    let v: Vec<f64> = (0..n)
                        .map(|t| self.dry * pre_conv_chan[t] + acc_pre[t])
                        .collect();
                    tier_sum[q] = Some(v);
                }
            }
            let mut col = start_col;
            for k in fir_range {
                for ti in 0..4 {
                    if let (Some(mat), Some(pre_filt)) = (
                        dst_tiers.tier_mats[ti].as_deref_mut(),
                        tier_sum[ti].as_deref(),
                    ) && col < dst_tiers.tier_dims[ti]
                    {
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            let t_abs = dst_tiers.w + t;
                            dst[t] = if t_abs >= k {
                                pre_filt[t_abs - k] as f32
                            } else {
                                0.0_f32
                            };
                        }
                    }
                }
                col += 1;
            }
            return col;
        }

        let mut tap_buf = vec![0.0_f64; n];
        let mut col = start_col;
        for k in fir_range {
            if !pre_conv_chan[..(n - k)].iter().all(|&v| v == 0.0) {
                tap_buf[..k].fill(0.0);
                tap_buf[k..n].copy_from_slice(&pre_conv_chan[..(n - k)]);
                self.acc.fill(0.0);
                let inputs = if dst_tiers.is_right {
                    (None, Some(&tap_buf[..n]))
                } else {
                    (Some(&tap_buf[..n]), None)
                };
                for q in 0..4 {
                    if let Some(ref pq) = pre_quad[q] {
                        for t in k..n {
                            self.acc[t] += pq[t - k];
                        }
                    } else if let Some(ref p) = self.quads[q] {
                        eval_op_t_quad_forward_into(
                            p,
                            inputs,
                            n,
                            self.scheds[q].as_ref(),
                            &mut self.ws,
                            OpTOutTarget::SingleChannel {
                                out: &mut self.acc,
                                is_right: dst_tiers.is_right,
                                add: true,
                            },
                        );
                    }
                    if let Some(ref mut mat) = dst_tiers.tier_mats[q]
                        && col < dst_tiers.tier_dims[q]
                    {
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            dst[t] = (self.dry * tap_buf[dst_tiers.w + t]
                                + self.acc[dst_tiers.w + t])
                                as f32;
                        }
                    }
                }
            }
            col += 1;
        }
        col
    }

    /// Evaluates stereo `(sig_l, sig_r)` through active quads `0..active_opt` using cached params
    /// and schedules (`0-ULP` identical to [`apply_op_t_stereo_bank`]).
    pub(super) fn eval_stereo_bank(
        &mut self,
        sig_l: &[f64],
        sig_r: &[f64],
        active_opt: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        let q_opt = active_opt.clamp(1, 4);
        let mut out_l = vec![0.0_f64; n];
        let mut out_r = vec![0.0_f64; n];
        for q in 0..q_opt {
            if let Some(ref p) = self.quads[q] {
                eval_op_t_quad_forward_into(
                    p,
                    (Some(&sig_l[..n]), Some(&sig_r[..n])),
                    n,
                    self.scheds[q].as_ref(),
                    &mut self.ws,
                    OpTOutTarget::Stereo {
                        out_l: &mut out_l,
                        out_r: &mut out_r,
                        add: true,
                    },
                );
            }
        }
        for t in 0..n {
            out_l[t] += self.dry * sig_l[t];
            out_r[t] += self.dry * sig_r[t];
        }
        (out_l, out_r)
    }

    /// Adds quad `q_idx`'s stereo wet output onto `(eff_l, eff_r)` in-place.
    pub(super) fn add_stereo_quad_wet(
        &mut self,
        q_idx: usize,
        sig_l: &[f64],
        sig_r: &[f64],
        eff_l: &mut [f64],
        eff_r: &mut [f64],
    ) {
        let n = self.n;
        if let Some(ref p) = self.quads[q_idx] {
            eval_op_t_quad_forward_into(
                p,
                (Some(&sig_l[..n]), Some(&sig_r[..n])),
                n,
                self.scheds[q_idx].as_ref(),
                &mut self.ws,
                OpTOutTarget::Stereo {
                    out_l: eff_l,
                    out_r: eff_r,
                    add: true,
                },
            );
        }
    }
}

pub(in super::super) fn unpack_weights_into_prefix(
    weights_l: &[f64],
    weights_r: &[f64],
    active_taps: usize,
    pc_gain: [f64; 2],
    max_tier_idx: usize,
    base_model: &SonaModelF64,
) -> TierReadoutPrefixF64 {
    let mut pfx = TierReadoutPrefixF64 {
        pre_conv_u_gain: pc_gain,
        pre_conv_hp_gain: base_model.pre_conv_hp_gain,
        direct_s2_u_gain: [weights_l[0].clamp(-8.0, 8.0), weights_r[0].clamp(-8.0, 8.0)],
        direct_s2_hp_gain: [weights_l[1].clamp(-8.0, 8.0), weights_r[1].clamp(-8.0, 8.0)],
        ..TierReadoutPrefixF64::default()
    };
    for l in 0..40 {
        pfx.w_ro[l][0..6].copy_from_slice(&base_model.w_ro[l][0..6]);
    }
    let kautz_cap = super::TIER_KAUTZ_CAPS[max_tier_idx.min(3)];
    for (k, kz) in base_model.kautz.iter().enumerate() {
        pfx.kautz_b_gamma[k] = kz.b_gamma;
        if k < kautz_cap {
            pfx.kautz_c_re_l[k] = kz.c_re_l;
            pfx.kautz_c_im_l[k] = kz.c_im_l;
            pfx.kautz_c_re_r[k] = kz.c_re_r;
            pfx.kautz_c_im_r[k] = kz.c_im_r;
        }
    }
    let tier_defs = [
        (0..16_usize, 0..active_taps.min(32)),
        (
            16..24_usize,
            32..(32 + active_taps.saturating_sub(32).min(16)),
        ),
        (
            24..32_usize,
            48..(48 + active_taps.saturating_sub(48).min(48)),
        ),
        (
            32..40_usize,
            96..(96 + active_taps.saturating_sub(96).min(32)),
        ),
    ];
    let mut col = 2_usize;
    for (ti, (lane_range, fir_range)) in tier_defs.into_iter().enumerate() {
        if ti > max_tier_idx {
            break;
        }
        for l in lane_range {
            pfx.w_ro[l][6] = weights_l[col].clamp(-8.0, 8.0);
            pfx.w_ro[l][7] = weights_r[col].clamp(-8.0, 8.0);
            pfx.w_ro[l][8] = weights_l[col + 1].clamp(-8.0, 8.0);
            pfx.w_ro[l][9] = weights_r[col + 1].clamp(-8.0, 8.0);
            pfx.w_ro[l][10] = weights_l[col + 2].clamp(-8.0, 8.0);
            pfx.w_ro[l][11] = weights_r[col + 2].clamp(-8.0, 8.0);
            col += 3;
        }
        for k in fir_range {
            pfx.fir_l[k] = weights_l[col].clamp(-8.0, 8.0);
            pfx.fir_r[k] = weights_r[col].clamp(-8.0, 8.0);
            col += 1;
        }
    }
    if active_taps > 0 && (base_model.sample_rate_hz - 48_000.0).abs() > 1.0e-6 {
        let basis = HostFirLinearBasis::new(
            base_model.sample_rate_hz,
            tier_prep_len(max_tier_idx, active_taps),
        );
        let _ = basis.compensate_fir_for_vm_dc_norm(&mut pfx.fir_l, active_taps);
        let _ = basis.compensate_fir_for_vm_dc_norm(&mut pfx.fir_r, active_taps);
    }
    pfx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pass3_helpers_hp_op_t_and_unpack_prefix() {
        let sig = [0.0, 1.0, 1.0, 1.0];
        assert!(eval_highpass_pole(&sig, 0.0).iter().all(|&v| v == 0.0));
        let hp = eval_highpass_pole(&sig, 0.9);
        assert!(hp[1] > 0.8 && hp[3] < hp[2]);

        let mut model = SonaModelF64::new(48_000.0);
        assert!(!is_op_t_active_up_to(&model, 1));
        assert!(is_op_t_strictly_lti_up_to(&model, 1));
        let dry_only = apply_op_t_series_channel_bank(&model, &sig, false, 1);
        assert_eq!(dry_only, sig);
        let (sl, sr) = apply_op_t_stereo_bank(&model, &sig, &sig, 1);
        assert_eq!(sl, sig);
        assert_eq!(sr, sig);

        model.transport_quads[0].input_gains[0] = 0.5;
        model.transport_quads[0].wet_tap_l[0] = 0.25;
        model.transport_quads[0].delay_samples[0] = 5.0;
        model.transport_quads[0].lfo_rate_hz = 1.0;
        assert!(is_op_t_active_up_to(&model, 1));
        assert!(!is_op_t_strictly_lti_up_to(&model, 1));
        let active_s = apply_op_t_series_channel_bank(&model, &[0.0; 16], true, 1);
        assert_eq!(active_s.len(), 16);
        let (al, ar) = apply_op_t_stereo_bank(&model, &[1.0; 16], &[1.0; 16], 1);
        assert!(al.iter().chain(&ar).all(|v| v.is_finite()));

        let wl = vec![0.1_f64; 2 + 16 * 3 + 32];
        let wr = vec![-0.1_f64; 2 + 16 * 3 + 32];
        let pfx = unpack_weights_into_prefix(&wl, &wr, 32, [0.5, -0.5], 0, &model);
        assert_eq!(pfx.pre_conv_u_gain, [0.5, -0.5]);
        assert!((pfx.direct_s2_u_gain[0] - 0.1).abs() < 1.0e-12);
        assert!((pfx.fir_l[0] - 0.1).abs() < 1.0e-12);
    }

    #[test]
    fn test_op_t_series_plan_matches_direct_0ulp_across_tiers() {
        let n = 256_usize;
        let w = 32_usize;
        let m = n - w;
        let sig_l: Vec<f64> = (0..n).map(|t| 0.4 * ((t as f64) * 0.11).sin()).collect();
        let sig_r: Vec<f64> = (0..n).map(|t| -0.3 * ((t as f64) * 0.17).cos()).collect();

        for &with_mod in &[false, true] {
            let mut model = SonaModelF64::new(48_000.0);
            model.tank_dry_mix = 0.85;
            for q in 0..4 {
                let tq = &mut model.transport_quads[q];
                tq.delay_samples = [13.5 + q as f64, 19.25, 29.75, 37.1];
                tq.g_loop = -0.65;
                tq.damp_pole = 0.25;
                tq.input_gains = [0.4, -0.3, 0.25, -0.2];
                tq.wet_tap_l = [0.35, -0.2, 0.15, 0.1];
                tq.wet_tap_r = [-0.15, 0.4, 0.2, -0.25];
                tq.allpass_delays = [3, 5, 7, 11];
                tq.allpass_g = [0.2, -0.15, 0.18, -0.12];
                if with_mod && q == 1 {
                    tq.lfo_rate_hz = 3.2;
                    tq.lfo_depths = [1.5, 0.0, 2.0, 0.8];
                    tq.ramp_rate_hz = -6.0;
                    tq.ramp_spans_samples = [3.0, 0.0, 2.0, 1.0];
                    tq.window_depth = 0.35;
                }
            }

            let mut plan = OpTSeriesPlan::new(&model, n);
            let tier_dims = [8_usize, 12, 16, 20];
            let mut m0 = vec![0.0_f32; tier_dims[0] * m];
            let mut m1 = vec![0.0_f32; tier_dims[1] * m];
            let mut m2 = vec![0.0_f32; tier_dims[2] * m];
            let mut m3 = vec![0.0_f32; tier_dims[3] * m];

            for &is_right in &[false, true] {
                let sig = if is_right { &sig_r } else { &sig_l };
                m0.fill(0.0);
                m1.fill(0.0);
                m2.fill(0.0);
                m3.fill(0.0);
                let mut mats = [
                    Some(m0.as_mut_slice()),
                    Some(m1.as_mut_slice()),
                    Some(m2.as_mut_slice()),
                    Some(m3.as_mut_slice()),
                ];
                let mut dst = TierColTarget {
                    is_right,
                    tier_dims,
                    tier_mats: &mut mats,
                    w,
                };
                plan.eval_col_into_tiers(sig, 0, &mut dst);
                let pre_q = plan.eval_channel_per_quad_on_signal(sig, is_right);
                let basis48 = HostFirLinearBasis::new(48_000.0, 0);
                let bases = FirTierBases {
                    ultra: &basis48,
                    prefixes: &[None, None, None],
                };
                plan.fill_fir_taps_into_tiers(sig, &pre_q, 0..4, 2, &mut dst, &bases);

                for ti in 0..4 {
                    let ref_col0 = apply_op_t_series_channel_bank(&model, sig, is_right, ti + 1);
                    let got_mat = match ti {
                        0 => &m0,
                        1 => &m1,
                        2 => &m2,
                        _ => &m3,
                    };
                    for t in 0..m {
                        assert_eq!(got_mat[t], ref_col0[w + t] as f32);
                    }
                    for k in 0..4 {
                        let mut tap_col = vec![0.0_f64; n];
                        tap_col[k..n].copy_from_slice(&sig[..(n - k)]);
                        let ref_tap =
                            apply_op_t_series_channel_bank(&model, &tap_col, is_right, ti + 1);
                        for t in 0..m {
                            assert_eq!(got_mat[(2 + k) * m + t], ref_tap[w + t] as f32);
                        }
                    }
                }
            }

            let (pl, pr) = plan.eval_stereo_bank(&sig_l, &sig_r, 4);
            let (rl, rr) = apply_op_t_stereo_bank(&model, &sig_l, &sig_r, 4);
            assert_eq!(pl, rl);
            assert_eq!(pr, rr);
        }
    }
}
