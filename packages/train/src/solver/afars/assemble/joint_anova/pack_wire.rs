//! Wire packing for Joint Helmert-ANOVA Level-1 switch rows, Level-2 Fritsch–Carlson 1D splines,
//! and BIC-screened residual switch-conditioned (`cond_sw`) 1D curves (`ADR-0030`, `REQ-5.3`).

mod pade_warp;

use std::collections::BTreeSet;

use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS,
    AFARS_MAX_TERMS_1D, AFARS_Z_HEAD_DIM, AfarsSpline1DTermWire, AfarsSwitchRowWire, AfarsTargetId,
    AfarsTargetKind, ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use crate::error::TrainError;

use super::super::super::stem::AfarsControlMeta;
use super::super::ShiftedSettingView;
use super::super::spline_1d::compute_fritsch_carlson_slopes;
use super::JointHelmertSolution;
use super::design::KNOT_EPS;
use pade_warp::optimize_packed_curve_pade_warps;

const TERM_ACTIVE_ABS_EPS: f32 = 1.0e-5;

struct PackedCurveTerm {
    slot: u8,
    importance: f64,
    y_knots: [f32; AFARS_MAX_KNOTS],
    slopes: [f32; AFARS_MAX_KNOTS],
}

/// Packs Level 1 switch rows, Level 2 continuous 1D splines (Fritsch–Carlson monotone slopes),
/// and BIC-screened residual `cond_sw` 1D curves from a [`JointHelmertSolution`] into `wire`.
pub(in super::super) fn pack_joint_helmert_into_wire(
    wire: &mut ControlBusAfarsV5Wire,
    sol: &JointHelmertSolution,
    shifted_views: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    n_coords: usize,
) -> Result<(usize, usize), TrainError> {
    // 1. Pack Level 1 switch rows (`<= 9`).
    let mut row_count = 0_usize;
    for sw_row in &sol.sw_rows {
        if row_count >= AFARS_MAX_SW_ROWS {
            break;
        }
        let mut row = AfarsSwitchRowWire::new_zeroed();
        row.match_mask = U16::new(sw_row.match_mask);
        row.match_opts = sw_row.match_opts;
        for i in 0..n_coords {
            row.deltas_fp16[i] = U16::new(f32_to_fp16(sw_row.deltas[i] as f32));
        }
        wire.sw_rows[row_count] = row;
        for m in 0..AFARS_Z_HEAD_DIM {
            wire.sw_z_head_fp16[row_count][m] = U16::new(f32_to_fp16(sw_row.z_head[m] as f32));
        }
        row_count += 1;
    }
    wire.hdr.num_sw_rows = row_count as u8;

    // 2. Pack Level 2 unconditional 1D splines (`<= 20` curves, `<= 128` sparse terms).
    let mut active_terms_per_curve: Vec<Vec<PackedCurveTerm>> =
        Vec::with_capacity(sol.curves_1d.len());
    for curve in &sol.curves_1d {
        let k_cnt = curve.knots.len();
        let unit_w = vec![1.0_f32; k_cnt.saturating_sub(1)];
        let mut terms = Vec::new();
        for i in 0..n_coords {
            let mut y_arr = [0.0_f32; AFARS_MAX_KNOTS];
            let mut max_abs = 0.0_f32;
            for k in 0..k_cnt {
                let v = if k == usize::from(curve.anchor_idx) {
                    0.0_f32
                } else {
                    fp16_to_f32(f32_to_fp16(curve.y_theta[i][k] as f32))
                };
                y_arr[k] = v;
                max_abs = max_abs.max(v.abs());
            }
            if max_abs < TERM_ACTIVE_ABS_EPS {
                continue;
            }
            let slopes = compute_fritsch_carlson_slopes(&curve.knots, &y_arr[..k_cnt], &unit_w);
            let is_primary_gain = matches!(
                AfarsTargetId(wire.target_ids[i].get()).decode(),
                Some(
                    AfarsTargetKind::Slot31 { .. }
                        | AfarsTargetKind::StripLog2Gain { .. }
                        | AfarsTargetKind::GDi { .. }
                )
            );
            let prio_boost = if is_primary_gain && max_abs >= 0.02 {
                100.0
            } else {
                1.0
            };
            terms.push(PackedCurveTerm {
                slot: i as u8,
                importance: curve.importance[i] * prio_boost,
                y_knots: y_arr,
                slopes,
            });
        }
        active_terms_per_curve.push(terms);
    }

    // Prune sparse terms globally by pullback importance if total exceeds `AFARS_MAX_TERMS_1D`.
    let total_terms: usize = active_terms_per_curve.iter().map(Vec::len).sum();
    if total_terms > AFARS_MAX_TERMS_1D {
        let mut ranked: Vec<(usize, usize, f64)> = Vec::with_capacity(total_terms);
        for (ci, terms) in active_terms_per_curve.iter().enumerate() {
            for (ti, term) in terms.iter().enumerate() {
                ranked.push((ci, ti, term.importance));
            }
        }
        ranked.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        ranked.truncate(AFARS_MAX_TERMS_1D);
        let keep: BTreeSet<(usize, usize)> =
            ranked.into_iter().map(|(ci, ti, _)| (ci, ti)).collect();
        for (ci, terms) in active_terms_per_curve.iter_mut().enumerate() {
            let mut kept = Vec::new();
            for (ti, t) in terms.drain(..).enumerate() {
                if keep.contains(&(ci, ti)) {
                    kept.push(t);
                }
            }
            *terms = kept;
        }
    }

    let mut curve_cursor = 0_usize;
    let mut term_cursor = 0_usize;
    for (curve, terms) in sol.curves_1d.iter().zip(&active_terms_per_curve) {
        if curve_cursor >= AFARS_MAX_CURVES_1D {
            break;
        }
        let k_cnt = curve.knots.len();
        let unit_w = vec![1.0_f32; k_cnt.saturating_sub(1)];
        let term_start = term_cursor as u8;
        let term_count = terms.len().min(AFARS_MAX_TERMS_1D - term_cursor) as u8;
        let hdr = ControlBusAfarsV5Wire::build_curve_1d_header(
            curve.ctrl_idx,
            &curve.knots,
            curve.anchor_idx,
            &unit_w,
            None,
            term_start,
            term_count,
        )
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.joint_anova.curve_1d_header",
            detail: "invalid 1D spline curve header parameters",
        })?;
        wire.curves_1d[curve_cursor] = hdr;
        for term in terms.iter().take(usize::from(term_count)) {
            let mut tw = AfarsSpline1DTermWire::new_zeroed();
            tw.target_slot = term.slot;
            tw.curve_idx = curve_cursor as u8;
            for k in 0..k_cnt {
                tw.y_knots_fp16[k] = U16::new(if k == usize::from(curve.anchor_idx) {
                    0
                } else {
                    f32_to_fp16(term.y_knots[k])
                });
                tw.s_knots_fp16[k] = U16::new(f32_to_fp16(term.slopes[k]));
            }
            wire.terms_1d[term_cursor] = tw;
            term_cursor += 1;
        }
        if curve_cursor < AFARS_CURVE1D_Z_HEAD_COUNT {
            for m in 0..AFARS_Z_HEAD_DIM {
                let mut ym = [0.0_f32; AFARS_MAX_KNOTS];
                for k in 0..k_cnt {
                    ym[k] = if k == usize::from(curve.anchor_idx) {
                        0.0
                    } else {
                        fp16_to_f32(f32_to_fp16(curve.y_z[m][k] as f32))
                    };
                }
                let sm = compute_fritsch_carlson_slopes(&curve.knots, &ym[..k_cnt], &unit_w);
                for k in 0..k_cnt {
                    wire.curve1d_z_head_fp16[curve_cursor][k][m] =
                        U16::new(if k == usize::from(curve.anchor_idx) {
                            0
                        } else {
                            f32_to_fp16(ym[k])
                        });
                    wire.curve1d_z_head_fp16[curve_cursor][AFARS_MAX_KNOTS + k][m] =
                        U16::new(f32_to_fp16(sm[k]));
                }
            }
        }
        curve_cursor += 1;
    }

    wire.hdr.num_curves_1d = curve_cursor as u8;
    wire.hdr.num_terms_1d = term_cursor as u8;

    // 2b. Optimize segment Möbius warps `pade_w in [0.125, 8.0]` on interior observations for
    // unconditional Level-2 curves without cross-knob confounding (isolating each curve residual).
    optimize_packed_curve_pade_warps(wire, shifted_views, curve_cursor, term_cursor);

    // 3. BIC-screened residual `cond_sw` 1D curves on remaining slots (`up to 20 - P_range`).
    if meta.switch_ctrl_mask != 0
        && curve_cursor < AFARS_MAX_CURVES_1D
        && term_cursor < AFARS_MAX_TERMS_1D
    {
        pack_bic_cond_sw_curves(
            wire,
            shifted_views,
            meta,
            n_coords,
            &mut curve_cursor,
            &mut term_cursor,
        )?;
        wire.hdr.num_curves_1d = curve_cursor as u8;
        wire.hdr.num_terms_1d = term_cursor as u8;
    }

    Ok((row_count, curve_cursor))
}

fn pack_bic_cond_sw_curves(
    wire: &mut ControlBusAfarsV5Wire,
    shifted_views: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    n_coords: usize,
    curve_cursor: &mut usize,
    term_cursor: &mut usize,
) -> Result<(), TrainError> {
    let p = meta.num_controls.min(16);
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];

    let mut sw_residuals: Vec<(&ShiftedSettingView<'_>, Vec<f64>, [f64; AFARS_Z_HEAD_DIM])> =
        Vec::new();
    for s in shifted_views {
        let non_def_sw =
            (0..p).any(|c| meta.is_switch(c) && s.switch_opts[c] != meta.default_switch_opts[c]);
        if !non_def_sw {
            continue;
        }
        let (pt, pz) =
            eval_afars_wire_point_f32(wire, 3, &s.switch_opts, &s.u_norm, &zero_lfo, &zero_env);
        let rt: Vec<f64> = (0..n_coords)
            .map(|i| s.theta[i] - f64::from(pt[i]))
            .collect();
        let mut rz = [0.0_f64; AFARS_Z_HEAD_DIM];
        for m in 0..AFARS_Z_HEAD_DIM {
            rz[m] = s.z_head[m] - f64::from(pz[m]);
        }
        sw_residuals.push((s, rt, rz));
    }
    if sw_residuals.len() < 3 {
        return Ok(());
    }

    struct CondCand {
        knob_c: usize,
        sw_c: usize,
        opt: u8,
        gain: f64,
        u_lo: f32,
        u_hi: f32,
        slope_t: Vec<f64>,
        slope_z: [f64; AFARS_Z_HEAD_DIM],
    }
    let mut cands = Vec::new();
    for sw_c in 0..p {
        if !meta.is_switch(sw_c) {
            continue;
        }
        let mut opts: Vec<u8> = sw_residuals
            .iter()
            .filter_map(|(s, _, _)| {
                let o = s.switch_opts[sw_c];
                (o != meta.default_switch_opts[sw_c] && o < 16).then_some(o)
            })
            .collect();
        opts.sort_unstable();
        opts.dedup();
        for opt in opts {
            let group: Vec<_> = sw_residuals
                .iter()
                .filter(|(s, _, _)| s.switch_opts[sw_c] == opt)
                .collect();
            if group.len() < 3 {
                continue;
            }
            for knob_c in 0..p {
                if meta.is_switch(knob_c) {
                    continue;
                }
                let anc = meta.default_u_norm[knob_c];
                let mut u_lo = anc;
                let mut u_hi = anc;
                let mut s_du2 = 0.0_f64;
                for (s, _, _) in &group {
                    let u = s.u_norm[knob_c];
                    u_lo = u_lo.min(u);
                    u_hi = u_hi.max(u);
                    let du = f64::from(u - anc);
                    s_du2 += s.effective_weight * du * du;
                }
                if u_hi - u_lo < 0.25 || s_du2 < 1.0e-4 {
                    continue;
                }
                let mut slope_t = vec![0.0_f64; n_coords];
                let mut slope_z = [0.0_f64; AFARS_Z_HEAD_DIM];
                let mut rss_before = 0.0_f64;
                let mut rss_after = 0.0_f64;
                for i in 0..n_coords {
                    let (mut num, mut den) = (0.0_f64, 0.0_f64);
                    for (s, rt, _) in &group {
                        let w = s.effective_weight * s.coord_precision(i);
                        let du = f64::from(s.u_norm[knob_c] - anc);
                        num += w * du * rt[i];
                        den += w * du * du;
                        rss_before += w * rt[i] * rt[i];
                    }
                    let sl = if den > 1.0e-8 { num / den } else { 0.0 };
                    slope_t[i] = sl;
                    for (s, rt, _) in &group {
                        let w = s.effective_weight * s.coord_precision(i);
                        let e = rt[i] - sl * f64::from(s.u_norm[knob_c] - anc);
                        rss_after += w * e * e;
                    }
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    let (mut num, mut den) = (0.0_f64, 0.0_f64);
                    for (s, _, rz) in &group {
                        let w = s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4);
                        let du = f64::from(s.u_norm[knob_c] - anc);
                        num += w * du * rz[m];
                        den += w * du * du;
                        rss_before += w * rz[m] * rz[m];
                    }
                    let sl = if den > 1.0e-8 { num / den } else { 0.0 };
                    slope_z[m] = sl;
                    for (s, _, rz) in &group {
                        let w = s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4);
                        let e = rz[m] - sl * f64::from(s.u_norm[knob_c] - anc);
                        rss_after += w * e * e;
                    }
                }
                let gain = rss_before - rss_after;
                if rss_before > 1.0e-4 && gain > 0.35 * rss_before {
                    cands.push(CondCand {
                        knob_c,
                        sw_c,
                        opt,
                        gain,
                        u_lo,
                        u_hi,
                        slope_t,
                        slope_z,
                    });
                }
            }
        }
    }
    cands.sort_by(|a, b| b.gain.total_cmp(&a.gain));

    for cand in cands {
        if *curve_cursor >= AFARS_MAX_CURVES_1D || *term_cursor >= AFARS_MAX_TERMS_1D {
            break;
        }
        let anc = meta.default_u_norm[cand.knob_c];
        let mut knots = vec![cand.u_lo, anc, cand.u_hi];
        knots.sort_by(|a, b| a.total_cmp(b));
        knots.dedup_by(|a, b| (*a - *b).abs() <= KNOT_EPS);
        if knots.len() < 2 {
            continue;
        }
        let anc_idx = knots
            .iter()
            .position(|&k| (k - anc).abs() <= KNOT_EPS)
            .unwrap_or(0) as u8;
        let k_cnt = knots.len();
        let unit_w = vec![1.0_f32; k_cnt - 1];
        let mut active_slots = Vec::new();
        for i in 0..n_coords {
            let sl = cand.slope_t[i] as f32;
            if sl.abs() * (cand.u_hi - cand.u_lo) >= 1.0e-3 {
                active_slots.push((i as u8, sl));
            }
        }
        let max_add = (AFARS_MAX_TERMS_1D - *term_cursor).min(8);
        active_slots.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        active_slots.truncate(max_add);
        if active_slots.is_empty() && cand.slope_z.iter().all(|&z| z.abs() < 1.0e-3) {
            continue;
        }

        let hdr = ControlBusAfarsV5Wire::build_curve_1d_header(
            cand.knob_c as u8,
            &knots,
            anc_idx,
            &unit_w,
            Some((cand.sw_c as u8, 1_u16 << cand.opt)),
            *term_cursor as u8,
            active_slots.len() as u8,
        )
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.joint_anova.cond_sw_header",
            detail: "invalid switch-conditioned 1D curve header",
        })?;
        let ci = *curve_cursor;
        wire.curves_1d[ci] = hdr;
        for (slot, sl) in active_slots {
            let mut tw = AfarsSpline1DTermWire::new_zeroed();
            tw.target_slot = slot;
            tw.curve_idx = ci as u8;
            for k in 0..k_cnt {
                let y = if k == usize::from(anc_idx) {
                    0.0
                } else {
                    sl * (knots[k] - anc)
                };
                tw.y_knots_fp16[k] = U16::new(f32_to_fp16(y));
                tw.s_knots_fp16[k] = U16::new(f32_to_fp16(sl));
            }
            wire.terms_1d[*term_cursor] = tw;
            *term_cursor += 1;
        }
        if ci < AFARS_CURVE1D_Z_HEAD_COUNT {
            for m in 0..AFARS_Z_HEAD_DIM {
                let sl = cand.slope_z[m] as f32;
                for k in 0..k_cnt {
                    let y = if k == usize::from(anc_idx) {
                        0.0
                    } else {
                        sl * (knots[k] - anc)
                    };
                    wire.curve1d_z_head_fp16[ci][k][m] = U16::new(f32_to_fp16(y));
                    wire.curve1d_z_head_fp16[ci][AFARS_MAX_KNOTS + k][m] =
                        U16::new(f32_to_fp16(sl));
                }
            }
        }
        *curve_cursor += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, StripSParam};

    use super::super::{JointCurve1DSolved, JointHelmertSolution, JointSwitchRowSolved};
    use super::*;

    #[test]
    fn test_pack_joint_helmert_term_pruning_and_bic_cond_sw_curves() {
        let mut meta = AfarsControlMeta {
            num_controls: 5,
            switch_ctrl_mask: 1 << 4,
            ..AfarsControlMeta::default()
        };
        meta.default_switch_opts[4] = 0;

        // Build 44 targets (including Slot31/GDi priority targets) across 4 continuous curves
        // (4 * 44 = 176 > AFARS_MAX_TERMS_1D = 128) to exercise global importance pruning.
        let mut kinds = vec![
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 1 },
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
        ];
        for c in 0..4_u8 {
            for l in 0..4_u8 {
                kinds.push(AfarsTargetKind::StripS {
                    strip: 0,
                    cell: c,
                    lane: l,
                    param: StripSParam::Log2Drive,
                });
                kinds.push(AfarsTargetKind::StripS {
                    strip: 0,
                    cell: c,
                    lane: l,
                    param: StripSParam::LinMix,
                });
            }
        }
        let mut ids: Vec<AfarsTargetId> = kinds
            .iter()
            .filter_map(|&k| AfarsTargetId::encode(k))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let n_coords = ids.len();
        assert!(n_coords >= 34);

        let mut wire = Box::new(ControlBusAfarsV5Wire::active_empty());
        wire.hdr.num_targets = n_coords as u8;
        wire.hdr.switch_ctrl_mask = U16::new(meta.switch_ctrl_mask);
        for (slot, &tid) in ids.iter().enumerate() {
            wire.target_ids[slot] = U16::new(tid.0);
        }
        wire.recompute_tier_target_ends().expect("tier sorted");

        let knots = vec![-1.0_f32, 0.0, 1.0];
        let mut curves_1d = Vec::new();
        for ctrl in 0..4_u8 {
            let mut y_theta = vec![vec![0.0_f64; 3]; n_coords];
            let mut importance = vec![0.0_f64; n_coords];
            for i in 0..n_coords {
                let amp = 0.05 + 0.002 * (i as f64);
                y_theta[i] = vec![-amp, 0.0, amp];
                importance[i] = amp * amp;
            }
            curves_1d.push(JointCurve1DSolved {
                ctrl_idx: ctrl,
                knots: knots.clone(),
                anchor_idx: 1,
                y_theta,
                y_z: [[0.0; AFARS_MAX_KNOTS]; AFARS_Z_HEAD_DIM],
                importance,
            });
        }
        let mut sw_opts = [0_u8; 16];
        sw_opts[4] = 1;
        let sol = JointHelmertSolution {
            default_theta: vec![0.0; n_coords],
            default_z_head: [0.0; AFARS_Z_HEAD_DIM],
            sw_rows: vec![JointSwitchRowSolved {
                match_mask: 1 << 4,
                match_opts: sw_opts,
                deltas: vec![0.02; n_coords],
                z_head: [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }],
            curves_1d,
        };

        let (n_sw, n_c) = pack_joint_helmert_into_wire(&mut wire, &sol, &[], &meta, n_coords)
            .expect("pack prune");
        assert_eq!(n_sw, 1);
        assert_eq!(n_c, 4);
        assert_eq!(usize::from(wire.hdr.num_terms_1d), AFARS_MAX_TERMS_1D);

        // Second check: low term count + strong switch-conditioned slope triggers BIC `cond_sw`.
        let mut wire2 = Box::new(ControlBusAfarsV5Wire::active_empty());
        wire2.hdr.num_targets = 4;
        wire2.hdr.switch_ctrl_mask = U16::new(meta.switch_ctrl_mask);
        for slot in 0..4 {
            wire2.target_ids[slot] = U16::new(ids[slot].0);
        }
        wire2.recompute_tier_target_ends().expect("tier sorted");
        let sol2 = JointHelmertSolution {
            default_theta: vec![0.0; 4],
            default_z_head: [0.0; AFARS_Z_HEAD_DIM],
            sw_rows: vec![JointSwitchRowSolved {
                match_mask: 1 << 4,
                match_opts: sw_opts,
                deltas: vec![0.1, 0.0, 0.0, 0.0],
                z_head: [0.0; AFARS_Z_HEAD_DIM],
            }],
            curves_1d: vec![JointCurve1DSolved {
                ctrl_idx: 0,
                knots: knots.clone(),
                anchor_idx: 1,
                y_theta: vec![
                    vec![-0.2, 0.0, 0.2],
                    vec![0.0; 3],
                    vec![0.0; 3],
                    vec![0.0; 3],
                ],
                y_z: [[0.0; AFARS_MAX_KNOTS]; AFARS_Z_HEAD_DIM],
                importance: vec![1.0, 0.0, 0.0, 0.0],
            }],
        };
        let shifted: Vec<ShiftedSettingView<'_>> = [-1.0_f32, -0.5, 0.5, 1.0]
            .into_iter()
            .map(|u0| {
                let mut u_norm = [0.0_f32; 16];
                u_norm[0] = u0;
                ShiftedSettingView {
                    is_sweep: false,
                    switch_opts: sw_opts,
                    u_norm,
                    effective_weight: 1.0,
                    theta: vec![0.1 + 0.8 * f64::from(u0), 0.0, 0.0, 0.0],
                    z_head: [0.4 * f64::from(u0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    z_prec: [1.0; AFARS_Z_HEAD_DIM],
                    diag_prec: vec![2.0; 4],
                    _marker: core::marker::PhantomData,
                }
            })
            .collect();
        let (_, n_c2) =
            pack_joint_helmert_into_wire(&mut wire2, &sol2, &shifted, &meta, 4).expect("cond_sw");
        assert!(
            n_c2 >= 2,
            "BIC cond_sw screening must emit switch-conditioned curve (got {n_c2})"
        );
    }
}
