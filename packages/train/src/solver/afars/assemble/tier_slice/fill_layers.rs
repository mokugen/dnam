//! Prefix-preserving Level-1 switch row, Level-2 1D spline term, and Level-3 coupled clique
//! term fillers for incremental tier-`t` (`Full`/`Pro`/`Ultra`) `AFARS` wire assembly (`REQ-5.6`).

use dnam_vm::bin::{
    AFARS_COND_SW_UNCONDITIONAL, AFARS_MAX_CLIQUE_TERMS, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D,
    AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS, AFARS_MAX_TERMS_1D, AfarsCliqueTermWire,
    AfarsSpline1DTermWire, AfarsSwitchRowWire, AfarsTargetId, AfarsTargetKind,
    ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::{eval_afars_wire_point_f32, eval_clique_octant};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use crate::error::TrainError;
use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::super::stem::AfarsControlMeta;
use super::super::ShiftedSettingView;
use super::super::de_boor::{PADE_WARP_MAX, PADE_WARP_MIN};
use super::super::spline_1d::compute_fritsch_carlson_slopes;

const TERM_ACTIVE_ABS_EPS: f32 = 1.0e-5;
const CLIQUE_TERM_ABS_EPS: f32 = 1.0e-4;
const CLIQUE_MIN_OCTANT_LEVERAGE: f64 = 0.15;
const CLIQUE_OCTANT_RIDGE: f64 = 0.25;
const KNOT_FIT_RIDGE: f64 = 1.0e-8;

#[inline]
fn switch_row_matches(match_mask: u16, match_opts: &[u8; 16], sw_opts: &[u8; 16]) -> bool {
    if match_mask == 0 {
        return false;
    }
    let mut rem = match_mask;
    while rem != 0 {
        let p = rem.trailing_zeros() as usize;
        rem &= rem - 1;
        if sw_opts[p] != match_opts[p] {
            return false;
        }
    }
    true
}

#[inline]
fn eval_warped_segment_alpha(u: f32, k0: f32, k1: f32, pade_w: f32) -> f64 {
    let h = (k1 - k0).max(1.0e-6);
    let t = ((u - k0) / h).clamp(0.0, 1.0);
    let w = pade_w.clamp(PADE_WARP_MIN, PADE_WARP_MAX);
    let den = 1.0 + (w - 1.0) * t;
    let s = if den.abs() > 1.0e-9 {
        (w * t / den).clamp(0.0, 1.0)
    } else {
        t
    };
    f64::from(s)
}

#[inline]
fn eval_switch_rows_delta_for_slot(
    wire: &ControlBusAfarsV5Wire,
    sw_opts: &[u8; 16],
    slot: usize,
) -> f64 {
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
    let mut acc = 0.0_f64;
    for r in 0..n_sw {
        let row = &wire.sw_rows[r];
        if switch_row_matches(row.match_mask.get(), &row.match_opts, sw_opts) {
            acc += f64::from(fp16_to_f32(row.deltas_fp16[slot].get()));
        }
    }
    acc
}

fn switch_tuple_for_setting(
    s: &ShiftedSettingView<'_>,
    meta: &AfarsControlMeta,
    p: usize,
) -> Option<(u16, [u8; 16])> {
    let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
    if moved.is_empty() || !moved.iter().all(|&c| meta.is_switch(c)) {
        return None;
    }
    let mut mask = 0_u16;
    let mut opts = [0_u8; 16];
    for &c in &moved {
        if c < p {
            mask |= 1_u16 << c;
            opts[c] = s.switch_opts[c];
        }
    }
    (mask != 0).then_some((mask, opts))
}

/// Populates Level-1 switch row deltas strictly for `prev_end..new_end`, keeping `0..prev_end`
/// and `sw_z_head_fp16` `0-ULP` immutable.
pub(super) fn fill_tier_slice_switch_rows(
    wire: &mut ControlBusAfarsV5Wire,
    shifted_views: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    prev_end: usize,
    new_end: usize,
) {
    if meta.switch_ctrl_mask == 0 {
        return;
    }
    let p = meta.num_controls.min(16);
    let n_sw = usize::from(wire.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);

    for r in 0..n_sw {
        let mask = wire.sw_rows[r].match_mask.get();
        let opts = wire.sw_rows[r].match_opts;
        let matching: Vec<&ShiftedSettingView<'_>> = shifted_views
            .iter()
            .filter(|s| switch_tuple_for_setting(s, meta, p) == Some((mask, opts)))
            .collect();
        if matching.is_empty() {
            continue;
        }
        let mut full_sw = meta.default_switch_opts;
        for c in 0..p {
            if (mask & (1_u16 << c)) != 0 {
                full_sw[c] = opts[c];
            }
        }
        for slot in prev_end..new_end {
            let (mut num, mut den) = (0.0_f64, 0.0_f64);
            for &s in &matching {
                let w = s.effective_weight * s.coord_precision(slot);
                num += w * s.theta.get(slot).copied().unwrap_or(0.0);
                den += w;
            }
            let mut val = if den > 0.0 { num / den } else { 0.0 };
            for prev in 0..r {
                let prow = &wire.sw_rows[prev];
                if switch_row_matches(prow.match_mask.get(), &prow.match_opts, &full_sw) {
                    val -= f64::from(fp16_to_f32(prow.deltas_fp16[slot].get()));
                }
            }
            wire.sw_rows[r].deltas_fp16[slot] = U16::new(f32_to_fp16(val as f32));
        }
    }

    let mut cur_sw = n_sw;
    let mut tuples: Vec<(u32, u16, [u8; 16])> = Vec::new();
    for s in shifted_views {
        if let Some((mask, opts)) = switch_tuple_for_setting(s, meta, p)
            && !tuples.iter().any(|&(_, m, o)| m == mask && o == opts)
        {
            tuples.push((mask.count_ones(), mask, opts));
        }
    }
    tuples.sort_by_key(|&(hw, m, o)| (hw, m, o));
    for (_, mask, opts) in tuples {
        if cur_sw >= AFARS_MAX_SW_ROWS {
            break;
        }
        let exists = (0..cur_sw).any(|r| {
            wire.sw_rows[r].match_mask.get() == mask && wire.sw_rows[r].match_opts == opts
        });
        if exists {
            continue;
        }
        let mut full_sw = meta.default_switch_opts;
        for c in 0..p {
            if (mask & (1_u16 << c)) != 0 {
                full_sw[c] = opts[c];
            }
        }
        let mut row = AfarsSwitchRowWire::new_zeroed();
        row.match_mask = U16::new(mask);
        row.match_opts = opts;
        let mut any_nz = false;
        for slot in prev_end..new_end {
            let (mut num, mut den) = (0.0_f64, 0.0_f64);
            for s in shifted_views {
                if switch_tuple_for_setting(s, meta, p) == Some((mask, opts)) {
                    let w = s.effective_weight * s.coord_precision(slot);
                    num += w * s.theta.get(slot).copied().unwrap_or(0.0);
                    den += w;
                }
            }
            let mut val = if den > 0.0 { num / den } else { 0.0 };
            for prev in 0..cur_sw {
                let prow = &wire.sw_rows[prev];
                if switch_row_matches(prow.match_mask.get(), &prow.match_opts, &full_sw) {
                    val -= f64::from(fp16_to_f32(prow.deltas_fp16[slot].get()));
                }
            }
            let q = fp16_to_f32(f32_to_fp16(val as f32));
            if q.abs() >= TERM_ACTIVE_ABS_EPS {
                any_nz = true;
            }
            row.deltas_fp16[slot] = U16::new(f32_to_fp16(q));
        }
        if any_nz {
            wire.sw_rows[cur_sw] = row;
            wire.sw_z_head_fp16[cur_sw] = [U16::new(0); 8];
            cur_sw += 1;
        }
    }
    wire.hdr.num_sw_rows = cur_sw as u8;
}

/// Fits `y_knots[0..k_cnt]` (with `y_knots[anchor_idx] === 0.0` exact) onto a frozen 1D curve's
/// knot/warp grid via `(k_cnt - 1) x (k_cnt - 1)` warped hat-basis least squares (`0-ULP` exact
/// when observations sit at knots).
fn fit_slot_onto_frozen_curve_knots(
    knots: &[f32],
    pade_w: &[f32],
    anchor_idx: usize,
    obs: &[(f32, f64, f64)],
) -> ([f32; AFARS_MAX_KNOTS], f64) {
    let k_cnt = knots.len().min(AFARS_MAX_KNOTS);
    let mut y_out = [0.0_f32; AFARS_MAX_KNOTS];
    if k_cnt < 2 || obs.is_empty() {
        return (y_out, 0.0);
    }
    let free_knots: Vec<usize> = (0..k_cnt).filter(|&k| k != anchor_idx).collect();
    let d = free_knots.len();
    if d == 0 {
        return (y_out, 0.0);
    }
    let mut knot_to_col = [usize::MAX; AFARS_MAX_KNOTS];
    for (col, &k) in free_knots.iter().enumerate() {
        knot_to_col[k] = col;
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(d)];
    let mut rhs = vec![0.0_f64; d];
    for &(u, y, w) in obs {
        if !w.is_finite() || w <= 0.0 || !y.is_finite() {
            continue;
        }
        let u_c = u.clamp(knots[0], knots[k_cnt - 1]);
        let mut seg = 0_usize;
        while seg + 1 < k_cnt - 1 && u_c > knots[seg + 1] {
            seg += 1;
        }
        let alpha = eval_warped_segment_alpha(u_c, knots[seg], knots[seg + 1], pade_w[seg]);
        let entries = [(seg, 1.0 - alpha), (seg + 1, alpha)];
        for &(k_a, b_a) in &entries {
            let ca = knot_to_col[k_a];
            if ca == usize::MAX || b_a.abs() <= 1.0e-12 {
                continue;
            }
            rhs[ca] += w * b_a * y;
            for &(k_b, b_b) in &entries {
                let cb = knot_to_col[k_b];
                if cb == usize::MAX || ca > cb || b_b.abs() <= 1.0e-12 {
                    continue;
                }
                gram[uplo_u_index(ca, cb)] += w * b_a * b_b;
            }
        }
    }

    let mut max_diag = 0.0_f64;
    for i in 0..d {
        max_diag = max_diag.max(gram[uplo_u_index(i, i)]);
    }
    if max_diag <= 1.0e-12 {
        return (y_out, 0.0);
    }
    let ridge = (KNOT_FIT_RIDGE * max_diag).max(1.0e-12);
    let Ok(sol) = solve_uplo_u_cholesky(&gram, &rhs, ridge) else {
        return (y_out, 0.0);
    };
    let mut imp = 0.0_f64;
    for (col, &k) in free_knots.iter().enumerate() {
        let v = fp16_to_f32(f32_to_fp16(sol[col] as f32));
        y_out[k] = v;
        imp += f64::from(v) * f64::from(v) * gram[uplo_u_index(col, col)].max(1.0e-4);
    }
    y_out[anchor_idx] = 0.0;
    (y_out, imp)
}

/// Appends Level-2 1D spline terms strictly for `prev_end..new_end` onto frozen curve headers,
/// preserving all locked lower-tier terms `0-ULP` verbatim.
pub(super) fn fill_tier_slice_curves_1d(
    wire: &mut ControlBusAfarsV5Wire,
    shifted_views: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    prev_end: usize,
    new_end: usize,
) -> Result<usize, TrainError> {
    let mut n_curves = usize::from(wire.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
    let n_terms_prev = usize::from(wire.hdr.num_terms_1d).min(AFARS_MAX_TERMS_1D);

    let mut locked_per_curve: Vec<Vec<AfarsSpline1DTermWire>> = Vec::with_capacity(n_curves);
    for c in 0..n_curves {
        let hdr = &wire.curves_1d[c];
        let ts = usize::from(hdr.term_start).min(n_terms_prev);
        let te = ts
            .saturating_add(usize::from(hdr.term_count))
            .min(n_terms_prev);
        locked_per_curve.push(wire.terms_1d[ts..te].to_vec());
    }

    let p = meta.num_controls.min(16);
    for ctrl in 0..p {
        if meta.is_switch(ctrl) || n_curves >= AFARS_MAX_CURVES_1D {
            continue;
        }
        let has_uncond = (0..n_curves).any(|ci| {
            usize::from(wire.curves_1d[ci].ctrl_idx) == ctrl
                && wire.curves_1d[ci].cond_sw_opt_mask.get() == 0
                && wire.curves_1d[ci].num_knots >= 2
        });
        if has_uncond {
            continue;
        }
        let anc_u = meta.default_u_norm[ctrl];
        let mut us: Vec<f32> = vec![anc_u];
        for s in shifted_views {
            let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
            if moved.contains(&ctrl) && !moved.iter().any(|&m| meta.is_switch(m)) {
                us.push(s.u_norm[ctrl].clamp(-1.0, 1.0));
            }
        }
        us.sort_by(|a, b| a.total_cmp(b));
        us.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-3);
        if us.len() < 2 {
            continue;
        }
        if us.len() > AFARS_MAX_KNOTS {
            us = vec![us[0], anc_u, *us.last().unwrap()];
            us.sort_by(|a, b| a.total_cmp(b));
            us.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-3);
        }
        if us.len() < 2 {
            continue;
        }
        let anc_idx = us
            .iter()
            .position(|&k| (k - anc_u).abs() <= 1.0e-3)
            .unwrap_or(0) as u8;
        let unit_w = vec![1.0_f32; us.len() - 1];
        if let Ok(hdr) = ControlBusAfarsV5Wire::build_curve_1d_header(
            ctrl as u8, &us, anc_idx, &unit_w, None, 0, 0,
        ) {
            wire.curves_1d[n_curves] = hdr;
            if n_curves < wire.curve1d_z_head_fp16.len() {
                wire.curve1d_z_head_fp16[n_curves] = [[U16::new(0); 8]; 10];
            }
            locked_per_curve.push(Vec::new());
            n_curves += 1;
        }
    }
    wire.hdr.num_curves_1d = n_curves as u8;

    let locked_total: usize = locked_per_curve.iter().map(Vec::len).sum();
    let avail_budget = AFARS_MAX_TERMS_1D.saturating_sub(locked_total);
    if avail_budget == 0 {
        return Ok(0);
    }

    struct NewTermCand {
        curve_idx: usize,
        importance: f64,
        term: AfarsSpline1DTermWire,
    }
    let mut cands: Vec<NewTermCand> = Vec::new();
    for ci in 0..n_curves {
        let hdr = wire.curves_1d[ci];
        let k_cnt = usize::from(hdr.num_knots);
        if !(2..=AFARS_MAX_KNOTS).contains(&k_cnt) {
            continue;
        }
        let ctrl = usize::from(hdr.ctrl_idx);
        let anc_idx = usize::from(hdr.anchor_idx).min(k_cnt - 1);
        let knots: Vec<f32> = (0..k_cnt).map(|k| hdr.knots_norm[k].get()).collect();
        let pade_w: Vec<f32> = (0..(k_cnt - 1))
            .map(|j| fp16_to_f32(hdr.pade_w_fp16[j].get()).clamp(PADE_WARP_MIN, PADE_WARP_MAX))
            .collect();
        let is_uncond = hdr.cond_sw_ctrl == AFARS_COND_SW_UNCONDITIONAL;

        let ray_views: Vec<&ShiftedSettingView<'_>> = if is_uncond {
            let iso: Vec<&ShiftedSettingView<'_>> = shifted_views
                .iter()
                .filter(|s| {
                    let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
                    moved.len() == 1 && moved[0] == ctrl
                })
                .collect();
            if !iso.is_empty() {
                iso
            } else {
                shifted_views
                    .iter()
                    .filter(|s| {
                        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
                        moved.contains(&ctrl) && !moved.iter().any(|&m| meta.is_switch(m))
                    })
                    .collect()
            }
        } else {
            let sw_c = usize::from(hdr.cond_sw_ctrl);
            let sw_mask = hdr.cond_sw_opt_mask.get();
            shifted_views
                .iter()
                .filter(|s| {
                    let opt = s.switch_opts.get(sw_c).copied().unwrap_or(16);
                    opt < 16 && (sw_mask & (1_u16 << opt)) != 0
                })
                .collect()
        };
        if ray_views.is_empty() {
            continue;
        }

        for slot in prev_end..new_end {
            let obs: Vec<(f32, f64, f64)> = ray_views
                .iter()
                .map(|s| {
                    let sw_sub = eval_switch_rows_delta_for_slot(wire, &s.switch_opts, slot);
                    let y = s.theta.get(slot).copied().unwrap_or(0.0) - sw_sub;
                    let w = s.effective_weight * s.coord_precision(slot);
                    (s.u_norm[ctrl], y, w)
                })
                .collect();
            let (y_knots, imp) = fit_slot_onto_frozen_curve_knots(&knots, &pade_w, anc_idx, &obs);
            let max_abs = y_knots[..k_cnt]
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            if max_abs < TERM_ACTIVE_ABS_EPS {
                continue;
            }
            let slopes = compute_fritsch_carlson_slopes(&knots, &y_knots[..k_cnt], &pade_w);
            let mut tw = AfarsSpline1DTermWire::new_zeroed();
            tw.target_slot = slot as u8;
            tw.curve_idx = ci as u8;
            for k in 0..k_cnt {
                tw.y_knots_fp16[k] = U16::new(if k == anc_idx {
                    0
                } else {
                    f32_to_fp16(y_knots[k])
                });
                tw.s_knots_fp16[k] = U16::new(f32_to_fp16(slopes[k]));
            }
            let is_primary = matches!(
                AfarsTargetId(wire.target_ids[slot].get()).decode(),
                Some(AfarsTargetKind::StripLog2Gain { .. } | AfarsTargetKind::ReflBankGain { .. })
            );
            let boost = if is_primary && max_abs >= 0.02 {
                100.0
            } else {
                1.0
            };
            cands.push(NewTermCand {
                curve_idx: ci,
                importance: imp * boost,
                term: tw,
            });
        }
    }

    cands.sort_by(|a, b| {
        b.importance
            .total_cmp(&a.importance)
            .then_with(|| a.curve_idx.cmp(&b.curve_idx))
            .then_with(|| a.term.target_slot.cmp(&b.term.target_slot))
    });
    cands.truncate(avail_budget);
    let added = cands.len();

    let mut new_per_curve: Vec<Vec<AfarsSpline1DTermWire>> = vec![Vec::new(); n_curves];
    for c in cands {
        new_per_curve[c.curve_idx].push(c.term);
    }
    for list in &mut new_per_curve {
        list.sort_by_key(|t| t.target_slot);
    }

    let mut cursor = 0_usize;
    for ci in 0..n_curves {
        let start = cursor as u8;
        let mut cnt = 0_usize;
        for &tw in &locked_per_curve[ci] {
            wire.terms_1d[cursor] = tw;
            cursor += 1;
            cnt += 1;
        }
        for &tw in &new_per_curve[ci] {
            wire.terms_1d[cursor] = tw;
            cursor += 1;
            cnt += 1;
        }
        wire.curves_1d[ci].term_start = start;
        wire.curves_1d[ci].term_count = cnt as u8;
    }
    wire.hdr.num_terms_1d = cursor as u8;
    Ok(added)
}

/// Appends Level-3 coupled octant clique terms strictly for `prev_end..new_end` onto existing
/// frozen clique headers, preserving all locked lower-tier clique terms `0-ULP` verbatim.
pub(super) fn fill_tier_slice_cliques(
    wire: &mut ControlBusAfarsV5Wire,
    tier_idx: usize,
    shifted_views: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    prev_end: usize,
    new_end: usize,
) -> usize {
    let n_cliques = usize::from(wire.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
    let n_ct_prev = usize::from(wire.hdr.num_clique_terms).min(AFARS_MAX_CLIQUE_TERMS);
    if n_cliques == 0 {
        return 0;
    }
    let mut locked_per_clique: Vec<Vec<AfarsCliqueTermWire>> = Vec::with_capacity(n_cliques);
    for cl in 0..n_cliques {
        let hdr = &wire.cliques[cl];
        let ts = usize::from(hdr.term_start).min(n_ct_prev);
        let te = ts
            .saturating_add(usize::from(hdr.term_count))
            .min(n_ct_prev);
        locked_per_clique.push(wire.clique_terms[ts..te].to_vec());
    }
    let locked_total: usize = locked_per_clique.iter().map(Vec::len).sum();
    let avail = AFARS_MAX_CLIQUE_TERMS.saturating_sub(locked_total);
    if avail == 0 {
        return 0;
    }

    let multi: Vec<&ShiftedSettingView<'_>> = shifted_views
        .iter()
        .filter(|s| {
            let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
            moved.len() >= 2 && !moved.iter().any(|&c| meta.is_switch(c))
        })
        .collect();
    if multi.is_empty() {
        return 0;
    }

    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let residuals: Vec<Vec<f64>> = multi
        .iter()
        .map(|s| {
            let (pred, _) = eval_afars_wire_point_f32(
                wire,
                tier_idx,
                &s.switch_opts,
                &s.u_norm,
                &zero_lfo,
                &zero_env,
            );
            (prev_end..new_end)
                .map(|slot| s.theta.get(slot).copied().unwrap_or(0.0) - f64::from(pred[slot]))
                .collect()
        })
        .collect();

    struct NewCliqueCand {
        clique_idx: usize,
        drop: f64,
        term: AfarsCliqueTermWire,
    }
    let mut cands: Vec<NewCliqueCand> = Vec::new();
    for cl in 0..n_cliques {
        let hdr = wire.cliques[cl];
        let arity = usize::from(hdr.arity);
        if !(2..=3).contains(&arity) {
            continue;
        }
        let n_oct = 1_usize << arity;
        let evals: Vec<Option<(usize, f64)>> = multi
            .iter()
            .map(|s| eval_clique_octant(&hdr, &s.u_norm).map(|(o, p)| (o, f64::from(p))))
            .collect();
        if !evals
            .iter()
            .any(|e| matches!(e, Some((_, p)) if *p >= CLIQUE_MIN_OCTANT_LEVERAGE))
        {
            continue;
        }
        for (local_i, slot) in (prev_end..new_end).enumerate() {
            let mut coeffs = [0.0_f32; 8];
            let mut drop = 0.0_f64;
            let mut max_abs = 0.0_f32;
            for (oct, c_dst) in coeffs.iter_mut().enumerate().take(n_oct) {
                let (mut num, mut den, mut sw) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (si, s) in multi.iter().enumerate() {
                    let Some((o, prod)) = evals[si] else {
                        continue;
                    };
                    if o != oct || prod < CLIQUE_MIN_OCTANT_LEVERAGE {
                        continue;
                    }
                    let w = s.effective_weight * s.coord_precision(slot);
                    let r = residuals[si][local_i];
                    num += w * prod * r;
                    den += w * prod * prod;
                    sw += w;
                }
                if den <= 1.0e-12 {
                    continue;
                }
                let raw = num / (den + CLIQUE_OCTANT_RIDGE * sw);
                let q = fp16_to_f32(f32_to_fp16(raw as f32));
                *c_dst = q;
                max_abs = max_abs.max(q.abs());
                let c_f = f64::from(q);
                drop += 2.0 * c_f * num - c_f * c_f * den;
            }
            if max_abs >= CLIQUE_TERM_ABS_EPS && drop > 1.0e-6 {
                let mut tw = AfarsCliqueTermWire::new_zeroed();
                tw.target_slot = slot as u8;
                tw.clique_idx = cl as u8;
                for o in 0..8 {
                    tw.coeffs_fp16[o] =
                        U16::new(if o < n_oct { f32_to_fp16(coeffs[o]) } else { 0 });
                }
                cands.push(NewCliqueCand {
                    clique_idx: cl,
                    drop,
                    term: tw,
                });
            }
        }
    }

    cands.sort_by(|a, b| {
        b.drop
            .total_cmp(&a.drop)
            .then_with(|| a.clique_idx.cmp(&b.clique_idx))
            .then_with(|| a.term.target_slot.cmp(&b.term.target_slot))
    });
    cands.truncate(avail);
    let added = cands.len();

    let mut new_per_clique: Vec<Vec<AfarsCliqueTermWire>> = vec![Vec::new(); n_cliques];
    for c in cands {
        new_per_clique[c.clique_idx].push(c.term);
    }
    for list in &mut new_per_clique {
        list.sort_by_key(|t| t.target_slot);
    }

    let mut cursor = 0_usize;
    for cl in 0..n_cliques {
        let start = cursor as u8;
        let mut cnt = 0_usize;
        for &tw in &locked_per_clique[cl] {
            wire.clique_terms[cursor] = tw;
            cursor += 1;
            cnt += 1;
        }
        for &tw in &new_per_clique[cl] {
            wire.clique_terms[cursor] = tw;
            cursor += 1;
            cnt += 1;
        }
        wire.cliques[cl].term_start = start;
        wire.cliques[cl].term_count = cnt as u8;
    }
    wire.hdr.num_clique_terms = cursor as u8;
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::marker::PhantomData;
    use dnam_vm::bin::AFARS_Z_HEAD_DIM;
    use dnam_vm::control::ControlClampDescriptor;

    fn make_view(
        sw: [u8; 16],
        u: [f32; 16],
        theta: Vec<f64>,
        weight: f64,
    ) -> ShiftedSettingView<'static> {
        let diag_prec = vec![2.0; theta.len()];
        ShiftedSettingView {
            is_sweep: false,
            switch_opts: sw,
            u_norm: u,
            effective_weight: weight,
            theta,
            z_head: [0.0; AFARS_Z_HEAD_DIM],
            z_prec: [1.0; AFARS_Z_HEAD_DIM],
            diag_prec,
            _marker: PhantomData,
        }
    }

    #[test]
    fn test_fill_tier_slice_switch_curves_and_cliques_preserve_prefix() {
        let descs = [
            ControlClampDescriptor::range(-1.0, 1.0, 0.0, 3, [-1.0, 0.0, 1.0]).to_wire(),
            ControlClampDescriptor::range(-1.0, 1.0, 0.0, 3, [-1.0, 0.0, 1.0]).to_wire(),
            ControlClampDescriptor::switch(3, 0b111, 0).to_wire(),
        ];
        let meta = AfarsControlMeta::from_descriptors(&descs);

        let mut wire = ControlBusAfarsV5Wire::new_zeroed();
        wire.hdr.num_targets = 4;
        let tids = [
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 1 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::ReflBankGain { bank: 1 }).unwrap(),
        ];
        for (i, t) in tids.iter().enumerate() {
            wire.target_ids[i] = U16::new(t.0);
        }

        // Pre-populate one locked switch row, one locked 1D curve + switch-conditioned curve, and one locked clique.
        wire.hdr.num_sw_rows = 1;
        wire.sw_rows[0].match_mask = U16::new(1 << 2);
        wire.sw_rows[0].match_opts[2] = 1;
        wire.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.25));

        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.5],
            None,
            0,
            1,
        )
        .unwrap();
        wire.curves_1d[1] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            Some((2, 1 << 1)),
            1,
            0,
        )
        .unwrap();
        wire.hdr.num_curves_1d = 2;
        wire.hdr.num_terms_1d = 1;
        wire.terms_1d[0].target_slot = 0;
        wire.terms_1d[0].curve_idx = 0;
        wire.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(0.5));
        let locked_term0 = wire.terms_1d[0];

        wire.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[0, 1],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        wire.hdr.num_cliques = 1;
        wire.hdr.num_clique_terms = 1;
        wire.clique_terms[0].target_slot = 1;
        wire.clique_terms[0].clique_idx = 0;
        wire.clique_terms[0].coeffs_fp16[3] = U16::new(f32_to_fp16(0.2));
        let locked_ct0 = wire.clique_terms[0];

        let mut sw1 = [0_u8; 16];
        sw1[2] = 1;
        let mut sw2 = [0_u8; 16];
        sw2[2] = 2;
        let mut u_c0_hi = [0.0_f32; 16];
        u_c0_hi[0] = 0.8;
        let mut u_c0_lo = [0.0_f32; 16];
        u_c0_lo[0] = -0.8;
        let mut u_c1_hi = [0.0_f32; 16];
        u_c1_hi[1] = 0.9;
        let mut u_both = [0.0_f32; 16];
        u_both[0] = 0.85;
        u_both[1] = 0.85;

        let views = vec![
            make_view(sw1, [0.0; 16], vec![0.25, 0.0, 0.40, -0.30], 1.0),
            make_view(sw2, [0.0; 16], vec![0.0, 0.0, -0.50, 0.35], 1.0),
            make_view([0; 16], u_c0_hi, vec![0.4, 0.0, 0.60, 0.25], 1.0),
            make_view([0; 16], u_c0_lo, vec![-0.4, 0.0, -0.55, -0.20], 1.0),
            make_view(sw1, u_c0_hi, vec![0.65, 0.0, 0.95, -0.10], 1.0),
            make_view([0; 16], u_c1_hi, vec![0.0, 0.1, 0.30, 0.45], 1.0),
            make_view([0; 16], u_both, vec![0.4, 0.3, 1.45, 1.20], 1.0),
        ];

        fill_tier_slice_switch_rows(&mut wire, &views, &meta, 2, 4);
        assert_eq!(wire.hdr.num_sw_rows, 2);
        assert_eq!(wire.sw_rows[0].deltas_fp16[0].get(), f32_to_fp16(0.25));
        assert_ne!(wire.sw_rows[0].deltas_fp16[2].get(), 0);
        assert_ne!(wire.sw_rows[1].deltas_fp16[2].get(), 0);

        let added_1d = fill_tier_slice_curves_1d(&mut wire, &views, &meta, 2, 4).unwrap();
        assert!(added_1d >= 3);
        assert_eq!(wire.hdr.num_curves_1d, 3); // Added missing unconditional curve for ctrl 1
        assert_eq!(wire.terms_1d[0], locked_term0);

        let added_cl = fill_tier_slice_cliques(&mut wire, 1, &views, &meta, 2, 4);
        assert!(added_cl >= 1);
        assert_eq!(wire.clique_terms[0], locked_ct0);
    }
}
