//! Level 1 exact ANOVA switch inclusion-exclusion rows (`<= 9` rows, `0-ULP` on observed tuples)
//! and Level 3 vanishing-boundary `2D`/`3D` coupled octant cliques (`<= 4` cliques, `<= 32` terms,
//! strictly `0-ULP` transparent on `L1` and all 1-knob `L3`/`L4` trajectories; `ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

use std::collections::{BTreeMap, BTreeSet};

use dnam_vm::bin::{
    AFARS_MAX_CLIQUE_TERMS, AFARS_MAX_CLIQUES, AFARS_MAX_SW_ROWS, AFARS_Z_HEAD_DIM,
    AfarsCliqueHeaderWire, AfarsCliqueTermWire, AfarsSwitchRowWire, ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::{eval_afars_wire_point_f32, eval_clique_octant};
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::U16;

use crate::error::TrainError;

use super::super::stem::AfarsControlMeta;
use super::ShiftedSettingView;

const CLIQUE_RESIDUAL_NOISE_FLOOR: f64 = 1.0e-5;
const CLIQUE_TERM_ABS_EPS: f32 = 1.0e-4;
/// Minimum octant basis product `prod = prod_a warped(t_a)` required for an observation to
/// contribute to a clique fit, preventing low-leverage (`prod ~ 0.02`) `1 / prod` extrapolation.
const CLIQUE_MIN_OCTANT_LEVERAGE: f64 = 0.15;
/// Relative ridge `lambda = 0.25 * sum(w)` in octant LS `num / (den + lambda)`, bounding peak
/// leverage gain `p / (p^2 + 0.25) <= 1.0` so noisy residuals can never amplify past `1x`.
const CLIQUE_OCTANT_RIDGE: f64 = 0.25;
/// Minimum relative reduction in global pullback-weighted multi-control residual energy (`15%`)
/// required to accept a greedy Level-3 clique (`ADR-0030`, BIC/parsimony gate).
const CLIQUE_MIN_REL_ENERGY_DROP: f64 = 0.15;
/// Minimum fraction of initial Level-2 multi-control residual energy (`5%`) an additional clique
/// must eliminate before greedy pursuit terminates cleanly.
const CLIQUE_MIN_INIT_ENERGY_FRAC: f64 = 0.05;

/// Checks if a switch row with `(match_mask, match_opts)` fires on `sw_opts`.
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

/// Assembles Level 1 exact ANOVA switch inclusion-exclusion rows (`<= 9` rows) from observed
/// switch-only settings (`u == u_0`, `sw != sw_0`), ordered by ascending Hamming weight so every
/// observed switch tuple reproduces its solved optimum at `0-ULP` `fp16` precision.
pub(super) fn assemble_level1_switch_anova(
    wire: &mut ControlBusAfarsV5Wire,
    settings: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    n_coords: usize,
) -> usize {
    let p = meta.num_controls.min(16);
    if meta.switch_ctrl_mask == 0 {
        wire.hdr.num_sw_rows = 0;
        return 0;
    }

    // Collect switch-only settings (`0` continuous knobs moved, `>= 1` switch moved), grouping
    // duplicate tuples by precision-weighted merge.
    type SwTupleKey = (u16, [u8; 16]);
    let mut grouped: BTreeMap<SwTupleKey, Vec<&ShiftedSettingView<'_>>> = BTreeMap::new();
    for s in settings {
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        if moved.is_empty() || !moved.iter().all(|&c| meta.is_switch(c)) {
            continue;
        }
        let mut mask = 0_u16;
        let mut opts = [0_u8; 16];
        for &c in &moved {
            if c < p {
                mask |= 1_u16 << c;
                opts[c] = s.switch_opts[c];
            }
        }
        if mask != 0 {
            grouped.entry((mask, opts)).or_default().push(s);
        }
    }

    // Sort tuples by ascending popcount (1-switch flips first, then 2-switch interactions, etc.)
    // so inclusion-exclusion subtracts lower-order subsets before writing higher-order rows.
    let mut ordered: Vec<(u32, SwTupleKey, Vec<&ShiftedSettingView<'_>>)> = grouped
        .into_iter()
        .map(|(k, v)| (k.0.count_ones(), k, v))
        .collect();
    ordered.sort_by_key(|&(hw, (mask, opts), _)| (hw, mask, opts));

    let mut row_count = 0_usize;
    for (_, (mask, opts), grp) in ordered {
        if row_count >= AFARS_MAX_SW_ROWS {
            break;
        }
        // Precision-weighted mean across settings sharing this exact switch tuple.
        let mut tgt_theta = vec![0.0_f64; n_coords];
        let mut tgt_z = [0.0_f64; AFARS_Z_HEAD_DIM];
        for i in 0..n_coords {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for &s in &grp {
                let w = s.effective_weight * s.coord_precision(i);
                num += w * s.theta[i];
                den += w;
            }
            if den > 0.0 {
                tgt_theta[i] = num / den;
            }
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for &s in &grp {
                let w = s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4);
                num += w * s.z_head[m];
                den += w;
            }
            if den > 0.0 {
                tgt_z[m] = num / den;
            }
        }

        // Subtract all previously emitted proper-subset switch rows that match this tuple (using
        // exact fp16-decoded values for 0-ULP inclusion-exclusion!).
        let mut full_sw = meta.default_switch_opts;
        for c in 0..p {
            if (mask & (1_u16 << c)) != 0 {
                full_sw[c] = opts[c];
            }
        }
        for prev in 0..row_count {
            let prow = &wire.sw_rows[prev];
            if switch_row_matches(prow.match_mask.get(), &prow.match_opts, &full_sw) {
                for (i, slot) in tgt_theta.iter_mut().enumerate().take(n_coords) {
                    *slot -= f64::from(fp16_to_f32(prow.deltas_fp16[i].get()));
                }
                for (m, zslot) in tgt_z.iter_mut().enumerate() {
                    *zslot -= f64::from(fp16_to_f32(wire.sw_z_head_fp16[prev][m].get()));
                }
            }
        }

        let mut row = AfarsSwitchRowWire::new_zeroed();
        row.match_mask = U16::new(mask);
        row.match_opts = opts;
        for (i, &val) in tgt_theta.iter().enumerate().take(n_coords) {
            row.deltas_fp16[i] = U16::new(f32_to_fp16(val as f32));
        }
        wire.sw_rows[row_count] = row;
        for (m, &val) in tgt_z.iter().enumerate() {
            wire.sw_z_head_fp16[row_count][m] = U16::new(f32_to_fp16(val as f32));
        }
        row_count += 1;
    }

    wire.hdr.num_sw_rows = row_count as u8;
    row_count
}

/// Assembles Level 3 vanishing-boundary `2D`/`3D` coupled octant cliques (`<= 4` cliques, `<= 32`
/// terms) from coupled multi-knob residuals exceeding [`CLIQUE_RESIDUAL_NOISE_FLOOR`], leaving
/// `L1` (`ReferencePivot`) and all 1-knob `L3`/`L4` trajectories 100% invariant at `0-ULP`.
struct EvaluatedCandidateClique {
    ctrl_indices: Vec<u8>,
    slot_coeffs: Vec<(u8, [f32; 8])>,
    z_coeffs: [[f32; AFARS_Z_HEAD_DIM]; 8],
    energy_drop: f64,
    rel_drop: f64,
}

fn collect_candidate_clique_tuples(
    multi_settings: &[&ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
) -> Vec<Vec<u8>> {
    let mut keys: BTreeSet<Vec<u8>> = BTreeSet::new();
    for s in multi_settings {
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        if moved.len() < 2 || moved.iter().any(|&c| meta.is_switch(c)) {
            continue;
        }
        // Always include all 2D continuous pairs active on multi-control observations.
        for i in 0..moved.len() {
            for j in (i + 1)..moved.len() {
                keys.insert(vec![moved[i] as u8, moved[j] as u8]);
            }
        }
        // Include 3D continuous tuples from exact 3-control observations or stationary multi-knob probes.
        if moved.len() == 3 {
            keys.insert(vec![moved[0] as u8, moved[1] as u8, moved[2] as u8]);
        } else if moved.len() > 3 && !s.is_sweep {
            let mut top3 = moved;
            top3.sort_by(|&a, &b| {
                let da = (s.u_norm[a] - meta.default_u_norm[a]).abs();
                let db = (s.u_norm[b] - meta.default_u_norm[b]).abs();
                db.total_cmp(&da).then_with(|| a.cmp(&b))
            });
            top3.truncate(3);
            top3.sort_unstable();
            keys.insert(vec![top3[0] as u8, top3[1] as u8, top3[2] as u8]);
        }
    }
    keys.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
fn fit_and_score_candidate_clique(
    ctrl_indices: &[u8],
    multi_settings: &[&ShiftedSettingView<'_>],
    res_theta_all: &[Vec<f64>],
    res_z_all: &[[f64; AFARS_Z_HEAD_DIM]],
    cur_total_energy: f64,
    meta: &AfarsControlMeta,
    n_coords: usize,
    max_terms: usize,
) -> Result<Option<EvaluatedCandidateClique>, TrainError> {
    let arity = ctrl_indices.len();
    let anchors: Vec<f32> = ctrl_indices
        .iter()
        .map(|&c| meta.default_u_norm[usize::from(c)])
        .collect();
    // `build_clique_header` computes exact `span_neg = anc + 1`, `span_pos = 1 - anc` internally;
    // args 3 & 4 are Möbius Padé weights (`1.0` = unwarped linear octant coordinates).
    let ones = vec![1.0_f32; arity];
    let temp_hdr: AfarsCliqueHeaderWire = ControlBusAfarsV5Wire::build_clique_header(
        ctrl_indices,
        &anchors,
        &ones,
        &ones,
        None,
        0,
        0,
    )
    .map_err(|_| TrainError::InvalidControlSpec {
        context: "afars.assemble.clique_header",
        detail: "invalid 2D/3D clique header parameters",
    })?;

    let n_octants = 1_usize << arity;
    let evals: Vec<Option<(usize, f64)>> = multi_settings
        .iter()
        .map(|s| eval_clique_octant(&temp_hdr, &s.u_norm).map(|(o, p)| (o, f64::from(p))))
        .collect();
    if !evals
        .iter()
        .any(|e| matches!(e, Some((_, p)) if *p >= CLIQUE_MIN_OCTANT_LEVERAGE))
    {
        return Ok(None);
    }

    let mut ranked_slots: Vec<(u8, f64, [f32; 8])> = Vec::new();
    for i in 0..n_coords {
        let mut coeffs = [0.0_f32; 8];
        let mut imp = 0.0_f64;
        let mut max_abs = 0.0_f32;
        for oct in 0..n_octants {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for (idx, s) in multi_settings.iter().enumerate() {
                if let Some((o, p)) = evals[idx]
                    && o == oct
                    && p >= CLIQUE_MIN_OCTANT_LEVERAGE
                {
                    let w = s.effective_weight * s.coord_precision(i);
                    num += w * p * res_theta_all[idx][i];
                    den += w * p * p;
                    sum_w += w;
                }
            }
            if den > 1.0e-12 && sum_w > 0.0 {
                let c_q = fp16_to_f32(f32_to_fp16(
                    (num / (den + CLIQUE_OCTANT_RIDGE * sum_w)) as f32,
                ));
                coeffs[oct] = c_q;
                max_abs = max_abs.max(c_q.abs());
                imp += f64::from(c_q) * f64::from(c_q) * den;
            }
        }
        if max_abs >= CLIQUE_TERM_ABS_EPS {
            ranked_slots.push((i as u8, imp, coeffs));
        }
    }
    ranked_slots.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked_slots.truncate(max_terms);
    let slot_coeffs: Vec<(u8, [f32; 8])> = ranked_slots
        .into_iter()
        .map(|(slot, _, c)| (slot, c))
        .collect();

    let mut z_coeffs = [[0.0_f32; AFARS_Z_HEAD_DIM]; 8];
    for oct in 0..n_octants {
        for m in 0..AFARS_Z_HEAD_DIM {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            let mut sum_w = 0.0_f64;
            for (idx, s) in multi_settings.iter().enumerate() {
                if let Some((o, p)) = evals[idx]
                    && o == oct
                    && p >= CLIQUE_MIN_OCTANT_LEVERAGE
                {
                    let w = s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4);
                    num += w * p * res_z_all[idx][m];
                    den += w * p * p;
                    sum_w += w;
                }
            }
            if den > 1.0e-12 && sum_w > 0.0 {
                z_coeffs[oct][m] = fp16_to_f32(f32_to_fp16(
                    (num / (den + CLIQUE_OCTANT_RIDGE * sum_w)) as f32,
                ));
            }
        }
    }

    // Score exact post-clique residual energy globally across ALL multi-control observations
    // (including points where `0 < p < CLIQUE_MIN_OCTANT_LEVERAGE`) so any clique that overfits
    // one point at the expense of another pose is rejected.
    let mut post_energy = cur_total_energy;
    for (idx, s) in multi_settings.iter().enumerate() {
        let Some((o, p)) = evals[idx] else {
            continue;
        };
        for &(slot, ref coeffs) in &slot_coeffs {
            let i = usize::from(slot);
            let old_r = res_theta_all[idx][i];
            let new_r = old_r - p * f64::from(coeffs[o]);
            let w = s.effective_weight * s.coord_precision(i);
            post_energy += w * (new_r * new_r - old_r * old_r);
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            let c_z = f64::from(z_coeffs[o][m]);
            if c_z == 0.0 {
                continue;
            }
            let old_r = res_z_all[idx][m];
            let new_r = old_r - p * c_z;
            let w = s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4);
            post_energy += w * (new_r * new_r - old_r * old_r);
        }
    }
    let energy_drop = cur_total_energy - post_energy;
    let rel_drop = energy_drop / cur_total_energy.max(1.0e-12);
    if energy_drop <= CLIQUE_RESIDUAL_NOISE_FLOOR || rel_drop < CLIQUE_MIN_REL_ENERGY_DROP {
        return Ok(None);
    }

    Ok(Some(EvaluatedCandidateClique {
        ctrl_indices: ctrl_indices.to_vec(),
        slot_coeffs,
        z_coeffs,
        energy_drop,
        rel_drop,
    }))
}

pub(super) fn assemble_level3_coupled_cliques(
    wire: &mut ControlBusAfarsV5Wire,
    settings: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    active_tier_idx: usize,
    n_coords: usize,
) -> Result<usize, TrainError> {
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];

    let multi_settings: Vec<&ShiftedSettingView<'_>> = settings
        .iter()
        .filter(|s| {
            let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
            moved.len() >= 2 && moved.iter().all(|&c| !meta.is_switch(c))
        })
        .collect();
    if multi_settings.is_empty() {
        wire.hdr.num_cliques = 0;
        wire.hdr.num_clique_terms = 0;
        return Ok(0);
    }

    let candidate_tuples = collect_candidate_clique_tuples(&multi_settings, meta);
    if candidate_tuples.is_empty() {
        wire.hdr.num_cliques = 0;
        wire.hdr.num_clique_terms = 0;
        return Ok(0);
    }

    let mut used_tuples: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut clique_count = 0_usize;
    let mut term_cursor = 0_usize;
    let mut init_total_energy: Option<f64> = None;

    // Sequential greedy residual pursuit: re-evaluate `eval_afars_wire_point_f32` after each
    // accepted clique so overlapping cliques never double-count the same residual.
    while clique_count < AFARS_MAX_CLIQUES {
        let mut res_theta_all = Vec::with_capacity(multi_settings.len());
        let mut res_z_all = Vec::with_capacity(multi_settings.len());
        let mut cur_total_energy = 0.0_f64;
        for s in &multi_settings {
            let (pred_t, pred_z) = eval_afars_wire_point_f32(
                wire,
                active_tier_idx,
                &s.switch_opts,
                &s.u_norm,
                &zero_lfo,
                &zero_env,
            );
            let mut rt = vec![0.0_f64; n_coords];
            let mut rz = [0.0_f64; AFARS_Z_HEAD_DIM];
            for i in 0..n_coords {
                let r = s.theta[i] - f64::from(pred_t[i]);
                rt[i] = r;
                cur_total_energy += s.effective_weight * s.coord_precision(i) * r * r;
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                let r = s.z_head[m] - f64::from(pred_z[m]);
                rz[m] = r;
                cur_total_energy += s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4) * r * r;
            }
            res_theta_all.push(rt);
            res_z_all.push(rz);
        }
        if cur_total_energy <= CLIQUE_RESIDUAL_NOISE_FLOOR {
            break;
        }
        let init_e = *init_total_energy.get_or_insert(cur_total_energy);
        if cur_total_energy < CLIQUE_MIN_INIT_ENERGY_FRAC * init_e {
            break;
        }

        let rem_cliques = (AFARS_MAX_CLIQUES - clique_count).max(1);
        let avail_terms = AFARS_MAX_CLIQUE_TERMS.saturating_sub(term_cursor);
        let max_terms_this = (avail_terms / rem_cliques).max(avail_terms.min(8));

        let mut best: Option<EvaluatedCandidateClique> = None;
        for cand_key in &candidate_tuples {
            if used_tuples.contains(cand_key) {
                continue;
            }
            if let Some(cand) = fit_and_score_candidate_clique(
                cand_key,
                &multi_settings,
                &res_theta_all,
                &res_z_all,
                cur_total_energy,
                meta,
                n_coords,
                max_terms_this,
            )? {
                let replace = match &best {
                    None => true,
                    Some(prev) => {
                        // Prefer 2D parsimony when within 3% relative drop of a 3D candidate.
                        if cand.ctrl_indices.len() < prev.ctrl_indices.len()
                            && cand.rel_drop + 0.03 >= prev.rel_drop
                        {
                            true
                        } else if cand.ctrl_indices.len() > prev.ctrl_indices.len()
                            && prev.rel_drop + 0.03 >= cand.rel_drop
                        {
                            false
                        } else {
                            cand.energy_drop > prev.energy_drop + 1.0e-12
                                || ((cand.energy_drop - prev.energy_drop).abs() <= 1.0e-12
                                    && cand.ctrl_indices < prev.ctrl_indices)
                        }
                    }
                };
                if replace {
                    best = Some(cand);
                }
            }
        }

        let Some(chosen) = best else {
            break;
        };
        if chosen.energy_drop < CLIQUE_MIN_INIT_ENERGY_FRAC * init_e {
            break;
        }
        let arity = chosen.ctrl_indices.len();
        let n_octants = 1_usize << arity;
        let anchors: Vec<f32> = chosen
            .ctrl_indices
            .iter()
            .map(|&c| meta.default_u_norm[usize::from(c)])
            .collect();
        let ones = vec![1.0_f32; arity];
        let term_start = term_cursor as u8;
        let term_count = chosen
            .slot_coeffs
            .len()
            .min(AFARS_MAX_CLIQUE_TERMS.saturating_sub(term_cursor)) as u8;
        let hdr = ControlBusAfarsV5Wire::build_clique_header(
            &chosen.ctrl_indices,
            &anchors,
            &ones,
            &ones,
            None,
            term_start,
            term_count,
        )
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.assemble.clique_header_final",
            detail: "invalid 2D/3D clique header finalization",
        })?;
        wire.cliques[clique_count] = hdr;

        for &(slot, ref coeffs) in chosen.slot_coeffs.iter().take(usize::from(term_count)) {
            let mut tw = AfarsCliqueTermWire::new_zeroed();
            tw.target_slot = slot;
            tw.clique_idx = clique_count as u8;
            for oct in 0..n_octants {
                tw.coeffs_fp16[oct] = U16::new(f32_to_fp16(coeffs[oct]));
            }
            wire.clique_terms[term_cursor] = tw;
            term_cursor += 1;
        }
        for oct in 0..n_octants {
            for m in 0..AFARS_Z_HEAD_DIM {
                wire.clique_z_head_fp16[clique_count][oct][m] =
                    U16::new(f32_to_fp16(chosen.z_coeffs[oct][m]));
            }
        }

        used_tuples.insert(chosen.ctrl_indices);
        clique_count += 1;
        wire.hdr.num_cliques = clique_count as u8;
        wire.hdr.num_clique_terms = term_cursor as u8;
    }

    wire.hdr.num_cliques = clique_count as u8;
    wire.hdr.num_clique_terms = term_cursor as u8;
    Ok(clique_count)
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AFARS_FLAG_ACTIVE, AfarsTargetId, AfarsTargetKind, StripLParam};

    use super::*;

    #[test]
    fn test_greedy_cliques_block_low_leverage_blowup_and_overlapping_double_counting() {
        let mut meta = AfarsControlMeta {
            num_controls: 4,
            ..AfarsControlMeta::default()
        };
        meta.default_u_norm[0] = -1.0;
        meta.default_u_norm[1] = -1.0;
        meta.default_u_norm[2] = -1.0;
        meta.default_u_norm[3] = -1.0;

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.flags = AFARS_FLAG_ACTIVE;
        wire.hdr.num_targets = 1;
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap();
        wire.target_ids[0] = U16::new(tid.0);
        wire.recompute_tier_target_ends().unwrap();

        // Low-leverage interior pose (`t = 0.1` per axis -> `prod_2d = 0.01`, `prod_3d = 0.001`)
        // must NOT trigger a `1 / prod` blow-up clique.
        let low_lev = [ShiftedSettingView {
            is_sweep: true,
            switch_opts: [0; 16],
            u_norm: [
                -0.8, -0.8, -0.8, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            effective_weight: 1.0,
            theta: vec![0.05],
            z_head: [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            z_prec: [1.0; AFARS_Z_HEAD_DIM],
            diag_prec: vec![1.0],
            _marker: core::marker::PhantomData,
        }];
        let n_low = assemble_level3_coupled_cliques(&mut wire, &low_lev, &meta, 0, 1).unwrap();
        assert_eq!(n_low, 0, "low-leverage prod < 0.15 must produce 0 cliques");

        // Genuine high-leverage corner `(+1, +1, +1, +1)` with residual `+1.0` must produce a
        // single parsimonious 2D clique (never 4 overlapping cliques summing to 4x!).
        let corner = [ShiftedSettingView {
            is_sweep: false,
            switch_opts: [0; 16],
            u_norm: [
                1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            effective_weight: 1.0,
            theta: vec![1.0],
            z_head: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            z_prec: [1.0; AFARS_Z_HEAD_DIM],
            diag_prec: vec![1.0],
            _marker: core::marker::PhantomData,
        }];
        let n_hi = assemble_level3_coupled_cliques(&mut wire, &corner, &meta, 0, 1).unwrap();
        assert!(
            n_hi <= 2,
            "greedy pursuit must not over-pack overlapping cliques"
        );
        let (pt, pz) =
            eval_afars_wire_point_f32(&wire, 0, &[0; 16], &corner[0].u_norm, &[0.0; 8], &[0.0; 4]);
        assert!(
            pt[0] > 0.75 && pt[0] <= 1.05,
            "no 4x overshoot: pt[0]={}",
            pt[0]
        );
        assert!(
            pz[0] > 0.75 && pz[0] <= 1.05,
            "no 4x overshoot: pz[0]={}",
            pz[0]
        );
    }
}
