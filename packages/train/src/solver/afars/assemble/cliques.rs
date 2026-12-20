//! Level 1 exact ANOVA switch inclusion-exclusion rows (`<= 9` rows, `0-ULP` on observed tuples)
//! and Level 3 vanishing-boundary `2D`/`3D` coupled octant cliques (`<= 4` cliques, `<= 32` terms,
//! strictly `0-ULP` transparent on `L1` and all 1-knob `L3`/`L4` trajectories; `ADR-0030`,
//! `ref[train.pipeline.control-projection-fit]`).

use std::collections::BTreeMap;

use dnam_vm::bin::{
    AFARS_MAX_CLIQUE_TERMS, AFARS_MAX_CLIQUES, AFARS_MAX_SW_ROWS, AFARS_Z_HEAD_DIM,
    AfarsCliqueTermWire, AfarsSwitchRowWire, ControlBusAfarsV5Wire,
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
/// `L1` (`StarCenter`) and all 1-knob `L3`/`L4` trajectories 100% invariant at `0-ULP`.
pub(super) fn assemble_level3_coupled_cliques(
    wire: &mut ControlBusAfarsV5Wire,
    settings: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
    active_tier_idx: usize,
    n_coords: usize,
) -> Result<usize, TrainError> {
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];

    // Group coupled 2-knob and 3-knob settings (on default switches) by sorted knob tuple.
    type CliqueKey = Vec<u8>;
    struct CoupledResidual<'a> {
        setting: &'a ShiftedSettingView<'a>,
        res_theta: Vec<f64>,
        res_z: [f64; AFARS_Z_HEAD_DIM],
        energy: f64,
    }
    let mut by_tuple: BTreeMap<CliqueKey, Vec<CoupledResidual<'_>>> = BTreeMap::new();

    for s in settings {
        let moved = meta.moved_controls_from_default(&s.switch_opts, &s.u_norm);
        if moved.len() < 2 || moved.iter().any(|&c| meta.is_switch(c)) {
            continue;
        }
        // For `P >= 4` hub-free poses where `> 3` continuous controls differ from `u_0`, bind the
        // interaction residual to the top-3 largest-excursion continuous controls.
        let mut clique_ctrls: Vec<usize> = moved;
        if clique_ctrls.len() > 3 {
            clique_ctrls.sort_by(|&a, &b| {
                let da = (s.u_norm[a] - meta.default_u_norm[a]).abs();
                let db = (s.u_norm[b] - meta.default_u_norm[b]).abs();
                db.total_cmp(&da).then_with(|| a.cmp(&b))
            });
            clique_ctrls.truncate(3);
        }
        let (pred_t, pred_z) = eval_afars_wire_point_f32(
            wire,
            active_tier_idx,
            &s.switch_opts,
            &s.u_norm,
            &zero_lfo,
            &zero_env,
        );
        let mut res_theta = vec![0.0_f64; n_coords];
        let mut res_z = [0.0_f64; AFARS_Z_HEAD_DIM];
        let mut energy = 0.0_f64;
        for i in 0..n_coords {
            let r = s.theta[i] - f64::from(pred_t[i]);
            res_theta[i] = r;
            energy += s.effective_weight * s.coord_precision(i) * r * r;
        }
        for m in 0..AFARS_Z_HEAD_DIM {
            let r = s.z_head[m] - f64::from(pred_z[m]);
            res_z[m] = r;
            energy += s.effective_weight * f64::from(s.z_prec[m]).max(1.0e-4) * r * r;
        }
        if energy > CLIQUE_RESIDUAL_NOISE_FLOOR {
            let mut key: Vec<u8> = clique_ctrls.iter().map(|&c| c as u8).collect();
            key.sort_unstable();
            by_tuple.entry(key).or_default().push(CoupledResidual {
                setting: s,
                res_theta,
                res_z,
                energy,
            });
        }
    }

    // Rank cliques by total pullback-weighted residual energy and keep top `<= 4`.
    let mut ranked_cliques: Vec<(CliqueKey, Vec<CoupledResidual<'_>>, f64)> = by_tuple
        .into_iter()
        .map(|(k, v)| {
            let tot: f64 = v.iter().map(|r| r.energy).sum();
            (k, v, tot)
        })
        .collect();
    ranked_cliques.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    ranked_cliques.truncate(AFARS_MAX_CLIQUES);

    let mut clique_count = 0_usize;
    let mut term_cursor = 0_usize;
    let max_terms_per_clique = if ranked_cliques.is_empty() {
        0
    } else {
        (AFARS_MAX_CLIQUE_TERMS / ranked_cliques.len()).max(1)
    };

    for (ctrl_indices, items, _) in ranked_cliques {
        let arity = ctrl_indices.len();
        let anchors: Vec<f32> = ctrl_indices
            .iter()
            .map(|&c| meta.default_u_norm[usize::from(c)])
            .collect();
        let ones = vec![1.0_f32; arity];
        // Build temporary clique header to evaluate exact octant basis `eval_clique_octant`.
        let temp_hdr = ControlBusAfarsV5Wire::build_clique_header(
            &ctrl_indices,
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
        let mut slot_coeffs: Vec<(u8, f64, [f32; 8])> = Vec::new();
        for i in 0..n_coords {
            let mut coeffs = [0.0_f32; 8];
            let mut imp = 0.0_f64;
            let mut max_abs = 0.0_f32;
            for oct in 0..n_octants {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for it in &items {
                    if let Some((o, prod)) = eval_clique_octant(&temp_hdr, &it.setting.u_norm)
                        && o == oct
                    {
                        let p = f64::from(prod);
                        let w = it.setting.effective_weight * it.setting.coord_precision(i);
                        num += w * p * it.res_theta[i];
                        den += w * p * p;
                    }
                }
                if den > 1.0e-12 {
                    let c_val = (num / (den + 1.0e-9)) as f32;
                    coeffs[oct] = c_val;
                    max_abs = max_abs.max(c_val.abs());
                    imp += f64::from(c_val) * f64::from(c_val) * den;
                }
            }
            if max_abs >= CLIQUE_TERM_ABS_EPS {
                slot_coeffs.push((i as u8, imp, coeffs));
            }
        }
        slot_coeffs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let avail_terms = AFARS_MAX_CLIQUE_TERMS.saturating_sub(term_cursor);
        slot_coeffs.truncate(max_terms_per_clique.min(avail_terms));

        let term_start = term_cursor as u8;
        let term_count = slot_coeffs.len() as u8;
        let hdr = ControlBusAfarsV5Wire::build_clique_header(
            &ctrl_indices,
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

        for (slot, _, coeffs) in slot_coeffs {
            let mut tw = AfarsCliqueTermWire::new_zeroed();
            tw.target_slot = slot;
            tw.clique_idx = clique_count as u8;
            for oct in 0..n_octants {
                tw.coeffs_fp16[oct] = U16::new(f32_to_fp16(coeffs[oct]));
            }
            wire.clique_terms[term_cursor] = tw;
            term_cursor += 1;
        }

        // Fit dense `clique_z_head_fp16[clique_count][oct][0..8]`.
        for oct in 0..n_octants {
            for m in 0..AFARS_Z_HEAD_DIM {
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for it in &items {
                    if let Some((o, prod)) = eval_clique_octant(&hdr, &it.setting.u_norm)
                        && o == oct
                    {
                        let p = f64::from(prod);
                        let w = it.setting.effective_weight
                            * f64::from(it.setting.z_prec[m]).max(1.0e-4);
                        num += w * p * it.res_z[m];
                        den += w * p * p;
                    }
                }
                if den > 1.0e-12 {
                    let c_val = (num / (den + 1.0e-9)) as f32;
                    wire.clique_z_head_fp16[clique_count][oct][m] = U16::new(f32_to_fp16(c_val));
                }
            }
        }
        clique_count += 1;
    }

    wire.hdr.num_cliques = clique_count as u8;
    wire.hdr.num_clique_terms = term_cursor as u8;
    Ok(clique_count)
}
