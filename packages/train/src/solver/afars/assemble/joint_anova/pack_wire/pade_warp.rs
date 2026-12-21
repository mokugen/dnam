//! Per-segment Möbius `Padé-[1/1]` warp optimization (`w in [0.125, 8.0]`) for packed Level-2
//! unconditional 1D spline curves, keeping `pade_w_fp16`, `h_div_w_fp16`, `inv_seg_h`, and warped
//! Fritsch–Carlson slopes synchronized with `dnam_vm::control::afars::eval_curve_1d_basis`
//! (`ADR-0030`, `REQ-5.6`).

use dnam_vm::bin::{
    AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_MAX_CURVES_1D, AFARS_MAX_KNOTS, AFARS_Z_HEAD_DIM,
    ControlBusAfarsV5Wire,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};
use zerocopy::byteorder::little_endian::U16;

use super::super::super::ShiftedSettingView;
use super::super::super::de_boor::{
    PADE_WARP_GRID_EXTENDED, enforce_warped_fritsch_carlson_slopes_f32,
    eval_hermite_segment_warped_f32,
};
use super::super::design::KNOT_EPS;

/// Optimizes per-segment Möbius `Padé-[1/1]` warps `w in [0.125, 8.0]` on interior observations
/// for already-packed unconditional Level-2 curves, subtracting all other Level-1/2 contributions
/// to prevent cross-knob confounding, rebuilding the curve header via
/// [`ControlBusAfarsV5Wire::build_curve_1d_header`] so `h_div_w_fp16` matches `pade_w_fp16` at
/// `0-ULP`, and re-limiting slopes via warped Fritsch–Carlson bounds.
pub(super) fn optimize_packed_curve_pade_warps(
    wire: &mut ControlBusAfarsV5Wire,
    shifted_views: &[ShiftedSettingView<'_>],
    num_curves: usize,
    num_terms: usize,
) {
    if shifted_views.is_empty() || num_curves == 0 || num_terms == 0 {
        return;
    }
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];

    for ci in 0..num_curves.min(AFARS_MAX_CURVES_1D) {
        let ch = wire.curves_1d[ci];
        if ch.cond_sw_opt_mask.get() != 0 || ch.num_knots < 2 {
            continue;
        }
        let ctrl = usize::from(ch.ctrl_idx);
        if ctrl >= 16 {
            continue;
        }
        let k_cnt = usize::from(ch.num_knots).min(AFARS_MAX_KNOTS);
        let knots = ch.knots_norm.map(|k| k.get());
        let term_start = usize::from(ch.term_start).min(num_terms);
        let term_end = (term_start + usize::from(ch.term_count)).min(num_terms);
        if term_end <= term_start {
            continue;
        }

        let mut new_pade_w = [1.0_f32; AFARS_MAX_KNOTS - 1];
        let mut any_changed = false;

        for seg in 0..(k_cnt - 1) {
            let k0 = knots[seg];
            let k1 = knots[seg + 1];
            // Only fit segment Möbius warp against observations belonging to `ctrl`'s own 1D axis
            // sweeps (same companion controls, varying in `ctrl`) with >= 2 distinct interior u
            // values so constant Halton companion offsets on other controls' sweeps never warp `ctrl`.
            let interior: Vec<&ShiftedSettingView<'_>> = shifted_views
                .iter()
                .enumerate()
                .filter(|&(idx, s)| {
                    s.u_norm[ctrl] > k0 + KNOT_EPS
                        && s.u_norm[ctrl] < k1 - KNOT_EPS
                        && shifted_views.iter().enumerate().any(|(j, other)| {
                            j != idx
                                && other.switch_opts == s.switch_opts
                                && (other.u_norm[ctrl] - s.u_norm[ctrl]).abs() > 0.05
                                && (0..16).all(|q| {
                                    q == ctrl || (other.u_norm[q] - s.u_norm[q]).abs() <= 1.0e-3
                                })
                        })
                })
                .map(|(_, s)| s)
                .collect();
            let mut uniq_int: Vec<f32> = interior.iter().map(|s| s.u_norm[ctrl]).collect();
            uniq_int.sort_by(|a, b| a.total_cmp(b));
            uniq_int.dedup_by(|a, b| (*a - *b).abs() <= KNOT_EPS);
            if uniq_int.len() < 2 {
                continue;
            }
            // Isolate curve `ci`'s target residual on each interior setting by subtracting all
            // other switch/curve contributions from `eval_afars_wire_point_f32`.
            let n_t = term_end - term_start;
            let mut iso_targets: Vec<Vec<f64>> = Vec::with_capacity(interior.len());
            for s in &interior {
                let (pt_all, _) = eval_afars_wire_point_f32(
                    wire,
                    3,
                    &s.switch_opts,
                    &s.u_norm,
                    &zero_lfo,
                    &zero_env,
                );
                let u = s.u_norm[ctrl];
                let mut row = Vec::with_capacity(n_t);
                for ti in term_start..term_end {
                    let tw = &wire.terms_1d[ti];
                    let slot = usize::from(tw.target_slot);
                    let cur_contrib = eval_hermite_segment_warped_f32(
                        [k0, k1],
                        [
                            fp16_to_f32(tw.y_knots_fp16[seg].get()),
                            fp16_to_f32(tw.y_knots_fp16[seg + 1].get()),
                        ],
                        [
                            fp16_to_f32(tw.s_knots_fp16[seg].get()),
                            fp16_to_f32(tw.s_knots_fp16[seg + 1].get()),
                        ],
                        1.0,
                        u,
                    );
                    let pred_other = f64::from(pt_all[slot]) - f64::from(cur_contrib);
                    row.push(s.theta[slot] - pred_other);
                }
                iso_targets.push(row);
            }

            let k_pair = [k0, k1, 0.0, 0.0, 0.0];
            let eval_warp_err = |w: f32| -> f64 {
                let mut err = 0.0_f64;
                for (loc_t, ti) in (term_start..term_end).enumerate() {
                    let tw = &wire.terms_1d[ti];
                    let slot = usize::from(tw.target_slot);
                    let y0 = fp16_to_f32(tw.y_knots_fp16[seg].get());
                    let y1 = fp16_to_f32(tw.y_knots_fp16[seg + 1].get());
                    let mut s_pair = [
                        fp16_to_f32(tw.s_knots_fp16[seg].get()),
                        fp16_to_f32(tw.s_knots_fp16[seg + 1].get()),
                        0.0,
                        0.0,
                        0.0,
                    ];
                    enforce_warped_fritsch_carlson_slopes_f32(
                        &k_pair,
                        2,
                        &[y0, y1, 0.0, 0.0, 0.0],
                        &[w],
                        &mut s_pair,
                    );
                    let s0 = fp16_to_f32(f32_to_fp16(s_pair[0]));
                    let s1 = fp16_to_f32(f32_to_fp16(s_pair[1]));
                    for (idx, s) in interior.iter().enumerate() {
                        let pred = f64::from(eval_hermite_segment_warped_f32(
                            [k0, k1],
                            [y0, y1],
                            [s0, s1],
                            w,
                            s.u_norm[ctrl],
                        ));
                        let diff = pred - iso_targets[idx][loc_t];
                        err += s.effective_weight * s.coord_precision(slot) * diff * diff;
                    }
                }
                err
            };

            let (err_unit, sum_w) = {
                let mut sw = 0.0_f64;
                for ti in term_start..term_end {
                    let slot = usize::from(wire.terms_1d[ti].target_slot);
                    for s in &interior {
                        sw += s.effective_weight * s.coord_precision(slot);
                    }
                }
                (eval_warp_err(1.0), sw.max(1.0e-12))
            };
            // Do not fit Möbius warp to pure fp16 quantization noise when `w == 1.0` already
            // achieves `< 5e-3` weighted RMSE across interior observations.
            if err_unit <= 2.5e-5 * sum_w {
                continue;
            }
            let mut best_w = 1.0_f32;
            let mut best_err = err_unit;
            for &w in &PADE_WARP_GRID_EXTENDED {
                if (w - 1.0).abs() < 1.0e-6 {
                    continue;
                }
                let e = eval_warp_err(w);
                if e < best_err {
                    best_err = e;
                    best_w = w;
                }
            }
            if best_err < 0.85 * err_unit {
                new_pade_w[seg] = best_w;
                any_changed = true;
            }
        }

        if any_changed
            && let Ok(updated_hdr) = ControlBusAfarsV5Wire::build_curve_1d_header(
                ch.ctrl_idx,
                &knots[..k_cnt],
                ch.anchor_idx,
                &new_pade_w[..(k_cnt - 1)],
                None,
                ch.term_start,
                ch.term_count,
            )
        {
            wire.curves_1d[ci] = updated_hdr;
            for seg in 0..(k_cnt - 1) {
                new_pade_w[seg] = fp16_to_f32(updated_hdr.pade_w_fp16[seg].get());
            }
            for ti in term_start..term_end {
                let tw = &mut wire.terms_1d[ti];
                let y = tw.y_knots_fp16.map(|b| fp16_to_f32(b.get()));
                let mut s = tw.s_knots_fp16.map(|b| fp16_to_f32(b.get()));
                enforce_warped_fritsch_carlson_slopes_f32(
                    &knots,
                    k_cnt,
                    &y,
                    &new_pade_w[..(k_cnt - 1)],
                    &mut s,
                );
                for k in 0..k_cnt {
                    tw.s_knots_fp16[k] = U16::new(f32_to_fp16(s[k]));
                }
            }
            if ci < AFARS_CURVE1D_Z_HEAD_COUNT {
                for m in 0..AFARS_Z_HEAD_DIM {
                    let mut y = [0.0_f32; AFARS_MAX_KNOTS];
                    let mut s = [0.0_f32; AFARS_MAX_KNOTS];
                    for k in 0..k_cnt {
                        y[k] = fp16_to_f32(wire.curve1d_z_head_fp16[ci][k][m].get());
                        s[k] =
                            fp16_to_f32(wire.curve1d_z_head_fp16[ci][AFARS_MAX_KNOTS + k][m].get());
                    }
                    enforce_warped_fritsch_carlson_slopes_f32(
                        &knots,
                        k_cnt,
                        &y,
                        &new_pade_w[..(k_cnt - 1)],
                        &mut s,
                    );
                    for k in 0..k_cnt {
                        wire.curve1d_z_head_fp16[ci][AFARS_MAX_KNOTS + k][m] =
                            U16::new(f32_to_fp16(s[k]));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dnam_vm::bin::{AfarsTargetId, AfarsTargetKind, StripLParam};

    use super::super::super::super::super::stem::AfarsControlMeta;
    use super::super::super::{JointCurve1DSolved, JointHelmertSolution};
    use super::super::pack_joint_helmert_into_wire;
    use super::*;

    #[test]
    fn test_optimize_packed_curve_pade_warps_syncs_h_div_w_and_vm_eval_parity() {
        let meta = AfarsControlMeta {
            num_controls: 1,
            ..AfarsControlMeta::default()
        };
        let mut wire = Box::new(ControlBusAfarsV5Wire::active_empty());
        wire.hdr.num_targets = 1;
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap();
        wire.target_ids[0] = U16::new(tid.0);
        wire.recompute_tier_target_ends().unwrap();

        let sol = JointHelmertSolution {
            default_theta: vec![0.0],
            default_z_head: [0.0; AFARS_Z_HEAD_DIM],
            sw_rows: Vec::new(),
            curves_1d: vec![JointCurve1DSolved {
                ctrl_idx: 0,
                knots: vec![-1.0, 0.0, 1.0],
                anchor_idx: 1,
                y_theta: vec![vec![-1.0, 0.0, 1.0]],
                y_z: [[0.0; AFARS_MAX_KNOTS]; AFARS_Z_HEAD_DIM],
                importance: vec![2.0],
            }],
        };
        // Dense pure-axis interior samples generated by a steep w=4.0 Mobius-warped taper on [0, 1].
        let probe_u = [0.1_f32, 0.25, 0.4, 0.6, 0.8];
        let shifted: Vec<ShiftedSettingView<'_>> = probe_u
            .into_iter()
            .map(|u0| {
                let mut u_norm = [0.0_f32; 16];
                u_norm[0] = u0;
                let y = f64::from(eval_hermite_segment_warped_f32(
                    [0.0, 1.0],
                    [0.0, 1.0],
                    [0.5, 0.5],
                    4.0,
                    u0,
                ));
                ShiftedSettingView {
                    is_sweep: true,
                    switch_opts: [0; 16],
                    u_norm,
                    effective_weight: 1.0,
                    theta: vec![y],
                    z_head: [0.0; AFARS_Z_HEAD_DIM],
                    z_prec: [1.0; AFARS_Z_HEAD_DIM],
                    diag_prec: vec![4.0],
                    _marker: core::marker::PhantomData,
                }
            })
            .collect();

        pack_joint_helmert_into_wire(&mut wire, &sol, &shifted, &meta, 1).unwrap();
        let ch = wire.curves_1d[0];
        let w_bits = ch.pade_w_fp16[1].get();
        let w_q = fp16_to_f32(w_bits);
        assert!(
            w_q > 1.5,
            "expected non-unit Mobius warp on steep taper segment, got w_q={w_q}"
        );
        let expected_h_div_w = f32_to_fp16((1.0_f64 / f64::from(w_q)) as f32);
        assert_eq!(
            ch.h_div_w_fp16[1].get(),
            expected_h_div_w,
            "h_div_w_fp16 must stay synchronized with pade_w_fp16"
        );
        let tw = wire.terms_1d[0];
        let y0 = fp16_to_f32(tw.y_knots_fp16[1].get());
        let y1 = fp16_to_f32(tw.y_knots_fp16[2].get());
        let s0 = fp16_to_f32(tw.s_knots_fp16[1].get());
        let s1 = fp16_to_f32(tw.s_knots_fp16[2].get());
        for u0 in probe_u {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            let (vm_pt, _) =
                eval_afars_wire_point_f32(&wire, 3, &[0; 16], &u, &[0.0; 8], &[0.0; 4]);
            let ref_pt = eval_hermite_segment_warped_f32([0.0, 1.0], [y0, y1], [s0, s1], w_q, u0);
            assert!(
                (vm_pt[0] - ref_pt).abs() < 2.5e-3,
                "VM eval ({}) drifted from warped Hermite ({ref_pt}) at u={u0}",
                vm_pt[0]
            );
            assert!(vm_pt[0] >= -1.0e-5 && vm_pt[0] <= 1.0 + 1.0e-5);
        }
    }
}
