//! Per-tier `pre_conv` bus assembly and modal (`Kautz` + `Op-T`) target subtraction for
//! Pass-3 nested `VarPro` (`ref[train.pipeline.nested-varpro-schur]`).

use crate::control::stability::MAX_RO_POLE_48K_F64;

use super::super::super::model::SonaModelF64;
use super::super::super::model::cascade::downsample_lane_2x_f64;
use super::super::super::pass2_opt::eval_kautz_bank_stereo_v4_and_adjoint;
use super::super::super::pass2_opt::op_t_quad::has_wet_op_t_output;
use super::super::super::pass2_opt::theta::TIER_QUADS;
use super::TIER_KAUTZ_CAPS;
use super::helpers::{OpTSeriesPlan, eval_highpass_pole};

/// Returns `true` when any `CoreQuad` strictly above tier `ti` (`(TIER_QUADS[ti] * 4)..40`)
/// contributes nonzero `pre_conv_bus` weights (`w_ro[l][0..6] != 0.0`).
#[inline]
pub(in crate::solver::pass3_varpro) fn has_higher_tier_pre_conv(
    model: &SonaModelF64,
    ti: usize,
) -> bool {
    if ti >= 3 {
        return false;
    }
    let start_lane = TIER_QUADS[ti] * 4;
    model.w_ro[start_lane..40]
        .iter()
        .any(|r| r[0..6].iter().any(|&v| v != 0.0))
}

pub(in crate::solver::pass3_varpro) fn build_pre_conv_bus(
    model: &SonaModelF64,
    u_l: &[f64],
    u_r: &[f64],
    cascade_feats: &[[f32; 4]],
    active_quads: usize,
    rho_core: f64,
    is_2x: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n_sub = u_l.len().min(u_r.len());
    let (pc_l, pc_r) = (model.pre_conv_u_gain[0], model.pre_conv_u_gain[1]);
    let (hp_gain_l, hp_gain_r) = (model.pre_conv_hp_gain[0], model.pre_conv_hp_gain[1]);
    let ro_core = if model.ro_pole_48k > 0.0 && model.ro_pole_48k.is_finite() {
        model
            .ro_pole_48k
            .powf(rho_core)
            .clamp(0.0, MAX_RO_POLE_48K_F64)
    } else {
        0.0
    };
    let hp_l = eval_highpass_pole(&u_l[..n_sub], ro_core);
    let hp_r = eval_highpass_pole(&u_r[..n_sub], ro_core);
    let mut pre_l = vec![0.0_f64; n_sub];
    let mut pre_r = vec![0.0_f64; n_sub];
    let active_lanes = (active_quads * 4).min(40);
    for t in 0..n_sub {
        let mut bus_l = pc_l * u_l[t] + hp_gain_l * hp_l[t];
        let mut bus_r = pc_r * u_r[t] + hp_gain_r * hp_r[t];
        for l in 0..active_lanes {
            let r = &model.w_ro[l];
            if r[0] == 0.0
                && r[1] == 0.0
                && r[2] == 0.0
                && r[3] == 0.0
                && r[4] == 0.0
                && r[5] == 0.0
            {
                continue;
            }
            let q = l / 4;
            let k = l % 4;
            let fbase = (q * n_sub + t) * 6;
            let v_eff_l = f64::from(cascade_feats[fbase][k]);
            let v_eff_r = f64::from(cascade_feats[fbase + 1][k]);
            let odd_l = f64::from(cascade_feats[fbase + 2][k]);
            let odd_r = f64::from(cascade_feats[fbase + 3][k]);
            let even_l = f64::from(cascade_feats[fbase + 4][k]);
            let even_r = f64::from(cascade_feats[fbase + 5][k]);
            bus_l += r[0] * odd_l + r[2] * even_l + r[4] * v_eff_l;
            bus_r += r[1] * odd_r + r[3] * even_r + r[5] * v_eff_r;
        }
        pre_l[t] = bus_l;
        pre_r[t] = bus_r;
    }
    if is_2x {
        (
            downsample_lane_2x_f64(&pre_l),
            downsample_lane_2x_f64(&pre_r),
        )
    } else {
        (pre_l, pre_r)
    }
}

pub(super) fn build_tier_pre_conv_buses(
    model: &SonaModelF64,
    core_in_l: &[f64],
    core_in_r: &[f64],
    cascade_feats: &[[f32; 4]],
    rho_core: f64,
    is_2x: bool,
) -> [(Vec<f64>, Vec<f64>); 4] {
    let ultra = build_pre_conv_bus(
        model,
        core_in_l,
        core_in_r,
        cascade_feats,
        10,
        rho_core,
        is_2x,
    );
    let mut buses = [
        (Vec::new(), Vec::new()),
        (Vec::new(), Vec::new()),
        (Vec::new(), Vec::new()),
        ultra,
    ];
    for (ti, slot) in buses[..3].iter_mut().enumerate() {
        if has_higher_tier_pre_conv(model, ti) {
            *slot = build_pre_conv_bus(
                model,
                core_in_l,
                core_in_r,
                cascade_feats,
                TIER_QUADS[ti],
                rho_core,
                is_2x,
            );
        }
    }
    buses
}

pub(super) fn subtract_modal_contributions_per_tier(
    model: &SonaModelF64,
    plan: &mut OpTSeriesPlan,
    tier_pre_l: [&[f64]; 4],
    tier_pre_r: [&[f64]; 4],
    target_l: &[f64],
    target_r: &[f64],
) -> ([Vec<f64>; 4], [Vec<f64>; 4]) {
    let n = tier_pre_l[3]
        .len()
        .min(tier_pre_r[3].len())
        .min(target_l.len())
        .min(target_r.len());
    let active_k = model.active_kautz_pairs.min(model.kautz.len());
    if active_k == 0 {
        let base_l = target_l[..n].to_vec();
        let base_r = target_r[..n].to_vec();
        return (
            core::array::from_fn(|_| base_l.clone()),
            core::array::from_fn(|_| base_r.clone()),
        );
    }

    let mut raw_l = [
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
    ];
    let mut raw_r = [
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
        vec![0.0_f64; n],
    ];
    let mut prev_cap = 0_usize;
    for ti in 0..4 {
        let cur_cap = active_k.min(TIER_KAUTZ_CAPS[ti]);
        let same_pre_as_prev = ti > 0
            && core::ptr::eq(tier_pre_l[ti], tier_pre_l[ti - 1])
            && core::ptr::eq(tier_pre_r[ti], tier_pre_r[ti - 1]);
        if same_pre_as_prev {
            let (lo_l, hi_l) = raw_l.split_at_mut(ti);
            hi_l[0].copy_from_slice(&lo_l[ti - 1]);
            let (lo_r, hi_r) = raw_r.split_at_mut(ti);
            hi_r[0].copy_from_slice(&lo_r[ti - 1]);
            if cur_cap > prev_cap {
                let (dl, dr, _) = eval_kautz_bank_stereo_v4_and_adjoint(
                    &tier_pre_l[ti][..n],
                    &tier_pre_r[ti][..n],
                    &model.kautz[prev_cap..cur_cap],
                    model.sample_rate_hz,
                    None,
                    None,
                );
                for t in 0..n {
                    raw_l[ti][t] += dl[t];
                    raw_r[ti][t] += dr[t];
                }
                prev_cap = cur_cap;
            }
        } else {
            if cur_cap > 0 {
                let (dl, dr, _) = eval_kautz_bank_stereo_v4_and_adjoint(
                    &tier_pre_l[ti][..n],
                    &tier_pre_r[ti][..n],
                    &model.kautz[..cur_cap],
                    model.sample_rate_hz,
                    None,
                    None,
                );
                raw_l[ti].copy_from_slice(&dl);
                raw_r[ti].copy_from_slice(&dr);
            }
            prev_cap = cur_cap;
        }
    }

    let mut adj_l: [Vec<f64>; 4] = core::array::from_fn(|_| target_l[..n].to_vec());
    let mut adj_r: [Vec<f64>; 4] = core::array::from_fn(|_| target_r[..n].to_vec());
    let caps = TIER_KAUTZ_CAPS.map(|c| active_k.min(c));
    let mut last_eff: Option<(Vec<f64>, Vec<f64>)> = None;
    for ti in 0..4 {
        let active_opt = ti + 1;
        let same_pre_as_prev = ti > 0
            && core::ptr::eq(tier_pre_l[ti], tier_pre_l[ti - 1])
            && core::ptr::eq(tier_pre_r[ti], tier_pre_r[ti - 1]);
        if !same_pre_as_prev || caps[ti] != caps[ti - 1] {
            last_eff = Some(plan.eval_stereo_bank(&raw_l[ti], &raw_r[ti], active_opt));
        } else if has_wet_op_t_output(&model.transport_quads[ti])
            && let Some((ref mut eff_l, ref mut eff_r)) = last_eff
        {
            plan.add_stereo_quad_wet(ti, &raw_l[ti], &raw_r[ti], eff_l, eff_r);
        }
        if let Some((ref eff_l, ref eff_r)) = last_eff {
            for t in 0..n {
                adj_l[ti][t] -= eff_l[t];
                adj_r[ti][t] -= eff_r[t];
            }
        }
    }
    (adj_l, adj_r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_per_tier_pre_conv_bus_and_kautz_subtraction_isolates_upper_lanes() {
        let n = 128_usize;
        let mut model = SonaModelF64::new(48_000.0);
        model.pre_conv_u_gain = [1.0, 1.0];
        model.active_kautz_pairs = 4;
        model.kautz[0].r_low = 0.85;
        model.kautz[0].theta = 0.35;
        model.kautz[0].b_gamma = (1.0 - 0.85 * 0.85_f64).sqrt();
        model.kautz[0].c_re_l = 0.5;
        model.kautz[0].c_re_r = 0.5;
        // Enable pre_conv weights on Full (lane 16 = Q4) while leaving Pro/Ultra (lanes 24..40) zero.
        model.w_ro[16][0] = 0.4;
        model.w_ro[16][1] = 0.4;
        assert!(has_higher_tier_pre_conv(&model, 0));
        assert!(!has_higher_tier_pre_conv(&model, 1));
        assert!(!has_higher_tier_pre_conv(&model, 2));
        assert!(!has_higher_tier_pre_conv(&model, 3));

        let u_l: Vec<f64> = (0..n).map(|t| (0.1 * (t as f64)).sin()).collect();
        let u_r = u_l.clone();
        let mut cas_feats = vec![[0.0_f32; 4]; 10 * n * 6];
        for t in 0..n {
            // Quad 4, odd_l (+2) and odd_r (+3), lane k = 0.
            cas_feats[(4 * n + t) * 6 + 2][0] = 0.25;
            cas_feats[(4 * n + t) * 6 + 3][0] = 0.25;
        }
        let buses = build_tier_pre_conv_buses(&model, &u_l, &u_r, &cas_feats, 1.0, false);
        assert_eq!(buses[0].0.len(), n);
        assert!(buses[1].0.is_empty());
        assert!(buses[2].0.is_empty());
        assert_eq!(buses[3].0.len(), n);
        // Lite (4 quads) excludes lane 16; Full..Ultra (6..10 quads) include +0.4 * 0.25 = +0.10.
        for t in 0..n {
            assert!((buses[0].0[t] - u_l[t]).abs() < 1.0e-12);
            assert!((buses[3].0[t] - (u_l[t] + 0.1)).abs() < 1.0e-12);
        }

        let mut plan = OpTSeriesPlan::new(&model, n);
        let tgt = vec![0.0_f64; n];
        let tier_l = [
            buses[0].0.as_slice(),
            buses[3].0.as_slice(),
            buses[3].0.as_slice(),
            buses[3].0.as_slice(),
        ];
        let tier_r = [
            buses[0].1.as_slice(),
            buses[3].1.as_slice(),
            buses[3].1.as_slice(),
            buses[3].1.as_slice(),
        ];
        let (adj_l, _) =
            subtract_modal_contributions_per_tier(&model, &mut plan, tier_l, tier_r, &tgt, &tgt);
        // Lite's Kautz subtraction must differ from Full/Ultra because Q4 changed pre_conv_bus.
        let diff: f64 = adj_l[0]
            .iter()
            .zip(&adj_l[3])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff > 0.05,
            "expected distinct Kautz subtraction, got {diff}"
        );
    }
}
