//! Dynamic L1 excursion bounds and static-corner target evaluation across all `67` `GRA`
//! rows and `12` dynamic channels (`ref[train.audit.phase3.clamp-dynamic]`).

use dnam_kernels::fp16_to_f32;
use dnam_vm::Tier;
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::gra::{GRA_MAX_D, GraWeights, TRUST_RAD_MAX, TRUST_RAD_MIN};
use dnam_vm::control::{ControlBus, GRA_OUT_DELTA_DIM, STAGE_TARGET_SLOTS};
use dnam_vm::math::DefaultMathBackend;

use crate::error::TrainError;

#[inline]
fn decode_skew_abs_fp16(raw_bits: u16) -> f64 {
    let v = fp16_to_f32(raw_bits);
    if v.is_finite() {
        f64::from(v.clamp(-1.0, 1.0)).abs()
    } else {
        0.0
    }
}

#[inline]
fn blockwise_cauchy_schwarz_norm_f64(row: &[f32], d: usize) -> f64 {
    let mut sum = 0.0_f64;
    let blocks = d / 4;
    for b in 0..blocks {
        let base = b * 4;
        let mut sq = 0.0_f64;
        for k in 0..4 {
            let w = f64::from(row[base + k]);
            if !w.is_finite() {
                return f64::INFINITY;
            }
            sq += w * w;
        }
        sum += sq.sqrt();
    }
    let rem_start = blocks * 4;
    if rem_start < d {
        let mut sq = 0.0_f64;
        for &elem in &row[rem_start..d] {
            let w = f64::from(elem);
            if !w.is_finite() {
                return f64::INFINITY;
            }
            sq += w * w;
        }
        sum += sq.sqrt();
    }
    sum
}

/// Computes exact worst-case dynamic L1 excursion bounds across all `67` `GRA` output rows for
/// a decoded `GraWeights` block, matching `eval_gra_static_stages` 4-D blockwise `h1` trust clipping
/// and `audit_gra_bibo_hull_12ch_f32` (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn compute_gra_weights_excursion_bounds_67<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    w: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    m_lfo_01: &[f64; 4],
) -> [f64; GRA_OUT_DELTA_DIM] {
    if !w.trust_radius.is_finite() {
        return [f64::INFINITY; GRA_OUT_DELTA_DIM];
    }
    let r_trust = f64::from(w.trust_radius.clamp(TRUST_RAD_MIN, TRUST_RAD_MAX));
    let d = w.profile.dims().0.min(D_CAP).min(GRA_MAX_D);

    let mut chan_bnd = [0.0_f64; 8];
    for i in 0..4 {
        let q2_gain = if w.dyn_gate.w_lfo_base[i].is_finite() {
            let cs = blockwise_cauchy_schwarz_norm_f64(&w.dyn_gate.w_knob_lfo[i], d);
            if cs.is_finite() {
                f64::from(w.dyn_gate.w_lfo_base[i]).abs() + r_trust * cs
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        chan_bnd[i] = if q2_gain.is_finite() && m_lfo_01[i].is_finite() {
            q2_gain * m_lfo_01[i]
        } else {
            f64::INFINITY
        };

        let q3_gain = if w.dyn_gate.w_env_base[i].is_finite() {
            let cs = blockwise_cauchy_schwarz_norm_f64(&w.dyn_gate.w_knob_env[i], d);
            if cs.is_finite() {
                f64::from(w.dyn_gate.w_env_base[i]).abs() + r_trust * cs
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        let q3_pade = if w.dyn_gate.env_pade_den[i].is_finite() {
            1.0 / (1.0 + f64::from(w.dyn_gate.env_pade_den[i]).max(0.0))
        } else {
            f64::INFINITY
        };
        chan_bnd[4 + i] = if q3_gain.is_finite() && q3_pade.is_finite() {
            q3_gain * q3_pade
        } else {
            f64::INFINITY
        };
    }

    let mut chan_ext = [0.0_f64; 4];
    if w.dyn_gate.quad_lfo_active {
        let beta2 = if w.dyn_gate.lfo_skew_ext[0].is_finite() {
            f64::from(w.dyn_gate.lfo_skew_ext[0].clamp(-1.0, 1.0)).abs()
        } else {
            0.0
        };
        let beta3 = if w.dyn_gate.lfo_skew_ext[1].is_finite() {
            f64::from(w.dyn_gate.lfo_skew_ext[1].clamp(-1.0, 1.0)).abs()
        } else {
            0.0
        };
        let m_max_ext = [1.0 + beta2, 1.0, 1.0 + beta3, 1.0];
        for i in 0..4 {
            let q2_ext_gain = if w.dyn_gate.w_lfo_base_ext[i].is_finite() {
                let cs = blockwise_cauchy_schwarz_norm_f64(&w.dyn_gate.w_knob_lfo_ext[i], d);
                if cs.is_finite() {
                    f64::from(w.dyn_gate.w_lfo_base_ext[i]).abs() + r_trust * cs
                } else {
                    f64::INFINITY
                }
            } else {
                f64::INFINITY
            };
            chan_ext[i] = if q2_ext_gain.is_finite() {
                q2_ext_gain * m_max_ext[i]
            } else {
                f64::INFINITY
            };
        }
    }

    let mut delta = [0.0_f64; GRA_OUT_DELTA_DIM];
    for (r, d_out) in delta.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (j, &cb) in chan_bnd.iter().enumerate() {
            let w_val = f64::from(w.dyn_gate.dyn_to_out[r][j]);
            if !w_val.is_finite() || (!cb.is_finite() && w_val != 0.0) {
                sum = f64::INFINITY;
                break;
            }
            if w_val != 0.0 {
                sum += w_val.abs() * cb;
            }
        }
        if sum.is_finite() && w.dyn_gate.quad_lfo_active {
            for (j, &ce) in chan_ext.iter().enumerate() {
                let w_val = f64::from(w.dyn_gate.dyn_to_out_lfo_ext[r][j]);
                if !w_val.is_finite() || (!ce.is_finite() && w_val != 0.0) {
                    sum = f64::INFINITY;
                    break;
                }
                if w_val != 0.0 {
                    sum += w_val.abs() * ce;
                }
            }
        }
        *d_out = if sum.is_finite() { sum } else { f64::INFINITY };
    }
    delta
}

/// Computes the per-slot worst-case dynamic L1 excursion `delta_r` across all `67` `GRA`
/// output rows (`stage_targets[0..32]`, `slot31_r`, `z_stage[0..8]`, `z_head[4..8]`, `g_edge[0..6]`,
/// `op_t_q[0..16]`) for a specific [`Tier`] (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn compute_dynamic_excursion_bounds_67_for_tier(
    view: &DnamBinView<'_>,
    tier: Tier,
) -> [f64; GRA_OUT_DELTA_DIM] {
    let beta0 = decode_skew_abs_fp16(view.arena0.control_bus_lite.lfo_skew_fp16[0].get());
    let beta1 = decode_skew_abs_fp16(view.arena0.control_bus_lite.lfo_skew_fp16[1].get());
    let m_lfo_01 = [1.0 + beta0, 1.0, 1.0 + beta1, 1.0];
    let m_max = [1.0 + beta0, 1.0, 1.0 + beta1, 1.0, 1.0, 1.0, 1.0, 1.0];

    let mut gra_base =
        dnam_vm::control::gra::GraBaseWeights::zeros(dnam_vm::control::gra::GraTierProfile::Lite);
    let mut gra_ultra =
        dnam_vm::control::gra::GraUltraWeights::zeros(dnam_vm::control::gra::GraTierProfile::Ultra);
    let mut has_ultra = false;
    let gra_ok = dnam_vm::control::bus::load::wire_gra::decode_gra_weights(
        &view.arena0.control_bus_lite,
        view.arena3.map(|a3| &a3.control_bus_ultra_delta),
        view.cp1_overflow,
        &mut gra_base,
        &mut gra_ultra,
        &mut has_ultra,
    )
    .is_ok();
    if !gra_ok {
        return [f64::INFINITY; GRA_OUT_DELTA_DIM];
    }

    if matches!(tier, Tier::Ultra) && has_ultra && gra_ultra.active {
        compute_gra_weights_excursion_bounds_67(&gra_ultra, &m_lfo_01)
    } else if gra_base.active {
        compute_gra_weights_excursion_bounds_67(&gra_base, &m_lfo_01)
    } else {
        let mut delta = [0.0_f64; GRA_OUT_DELTA_DIM];
        for (r, d) in delta.iter_mut().enumerate().take(16) {
            let row = &view.arena0.control_bus_lite.w_ctrl[r];
            let mut sum = 0.0_f64;
            for j in 0..8 {
                let w = f64::from(row[8 + j].get());
                if !w.is_finite() {
                    sum = f64::INFINITY;
                    break;
                }
                sum += w.abs() * m_max[j];
            }
            *d = sum;
        }
        delta
    }
}

/// Computes the per-slot worst-case dynamic L1 excursion `delta_r` over slots `0..32` for a
/// specific [`Tier`] (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn compute_dynamic_excursion_bounds_32_for_tier(
    view: &DnamBinView<'_>,
    tier: Tier,
) -> [f64; STAGE_TARGET_SLOTS] {
    let full = compute_dynamic_excursion_bounds_67_for_tier(view, tier);
    let mut delta = [0.0_f64; STAGE_TARGET_SLOTS];
    delta.copy_from_slice(&full[..STAGE_TARGET_SLOTS]);
    delta
}

/// Computes the per-slot worst-case dynamic L1 excursion `delta_r` across all `67` `GRA`
/// output rows (`stage_targets[0..32]`, `slot31_r`, `z_stage[0..8]`, `z_head[4..8]`, `g_edge[0..6]`,
/// `op_t_q[0..16]`) over all retained tiers (`Lite` and `Ultra` when present)
/// (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn compute_dynamic_excursion_bounds_67(view: &DnamBinView<'_>) -> [f64; GRA_OUT_DELTA_DIM] {
    let mut delta = compute_dynamic_excursion_bounds_67_for_tier(view, Tier::Lite);
    if matches!(view.retained_tier, Tier::Ultra) {
        let ultra = compute_dynamic_excursion_bounds_67_for_tier(view, Tier::Ultra);
        for (d, &u) in delta.iter_mut().zip(ultra.iter()) {
            if !d.is_finite() || !u.is_finite() {
                *d = f64::INFINITY;
            } else {
                *d = (*d).max(u);
            }
        }
    }
    delta
}

/// Computes the per-slot worst-case dynamic L1 excursion `delta_r` over slots `0..32` across
/// retained tiers (`Lite` and `Ultra` when present) (`ref[train.audit.phase3.clamp-dynamic]`).
#[must_use]
pub fn compute_dynamic_excursion_bounds_32(view: &DnamBinView<'_>) -> [f64; STAGE_TARGET_SLOTS] {
    let full = compute_dynamic_excursion_bounds_67(view);
    let mut delta = [0.0_f64; STAGE_TARGET_SLOTS];
    delta.copy_from_slice(&full[..STAGE_TARGET_SLOTS]);
    delta
}

#[inline]
fn eval_row_static(
    w_row: &[f32; 16],
    w_ultra_row: Option<&[f32; 4]>,
    q0: &[f32; 4],
    q1: &[f32; 4],
    qu: Option<&[f32; 4]>,
) -> f64 {
    let mut v = [0.0_f32; 4];
    for lane in 0..4 {
        let s0 = w_row[lane] * q0[lane];
        let s1 = w_row[4 + lane] * q1[lane];
        let su = match (w_ultra_row, qu) {
            (Some(wu), Some(u)) => wu[lane] * u[lane],
            _ => 0.0_f32,
        };
        v[lane] = (s0 + s1) + su;
    }
    f64::from((v[0] + v[1]) + (v[2] + v[3]))
}

/// Evaluates purely static `ControlBus(u)` dispatch targets (`q2 = q3 = ou = 0`, zero resting LFO
/// leakage) across all `67` `GRA` output rows and static 8-D stage sensitivity vector (`static_z_stage`)
/// (`ref[train.audit.phase3.clamp-dynamic]`).
pub fn eval_static_control_bus_targets_67(
    bus: &mut ControlBus<'_, DefaultMathBackend>,
    updates: &[(usize, f32)],
) -> Result<([f64; GRA_OUT_DELTA_DIM], [f32; 8]), TrainError> {
    bus.set_controls_batch(updates)?;
    bus.is_dirty = true;
    bus.clamp_and_eval_static_if_dirty();

    let q0 = bus.z_head;
    let q1 = bus.ctrl_basis_4;
    let is_ultra = matches!(bus.tier, Tier::Ultra);
    let qu = if is_ultra {
        bus.z_stage_ultra
    } else {
        [0.0_f32; 4]
    };
    let static_z_stage = [q1[0], q1[1], q1[2], q1[3], qu[0], qu[1], qu[2], qu[3]];

    let mut targets = [0.0_f64; GRA_OUT_DELTA_DIM];
    let use_gra = (is_ultra && bus.gra_has_ultra && bus.gra_ultra.active) || bus.gra_base.active;
    if use_gra && bus.gra_cache.valid {
        for (slot, dst) in targets.iter_mut().enumerate() {
            *dst = f64::from(bus.gra_cache.static_flat[slot]);
        }
    } else {
        for (r, slot_out) in targets.iter_mut().enumerate().take(16) {
            let wu = is_ultra.then_some(&bus.w_ctrl_ultra[r]);
            *slot_out = eval_row_static(&bus.w_ctrl[r], wu, &q0, &q1, is_ultra.then_some(&qu));
        }
        targets[31] = 0.0;
    }
    Ok((targets, static_z_stage))
}

/// Evaluates purely static `ControlBus(u)` dispatch targets (`q2 = q3 = ou = 0`, zero resting LFO
/// leakage) and static 8-D stage sensitivity vector (`static_z_stage`) on `bus` (`ref[train.audit.phase3.clamp-dynamic]`).
pub fn eval_static_control_bus_targets(
    bus: &mut ControlBus<'_, DefaultMathBackend>,
    updates: &[(usize, f32)],
) -> Result<([f64; STAGE_TARGET_SLOTS], [f32; 8]), TrainError> {
    let (full, static_z_stage) = eval_static_control_bus_targets_67(bus, updates)?;
    let mut targets = [0.0_f64; STAGE_TARGET_SLOTS];
    targets.copy_from_slice(&full[..STAGE_TARGET_SLOTS]);
    let is_ultra = matches!(bus.tier, Tier::Ultra);
    let use_gra = (is_ultra && bus.gra_has_ultra && bus.gra_ultra.active) || bus.gra_base.active;
    if !use_gra {
        targets[31] = 0.0;
    }
    Ok((targets, static_z_stage))
}

#[inline]
pub(super) fn has_active_gra_for_tier(view: &DnamBinView<'_>, tier: Tier) -> bool {
    let mut gra_base =
        dnam_vm::control::gra::GraBaseWeights::zeros(dnam_vm::control::gra::GraTierProfile::Lite);
    let mut gra_ultra =
        dnam_vm::control::gra::GraUltraWeights::zeros(dnam_vm::control::gra::GraTierProfile::Ultra);
    let mut has_ultra = false;
    if dnam_vm::control::bus::load::wire_gra::decode_gra_weights(
        &view.arena0.control_bus_lite,
        view.arena3.map(|a3| &a3.control_bus_ultra_delta),
        view.cp1_overflow,
        &mut gra_base,
        &mut gra_ultra,
        &mut has_ultra,
    )
    .is_err()
    {
        return false;
    }
    (matches!(tier, Tier::Ultra) && has_ultra && gra_ultra.active) || gra_base.active
}

#[cfg(test)]
mod tests {
    use dnam_vm::Tier;
    use dnam_vm::bin::DnamBinView;
    use dnam_vm::control::bus::load::wire_gra::encode_overflow_gra_stream_into;
    use dnam_vm::control::{GraBaseWeights, GraTierProfile, GraUltraWeights, STAGE_TARGET_SLOTS};

    use super::*;
    use crate::control::clamp::dynamic::{
        DynamicCornerViolation, check_corner_dynamic_stability_67,
    };
    use crate::solver::model::SonaModelF64;
    use crate::solver::pass5_emit::{Pass5EmitConfig, encode_model_to_dnam_bin};

    fn build_clean_ultra_dnam_bin() -> Vec<u8> {
        let mut model = SonaModelF64::new(48_000.0);
        model.ro_pole_48k = 0.99;
        for tq in &mut model.transport_quads {
            tq.delay_samples = [32.0; 4];
            tq.g_loop = 0.5;
            tq.damp_pole = 0.25;
            tq.allpass_g = [0.25; 4];
            tq.window_depth = 0.5;
            tq.freeze_mix = 0.0;
        }
        encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .expect("clean Ultra model encodes")
    }

    #[test]
    fn test_gra_blockwise_cauchy_schwarz_and_env_pade_bounds() {
        let bytes = build_clean_ultra_dnam_bin();
        let v0 = DnamBinView::parse(&bytes).unwrap();
        let a0 = *v0.arena0;

        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.xi_dim = 1;
        gra.trust_radius = 2.5;
        // w_lfo_base = 0 -> bound comes solely from r_trust * blockwise_cs(w_knob_lfo).
        gra.dyn_gate.w_knob_lfo[0][0] = 3.0;
        gra.dyn_gate.dyn_to_out[13][0] = 0.3;
        // Multi-block norm: block 0 = 0.6, block 1 = 0.8 => blockwise sum = 1.4 != sqrt(0.36+0.64)=1.0.
        gra.dyn_gate.w_knob_lfo[1][0] = 0.6;
        gra.dyn_gate.w_knob_lfo[1][4] = 0.8;
        gra.dyn_gate.dyn_to_out[14][1] = 0.5;
        // Env channel 0 (slot 4) with env_pade_den = 1.0 => (0.2 + 2.5 * 0.4) * (1 / 2) * 0.8 = 0.48.
        gra.dyn_gate.w_env_base[0] = 0.2;
        gra.dyn_gate.w_knob_env[0][0] = 0.4;
        gra.dyn_gate.env_pade_den[0] = 1.0;
        gra.dyn_gate.dyn_to_out[46][4] = 0.8;

        let mut overflow = vec![0_u8; 8192];
        let ov_len = encode_overflow_gra_stream_into(Some(&gra), None, &mut overflow).unwrap();
        let mut view = DnamBinView::parse(&bytes).unwrap();
        view.arena0 = &a0;
        view.cp1_overflow = &overflow[..ov_len];

        let delta_67 = compute_dynamic_excursion_bounds_67_for_tier(&view, Tier::Lite);
        assert!(
            (delta_67[13] - 2.25).abs() < 1.0e-3,
            "delta_67[13]={}",
            delta_67[13]
        );
        assert!(
            (delta_67[14] - 1.75).abs() < 1.0e-3,
            "delta_67[14]={}",
            delta_67[14]
        );
        assert!(
            (delta_67[46] - 0.48).abs() < 1.0e-3,
            "delta_67[46]={}",
            delta_67[46]
        );

        let static_67 = [0.0_f64; GRA_OUT_DELTA_DIM];
        let static_z = [0.0_f32; 8];
        let rep = check_corner_dynamic_stability_67(
            &view,
            Tier::Lite,
            &static_67,
            &static_z,
            &delta_67,
            true,
        );
        assert!(!rep.passed);
        assert!(
            rep.violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::TransportLoopGain { .. })),
            "expected TransportLoopGain, got {:?}",
            rep.violations
        );
    }

    #[test]
    fn test_dual_gra_lite_base_exceeds_safe_while_ultra_is_small() {
        let bytes = build_clean_ultra_dnam_bin();
        let v0 = DnamBinView::parse(&bytes).unwrap();
        let a0 = *v0.arena0;

        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra_base.active = true;
        gra_base.xi_dim = 1;
        gra_base.dyn_gate.w_lfo_base[0] = 1.0;
        gra_base.dyn_gate.dyn_to_out[13][0] = 0.8;

        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        gra_ultra.active = true;
        gra_ultra.xi_dim = 1;
        gra_ultra.dyn_gate.w_lfo_base[0] = 1.0;
        gra_ultra.dyn_gate.dyn_to_out[13][0] = 0.1;

        let mut overflow = vec![0_u8; 16_384];
        let ov_len =
            encode_overflow_gra_stream_into(Some(&gra_base), Some(&gra_ultra), &mut overflow)
                .unwrap();
        let mut view = DnamBinView::parse(&bytes).unwrap();
        view.arena0 = &a0;
        view.cp1_overflow = &overflow[..ov_len];

        let d_lite = compute_dynamic_excursion_bounds_67_for_tier(&view, Tier::Lite);
        let d_ultra = compute_dynamic_excursion_bounds_67_for_tier(&view, Tier::Ultra);
        let d_max = compute_dynamic_excursion_bounds_67(&view);
        assert!((d_lite[13] - 0.8).abs() < 1.0e-3, "d_lite={}", d_lite[13]);
        assert!(
            (d_ultra[13] - 0.1).abs() < 1.0e-3,
            "d_ultra={}",
            d_ultra[13]
        );
        assert!((d_max[13] - 0.8).abs() < 1.0e-3, "d_max={}", d_max[13]);

        let d32_lite = compute_dynamic_excursion_bounds_32_for_tier(&view, Tier::Lite);
        assert_eq!(d32_lite[13], d_lite[13]);

        let static_67 = [0.0_f64; GRA_OUT_DELTA_DIM];
        let static_z = [0.0_f32; 8];
        let rep_lite = check_corner_dynamic_stability_67(
            &view,
            Tier::Lite,
            &static_67,
            &static_z,
            &d_lite,
            true,
        );
        assert!(
            rep_lite
                .violations
                .iter()
                .any(|v| matches!(v, DynamicCornerViolation::TransportLoopGain { .. })),
            "expected Lite TransportLoopGain, got {:?}",
            rep_lite.violations
        );
        let rep_ultra = check_corner_dynamic_stability_67(
            &view,
            Tier::Ultra,
            &static_67,
            &static_z,
            &d_ultra,
            true,
        );
        assert!(
            rep_ultra.passed,
            "expected Ultra pass, got {:?}",
            rep_ultra.violations
        );
        let _ = STAGE_TARGET_SLOTS;
    }
}
