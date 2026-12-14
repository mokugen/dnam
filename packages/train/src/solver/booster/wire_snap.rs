//! Exact wire-snapping (`fp16` RNE / `f32` matching `wire.rs` bit-for-bit) and zero-delta
//! additive tier initialization guaranteeing `0.000000 dB` step-0 identity and `0` lower-tier
//! `Arena 0..t-1` byte mutations (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.joint-qat-monotone-and-stat]`).

use dnam_vm::Tier;

use crate::error::TrainError;
use crate::solver::model::{
    LModalBiquadF64, SonaV5ModelF64, SparseErTapF64, decode_dnam_bin_to_v5_model,
    encode_v5_model_to_dnam_bin,
};

/// Returns the inclusive-exclusive range of newly unlocked strip indices for `tier`:
/// `Lite => 0..1`, `Full => 1..2`, `Pro => 2..4`, `Ultra => 4..8`.
#[inline]
#[must_use]
pub const fn tier_new_strip_range(tier: Tier) -> core::ops::Range<usize> {
    match tier {
        Tier::Lite => 0..1,
        Tier::Full => 1..2,
        Tier::Pro => 2..4,
        Tier::Ultra => 4..8,
    }
}

/// Returns the newly unlocked `T_dense` tap range for `tier` (`0..32`, `32..48`, `48..96`, `96..128`),
/// matching `Arena0..3` wire layout in `solver/model/wire.rs` bit-for-bit.
#[inline]
#[must_use]
pub const fn tier_new_t_dense_range(tier: Tier) -> core::ops::Range<usize> {
    match tier {
        Tier::Lite => 0..32,
        Tier::Full => 32..48,
        Tier::Pro => 48..96,
        Tier::Ultra => 96..128,
    }
}

/// Returns the newly unlocked `L_modal` biquad range for `tier` (`0..8`, `8..16`, `16..24`, `24..32`).
#[inline]
#[must_use]
pub const fn tier_new_l_modal_range(tier: Tier) -> core::ops::Range<usize> {
    match tier {
        Tier::Lite => 0..8,
        Tier::Full => 8..16,
        Tier::Pro => 16..24,
        Tier::Ultra => 24..32,
    }
}

/// Returns the newly unlocked `T_sparse_ER` tap range for `tier` (`0..8`, `8..16`, `16..24`, `24..32`).
#[inline]
#[must_use]
pub const fn tier_new_er_range(tier: Tier) -> core::ops::Range<usize> {
    match tier {
        Tier::Lite => 0..8,
        Tier::Full => 8..16,
        Tier::Pro => 16..24,
        Tier::Ultra => 24..32,
    }
}

/// Configures `strip` as a pure linear unity pass-through (`s_core = u_1x[n - PDC]` through `L_2`'s
/// exact `y_lp + k * y_bp + y_hp == u` identity across all 4 log-spaced lanes, scaled by `gain_lr`),
/// keeping non-degenerate SVF center frequencies (`[220, 720, 2100, 5600] Hz`) so downstream
/// parametric `GRA(u)` modulation has full 4-band leverage (`ADR-0030`).
pub fn set_strip_unity_passthrough_with_gain(
    strip: &mut crate::solver::model::SonaV5StripF64,
    gain_lr: [f64; 2],
) {
    *strip = crate::solver::model::SonaV5StripF64::identity();
    strip.w_in_mid = [1.0, 1.0, 1.0, 1.0];
    strip.w_in_side = [1.0, 1.0, 1.0, 1.0];
    let log2_fcs = [
        220.0_f64.log2(),
        720.0_f64.log2(),
        2_100.0_f64.log2(),
        5_600.0_f64.log2(),
    ];
    for stage in &mut strip.stages_l {
        stage.log2_fc_hz = log2_fcs;
    }
    strip.w_ro_lr = [[0.0; 24]; 2];
    for ch in 0..2 {
        let g_lane = 0.25 * gain_lr[ch].clamp(-64.0, 64.0);
        for l in 0..4 {
            let k = strip.stages_l[2].k[l];
            strip.w_ro_lr[ch][l] = g_lane;
            strip.w_ro_lr[ch][4 + l] = g_lane * k;
            strip.w_ro_lr[ch][8 + l] = g_lane;
        }
    }
}

/// Configures `strip` as a pure linear unity pass-through (`gain_lr = [1.0, 1.0]`).
pub fn set_strip_unity_passthrough(strip: &mut crate::solver::model::SonaV5StripF64) {
    set_strip_unity_passthrough_with_gain(strip, [1.0, 1.0]);
}

/// Sets every additive parameter newly unlocked at `tier` (`Full`, `Pro`, or `Ultra`) to exact
/// zero (`W_ro,t = 0`, `t_dense[delta] = 0`, `l_modal[delta] weights = 0`, `t_sparse_er[delta] = 0`)
/// so step 0 reproduces `tier - 1` bit-identically (`0.000000 dB`, `0-ULP` parity).
pub fn zero_init_additive_tier(model: &mut SonaV5ModelF64, tier: Tier) {
    if tier == Tier::Lite {
        return;
    }
    for s in tier_new_strip_range(tier) {
        model.strips[s].w_ro_lr = [[0.0; 24]; 2];
    }
    for k in tier_new_t_dense_range(tier) {
        model.t_dense_l[k] = 0.0;
        model.t_dense_r[k] = 0.0;
    }
    for m in tier_new_l_modal_range(tier) {
        model.l_modal[m] = LModalBiquadF64::default();
    }
    for r in tier_new_er_range(tier) {
        model.t_sparse_er[r] = SparseErTapF64::default();
    }
}

/// Snaps ONLY the parameters owned by `tier` (`Arena t`) to exact `.dnam-bin` v5.0 wire precision
/// (`fp16` RNE on wire-`fp16` fields, `f32` on wire-`f32` fields) via canonical encode/decode,
/// leaving lower-tier arenas (`Arena 0..t-1`) strictly untouched (`0` mutated bytes).
pub fn snap_tier_to_exact_wire(model: &mut SonaV5ModelF64, tier: Tier) -> Result<(), TrainError> {
    let mut tmp = model.clone();
    tmp.clamp_stability_bounds();
    let bin = encode_v5_model_to_dnam_bin(&tmp, Tier::Ultra)?;
    let snapped = decode_dnam_bin_to_v5_model(&bin)?;

    for s in tier_new_strip_range(tier) {
        model.strips[s] = snapped.strips[s];
    }
    for k in tier_new_t_dense_range(tier) {
        model.t_dense_l[k] = snapped.t_dense_l[k];
        model.t_dense_r[k] = snapped.t_dense_r[k];
    }
    for m in tier_new_l_modal_range(tier) {
        model.l_modal[m] = snapped.l_modal[m];
    }
    for r in tier_new_er_range(tier) {
        model.t_sparse_er[r] = snapped.t_sparse_er[r];
    }
    if tier == Tier::Lite {
        model.g_di_lr = snapped.g_di_lr;
        model.tier_gain_trim[0] = snapped.tier_gain_trim[0];
    } else {
        model.tier_gain_trim[tier.index()] = snapped.tier_gain_trim[tier.index()];
    }
    Ok(())
}

/// Copies all lower-tier fields (`Arena 0..t-1`) from `locked_base` into `candidate` to enforce
/// zero lower-tier mutation structurally before any evaluation or export.
pub fn enforce_lower_tier_lock(
    candidate: &mut SonaV5ModelF64,
    locked_base: &SonaV5ModelF64,
    tier: Tier,
) {
    let t_idx = tier.index();
    if t_idx == 0 {
        return;
    }
    candidate.g_di_lr = locked_base.g_di_lr;
    for prev_t in [Tier::Lite, Tier::Full, Tier::Pro].into_iter().take(t_idx) {
        for s in tier_new_strip_range(prev_t) {
            candidate.strips[s] = locked_base.strips[s];
        }
        for k in tier_new_t_dense_range(prev_t) {
            candidate.t_dense_l[k] = locked_base.t_dense_l[k];
            candidate.t_dense_r[k] = locked_base.t_dense_r[k];
        }
        for m in tier_new_l_modal_range(prev_t) {
            candidate.l_modal[m] = locked_base.l_modal[m];
        }
        for r in tier_new_er_range(prev_t) {
            candidate.t_sparse_er[r] = locked_base.t_sparse_er[r];
        }
        candidate.tier_gain_trim[prev_t.index()] = locked_base.tier_gain_trim[prev_t.index()];
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};

    use super::*;

    #[test]
    fn test_zero_init_additive_tier_guarantees_step0_0ulp_parity() {
        let sr = 48_000.0;
        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.strips[0].w_in_mid = [0.7, 0.5, 0.3, 0.2];
        model.strips[0].stages_m[0].cols = [
            [0.80, 0.60, 0.0, 0.0],
            [-0.60, 0.80, 0.0, 0.0],
            [0.0, 0.0, 0.96, 0.28],
            [0.0, 0.0, -0.28, 0.96],
        ];
        model.strips[0].stages_s[0].drive = [1.5; 4];
        model.strips[0].w_ro_lr[0][12] = 0.6;
        model.strips[0].w_ro_lr[1][12] = 0.55;
        snap_tier_to_exact_wire(&mut model, Tier::Lite).unwrap();

        let in_l: Vec<f64> = (0..256)
            .map(|i| 0.4 * (TAU * 310.0 * (i as f64) / sr).sin())
            .collect();
        let in_r: Vec<f64> = (0..256)
            .map(|i| 0.35 * (TAU * 430.0 * (i as f64) / sr).cos())
            .collect();

        let cfg_lite = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let y_lite = eval_v5_model_forward(&model, &in_l, &in_r, &cfg_lite).unwrap();

        // Populate Strip 1 with non-trivial nonlinear drive, then zero-init its additive delta.
        model.strips[1].w_in_mid = [0.8, -0.5, 0.4, 0.3];
        model.strips[1].stages_s[0].drive = [2.5; 4];
        zero_init_additive_tier(&mut model, Tier::Full);
        snap_tier_to_exact_wire(&mut model, Tier::Full).unwrap();
        let cfg_full = SonaV5EvalConfig {
            tier: Tier::Full,
            ..cfg_lite
        };
        let y_full_step0 = eval_v5_model_forward(&model, &in_l, &in_r, &cfg_full).unwrap();
        assert_eq!(y_full_step0.out_l, y_lite.out_l);
        assert_eq!(y_full_step0.out_r, y_lite.out_r);
    }
}
