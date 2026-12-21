//! Exact wire-snapping (`fp16` RNE / `f32` matching `wire.rs` bit-for-bit) and zero-delta
//! additive tier initialization guaranteeing `0.000000 dB` step-0 identity and `0` lower-tier
//! `Arena 0..t-1` byte mutations (`ADR-0030`, `REQ-5.6`,
//! `ref[train.pipeline.joint-qat-monotone-and-stat]`).

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_L5_READOUT_OFFSET};
use dnam_vm::Tier;
use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, STRIP_POST_S3_MODAL_BIQUADS};

use crate::error::TrainError;
use crate::solver::afars::quantize_strip_w_ro_head_babai_fp16;
use crate::solver::eval::SonaV5EvalConfig;
use crate::solver::model::{
    SonaV5ModelF64, SparseErTapF64, TransportQuadF64, decode_dnam_bin_to_v5_model,
    encode_v5_model_to_dnam_bin,
};
use crate::solver::varpro::{
    PreweightedVarProContext, SonaV5BasisMatrix, apply_zone_and_erb_weighting,
    babai_nearest_plane_uplo_u_f32, filter_basis_by_t_reflections, pack_model_readout_weights,
    tier_basis_dim, unpack_readout_weights_into_model,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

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

/// Returns the newly unlocked `[16, 32, 48, 64]` `1x` `T` reflection tap range for `tier`:
/// `Lite => 0..16`, `Full => 16..32`, `Pro => 32..48`, `Ultra => 48..64`.
#[inline]
#[must_use]
pub const fn tier_new_t_refl_range(tier: Tier) -> core::ops::Range<usize> {
    match tier {
        Tier::Lite => 0..16,
        Tier::Full => 16..32,
        Tier::Pro => 32..48,
        Tier::Ultra => 48..64,
    }
}

/// Alias for [`tier_new_t_refl_range`].
#[inline]
#[must_use]
pub const fn tier_new_er_range(tier: Tier) -> core::ops::Range<usize> {
    tier_new_t_refl_range(tier)
}

/// Returns the newly unlocked `Op-T` transport quad range for `tier` (`0..1`, `1..2`, `2..3`, `3..4`).
#[inline]
#[must_use]
pub const fn tier_new_transport_quad_range(tier: Tier) -> core::ops::Range<usize> {
    match tier {
        Tier::Lite => 0..1,
        Tier::Full => 1..2,
        Tier::Pro => 2..3,
        Tier::Ultra => 3..4,
    }
}

/// Seeds newly unlocked `[16, 32, 48, 64]` `1x` `T` reflection delays and damping poles from
/// `er_pool` with `gain_l = gain_r = 0.0` so step 0 preserves exact `0-ULP` output parity while
/// keeping `T_refl` gradients and closed-form ER gain projections live during active tier `t`
/// optimization (`ADR-0030`).
pub fn prepare_unfrozen_additive_t_reflections(
    model: &mut SonaV5ModelF64,
    tier: Tier,
    er_pool: &[SparseErTapF64],
) {
    for r_idx in tier_new_t_refl_range(tier) {
        if model.t_reflections[r_idx].delay_samples_48k <= 0.0
            && let Some(src) = er_pool.get(r_idx)
            && src.delay_samples_48k > 0.0
        {
            model.t_reflections[r_idx] = SparseErTapF64 {
                delay_samples_48k: src.delay_samples_48k,
                gain_l: 0.0,
                gain_r: 0.0,
                damp_log2_fc_hz: src.damp_log2_fc_hz,
            };
        }
    }
}

/// Configures `strip` as a pure linear unity pass-through (`y_strip = gain_lr * u_core` through
/// `L_5`'s exact `y_lp + k * y_bp + y_hp == u` identity across all 4 log-spaced lanes), keeping
/// non-degenerate SVF center frequencies (`[220, 720, 2100, 5600] Hz`) across `L_0..L_5` so
/// downstream parametric `GRA(u)` modulation has full 4-band leverage (`ADR-0030`).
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
    strip.post_s3_b_modal = [1.0; STRIP_POST_S3_MODAL_BIQUADS];
    strip.w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    for ch in 0..2 {
        let g_lane = 0.25 * gain_lr[ch].clamp(-64.0, 64.0);
        for l in 0..4 {
            let k5 = strip.stages_l[5].k[l];
            strip.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + l] = g_lane;
            strip.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + 4 + l] = g_lane * k5;
            strip.w_ro_lr[ch][SONA_V5_L5_READOUT_OFFSET + 8 + l] = g_lane;
        }
    }
}

/// Configures `strip` as a pure linear unity pass-through (`gain_lr = [1.0, 1.0]`).
pub fn set_strip_unity_passthrough(strip: &mut crate::solver::model::SonaV5StripF64) {
    set_strip_unity_passthrough_with_gain(strip, [1.0, 1.0]);
}

/// Sets every additive parameter newly unlocked at `tier` (`Full`, `Pro`, or `Ultra`) to exact
/// zero (`W_ro,t = 0`, `t_reflections[delta] = 0`, `transport_quads[t] = idle`,
/// `tier_gain_trim[t] = tier_gain_trim[t - 1]`) so step 0 reproduces `tier - 1` bit-identically
/// (`0.000000 dB`, `0-ULP` parity).
pub fn zero_init_additive_tier(model: &mut SonaV5ModelF64, tier: Tier) {
    let t_idx = tier.index();
    if t_idx == 0 {
        return;
    }
    for s in tier_new_strip_range(tier) {
        model.strips[s].w_vt_mid = [0.0; 4];
        model.strips[s].w_vt_side = [0.0; 4];
        model.strips[s].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
    }
    for r in tier_new_t_refl_range(tier) {
        model.t_reflections[r] = SparseErTapF64::default();
    }
    model.transport_quads[t_idx] = TransportQuadF64::default();
    model.tier_gain_trim[t_idx] = model.tier_gain_trim[t_idx - 1];
}

/// Snaps ONLY the parameters owned by `tier` (`Arena t`) to exact `.dnam-bin` v5.0 wire precision
/// (`fp16` RNE on wire-`fp16` fields, `f32` on wire-`f32` fields) via canonical encode/decode,
/// leaving lower-tier arenas (`Arena 0..t-1`) strictly untouched (`0` mutated bytes).
pub fn snap_tier_to_exact_wire(model: &mut SonaV5ModelF64, tier: Tier) -> Result<(), TrainError> {
    let mut tmp = model.clone();
    tmp.clamp_stability_bounds();
    let bin = encode_v5_model_to_dnam_bin(&tmp, Tier::Ultra)?;
    let snapped = decode_dnam_bin_to_v5_model(&bin)?;

    let t_idx = tier.index();
    for s in tier_new_strip_range(tier) {
        model.strips[s] = snapped.strips[s];
    }
    for r in tier_new_t_refl_range(tier) {
        model.t_reflections[r] = snapped.t_reflections[r];
    }
    model.transport_quads[t_idx] = snapped.transport_quads[t_idx];
    if tier == Tier::Lite {
        model.temporal_route = snapped.temporal_route;
        model.pooled_p = snapped.pooled_p;
        model.pooled_q = snapped.pooled_q;
        model.g_di_lr = snapped.g_di_lr;
        model.tier_gain_trim[0] = snapped.tier_gain_trim[0];
    } else {
        model.tier_gain_trim[t_idx] = snapped.tier_gain_trim[t_idx];
    }
    Ok(())
}

/// Snaps ONLY the parameters owned by `tier` (`Arena t`) to exact `.dnam-bin` v5.0 wire precision,
/// applying curvature-ordered backward Cholesky Babai Nearest-Plane (`GPTQ`) lattice quantization:
/// - `f64 -> f32` Babai on unlocked `[w_ro_lr_f32, g_di_lr]` and active unlocked
///   `t_reflections.gain_{l,r}_f32` (keeping `Arena 0..t-1` `0-ULP` untouched),
/// - `f64 -> fp16` Babai on `Strip 0` `w_ro_head_fp16[1..8]` on `Lite` (strictly pinning `Head 0`
///   at `0-ULP` for exact `z_head[0] = -1.0` linear mute).
pub fn snap_tier_to_exact_wire_babai(
    model: &mut SonaV5ModelF64,
    tier: Tier,
    phi_1x: &SonaV5BasisMatrix,
    vp_ctx: &PreweightedVarProContext,
    eval_cfg: &SonaV5EvalConfig,
) -> Result<(), TrainError> {
    let unlock_col = match tier {
        Tier::Lite => 0,
        Tier::Full => tier_basis_dim(Tier::Lite),
        Tier::Pro => tier_basis_dim(Tier::Full),
        Tier::Ultra => tier_basis_dim(Tier::Pro),
    };
    let psi = filter_basis_by_t_reflections(phi_1x, model, eval_cfg);
    let n = psi.num_frames.min(vp_ctx.num_frames);
    let w_start = vp_ctx.warmup_frames.min(n);
    let zero_tgt = vec![0.0_f64; n];
    let (psi_w, _, _) = apply_zone_and_erb_weighting(
        &psi,
        &zero_tgt,
        &zero_tgt,
        &vp_ctx.zone_weights,
        &vp_ctx.erb_filter,
        w_start,
    );
    let dim = psi_w.dim;
    let is_stereo = (model.header_flags & DNBN_FLAG_STEREO_OUT) != 0;

    let build_full_gram = |cols: &[f64]| -> Vec<f64> {
        let mut g = vec![0.0_f64; uplo_u_packed_len(dim)];
        for c in 0..dim {
            let col_c = &cols[c * n + w_start..c * n + n];
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                let col_r = &cols[r * n + w_start..r * n + n];
                let mut sum = 0.0_f64;
                for (&a, &b) in col_r.iter().zip(col_c) {
                    sum += a * b;
                }
                g[col_off + r] = sum;
            }
        }
        g
    };

    let gram_l = build_full_gram(&psi_w.cols_l);
    let gram_r = if is_stereo && !psi_w.mono_4lane {
        build_full_gram(&psi_w.cols_r)
    } else {
        gram_l.clone()
    };

    // 1. `f64 -> f32` Babai on unlocked `[w_ro_lr_f32, g_di_lr]` (`0..unlock_col` 0-ULP pinned).
    let (wl, wr) = pack_model_readout_weights(model, tier);
    let ql = babai_nearest_plane_uplo_u_f32(&gram_l, &wl, unlock_col)?;
    let qr = if is_stereo {
        babai_nearest_plane_uplo_u_f32(&gram_r, &wr, unlock_col)?
    } else {
        ql.clone()
    };
    unpack_readout_weights_into_model(model, tier, &ql, &qr, unlock_col);

    // 2. `f64 -> f32` Babai on unlocked active `t_reflections.gain_{l,r}_f32`.
    let _ = vp_ctx.snap_active_er_gains_babai_f32(model, phi_1x, eval_cfg)?;

    // 3. On `Lite`, `f64 -> fp16` Babai on `w_ro_head[1..8]` (strictly pinning `Head 0` at `0-ULP`).
    if tier == Tier::Lite && dim >= SONA_V5_FEATURES_PER_STRIP {
        let has_nonzero_dir_heads = (1..dnam_vm::bin::AFARS_Z_HEAD_DIM).any(|k| {
            model.strips[0].w_ro_head[k]
                .iter()
                .flatten()
                .any(|&v| v.abs() > 1.0e-12)
        });
        if has_nonzero_dir_heads {
            let mut g28_l = vec![0.0_f64; uplo_u_packed_len(SONA_V5_FEATURES_PER_STRIP)];
            let mut g28_r = vec![0.0_f64; uplo_u_packed_len(SONA_V5_FEATURES_PER_STRIP)];
            for c in 0..SONA_V5_FEATURES_PER_STRIP {
                for r in 0..=c {
                    g28_l[uplo_u_index(r, c)] = gram_l[uplo_u_index(r, c)];
                    g28_r[uplo_u_index(r, c)] = gram_r[uplo_u_index(r, c)];
                }
            }
            quantize_strip_w_ro_head_babai_fp16(
                &mut model.strips[0],
                &g28_l,
                is_stereo.then_some(g28_r.as_slice()),
                is_stereo,
                true,
            )?;
        }
    }

    // 4. Final exact `.dnam-bin` round-trip snap (`0-ULP` pass-through on already-quantized weights).
    snap_tier_to_exact_wire(model, tier)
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
    candidate.temporal_route = locked_base.temporal_route;
    candidate.pooled_p = locked_base.pooled_p;
    candidate.pooled_q = locked_base.pooled_q;
    for prev_t in [Tier::Lite, Tier::Full, Tier::Pro].into_iter().take(t_idx) {
        let p_idx = prev_t.index();
        for s in tier_new_strip_range(prev_t) {
            candidate.strips[s] = locked_base.strips[s];
        }
        for r in tier_new_t_refl_range(prev_t) {
            candidate.t_reflections[r] = locked_base.t_reflections[r];
        }
        candidate.transport_quads[p_idx] = locked_base.transport_quads[p_idx];
        candidate.tier_gain_trim[p_idx] = locked_base.tier_gain_trim[p_idx];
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
        model.strips[0].w_ro_lr[0][16] = 0.6;
        model.strips[0].w_ro_lr[1][16] = 0.55;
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

        // Populate Strip 1 with non-trivial nonlinear drive + highway coupling, then zero-init its additive delta.
        model.strips[1].w_in_mid = [0.8, -0.5, 0.4, 0.3];
        model.strips[1].w_hwy_mid = [0.5, -0.4, 0.3, -0.2];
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
