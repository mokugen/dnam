//! Prefix-safe multi-stem modulated upper-strip (`s = 1..8`) readout solver (`base_w_ro_lr[s]`
//! and `w_ro_head[s][0..8]`) projected onto frozen Arena 0 `z_head[0..8](s, u)` (`ADR-0030`,
//! `REQ-5.3`, `REQ-5.5`, `REQ-5.6`).
//!
//! Solves mode-matched (`Live 2x` for `Full`, `Master 4x` with `delta_pdc` alignment for `Pro`
//! and `Ultra`) upper-strip `28`-feature residual readouts per stationary stem against exact
//! `prev_tier` VM outputs, then fits `[base_w_ro_lr[s], w_ro_head[s][0..8]]` via `9 x 9`
//! `uplo='U'` Cholesky ridge regression (pinning `base_w_ro_lr[s] = 0` when declared default
//! `(s_0, u_0)` is observed muted) while leaving Arena 0 and all lower tiers `0-ULP` untouched.

use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_MASTER_4X_PDC, SONA_V5_MAX_STRIPS};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    DnamBinView,
};
use dnam_vm::control::afars::eval_afars_wire_point_f32;
use dnam_vm::math::{f32_to_fp16, fp16_to_f32};

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::solver::booster::{enforce_lower_tier_lock, tier_new_strip_range};
use crate::solver::eval::{CORE_PDC_LIVE_2X, SonaV5EvalConfig};
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
use crate::solver::varpro::{
    extract_v5_basis_matrix_1x, extract_v5_basis_matrix_master4x, filter_basis_by_t_reflections,
    strip_basis_col_offset,
};
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::{AfarsTierBoostConfig, VmSettingSpec, eval_vm_at_setting};

const MUTED_STEM_RMS_LIN: f64 = 3.162_277_660_168_379_5e-4; // -70 dBFS
const MAX_MODULATED_SOLVE_FRAMES: usize = 16_384;
const MAX_MODULATED_STEMS: usize = 8;
const W_RO_CLAMP: f64 = 16.0;

/// Evaluates `z_head[0..8]` and `Slot31` linear output gains `[g_l, g_r]` from frozen Arena 0
/// `ControlBusAfarsV5Wire` at `(switch_opts, u_norm)`.
fn eval_frozen_z_and_slot31(
    wire: &ControlBusAfarsV5Wire,
    switch_opts: &[u8; 16],
    u_norm: &[f32; 16],
) -> ([f64; AFARS_Z_HEAD_DIM], [f64; 2]) {
    let zero_lfo = [0.0_f32; 8];
    let zero_env = [0.0_f32; 4];
    let (targets, z_f32) =
        eval_afars_wire_point_f32(wire, 0, switch_opts, u_norm, &zero_lfo, &zero_env);
    let mut z_out = [0.0_f64; AFARS_Z_HEAD_DIM];
    for (dst, &src) in z_out.iter_mut().zip(&z_f32) {
        *dst = if src.is_finite() { f64::from(src) } else { 0.0 };
    }
    let mut g_lr = [1.0_f64; 2];
    let n_t = usize::from(wire.hdr.num_targets).min(AFARS_MAX_TARGETS);
    for (slot, &val) in targets.iter().enumerate().take(n_t) {
        if let Some(AfarsTargetKind::Slot31 { ch }) =
            AfarsTargetId(wire.target_ids[slot].get()).decode()
            && usize::from(ch) < 2
            && val.is_finite()
        {
            g_lr[usize::from(ch)] = f64::from(val).clamp(-4.0, 4.0).exp2();
        }
    }
    (z_out, g_lr)
}

fn stem_rms(l: &[f64], r: &[f64], is_stereo: bool) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        e += l[i] * l[i];
        if is_stereo {
            e += r[i] * r[i];
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    (e / denom).sqrt()
}

fn is_default_pose(stem: &AfarsControlStem<'_>, meta: &AfarsControlMeta) -> bool {
    meta.moved_controls_from_default(&stem.switch_opts, &stem.u_norm)
        .is_empty()
}

/// Context for [`solve_modulated_upper_strip_candidate`].
pub(super) struct ModulatedUpperStripContext<'a> {
    pub locked_snapshot: &'a SonaV5ModelF64,
    pub saved_cb: &'a ControlBusAfarsV5Wire,
    pub tier: Tier,
    pub prev_tier: Tier,
    pub stems: &'a [AfarsControlStem<'a>],
    pub meta: &'a AfarsControlMeta,
    pub cfg: &'a AfarsTierBoostConfig,
    pub use_master4x: bool,
}

/// Solves prefix-safe modulated upper-strip readouts (`base_w_ro_lr[s]` and `w_ro_head[s][0..8]`
/// for `s in tier_new_strip_range(tier)`) across enabled stationary stems in target mode
/// (`Live 2x` for `Full`, `Master 4x` for `Pro`/`Ultra` when `use_master4x`).
///
/// Guarantees `0-ULP` preservation of `Arena 0` (`saved_cb`, `Strip 0`) and all lower tiers.
pub(super) fn solve_modulated_upper_strip_candidate(
    cand: &mut SonaV5ModelF64,
    ctx: &ModulatedUpperStripContext<'_>,
) -> bool {
    let ModulatedUpperStripContext {
        locked_snapshot,
        saved_cb,
        tier,
        prev_tier,
        stems,
        meta,
        cfg,
        use_master4x,
    } = *ctx;
    let new_strips: Vec<usize> = tier_new_strip_range(tier)
        .filter(|&s| s < SONA_V5_MAX_STRIPS)
        .collect();
    if new_strips.is_empty() {
        return false;
    }

    // Collect enabled stationary stems (Reference Pivot first, up to `MAX_MODULATED_STEMS`).
    let mut selected: Vec<&AfarsControlStem<'_>> = Vec::with_capacity(MAX_MODULATED_STEMS);
    if let Some(star) = stems
        .iter()
        .find(|s| s.enabled && !s.is_sweep && s.is_reference_pivot)
    {
        selected.push(star);
    }
    for s in stems.iter().filter(|s| s.enabled && !s.is_sweep) {
        if selected.len() >= MAX_MODULATED_STEMS {
            break;
        }
        if !selected.iter().any(|prev| prev.stem_index == s.stem_index) {
            selected.push(s);
        }
    }
    if selected.is_empty() {
        return false;
    }

    let ref_stem = selected[0];
    let n_ref = {
        let cap = if cfg.max_eval_frames > 0 {
            cfg.max_eval_frames.min(MAX_MODULATED_SOLVE_FRAMES)
        } else {
            MAX_MODULATED_SOLVE_FRAMES
        };
        ref_stem.aligned_len().min(cap)
    };
    let w = cfg.warmup_frames.min(n_ref / 4);
    let master_mode = matches!(tier, Tier::Pro | Tier::Ultra)
        && use_master4x
        && n_ref > SONA_V5_MASTER_4X_PDC + w + 256;
    let delta_pdc = if master_mode {
        SONA_V5_MASTER_4X_PDC.saturating_sub(CORE_PDC_LIVE_2X)
    } else {
        0
    };
    if n_ref <= w + delta_pdc + 256 {
        return false;
    }

    let dl_ref = &ref_stem.dry_l[..n_ref];
    let dr_ref = if cfg.is_stereo {
        &ref_stem.dry_r[..n_ref]
    } else {
        dl_ref
    };
    let eval_cfg = SonaV5EvalConfig {
        tier,
        sample_rate_hz: cfg.sample_rate_hz,
        oversample_factor: cfg.oversample_factor,
        ..SonaV5EvalConfig::default()
    };

    // Extract newly unlocked strips' basis matrix ONCE in target mode (identical across stems
    // sharing `INPC`, since Arena 0 AFARS never modifies upper strips' nonlinear filters).
    let phi = if master_mode {
        match extract_v5_basis_matrix_master4x(cand, dl_ref, dr_ref, &eval_cfg) {
            Ok(m) => m,
            Err(_) => return false,
        }
    } else {
        match extract_v5_basis_matrix_1x(cand, dl_ref, dr_ref, &eval_cfg) {
            Ok(raw) => filter_basis_by_t_reflections(&raw, cand, &eval_cfg),
            Err(_) => return false,
        }
    };

    let d_new = new_strips.len() * SONA_V5_FEATURES_PER_STRIP;
    let col_indices: Vec<usize> = new_strips
        .iter()
        .flat_map(|&s| {
            let off = strip_basis_col_offset(s);
            off..(off + SONA_V5_FEATURES_PER_STRIP)
        })
        .collect();
    if col_indices.iter().any(|&c| c >= phi.dim) {
        return false;
    }

    let t_start = (w + delta_pdc).min(phi.num_frames);
    let t_end = n_ref.min(phi.num_frames);
    if t_end <= t_start + 128 {
        return false;
    }

    // Build shared upper-strip Gram matrices `G_l = Phi_l^T Phi_l` (and `G_r` when stereo).
    let build_gram = |use_r: bool| -> Option<Vec<f64>> {
        let mut g = vec![0.0_f64; uplo_u_packed_len(d_new)];
        for c in 0..d_new {
            let col_c = if use_r {
                &phi.col_r(col_indices[c])[t_start..t_end]
            } else {
                &phi.col_l(col_indices[c])[t_start..t_end]
            };
            for r in 0..=c {
                let col_r = if use_r {
                    &phi.col_r(col_indices[r])[t_start..t_end]
                } else {
                    &phi.col_l(col_indices[r])[t_start..t_end]
                };
                let dot: f64 = col_r.iter().zip(col_c).map(|(&a, &b)| a * b).sum();
                g[uplo_u_index(r, c)] = dot;
            }
        }
        let mut max_diag = 0.0_f64;
        for j in 0..d_new {
            max_diag = max_diag.max(g[uplo_u_index(j, j)]);
        }
        if max_diag <= 1.0e-12 {
            return None;
        }
        let ridge_phi = (max_diag * cfg.ridge_rel.max(1.0e-5)).max(1.0e-8);
        for j in 0..d_new {
            g[uplo_u_index(j, j)] += ridge_phi;
        }
        Some(g)
    };
    let Some(gram_l) = build_gram(false) else {
        return false;
    };
    let gram_r = if cfg.is_stereo && !phi.mono_4lane {
        build_gram(true)
    } else {
        None
    };

    // Encode frozen `prev_tier` model ONCE to compute exact per-stem residuals.
    let Ok(prev_bin) = encode_v5_model_to_dnam_bin(locked_snapshot, prev_tier) else {
        return false;
    };
    let Ok(prev_view) = DnamBinView::parse(&prev_bin) else {
        return false;
    };

    struct StemReadoutSample {
        z_head: [f64; AFARS_Z_HEAD_DIM],
        weight: f64,
        w_hat_l: Vec<f64>,
        w_hat_r: Vec<f64>,
    }

    let mut samples: Vec<StemReadoutSample> = Vec::with_capacity(selected.len());
    let mut default_is_muted = false;

    for stem in &selected {
        let n_s = stem.aligned_len().min(n_ref);
        if n_s < t_end {
            continue;
        }
        // Only stems sharing the reference dry waveform can share `Phi_new` directly.
        let same_dry =
            stem.dry_l[t_start] == dl_ref[t_start] && stem.dry_l[t_end - 1] == dl_ref[t_end - 1];
        if !same_dry {
            continue;
        }
        let tl = &stem.target_l[..n_ref];
        let tr = if cfg.is_stereo {
            &stem.target_r[..n_ref]
        } else {
            tl
        };
        let (z_head, g_lr) = eval_frozen_z_and_slot31(saved_cb, &stem.switch_opts, &stem.u_norm);
        let rms = stem_rms(&tl[w..n_ref], &tr[w..n_ref], cfg.is_stereo);
        let is_muted = rms < MUTED_STEM_RMS_LIN;
        let is_def = is_default_pose(stem, meta);
        if is_def && is_muted {
            default_is_muted = true;
        }
        let weight = if is_def && is_muted {
            4.0
        } else if stem.is_reference_pivot {
            2.0
        } else {
            stem.stem_weight.clamp(0.25, 2.0)
        };

        if is_muted {
            samples.push(StemReadoutSample {
                z_head,
                weight,
                w_hat_l: vec![0.0_f64; d_new],
                w_hat_r: vec![0.0_f64; d_new],
            });
            continue;
        }

        let spec = VmSettingSpec {
            tier: prev_tier,
            sample_rate_hz: cfg.sample_rate_hz,
            master_mode,
            meta,
            switch_opts: &stem.switch_opts,
            u_norm: &stem.u_norm,
        };
        let Some((yp_l, yp_r, _)) = eval_vm_at_setting(&prev_view, &spec, dl_ref, dr_ref) else {
            continue;
        };

        // Residual aligned with `Phi_new` (`delta_pdc` shift for Master 4x basis columns).
        let inv_gl = 1.0 / g_lr[0].max(0.0625);
        let inv_gr = 1.0 / g_lr[1].max(0.0625);
        let mut rhs_l = vec![0.0_f64; d_new];
        let mut rhs_r = vec![0.0_f64; d_new];
        for (j, &col_idx) in col_indices.iter().enumerate() {
            let col_l = phi.col_l(col_idx);
            let col_r = phi.col_r(col_idx);
            let mut sum_l = 0.0_f64;
            let mut sum_r = 0.0_f64;
            for t in t_start..t_end {
                let src = t - delta_pdc;
                sum_l += col_l[t] * (tl[src] - yp_l[src]) * inv_gl;
                if cfg.is_stereo {
                    sum_r += col_r[t] * (tr[src] - yp_r[src]) * inv_gr;
                }
            }
            rhs_l[j] = sum_l;
            rhs_r[j] = if cfg.is_stereo { sum_r } else { sum_l };
        }

        let Ok(w_hat_l) = solve_uplo_u_cholesky(&gram_l, &rhs_l, 0.0) else {
            continue;
        };
        let w_hat_r = if cfg.is_stereo {
            let g_r = gram_r.as_deref().unwrap_or(&gram_l);
            match solve_uplo_u_cholesky(g_r, &rhs_r, 0.0) {
                Ok(v) => v,
                Err(_) => continue,
            }
        } else {
            w_hat_l.clone()
        };
        samples.push(StemReadoutSample {
            z_head,
            weight,
            w_hat_l,
            w_hat_r,
        });
    }

    if samples.is_empty() {
        return false;
    }

    // Project per-stem readouts onto `[1, z_head[0..8]]` (or `[z_head[0..8]]` with `base === 0.0`
    // when declared default `(s_0, u_0)` is observed muted).
    let n_cols = if default_is_muted {
        AFARS_Z_HEAD_DIM
    } else {
        1 + AFARS_Z_HEAD_DIM
    };
    let mut z_gram = vec![0.0_f64; uplo_u_packed_len(n_cols)];
    for s in &samples {
        let mut row = [0.0_f64; 1 + AFARS_Z_HEAD_DIM];
        if default_is_muted {
            row[..AFARS_Z_HEAD_DIM].copy_from_slice(&s.z_head);
        } else {
            row[0] = 1.0;
            row[1..].copy_from_slice(&s.z_head);
        }
        for c in 0..n_cols {
            let wc = s.weight * row[c];
            for r in 0..=c {
                z_gram[uplo_u_index(r, c)] += row[r] * wc;
            }
        }
    }
    let mut max_z_diag = 0.0_f64;
    for j in 0..n_cols {
        max_z_diag = max_z_diag.max(z_gram[uplo_u_index(j, j)]);
    }
    let base_ridge = (max_z_diag * 1.0e-5).max(1.0e-8);
    let head_ridge = (max_z_diag * 5.0e-2).max(1.0e-4);
    for j in 0..n_cols {
        let reg = if !default_is_muted && j == 0 {
            base_ridge
        } else {
            head_ridge
        };
        z_gram[uplo_u_index(j, j)] += reg;
    }

    let snap_fp16 = |v: f64| -> f64 {
        let c = v.clamp(-W_RO_CLAMP, W_RO_CLAMP);
        f64::from(fp16_to_f32(f32_to_fp16(c as f32)))
    };

    for (local_s, &s_idx) in new_strips.iter().enumerate() {
        cand.strips[s_idx].w_ro_lr = [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2];
        cand.strips[s_idx].w_ro_head = [[[0.0; SONA_V5_FEATURES_PER_STRIP]; 2]; AFARS_Z_HEAD_DIM];
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let flat_j = local_s * SONA_V5_FEATURES_PER_STRIP + f;
            for ch in 0..2 {
                if ch == 1 && !cfg.is_stereo {
                    cand.strips[s_idx].w_ro_lr[1][f] = cand.strips[s_idx].w_ro_lr[0][f];
                    for k in 0..AFARS_Z_HEAD_DIM {
                        cand.strips[s_idx].w_ro_head[k][1][f] =
                            cand.strips[s_idx].w_ro_head[k][0][f];
                    }
                    continue;
                }
                let mut z_rhs = vec![0.0_f64; n_cols];
                for s in &samples {
                    let y = if ch == 0 {
                        s.w_hat_l[flat_j]
                    } else {
                        s.w_hat_r[flat_j]
                    };
                    if default_is_muted {
                        for k in 0..AFARS_Z_HEAD_DIM {
                            z_rhs[k] += s.weight * s.z_head[k] * y;
                        }
                    } else {
                        z_rhs[0] += s.weight * y;
                        for k in 0..AFARS_Z_HEAD_DIM {
                            z_rhs[1 + k] += s.weight * s.z_head[k] * y;
                        }
                    }
                }
                let coef = solve_uplo_u_cholesky(&z_gram, &z_rhs, 0.0)
                    .unwrap_or_else(|_| vec![0.0; n_cols]);
                if default_is_muted {
                    cand.strips[s_idx].w_ro_lr[ch][f] = 0.0;
                    for k in 0..AFARS_Z_HEAD_DIM {
                        cand.strips[s_idx].w_ro_head[k][ch][f] = snap_fp16(coef[k]);
                    }
                } else {
                    cand.strips[s_idx].w_ro_lr[ch][f] = coef[0].clamp(-W_RO_CLAMP, W_RO_CLAMP);
                    for k in 0..AFARS_Z_HEAD_DIM {
                        cand.strips[s_idx].w_ro_head[k][ch][f] = snap_fp16(coef[1 + k]);
                    }
                }
            }
        }
    }

    enforce_lower_tier_lock(cand, locked_snapshot, prev_tier);
    *cand.control_bus = *saved_cb;
    true
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::bin::{
        AFARS_FLAG_ACTIVE, AfarsSwitchRowWire, CONTROL_BUS_AFARS_MAGIC, ControlClampDescriptorWire,
        strip_dnam_bin_to_tier,
    };
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    use super::*;
    use crate::solver::booster::{seed_strip_staggered_m_and_d, set_strip_unity_passthrough};

    #[test]
    fn test_modulated_upper_strip_preserves_arena0_0ulp_and_mutes_dead_default() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.28 * (TAU * 210.0 * t).sin()
                    + 0.22 * (TAU * 930.0 * t).cos()
                    + 0.16 * (TAU * 2_750.0 * t).sin()
            })
            .collect();

        // Build a 1-switch model where default `sw=0` is muted (`0.0`), while active `sw=1`
        // wakes `z_head[0] = +1.0` and carries extra upper-strip Strip 1 resonance.
        let mut sw_desc = ControlClampDescriptorWire::new_zeroed();
        sw_desc.ctrl_kind = 1;
        sw_desc.active_options_mask = U16::new(0b11);
        sw_desc.default_val = F32::new(0.0);

        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
        wire.hdr.flags = AFARS_FLAG_ACTIVE;
        wire.hdr.switch_ctrl_mask = U16::new(1);
        wire.hdr.num_sw_rows = 1;
        let mut sw_row = AfarsSwitchRowWire::new_zeroed();
        sw_row.match_mask = U16::new(1);
        sw_row.match_opts[0] = 1;
        wire.sw_rows[0] = sw_row;
        wire.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(1.0));

        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 2;
        base.controls = vec![sw_desc];
        *base.control_bus = wire;
        base.strips[0].w_in_mid = [0.5, 0.35, 0.25, 0.2];
        base.strips[0].w_ro_lr = [[0.0; 28]; 2];
        base.strips[0].w_ro_head[0][0][16] = 0.6;
        base.strips[0].w_ro_head[0][1][16] = 0.6;

        // Ground truth adds Strip 1 readout ONLY when `sw == 1` (`z_head[0] == 1.0`).
        let mut truth = base.clone();
        set_strip_unity_passthrough(&mut truth.strips[1]);
        seed_strip_staggered_m_and_d(&mut truth.strips[1]);
        truth.strips[1].w_in_mid = [0.5, 0.35, 0.25, 0.2];
        truth.strips[1].w_ro_lr = [[0.0; 28]; 2];
        truth.strips[1].w_ro_head[0][0][16] = 0.35;
        truth.strips[1].w_ro_head[0][1][16] = 0.35;

        let meta = AfarsControlMeta::from_descriptors(&base.controls);
        let truth_bin = encode_v5_model_to_dnam_bin(&truth, Tier::Full).unwrap();
        let truth_view = DnamBinView::parse(&truth_bin).unwrap();
        let (tl_mute, tr_mute, _) = eval_vm_at_setting(
            &truth_view,
            &VmSettingSpec {
                tier: Tier::Full,
                sample_rate_hz: sr,
                master_mode: false,
                meta: &meta,
                switch_opts: &[0; 16],
                u_norm: &[0.0; 16],
            },
            &dry,
            &dry,
        )
        .unwrap();
        let mut active_sw = [0_u8; 16];
        active_sw[0] = 1;
        let (tl_act, tr_act, _) = eval_vm_at_setting(
            &truth_view,
            &VmSettingSpec {
                tier: Tier::Full,
                sample_rate_hz: sr,
                master_mode: false,
                meta: &meta,
                switch_opts: &active_sw,
                u_norm: &[0.0; 16],
            },
            &dry,
            &dry,
        )
        .unwrap();

        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: active_sw,
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &tl_act,
                target_r: &tr_act,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry,
                dry_r: &dry,
                target_l: &tl_mute,
                target_r: &tr_mute,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];

        let mut cand = base.clone();
        set_strip_unity_passthrough(&mut cand.strips[1]);
        seed_strip_staggered_m_and_d(&mut cand.strips[1]);
        cand.strips[1].w_in_mid = [0.5, 0.35, 0.25, 0.2];
        let cfg = AfarsTierBoostConfig {
            is_stereo: false,
            warmup_frames: 128,
            ..AfarsTierBoostConfig::default()
        };
        let ok = solve_modulated_upper_strip_candidate(
            &mut cand,
            &ModulatedUpperStripContext {
                locked_snapshot: &base,
                saved_cb: &wire,
                tier: Tier::Full,
                prev_tier: Tier::Lite,
                stems: &stems,
                meta: &meta,
                cfg: &cfg,
                use_master4x: true,
            },
        );
        assert!(ok);
        // 1. Muted default pins `base_w_ro_lr[1] === 0.0` (zero idle leakage!).
        assert!(cand.strips[1].w_ro_lr.iter().flatten().all(|&v| v == 0.0));
        // 2. `w_ro_head[1][0]` recovers active Strip 1 audio output across VM eval while keeping
        //    muted default `sw = 0` exact `0.0` silence!
        let full_new = encode_v5_model_to_dnam_bin(&cand, Tier::Full).unwrap();
        let full_view = DnamBinView::parse(&full_new).unwrap();
        let (yl_mute_fit, _, _) = eval_vm_at_setting(
            &full_view,
            &VmSettingSpec {
                tier: Tier::Full,
                sample_rate_hz: sr,
                master_mode: false,
                meta: &meta,
                switch_opts: &[0; 16],
                u_norm: &[0.0; 16],
            },
            &dry,
            &dry,
        )
        .unwrap();
        let mute_max = yl_mute_fit.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        assert!(mute_max == 0.0, "muted default leaked {mute_max}");
        let (yl_act_fit, _, _) = eval_vm_at_setting(
            &full_view,
            &VmSettingSpec {
                tier: Tier::Full,
                sample_rate_hz: sr,
                master_mode: false,
                meta: &meta,
                switch_opts: &active_sw,
                u_norm: &[0.0; 16],
            },
            &dry,
            &dry,
        )
        .unwrap();
        let err_e: f64 = tl_act[256..]
            .iter()
            .zip(&yl_act_fit[256..])
            .map(|(&t, &y)| (t - y).powi(2))
            .sum();
        let tgt_e: f64 = tl_act[256..].iter().map(|&t| t * t).sum();
        let err_db = 10.0 * (err_e / tgt_e.max(1.0e-18)).max(1.0e-18).log10();
        assert!(
            err_db < -30.0,
            "expected Strip 1 w_ro_head[0] recovery < -30 dB, got {err_db:.2} dB"
        );
        // 3. REQ-5.6 `0-ULP` prefix stripping: `Full -> Lite` preserves Arena 0 bit-for-bit!
        let full_orig = encode_v5_model_to_dnam_bin(&base, Tier::Full).unwrap();
        let lite_from_orig = strip_dnam_bin_to_tier(&full_orig, Tier::Lite).unwrap();
        let lite_stripped = strip_dnam_bin_to_tier(&full_new, Tier::Lite).unwrap();
        let orig_view = DnamBinView::parse(lite_from_orig).unwrap();
        let stripped_view = DnamBinView::parse(lite_stripped).unwrap();
        assert_eq!(orig_view.arena0.strip_0, stripped_view.arena0.strip_0);
        assert_eq!(
            orig_view.arena0.reflections_lite,
            stripped_view.arena0.reflections_lite
        );
        assert_eq!(
            orig_view.arena0.transport_lite,
            stripped_view.arena0.transport_lite
        );
        assert_eq!(
            orig_view.arena0.control_bus,
            stripped_view.arena0.control_bus
        );
        assert_eq!(
            orig_view.control_descriptors,
            stripped_view.control_descriptors
        );
    }

    #[test]
    fn test_modulated_upper_strip_stereo_master4x_pro_and_early_guards() {
        let sr = 48_000.0;
        let n = 4_096;
        let dry_l: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 240.0 * (i as f64) / sr).sin())
            .collect();
        let dry_r: Vec<f64> = (0..n)
            .map(|i| 0.25 * (TAU * 520.0 * (i as f64) / sr).cos())
            .collect();

        let mut sw_desc = ControlClampDescriptorWire::new_zeroed();
        sw_desc.ctrl_kind = 1;
        sw_desc.active_options_mask = U16::new(0b11);
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.magic = CONTROL_BUS_AFARS_MAGIC;
        wire.hdr.flags = AFARS_FLAG_ACTIVE;
        wire.hdr.switch_ctrl_mask = U16::new(1);
        wire.hdr.num_targets = 2;
        wire.hdr.tier_target_end = [2, 2, 2, 2];
        wire.target_ids[0] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 0 })
                .unwrap()
                .0,
        );
        wire.target_ids[1] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 1 })
                .unwrap()
                .0,
        );
        wire.hdr.num_sw_rows = 1;
        wire.sw_rows[0].match_mask = U16::new(1);
        wire.sw_rows[0].match_opts[0] = 1;
        wire.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.25));
        wire.sw_rows[0].deltas_fp16[1] = U16::new(f32_to_fp16(-0.25));
        wire.sw_z_head_fp16[0][0] = U16::new(f32_to_fp16(1.0));

        let mut base = SonaV5ModelF64::new(sr);
        base.oversample_factor = 2;
        base.controls = vec![sw_desc];
        *base.control_bus = wire;
        for s in 0..4 {
            set_strip_unity_passthrough(&mut base.strips[s]);
            seed_strip_staggered_m_and_d(&mut base.strips[s]);
            base.strips[s].w_in_mid = [0.4, 0.3, 0.2, 0.1];
        }
        base.strips[0].w_ro_lr[0][16] = 0.5;
        base.strips[0].w_ro_lr[1][16] = 0.5;
        let meta = AfarsControlMeta::from_descriptors(&base.controls);

        let mut truth = base.clone();
        truth.strips[2].w_ro_lr[0][16] = 0.2;
        truth.strips[2].w_ro_lr[1][16] = 0.15;
        truth.strips[2].w_ro_head[0][0][16] = 0.2;
        truth.strips[2].w_ro_head[0][1][16] = 0.2;
        let truth_bin = encode_v5_model_to_dnam_bin(&truth, Tier::Pro).unwrap();
        let truth_view = DnamBinView::parse(&truth_bin).unwrap();
        let mut sw1 = [0_u8; 16];
        sw1[0] = 1;
        let (tl0, tr0, _) = eval_vm_at_setting(
            &truth_view,
            &VmSettingSpec {
                tier: Tier::Pro,
                sample_rate_hz: sr,
                master_mode: true,
                meta: &meta,
                switch_opts: &[0; 16],
                u_norm: &[0.0; 16],
            },
            &dry_l,
            &dry_r,
        )
        .unwrap();
        let (tl1, tr1, _) = eval_vm_at_setting(
            &truth_view,
            &VmSettingSpec {
                tier: Tier::Pro,
                sample_rate_hz: sr,
                master_mode: true,
                meta: &meta,
                switch_opts: &sw1,
                u_norm: &[0.0; 16],
            },
            &dry_l,
            &dry_r,
        )
        .unwrap();
        let stems = [
            AfarsControlStem {
                stem_index: 0,
                is_reference_pivot: true,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: [0; 16],
                u_norm: [0.0; 16],
                dry_l: &dry_l,
                dry_r: &dry_r,
                target_l: &tl0,
                target_r: &tr0,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
            AfarsControlStem {
                stem_index: 1,
                is_reference_pivot: false,
                is_sweep: false,
                enabled: true,
                stem_weight: 1.0,
                switch_opts: sw1,
                u_norm: [0.0; 16],
                dry_l: &dry_l,
                dry_r: &dry_r,
                target_l: &tl1,
                target_r: &tr1,
                sweep_windows: &[],
                freeze_hold_window: None,
            },
        ];
        let cfg = AfarsTierBoostConfig {
            is_stereo: true,
            warmup_frames: 64,
            ..AfarsTierBoostConfig::default()
        };
        let mut cand = base.clone();
        // Early guards: empty stems or too-short stems return false cleanly.
        assert!(!solve_modulated_upper_strip_candidate(
            &mut cand,
            &ModulatedUpperStripContext {
                locked_snapshot: &base,
                saved_cb: &wire,
                tier: Tier::Pro,
                prev_tier: Tier::Full,
                stems: &[],
                meta: &meta,
                cfg: &cfg,
                use_master4x: true,
            },
        ));
        let tiny = [0.0_f64; 32];
        let short_stem = [AfarsControlStem {
            dry_l: &tiny,
            dry_r: &tiny,
            target_l: &tiny,
            target_r: &tiny,
            ..stems[0]
        }];
        assert!(!solve_modulated_upper_strip_candidate(
            &mut cand,
            &ModulatedUpperStripContext {
                locked_snapshot: &base,
                saved_cb: &wire,
                tier: Tier::Pro,
                prev_tier: Tier::Full,
                stems: &short_stem,
                meta: &meta,
                cfg: &cfg,
                use_master4x: true,
            },
        ));
        // Non-muted stereo Pro Master 4x fit succeeds and populates both base & w_ro_head[0].
        assert!(solve_modulated_upper_strip_candidate(
            &mut cand,
            &ModulatedUpperStripContext {
                locked_snapshot: &base,
                saved_cb: &wire,
                tier: Tier::Pro,
                prev_tier: Tier::Full,
                stems: &stems,
                meta: &meta,
                cfg: &cfg,
                use_master4x: true,
            },
        ));
        assert!(cand.strips[2].w_ro_lr[0].iter().any(|&v| v.abs() > 1.0e-3));
        assert!(cand.strips[2].w_ro_lr[1].iter().any(|&v| v.abs() > 1.0e-3));
    }
}
