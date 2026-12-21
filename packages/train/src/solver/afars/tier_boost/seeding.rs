//! Cross-stem `1.5-Entmax` residual-peak attention and non-collinear upper-strip seeding
//! (`ADR-0030`, `REQ-5.3`, `REQ-5.6`, `ref[train.pipeline.offline-attention]`).
//!
//! Blends a `0.30` `ReferencePivot` anchor floor with `0.70` excess-residual `1.5-Entmax` across
//! non-muted stems, extracts `4 * |new_strips|` distinct `>= 0.25`-octave separated ERB peaks from
//! the top `<= 4` attended residuals (`alpha > 0.05`), and assigns each newly unlocked strip
//! `s_local` a disjoint interleaved peak quartet alongside staggered pre-clip cutoffs
//! (`±0.18 * s_local` octaves) and geometric drive/input scales (`0.75 * 1.35^s_local`).

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::Tier;
use dnam_vm::bin::{ControlBusAfarsV5Wire, DnamBinView};

use crate::perceptual::uatt::UattThresholds;
use crate::solver::booster::{
    enforce_lower_tier_lock, seed_strip_staggered_m_and_d, set_strip_unity_passthrough,
    snap_tier_to_exact_wire, tier_new_strip_range, zero_init_additive_tier,
};
use crate::solver::eval::{SonaV5EvalConfig, eval_v5_model_forward};
use crate::solver::model::{
    MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, SonaV5ModelF64, encode_v5_model_to_dnam_bin,
};

use super::super::attention::{
    RESIDUAL_PEAK_TAU, allocate_non_collinear_upper_strip_peaks,
    compute_cross_stem_residual_salience, upper_strip_stagger_params,
};
use super::super::stem::{AfarsControlMeta, AfarsControlStem};
use super::accept::StemModeScores;
use super::{AfarsTierBoostConfig, StemEvalPack, VmSettingSpec, eval_vm_at_setting};

const ATTENDED_PACK_MIN_ALPHA: f64 = 0.05;
const ATTENDED_PACK_MAX_COUNT: usize = 4;
const RESIDUAL_PSD_MAX_FRAMES: usize = 16_384;
const BASE_PRE_STAGE_FC_HZ: [f64; 4] = [180.0, 620.0, 2_100.0, 7_200.0];

/// Computes per-pack target-tier residual excess above [`UattThresholds::for_tier`] (`PhaseLock` +
/// `LTAS_max` on non-muted packs), plus per-`stem_index` residual salience for upper-strip `z_head`
/// leverage cross-attention.
pub(super) fn compute_pack_residual_excesses(
    packs: &[StemEvalPack],
    prev_scores: &[StemModeScores],
    tier: Tier,
) -> (Vec<f64>, Option<usize>, Vec<(u16, f64)>) {
    let thresh = UattThresholds::for_tier(tier);
    let mut excesses = Vec::with_capacity(packs.len());
    let mut pivot_idx = None;
    let mut per_stem: Vec<(u16, f64)> = Vec::new();

    for (idx, (pk, sc)) in packs.iter().zip(prev_scores).enumerate() {
        if pk.is_star && pivot_idx.is_none() {
            pivot_idx = Some(idx);
        }
        let (summary, rms_db) = match (tier, sc.master.as_ref()) {
            (Tier::Pro | Tier::Ultra, Some(m)) => (m, sc.rms_db_master.unwrap_or(sc.rms_db_live)),
            _ => (&sc.live, sc.rms_db_live),
        };
        let excess = if rms_db <= -65.0 {
            0.0
        } else {
            let pl_ex = (summary.domains.phase_lock_db - thresh.phase_lock_db).max(0.0);
            let ltas_ex = (summary.domains.tone_ltas_db - thresh.ltas_max_db).max(0.0);
            pl_ex + 2.0 * ltas_ex
        };
        excesses.push(excess);
        if let Some(entry) = per_stem.iter_mut().find(|(id, _)| *id == pk.stem_index) {
            entry.1 = entry.1.max(excess);
        } else {
            per_stem.push((pk.stem_index, excess));
        }
    }
    (excesses, pivot_idx, per_stem)
}

fn locked_backbone_has_active_nl(model: &SonaV5ModelF64) -> bool {
    model.strips[0]
        .stages_s
        .iter()
        .any(|s| (0..4).any(|l| s.lin_mix[l] < 0.95 && s.drive[l] > 0.1))
}

/// Seeds newly unlocked upper-tier strips (`Full` `+1`, `Pro` `+2`, `Ultra` `+4`) with disjoint
/// `>= 0.25`-octave ERB peak quartets extracted from `attended_residuals`, staggered pre-clip
/// cutoffs (`±0.18 * s_local`), and geometric drive/input scales (`0.75 * 1.35^s_local`), preserving
/// lower tiers `0-ULP` locked (`ref[train.pipeline.offline-attention]`).
pub fn seed_upper_tier_strips_from_attended_residuals(
    locked_snapshot: &SonaV5ModelF64,
    saved_cb: &ControlBusAfarsV5Wire,
    tier: Tier,
    prev_tier: Tier,
    attended_residuals: &[(&[f64], &[f64], f64)],
    sample_rate_hz: f64,
    is_stereo: bool,
) -> SonaV5ModelF64 {
    let mut cand = locked_snapshot.clone();
    zero_init_additive_tier(&mut cand, tier);
    let new_strips: Vec<usize> = tier_new_strip_range(tier)
        .filter(|&s| s < SONA_V5_MAX_STRIPS)
        .collect();
    if new_strips.is_empty() {
        return cand;
    }

    let peak_quartets = allocate_non_collinear_upper_strip_peaks(
        attended_residuals,
        sample_rate_hz,
        new_strips.len(),
    );
    let has_nl = locked_backbone_has_active_nl(locked_snapshot);
    let base_nl_drive = locked_snapshot.strips[0]
        .stages_s
        .iter()
        .flat_map(|s| s.drive.iter().copied())
        .fold(0.0_f64, f64::max)
        .clamp(1.5, 4.0);
    let even_stagger = [0.0_f64, 0.35, -0.35, 0.55];

    for (s_local, &s_idx) in new_strips.iter().enumerate() {
        let strip = &mut cand.strips[s_idx];
        set_strip_unity_passthrough(strip);
        seed_strip_staggered_m_and_d(strip);

        let (pre_oct, drive_scale) = upper_strip_stagger_params(s_local);
        let base_mid = [0.5, 0.35, 0.25, 0.2];
        let base_side = [0.25, -0.2, 0.15, -0.1];
        for l in 0..4 {
            strip.w_in_mid[l] = (base_mid[l] * drive_scale).clamp(-4.0, 4.0);
            if is_stereo {
                strip.w_in_side[l] = (base_side[l] * drive_scale).clamp(-4.0, 4.0);
            }
        }

        let quartet = peak_quartets
            .get(s_local)
            .copied()
            .unwrap_or([200.0, 650.0, 2_100.0, 6_800.0]);
        let res_k = (0.70 / 1.25_f64.powi(s_local as i32)).clamp(0.32, 0.85);
        for st in 0..4 {
            let st_shift = 0.06 * (st as f64);
            for l in 0..4 {
                let fc_hz = if st == 2 {
                    (quartet[l] * (0.65 * pre_oct.exp2())).clamp(45.0, 14_000.0)
                } else {
                    (BASE_PRE_STAGE_FC_HZ[l] * (pre_oct + st_shift).exp2()).clamp(45.0, 14_000.0)
                };
                strip.stages_l[st].log2_fc_hz[l] =
                    fc_hz.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
                strip.stages_l[st].k[l] = res_k;
            }
            // Activate strictly passive pre-shaping (`|c_u| + |c_lp| + |c_bp| == 1.0`) so
            // `±0.18 * s_local` pre-clip octave stagger yields genuinely distinct strip spectra.
            match st {
                0 => {
                    strip.stages_l[st].c_u = [0.65; 4];
                    strip.stages_l[st].c_lp = [0.35; 4];
                    strip.stages_l[st].c_bp = [0.0; 4];
                }
                1 => {
                    strip.stages_l[st].c_u = [0.65; 4];
                    strip.stages_l[st].c_lp = [0.0; 4];
                    strip.stages_l[st].c_bp = [0.35; 4];
                }
                3 => {
                    strip.stages_l[st].c_u = [0.60; 4];
                    strip.stages_l[st].c_lp = [0.20; 4];
                    strip.stages_l[st].c_bp = [0.20; 4];
                }
                _ => {}
            }
        }
        for (l, &f_hz_raw) in quartet.iter().enumerate() {
            let f_hz = f_hz_raw.clamp(60.0, 14_000.0);
            strip.stages_l[4].log2_fc_hz[l] = f_hz.log2().clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
            strip.stages_l[4].k[l] = res_k;
            strip.stages_l[5].log2_fc_hz[l] = (f_hz * 1.15)
                .min(16_000.0)
                .log2()
                .clamp(MIN_LOG2_FC_HZ, MAX_LOG2_FC_HZ);
            strip.stages_l[5].k[l] = (res_k * 0.85).clamp(0.28, 0.85);
        }

        let strip_drive = (base_nl_drive * drive_scale).clamp(0.25, 12.0);
        for c in 0..3 {
            for l in 0..4 {
                strip.stages_s[c].drive[l] = strip_drive;
                if has_nl && s_local > 0 {
                    strip.stages_s[c].g_even[l] = even_stagger[s_local % even_stagger.len()];
                }
            }
        }
        if s_local > 0 {
            let mix_s0 = if has_nl { 0.0 } else { 1.0 };
            strip.stages_s[0].lin_mix = [mix_s0; 4];
            if has_nl {
                strip.stages_s[1].lin_mix = [0.25; 4];
            }
        }

        strip.w_ro_lr = [[0.0; 28]; 2];
        strip.w_ro_head = [[[0.0; 28]; 2]; 8];
    }

    let _ = snap_tier_to_exact_wire(&mut cand, tier);
    enforce_lower_tier_lock(&mut cand, locked_snapshot, prev_tier);
    *cand.control_bus = *saved_cb;
    cand
}

/// Evaluates previous-tier residuals on the top `<= 4` `1.5-Entmax`-attended packs (`alpha > 0.05`)
/// with a `0.30` `ReferencePivot` anchor floor and seeds non-collinear upper strips.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_attended_upper_tier_seed(
    locked_snapshot: &SonaV5ModelF64,
    saved_cb: &ControlBusAfarsV5Wire,
    tier: Tier,
    prev_tier: Tier,
    packs: &[StemEvalPack],
    prev_scores: &[StemModeScores],
    star: &AfarsControlStem<'_>,
    meta: &AfarsControlMeta,
    cfg: &AfarsTierBoostConfig,
) -> (SonaV5ModelF64, Vec<(u16, f64)>) {
    let (excesses, pivot_idx, stem_salience) =
        compute_pack_residual_excesses(packs, prev_scores, tier);
    let alphas = compute_cross_stem_residual_salience(&excesses, pivot_idx, RESIDUAL_PEAK_TAU);

    let mut ranked: Vec<(usize, f64)> = alphas
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, a)| a > ATTENDED_PACK_MIN_ALPHA)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(ATTENDED_PACK_MAX_COUNT);

    let prev_bin_opt = encode_v5_model_to_dnam_bin(locked_snapshot, prev_tier).ok();
    let prev_view_opt = prev_bin_opt
        .as_deref()
        .and_then(|b| DnamBinView::parse(b).ok());

    let mut residual_bufs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::with_capacity(ranked.len().max(1));
    if let Some(ref pview) = prev_view_opt {
        for &(p_idx, alpha) in &ranked {
            let pk = &packs[p_idx];
            let n_eval = pk
                .dry_l
                .len()
                .min(pk.target_l.len())
                .min(RESIDUAL_PSD_MAX_FRAMES);
            let w = pk.warmup.min(n_eval / 4);
            if n_eval <= w + 64 {
                continue;
            }
            let spec = VmSettingSpec {
                tier: prev_tier,
                sample_rate_hz: cfg.sample_rate_hz,
                master_mode: false,
                meta,
                switch_opts: &pk.switch_opts,
                u_norm: &pk.u_norm,
            };
            if let Some((yl, yr, _)) =
                eval_vm_at_setting(pview, &spec, &pk.dry_l[..n_eval], &pk.dry_r[..n_eval])
            {
                let rl: Vec<f64> = pk.target_l[w..n_eval]
                    .iter()
                    .zip(&yl[w..n_eval])
                    .map(|(&t, &y)| t - y)
                    .collect();
                let rr: Vec<f64> = pk.target_r[w..n_eval]
                    .iter()
                    .zip(&yr[w..n_eval])
                    .map(|(&t, &y)| t - y)
                    .collect();
                residual_bufs.push((rl, rr, alpha));
            }
        }
    }

    // Fallback to direct `ReferencePivot` forward residual if VM evaluation was unavailable.
    if residual_bufs.is_empty() {
        let n_star = star.aligned_len().min(RESIDUAL_PSD_MAX_FRAMES);
        let w = cfg.warmup_frames.min(n_star / 4);
        if n_star > w + 64 {
            let dl = &star.dry_l[..n_star];
            let dr = if cfg.is_stereo {
                &star.dry_r[..n_star]
            } else {
                dl
            };
            let tl = &star.target_l[..n_star];
            let tr = if cfg.is_stereo {
                &star.target_r[..n_star]
            } else {
                tl
            };
            if let Ok(prev_fwd) = eval_v5_model_forward(
                locked_snapshot,
                dl,
                dr,
                &SonaV5EvalConfig {
                    tier: prev_tier,
                    sample_rate_hz: cfg.sample_rate_hz,
                    oversample_factor: cfg.oversample_factor,
                    ..SonaV5EvalConfig::default()
                },
            ) {
                let rl: Vec<f64> = tl[w..n_star]
                    .iter()
                    .zip(&prev_fwd.out_l[w..n_star])
                    .map(|(&t, &y)| t - y)
                    .collect();
                let rr: Vec<f64> = tr[w..n_star]
                    .iter()
                    .zip(&prev_fwd.out_r[w..n_star])
                    .map(|(&t, &y)| t - y)
                    .collect();
                residual_bufs.push((rl, rr, 1.0));
            }
        }
    }

    let attended_refs: Vec<(&[f64], &[f64], f64)> = residual_bufs
        .iter()
        .map(|(l, r, a)| (l.as_slice(), r.as_slice(), *a))
        .collect();
    let cand = seed_upper_tier_strips_from_attended_residuals(
        locked_snapshot,
        saved_cb,
        tier,
        prev_tier,
        &attended_refs,
        cfg.sample_rate_hz,
        cfg.is_stereo,
    );
    (cand, stem_salience)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use crate::solver::afars::attention::symmetric_jacobi_eigen_sorted;
    use crate::solver::varpro::{extract_v5_basis_matrix_1x, strip_basis_col_offset};

    use super::*;

    fn numerical_rank_from_basis_cols(
        phi: &crate::solver::varpro::SonaV5BasisMatrix,
        strip_range: core::ops::Range<usize>,
        warmup: usize,
    ) -> usize {
        let cols: Vec<usize> = strip_range
            .flat_map(|s| {
                let off = strip_basis_col_offset(s);
                off..(off + 28)
            })
            .collect();
        let d = cols.len();
        let mut gram = vec![0.0_f64; d * d];
        for r in 0..d {
            let cr = &phi.col_l(cols[r])[warmup..];
            for c in r..d {
                let cc = &phi.col_l(cols[c])[warmup..];
                let dot: f64 = cr.iter().zip(cc).map(|(&a, &b)| a * b).sum();
                gram[r * d + c] = dot;
                gram[c * d + r] = dot;
            }
        }
        let eig = symmetric_jacobi_eigen_sorted(&gram, d);
        let top = eig.first().map_or(0.0, |p| p.0);
        if top <= 1.0e-18 {
            return 0;
        }
        eig.iter().filter(|&&(ev, _)| ev > top * 1.0e-6).count()
    }

    #[test]
    fn test_non_collinear_pro_and_ultra_seeding_strictly_expands_basis_rank() {
        let sr = 48_000.0;
        let n = 4_096;
        // Broadband LCG white-noise excitation (`rank >> 112`) so Pro (`56`) and Ultra (`112`)
        // strip bases are not limited by a narrow multisine tone count.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let dry: Vec<f64> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
                0.7 * (2.0 * u - 1.0)
            })
            .collect();
        let _ = TAU;

        let mut locked = SonaV5ModelF64::new(sr);
        locked.oversample_factor = 1;
        set_strip_unity_passthrough(&mut locked.strips[0]);
        locked.strips[0].stages_s[0].lin_mix = [0.0; 4];
        locked.strips[0].stages_s[0].drive = [2.5; 4];
        let cb = *locked.control_bus;

        // Pro (+2 strips = 56 cols) vs collinear identical-strip baseline.
        let pro_noncol = seed_upper_tier_strips_from_attended_residuals(
            &locked,
            &cb,
            Tier::Pro,
            Tier::Full,
            &[(&dry[128..], &dry[128..], 1.0)],
            sr,
            false,
        );
        let mut pro_collinear = pro_noncol.clone();
        pro_collinear.strips[3] = pro_collinear.strips[2];

        let cfg_pro = SonaV5EvalConfig {
            tier: Tier::Pro,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let phi_pro_nc = extract_v5_basis_matrix_1x(&pro_noncol, &dry, &dry, &cfg_pro).unwrap();
        let phi_pro_col = extract_v5_basis_matrix_1x(&pro_collinear, &dry, &dry, &cfg_pro).unwrap();
        let rank_pro_nc = numerical_rank_from_basis_cols(&phi_pro_nc, 2..4, 128);
        let rank_pro_col = numerical_rank_from_basis_cols(&phi_pro_col, 2..4, 128);
        assert!(
            rank_pro_nc > rank_pro_col + 10,
            "Pro non-collinear rank ({rank_pro_nc}) must strictly exceed collinear baseline ({rank_pro_col})"
        );

        // Ultra (+4 strips = 112 cols) strictly exceeds single-strip collinear ceiling.
        let ultra_noncol = seed_upper_tier_strips_from_attended_residuals(
            &pro_noncol,
            &cb,
            Tier::Ultra,
            Tier::Pro,
            &[(&dry[128..], &dry[128..], 1.0)],
            sr,
            false,
        );
        let cfg_ultra = SonaV5EvalConfig {
            tier: Tier::Ultra,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let phi_ultra = extract_v5_basis_matrix_1x(&ultra_noncol, &dry, &dry, &cfg_ultra).unwrap();
        let rank_ultra_1strip = numerical_rank_from_basis_cols(&phi_ultra, 4..5, 128);
        let rank_ultra_4strip = numerical_rank_from_basis_cols(&phi_ultra, 4..8, 128);
        assert!(
            rank_ultra_4strip > rank_ultra_1strip * 2,
            "Ultra 4-strip rank ({rank_ultra_4strip}) must expand well beyond 1-strip rank ({rank_ultra_1strip})"
        );
    }
}
