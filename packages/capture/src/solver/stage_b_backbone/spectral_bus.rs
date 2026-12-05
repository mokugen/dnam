#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! 100% data-driven universal spectral control bus (`TPT-SVF` partition-of-unity `LP`/`BP`/`HP` +
//! `c_u` across dedicated `Arena 0` `PolyADAA1` lanes into `pre_conv` with zero unmodulated
//! bypass) for parametric EQ, tone, and voicing controls discovered strictly from off-center
//! `STMC` wet audio divergence (`REQ-1.6`, `REQ-1.9`).

mod builder;
mod pivot;

use builder::{
    SpectralBusCandSpec, eval_vm_lite_ultra_uatt, new_spectral_bus_uatt_cache,
    solve_spectral_bus_candidate,
};
pub(crate) use pivot::detect_offcenter_spectral_pivot_hz;
#[cfg(test)]
use pivot::{MAX_PIVOT_HZ, MIN_PIVOT_HZ};

use dnam_engine::schema::DnamError;
use dnam_train::perceptual::UattFastCertMetrics;
use dnam_train::{SonaModelF64, StereoTrainingPairs, TrainRunner};

const DEDICATED_ADAA_DRIVE: f64 = 1.0 / 32.0;
const DEDICATED_PRE_DIR_WEIGHT: f64 = -24.0;
const DEDICATED_PRE_BAND_WEIGHT: f64 = 48.0;
const HYBRID_OS2X_MIN_PHASE_IMPROVE_DB: f64 = 1.0;
const HYBRID_OS2X_MIN_LTAS_IMPROVE_DB: f64 = 0.03;
const HYBRID_OS2X_MIN_DYN_IMPROVE_DB: f64 = 0.05;
const HYBRID_OS2X_MAX_PHASE_REGRESS_DB: f64 = 0.5;
const HYBRID_OS2X_MAX_LTAS_REGRESS_DB: f64 = 0.03;
const HYBRID_OS2X_MAX_DYN_REGRESS_DB: f64 = 0.05;
const PURE_PARSIMONY_PHASE_MARGIN_DB: f64 = 3.5;
const PURE_PARSIMONY_LTAS_MARGIN_DB: f64 = 0.08;
const PURE_PARSIMONY_DYN_MARGIN_DB: f64 = 0.08;
const BASE_COMMIT_PHASE_REGRESS_DB: f64 = 2.0;
const BASE_COMMIT_LTAS_REGRESS_DB: f64 = 0.08;
const BASE_COMMIT_DYN_REGRESS_DB: f64 = 0.08;

const _: () = assert!(
    DEDICATED_ADAA_DRIVE > 0.0
        && DEDICATED_ADAA_DRIVE <= 0.125
        && DEDICATED_PRE_DIR_WEIGHT < 0.0
        && DEDICATED_PRE_DIR_WEIGHT >= -64.0
        && DEDICATED_PRE_BAND_WEIGHT == -2.0 * DEDICATED_PRE_DIR_WEIGHT
        && DEDICATED_PRE_BAND_WEIGHT <= 64.0
        && HYBRID_OS2X_MIN_PHASE_IMPROVE_DB > 0.0
        && HYBRID_OS2X_MIN_LTAS_IMPROVE_DB > 0.0
        && HYBRID_OS2X_MIN_DYN_IMPROVE_DB > 0.0
        && HYBRID_OS2X_MAX_PHASE_REGRESS_DB > 0.0
        && HYBRID_OS2X_MAX_LTAS_REGRESS_DB > 0.0
        && HYBRID_OS2X_MAX_DYN_REGRESS_DB > 0.0
        && PURE_PARSIMONY_PHASE_MARGIN_DB > 0.0
        && PURE_PARSIMONY_LTAS_MARGIN_DB > 0.0
        && PURE_PARSIMONY_DYN_MARGIN_DB > 0.0
        && BASE_COMMIT_PHASE_REGRESS_DB > 0.0
        && BASE_COMMIT_LTAS_REGRESS_DB > 0.0
        && BASE_COMMIT_DYN_REGRESS_DB > 0.0
);

#[inline]
fn uatt_is_finite(m: &UattFastCertMetrics) -> bool {
    m.phase_lock_db.is_finite() && m.tone_ltas_db.is_finite() && m.dyn_env_db.is_finite()
}

#[inline]
fn uatt_pair_finite(pair: &[UattFastCertMetrics; 2]) -> bool {
    uatt_is_finite(&pair[0]) && uatt_is_finite(&pair[1])
}

#[inline]
fn tier_within_margin(
    cand: &UattFastCertMetrics,
    ref_m: &UattFastCertMetrics,
    phase_tol: f64,
    ltas_tol: f64,
    dyn_tol: f64,
) -> bool {
    cand.phase_lock_db <= ref_m.phase_lock_db + phase_tol
        && cand.tone_ltas_db <= ref_m.tone_ltas_db + ltas_tol
        && cand.dyn_env_db <= ref_m.dyn_env_db + dyn_tol
}

#[inline]
fn should_adopt_os2x(cand_2x: &[UattFastCertMetrics; 2], cur: &[UattFastCertMetrics; 2]) -> bool {
    if !uatt_pair_finite(cand_2x) {
        return false;
    }
    if !uatt_pair_finite(cur) {
        return true;
    }
    let lite_safe = tier_within_margin(
        &cand_2x[0],
        &cur[0],
        HYBRID_OS2X_MAX_PHASE_REGRESS_DB,
        HYBRID_OS2X_MAX_LTAS_REGRESS_DB,
        HYBRID_OS2X_MAX_DYN_REGRESS_DB,
    );
    let ultra_safe = tier_within_margin(
        &cand_2x[1],
        &cur[1],
        HYBRID_OS2X_MAX_PHASE_REGRESS_DB,
        HYBRID_OS2X_MAX_LTAS_REGRESS_DB,
        HYBRID_OS2X_MAX_DYN_REGRESS_DB,
    );
    let ultra_improves = cand_2x[1].phase_lock_db
        < cur[1].phase_lock_db - HYBRID_OS2X_MIN_PHASE_IMPROVE_DB
        || cand_2x[1].tone_ltas_db < cur[1].tone_ltas_db - HYBRID_OS2X_MIN_LTAS_IMPROVE_DB
        || cand_2x[1].dyn_env_db < cur[1].dyn_env_db - HYBRID_OS2X_MIN_DYN_IMPROVE_DB;
    lite_safe && ultra_safe && ultra_improves
}

#[inline]
fn should_prefer_pure(
    cand1: &[UattFastCertMetrics; 2],
    best_hybrid: &[UattFastCertMetrics; 2],
) -> bool {
    if !uatt_pair_finite(cand1) {
        return false;
    }
    if !uatt_pair_finite(best_hybrid) {
        return true;
    }
    (0..2).all(|t| {
        tier_within_margin(
            &cand1[t],
            &best_hybrid[t],
            PURE_PARSIMONY_PHASE_MARGIN_DB,
            PURE_PARSIMONY_LTAS_MARGIN_DB,
            PURE_PARSIMONY_DYN_MARGIN_DB,
        )
    })
}

#[inline]
fn should_commit_spectral_bus(
    chosen: &[UattFastCertMetrics; 2],
    base_uatt: &[UattFastCertMetrics; 2],
) -> bool {
    if !uatt_pair_finite(chosen) {
        return false;
    }
    if !uatt_pair_finite(base_uatt) {
        return true;
    }
    let lite_ok = chosen[0].phase_lock_db <= base_uatt[0].phase_lock_db.max(-20.0) + 6.0;
    let ultra_ok = chosen[1].phase_lock_db
        <= base_uatt[1].phase_lock_db.max(-24.0) + 2.0 * BASE_COMMIT_PHASE_REGRESS_DB
        && chosen[1].tone_ltas_db
            <= base_uatt[1].tone_ltas_db.max(0.20) + 3.0 * BASE_COMMIT_LTAS_REGRESS_DB
        && chosen[1].dyn_env_db
            <= base_uatt[1].dyn_env_db.max(0.25) + 3.0 * BASE_COMMIT_DYN_REGRESS_DB;
    lite_ok && ultra_ok
}

/// Configures a 4-block `Arena 0` partition-of-unity `TPT-SVF` + `tone_dir` spectral control bus
/// routed strictly into `pre_conv` (`w_ro[l][0..2]`) using a two-stage parsimonious solver over
/// `UattCertTargetCache` (`phase_lock_db`, `tone_ltas_db`, `dyn_env_db` across `Lite` and `Ultra`,
/// zero floor-based early exit per `r[qual.tiers.floors-not-stopping-criteria]`).
pub(super) fn try_apply_spectral_control_bus_pass3_with_options(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    pivot_hz: f64,
    skip_spectral_refine: bool,
) -> Result<bool, DnamError> {
    let mut cache = new_spectral_bus_uatt_cache(pairs, warmup, model.sample_rate_hz)?;
    let base_uatt = eval_vm_lite_ultra_uatt(model, pairs, warmup, &mut cache)?;

    let (cand1, u1) = solve_spectral_bus_candidate(
        runner,
        model,
        SpectralBusCandSpec {
            pairs,
            warmup,
            pivot_hz,
            clear_non_bus_core: true,
            os2x: false,
            skip_spectral_refine,
        },
        &mut cache,
    )?;

    let (cand2_1x, u2_1x) = solve_spectral_bus_candidate(
        runner,
        model,
        SpectralBusCandSpec {
            pairs,
            warmup,
            pivot_hz,
            clear_non_bus_core: false,
            os2x: false,
            skip_spectral_refine,
        },
        &mut cache,
    )?;
    let (mut best_hybrid, mut best_hybrid_uatt) = (cand2_1x, u2_1x);
    if !skip_spectral_refine && model.oversample_upper_tiers_2x {
        let (cand2_2x, u2_2x) = solve_spectral_bus_candidate(
            runner,
            model,
            SpectralBusCandSpec {
                pairs,
                warmup,
                pivot_hz,
                clear_non_bus_core: false,
                os2x: true,
                skip_spectral_refine,
            },
            &mut cache,
        )?;
        if should_adopt_os2x(&u2_2x, &best_hybrid_uatt) {
            best_hybrid = cand2_2x;
            best_hybrid_uatt = u2_2x;
        }
    }

    let (chosen, chosen_uatt) = if should_prefer_pure(&u1, &best_hybrid_uatt) {
        (cand1, u1)
    } else {
        (best_hybrid, best_hybrid_uatt)
    };

    if should_commit_spectral_bus(&chosen_uatt, &base_uatt) {
        *model = chosen;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::directory::{StmcTrajectoryWindow, build_proj_stmc_capsule};
    use crate::proj::schema::{DnamProjManifest, StemProvenance, StemRegistryEntry};
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER, STMC_FLAG_STEREO};
    use dnam_train::control::{
        StageTargetBounds, StageTargetSolveConfig, StageTargetSolveInput,
        solve_point_stage_targets_adjoint,
    };
    use dnam_train::losses::canonical_ltas_33_centers_hz;
    use dnam_train::perceptual::UattEvaluator;
    use dnam_train::{
        Pass5EmitConfig, SsBroydenConfig, UattLossWeights, encode_model_to_dnam_bin,
        run_pass1_probe, run_pass3_varpro_readout,
    };
    use dnam_vm::control::STAGE_TARGET_SLOTS;
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;
    use zerocopy::IntoBytes;

    fn make_stem_entry(id: &str, chunk_id: u32, is_star: bool) -> StemRegistryEntry {
        StemRegistryEntry {
            stem_id: id.to_string(),
            chunk_id,
            enabled: true,
            is_star_center: is_star,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "1".repeat(64),
                num_frames: 4_096,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        }
    }

    fn make_stmc_payload(chunk_id: u16, flags: u16, wet_lr: &[[f32; 2]]) -> Vec<u8> {
        let frames = 96_000_usize;
        let mut raw = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let [l, r] = wet_lr[i % wet_lr.len()];
            raw.push(l);
            raw.push(r);
        }
        let win = [StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 1,
            active_opt: chunk_id as u8,
            u_phys: f32::from(chunk_id),
            window_weight: 1.0,
            emr_velocity: 0.0,
        }];
        build_proj_stmc_capsule(
            chunk_id,
            flags,
            1.0,
            0.0,
            &[0; 88],
            0,
            &win,
            &[0; 4_096],
            raw.as_bytes(),
        )
        .expect("build test stmc")
    }

    #[test]
    fn test_detect_offcenter_spectral_pivot_and_pass3_spectral_bus() {
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let centers = canonical_ltas_33_centers_hz();
        let dry_lr: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let mut s = 0.0_f64;
                for (k, &fc) in centers.iter().enumerate() {
                    s += (TAU * fc * t + 0.31 * (k as f64)).sin();
                }
                let x = (0.045 * s) as f32;
                [x, x]
            })
            .collect();
        let star_wet: Vec<[f32; 2]> = dry_lr.iter().map(|&[l, r]| [0.8 * l, 0.8 * r]).collect();
        let gain_wet: Vec<[f32; 2]> = dry_lr.iter().map(|&[l, r]| [0.35 * l, 0.35 * r]).collect();

        // 1-pole lowpass around ~1.2 kHz creates significant spectral-shape divergence vs flat.
        let alpha = (-TAU * 1_200.0 / sr).exp() as f32;
        let mut lp_state = 0.0_f32;
        let lp_wet: Vec<[f32; 2]> = dry_lr
            .iter()
            .map(|&[l, _]| {
                lp_state = (1.0 - alpha) * 0.8 * l + alpha * lp_state;
                [lp_state, lp_state]
            })
            .collect();

        let mut manifest = DnamProjManifest::default_reference();
        let sw_def: dnam_engine::schema::ControlSchemaDef =
            serde_json::from_value(serde_json::json!({
                "id": "voicing",
                "name": "Voicing",
                "type": "switch",
                "declared_options": ["Flat", "Dark"],
                "active_options": ["Flat", "Dark"],
                "default": "Flat"
            }))
            .unwrap();
        manifest.base.controls_schema.push(sw_def);
        manifest.stems_registry = vec![
            make_stem_entry("star", 0, true),
            make_stem_entry("gain_only", 1, false),
        ];
        let mut stmc_by_id = BTreeMap::new();
        stmc_by_id.insert(
            0,
            make_stmc_payload(
                0,
                STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER | STMC_FLAG_STEREO,
                &star_wet,
            ),
        );
        stmc_by_id.insert(
            1,
            make_stmc_payload(1, STMC_FLAG_ENABLED | STMC_FLAG_STEREO, &gain_wet),
        );
        assert_eq!(
            detect_offcenter_spectral_pivot_hz(&manifest, &stmc_by_id, &star_wet, n),
            None,
            "pure broadband gain change must not trigger spectral pivot"
        );

        stmc_by_id.insert(
            1,
            make_stmc_payload(1, STMC_FLAG_ENABLED | STMC_FLAG_STEREO, &lp_wet),
        );
        let pivot = detect_offcenter_spectral_pivot_hz(&manifest, &stmc_by_id, &star_wet, n)
            .expect("1-pole LP voicing shift must yield spectral pivot");
        assert!(
            (MIN_PIVOT_HZ..=MAX_PIVOT_HZ).contains(&pivot),
            "pivot={pivot}"
        );

        let in_l: Vec<f64> = dry_lr.iter().map(|&[l, _]| f64::from(l)).collect();
        let in_r: Vec<f64> = dry_lr.iter().map(|&[_, r]| f64::from(r)).collect();
        let tgt_l: Vec<f64> = star_wet.iter().map(|&[l, _]| f64::from(l)).collect();
        let tgt_r: Vec<f64> = star_wet.iter().map(|&[_, r]| f64::from(r)).collect();

        let runner = TrainRunner::cpu();
        let mut model = run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr, 128, 32)
            .map_or_else(|_| SonaModelF64::new(sr), |p| p.1);
        model.oversample_upper_tiers_2x = false;
        let _ = run_pass3_varpro_readout(&runner, &mut model, &in_l, &in_r, &tgt_l, &tgt_r, 128);

        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let applied = try_apply_spectral_control_bus_pass3_with_options(
            &runner, &mut model, &pairs, 128, pivot, false,
        )
        .expect("spectral control bus pass3 should succeed");
        assert!(
            applied,
            "expected spectral control bus commit on flat target"
        );
        assert_eq!(model.direct_s2_u_gain, [0.0, 0.0]);
        assert_eq!(model.pre_conv_u_gain, [0.0, 0.0]);
        let mut cache = new_spectral_bus_uatt_cache(&pairs, 128, sr).unwrap();
        let [m_l, m_u] = eval_vm_lite_ultra_uatt(&model, &pairs, 128, &mut cache).unwrap();
        assert!(
            m_l.phase_lock_db < -40.0 && m_u.phase_lock_db < -40.0,
            "uatt=({:?}, {:?})",
            m_l.phase_lock_db,
            m_u.phase_lock_db
        );

        // Verify exact zero-bypass weights and zeroed ParaLRU across dedicated Arena 0 bus lanes.
        let mut bus_w = [0.0_f64; 4];
        for q in 0..4 {
            let l_q = (0..4)
                .find(|&l| model.w_ro[q * 4 + l][0].abs() > 0.5)
                .expect("dedicated bus lane must carry nonzero w_ro[0]");
            assert_eq!(model.core_quads[q].lru_alpha_rel[l_q], 0.0);
            assert_eq!(model.core_quads[q].lru_alpha_atk[l_q], 1.0);
            bus_w[q] = model.w_ro[q * 4 + l_q][0];
        }
        assert_eq!(
            bus_w,
            [
                DEDICATED_PRE_BAND_WEIGHT,
                DEDICATED_PRE_BAND_WEIGHT,
                DEDICATED_PRE_BAND_WEIGHT,
                DEDICATED_PRE_DIR_WEIGHT,
            ]
        );

        let bin_base = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let in_l32: Vec<f32> = dry_lr.iter().map(|lr| lr[0]).collect();

        // Sweeping block 3 ADAA slot t[5] alters balance smoothly via dedicated direct bus lane.
        let mut st_dark = [0.0_f32; STAGE_TARGET_SLOTS];
        st_dark[5] = -1.2;
        let mut vm_dark =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_base, Tier::Lite, sr as f32)
                .unwrap();
        vm_dark.reset_with_latched_stage_targets(&st_dark, &[0.0; 8]);
        let lat_dark = vm_dark.get_latency_samples();
        let mut in_dark = in_l32.clone();
        in_dark.resize(n + lat_dark, 0.0);
        let (mut dl, mut dr) = (vec![0.0_f32; n + lat_dark], vec![0.0_f32; n + lat_dark]);
        vm_dark
            .process_block(&in_dark, &in_dark, &mut dl, &mut dr)
            .unwrap();
        let mut star_sq = 0.0_f64;
        let mut diff_sq = 0.0_f64;
        for t in 128..n {
            star_sq += tgt_l[t] * tgt_l[t];
            diff_sq += (tgt_l[t] - f64::from(dl[t + lat_dark])).powi(2);
        }
        let dark_diff_esr = 10.0 * (diff_sq / star_sq.max(1.0e-18)).max(1.0e-16).log10();
        assert!(
            dark_diff_esr > -20.0,
            "t[5] modulation must alter response relative to StarCenter (got {dark_diff_esr})"
        );

        // Switch voicing check: pole = 0.45 1-pole LP target over 1,024 samples with adjoint solve.
        let mut pole45_wet = vec![[0.0_f32; 2]; n];
        let mut st45 = 0.0_f64;
        for (i, &[dl, _]) in dry_lr.iter().enumerate() {
            st45 = 0.55 * (0.8 * f64::from(dl)) + 0.45 * st45;
            pole45_wet[i] = [st45 as f32, st45 as f32];
        }
        stmc_by_id.insert(
            1,
            make_stmc_payload(1, STMC_FLAG_ENABLED | STMC_FLAG_STEREO, &pole45_wet),
        );
        let pivot45 = detect_offcenter_spectral_pivot_hz(&manifest, &stmc_by_id, &star_wet, n)
            .expect("pole=0.45 LP switch must yield spectral pivot");
        assert!(
            pivot45 >= 3_000.0,
            "expected >= 3 kHz pivot45, got {pivot45}"
        );

        // Non-stationary LF-then-HF broadband gain change (>= 12,288 frames) must return None.
        let n_ns = 12_288_usize;
        let ns_star: Vec<[f32; 2]> = (0..n_ns)
            .map(|i| {
                let t = (i as f64) / sr;
                let s = if i < n_ns / 3 {
                    0.25 * (TAU * 120.0 * t).sin() + 0.20 * (TAU * 280.0 * t).sin()
                } else {
                    0.25 * (TAU * 2_400.0 * t).sin() + 0.20 * (TAU * 6_000.0 * t).sin()
                } as f32;
                [s, s]
            })
            .collect();
        let ns_gain: Vec<[f32; 2]> = ns_star.iter().map(|&[l, r]| [0.4 * l, 0.4 * r]).collect();
        let mut ns_stmc = BTreeMap::new();
        ns_stmc.insert(
            0,
            make_stmc_payload(
                0,
                STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER | STMC_FLAG_STEREO,
                &ns_star,
            ),
        );
        ns_stmc.insert(
            1,
            make_stmc_payload(1, STMC_FLAG_ENABLED | STMC_FLAG_STEREO, &ns_gain),
        );
        assert_eq!(
            detect_offcenter_spectral_pivot_hz(&manifest, &ns_stmc, &ns_star, n_ns),
            None
        );
        let mut model45 = run_pass1_probe(&in_l, &in_r, &tgt_l, &tgt_r, sr, 128, 32)
            .map_or_else(|_| SonaModelF64::new(sr), |p| p.1);
        model45.oversample_upper_tiers_2x = false;
        assert!(
            try_apply_spectral_control_bus_pass3_with_options(
                &runner,
                &mut model45,
                &pairs,
                128,
                pivot45,
                false,
            )
            .unwrap()
        );

        let n_adj = 1_024_usize;
        let pole45_l: Vec<f64> = pole45_wet[..n_adj]
            .iter()
            .map(|lr| f64::from(lr[0]))
            .collect();
        let pole45_r: Vec<f64> = pole45_wet[..n_adj]
            .iter()
            .map(|lr| f64::from(lr[1]))
            .collect();
        let cfg = StageTargetSolveConfig {
            active_slots: (0..31).collect(),
            tier: Tier::Ultra,
            warmup_frames: 128,
            loss_weights: UattLossWeights {
                w_phase_lock: 0.45,
                w_ltas_erb: 4.0,
                w_rba: 4.0,
                w_mse: 0.40,
                ..UattLossWeights::zero()
            },
            barrier_weight: 0.0,
            l2_reg: 1.0e-6,
            opt: SsBroydenConfig {
                max_iters: 60,
                max_line_search: 8,
                rel_tol: 1.0e-6,
                patience: 6,
                ..SsBroydenConfig::default()
            },
            vm_micro_polish_iters: 0,
            ..StageTargetSolveConfig::default()
        };
        let bounds = StageTargetBounds::canonical(false, 16.0);
        let rep = solve_point_stage_targets_adjoint(
            &StageTargetSolveInput {
                runner: &runner,
                base: &model45,
                in_l: &in_l[..n_adj],
                in_r: &in_r[..n_adj],
                target_l: &pole45_l,
                target_r: &pole45_r,
                init_targets: &[0.0; 32],
                z_stage: &[0.0; 8],
                bounds: &bounds,
            },
            &cfg,
            None,
        )
        .expect("pole=0.45 adjoint solve should succeed");

        let bin45 = encode_model_to_dnam_bin(
            &model45,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let mut st32 = [0.0_f32; STAGE_TARGET_SLOTS];
        for (dst, &src) in st32[..STAGE_TARGET_SLOTS - 1]
            .iter_mut()
            .zip(&rep.stage_targets)
        {
            *dst = if src.is_finite() { src as f32 } else { 0.0 };
        }
        let tgt_full: Vec<f64> = pole45_wet.iter().map(|lr| f64::from(lr[0])).collect();
        let dry_f64: Vec<f64> = in_l32.iter().copied().map(f64::from).collect();
        let uatt_eval = UattEvaluator::new(
            &dry_f64[128..],
            &tgt_full[128..],
            &tgt_full[128..],
            sr,
            0.0,
            false,
        )
        .expect("uatt evaluator");
        for tier in [Tier::Lite, Tier::Ultra] {
            let mut vm45 =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin45, tier, sr as f32).unwrap();
            vm45.reset_with_latched_stage_targets(&st32, &[0.0; 8]);
            let lat45 = vm45.get_latency_samples();
            let mut in_pad = in_l32.clone();
            in_pad.resize(n + lat45, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; n + lat45], vec![0.0_f32; n + lat45]);
            vm45.process_block(&in_pad, &in_pad, &mut ol, &mut or)
                .unwrap();
            let mdl_f64: Vec<f64> = ol[lat45..lat45 + n]
                .iter()
                .copied()
                .map(f64::from)
                .collect();
            let rep = uatt_eval
                .evaluate(tier, &mdl_f64[128..], &mdl_f64[128..], false)
                .expect("uatt eval");
            assert!(
                rep.domains.phase_lock_db < -24.0 && rep.domains.tone_ltas_db < 0.5,
                "expected zero-bypass pre_conv bus on {tier:?} to solve pole=0.45 LP cleanly, got phase_lock={:.2} dB, tone_ltas={:.3} dB",
                rep.domains.phase_lock_db,
                rep.domains.tone_ltas_db
            );
        }
    }

    #[test]
    fn test_spectral_bus_hybrid_fallback_on_heavy_nonlinear_target() {
        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.16 * (TAU * 130.0 * t).sin()
                    + 0.12 * (TAU * 310.0 * t).sin()
                    + 0.08 * (TAU * 720.0 * t).sin()
                    + 0.05 * (TAU * 1_480.0 * t).sin()
            })
            .collect();
        let in_r = in_l.clone();
        let tgt_l: Vec<f64> = in_l.iter().map(|&x| 0.65 * (4.0 * x).tanh()).collect();
        let tgt_r = tgt_l.clone();

        let mut model = SonaModelF64::new(sr);
        model.oversample_upper_tiers_2x = false;
        model.active_fir_taps = 64;
        model.core_quads[0].tone_dir = [1.0, 0.0, 0.0, 0.0];
        model.core_quads[0].adaa_drive[0] = 3.0;
        model.core_quads[0].in_mid_weight = [1.0; 4];
        model.core_quads[0].in_side_weight = [1.0; 4];

        let runner = TrainRunner::cpu();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_r,
            target_l: &tgt_l,
            target_r: &tgt_r,
        };
        let applied = try_apply_spectral_control_bus_pass3_with_options(
            &runner, &mut model, &pairs, 128, 1_000.0, false,
        )
        .expect("hybrid fallback should succeed");
        assert!(applied, "expected Stage 2 hybrid spectral bus commit");
        assert_eq!(model.direct_s2_u_gain, [0.0, 0.0]);
        assert_eq!(model.pre_conv_u_gain, [0.0, 0.0]);
        assert!(
            (model.core_quads[0].adaa_drive[0] - 3.0).abs() < 1.0e-9,
            "Stage 2 hybrid must preserve non-bus nonlinear lane adaa_drive"
        );
        let mut cache = new_spectral_bus_uatt_cache(&pairs, 128, sr).unwrap();
        let [_m_l, m_u] = eval_vm_lite_ultra_uatt(&model, &pairs, 128, &mut cache).unwrap();
        assert!(
            m_u.phase_lock_db < -20.0,
            "phase_lock_u={}",
            m_u.phase_lock_db
        );
    }

    #[test]
    fn test_spectral_bus_broadband_ltas_and_unseen_drive_switch_clearance() {
        use dnam_train::solver::pass2_opt::{Pass2OptConfig, run_pass2_optimize};

        let n = 4_096_usize;
        let sr = 48_000.0_f64;
        let mut dry = vec![0.0_f32; n];
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        for (i, d) in dry.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let white = ((rng >> 11) as f64 / ((1_u64 << 53) as f64)) * 2.0 - 1.0;
            let s = 0.14 * white
                + 0.18 * (TAU * 110.0 * t).sin()
                + 0.12 * (TAU * 440.0 * t).sin()
                + 0.10 * (TAU * 2_200.0 * t).sin()
                + 0.08 * (TAU * 7_500.0 * t).sin();
            let env = if i % 1024 < 512 { 1.0 } else { 0.25 };
            *d = (s * env) as f32;
        }
        let render_synth = |u0: f64, sw: u8| -> Vec<f32> {
            let gain = 0.65 + 0.25 * u0;
            let mut lp = 0.0_f64;
            dry.iter()
                .map(|&x| {
                    let g = gain * f64::from(x);
                    let nl = g - 0.04 * g * g * g;
                    let y = if sw == 1 {
                        lp = 0.55 * nl + 0.45 * lp;
                        lp
                    } else {
                        nl
                    };
                    y as f32
                })
                .collect()
        };
        let star_wet = render_synth(0.0, 0);
        let sw_wet = render_synth(0.0, 1);
        let u5_wet = render_synth(0.5, 0);
        let unseen_sw_wet = render_synth(0.37, 1);

        let in_l: Vec<f64> = dry.iter().map(|&x| f64::from(x)).collect();
        let tgt_l: Vec<f64> = star_wet.iter().map(|&x| f64::from(x)).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let runner = TrainRunner::cpu();
        let mut model = run_pass1_probe(&in_l, &in_l, &tgt_l, &tgt_l, sr, 256, 32)
            .map_or_else(|_| SonaModelF64::new(sr), |p| p.1);
        let _ = run_pass2_optimize(
            &runner,
            &mut model,
            &pairs,
            Pass2OptConfig {
                warmup_frames: 256,
                num_prescreen_seeds: 4,
                top_k_seeds: 1,
                max_epochs: 1,
                adamw_steps: 2,
                ssbroyden_block_iters: 1,
                diminishing_patience: 1,
                qat_polish_steps: 0,
                use_progressive_matryoshka: false,
                use_pcgrad: false,
                ..Pass2OptConfig::default()
            },
            None,
        );
        let mut cache = new_spectral_bus_uatt_cache(&pairs, 256, sr).unwrap();
        let (cand1, _) = solve_spectral_bus_candidate(
            &runner,
            &model,
            SpectralBusCandSpec {
                pairs: &pairs,
                warmup: 256,
                pivot_hz: 4_500.0,
                clear_non_bus_core: true,
                os2x: false,
                skip_spectral_refine: false,
            },
            &mut cache,
        )
        .unwrap();

        let sw_l: Vec<f64> = sw_wet.iter().map(|&x| f64::from(x)).collect();
        let u5_l: Vec<f64> = u5_wet.iter().map(|&x| f64::from(x)).collect();
        let unseen_l: Vec<f64> = unseen_sw_wet.iter().map(|&x| f64::from(x)).collect();
        let cfg = StageTargetSolveConfig {
            active_slots: (0..31).collect(),
            tier: Tier::Ultra,
            warmup_frames: 256,
            loss_weights: UattLossWeights {
                w_mse: 0.45,
                w_phase_lock: 0.55,
                w_ltas_erb: 2.5,
                w_rba: 2.0,
                ..UattLossWeights::zero()
            },
            barrier_weight: 0.0,
            l2_reg: 1.0e-6,
            opt: SsBroydenConfig {
                max_iters: 32,
                max_line_search: 6,
                rel_tol: 1.0e-5,
                patience: 4,
                ..SsBroydenConfig::default()
            },
            vm_micro_polish_iters: 0,
            ..StageTargetSolveConfig::default()
        };
        let bounds = StageTargetBounds::canonical(false, 16.0);
        let rep_sw = solve_point_stage_targets_adjoint(
            &StageTargetSolveInput {
                runner: &runner,
                base: &cand1,
                in_l: &in_l[..2_048],
                in_r: &in_l[..2_048],
                target_l: &sw_l[..2_048],
                target_r: &sw_l[..2_048],
                init_targets: &[0.0; 32],
                z_stage: &[0.0; 8],
                bounds: &bounds,
            },
            &cfg,
            None,
        )
        .unwrap();
        let rep_u5 = solve_point_stage_targets_adjoint(
            &StageTargetSolveInput {
                runner: &runner,
                base: &cand1,
                in_l: &in_l[..2_048],
                in_r: &in_l[..2_048],
                target_l: &u5_l[..2_048],
                target_r: &u5_l[..2_048],
                init_targets: &[0.0; 32],
                z_stage: &[0.0; 8],
                bounds: &bounds,
            },
            &cfg,
            None,
        )
        .unwrap();
        let bin = encode_model_to_dnam_bin(
            &cand1,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let mut st_sw = [0.0_f32; STAGE_TARGET_SLOTS];
        let mut st_mix = [0.0_f32; STAGE_TARGET_SLOTS];
        for i in 0..31 {
            st_sw[i] = rep_sw.stage_targets[i] as f32;
            st_mix[i] = (rep_sw.stage_targets[i] + 0.74 * rep_u5.stage_targets[i]) as f32;
        }
        let dry_f64: Vec<f64> = dry.iter().copied().map(f64::from).collect();
        let uatt_sw =
            UattEvaluator::new(&dry_f64[256..], &sw_l[256..], &sw_l[256..], sr, 0.0, false)
                .unwrap();
        let uatt_un = UattEvaluator::new(
            &dry_f64[256..],
            &unseen_l[256..],
            &unseen_l[256..],
            sr,
            0.0,
            false,
        )
        .unwrap();
        let run_vm = |tier: Tier, st: &[f32; 32]| -> Vec<f64> {
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, sr as f32).unwrap();
            vm.reset_with_latched_stage_targets(st, &[0.0; 8]);
            let lat = vm.get_latency_samples();
            let mut in_pad = dry.clone();
            in_pad.resize(n + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
            vm.process_block(&in_pad, &in_pad, &mut ol, &mut or)
                .unwrap();
            ol[lat..lat + n].iter().copied().map(f64::from).collect()
        };
        let sw_u_out = run_vm(Tier::Ultra, &st_sw);
        let sw_u = uatt_sw
            .evaluate(Tier::Ultra, &sw_u_out[256..], &sw_u_out[256..], false)
            .unwrap();
        assert!(
            sw_u.domains.tone_ltas_db <= 0.50 && sw_u.domains.phase_lock_db <= -18.0,
            "sw_u: {:?}",
            sw_u.domains
        );
        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            let out = run_vm(tier, &st_mix);
            let un = uatt_un
                .evaluate(tier, &out[256..], &out[256..], false)
                .unwrap();
            assert!(
                un.domains.tone_ltas_db <= 1.125 && un.domains.phase_lock_db <= -18.0,
                "{tier:?} unseen (u0=0.37, sw=1): {:?}",
                un.domains
            );
        }
    }
}
