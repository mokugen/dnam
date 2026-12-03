#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! 100% data-driven universal spectral control bus (`TPT-SVF` partition-of-unity `LP`/`BP`/`HP` +
//! `c_u` across dedicated `Arena 0` `PolyADAA1` lanes into `pre_conv` with zero unmodulated
//! bypass) for parametric EQ, tone, and voicing controls discovered strictly from off-center
//! `STMC` wet audio divergence (`REQ-1.6`, `REQ-1.9`).

mod pivot;

pub(crate) use pivot::detect_offcenter_spectral_pivot_hz;
use pivot::{MAX_PIVOT_HZ, MIN_PIVOT_HZ};

use dnam_engine::schema::DnamError;
use dnam_train::{
    CoreQuadF64, InterBlockTileF64, NUM_CORE_QUADS_ULTRA, Pass3VarProOptions, Pass3VarProReport,
    Pass5EmitConfig, SonaModelF64, StereoTrainingPairs, TrainRunner, encode_model_to_dnam_bin,
    run_pass3_varpro_readout_with_options,
};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SONA_INTERBLOCK_TILES, SonaVm, Tier};

const DEDICATED_ADAA_DRIVE: f64 = 1.0 / 32.0;
const DEDICATED_PRE_DIR_WEIGHT: f64 = -24.0;
const DEDICATED_PRE_BAND_WEIGHT: f64 = 48.0;
const SPECTRAL_BUS_STAR_ESR_MAX_DB: f64 = -20.0;
const PURE_SPECTRAL_BUS_SUFFICIENT_ESR_DB: f64 = -48.0;
const HYBRID_OS2X_TRIGGER_ESR_DB: f64 = -38.0;
const HYBRID_OS2X_MIN_IMPROVE_DB: f64 = 2.0;
const HYBRID_OS2X_MAX_LITE_REGRESS_DB: f64 = 0.5;
const PURE_BUS_PARSIMONY_MARGIN_DB: f64 = 1.0;

const _: () = assert!(
    DEDICATED_ADAA_DRIVE > 0.0
        && DEDICATED_ADAA_DRIVE <= 0.125
        && DEDICATED_PRE_DIR_WEIGHT < 0.0
        && DEDICATED_PRE_DIR_WEIGHT >= -64.0
        && DEDICATED_PRE_BAND_WEIGHT == -2.0 * DEDICATED_PRE_DIR_WEIGHT
        && DEDICATED_PRE_BAND_WEIGHT <= 64.0
        && PURE_SPECTRAL_BUS_SUFFICIENT_ESR_DB < HYBRID_OS2X_TRIGGER_ESR_DB
        && HYBRID_OS2X_TRIGGER_ESR_DB < -34.0
        && -34.0 < SPECTRAL_BUS_STAR_ESR_MAX_DB
        && HYBRID_OS2X_MIN_IMPROVE_DB > 0.0
        && HYBRID_OS2X_MAX_LITE_REGRESS_DB > 0.0
        && PURE_BUS_PARSIMONY_MARGIN_DB > 0.0
);

#[inline]
fn map_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

fn eval_vm_lite_ultra_esr_db(
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
) -> Result<[f64; 2], DnamError> {
    let (in_l, in_r, tgt_l, tgt_r) = (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let n = in_l.len().min(in_r.len()).min(tgt_l.len()).min(tgt_r.len());
    let bin = encode_model_to_dnam_bin(
        model,
        Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        },
    )
    .map_err(map_err)?;
    let in_l32: Vec<f32> = in_l[..n].iter().map(|&v| v as f32).collect();
    let in_r32: Vec<f32> = in_r[..n].iter().map(|&v| v as f32).collect();
    let mut esrs = [0.0_f64; 2];
    for (idx, tier) in [Tier::Lite, Tier::Ultra].into_iter().enumerate() {
        let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
            &bin,
            tier,
            model.sample_rate_hz as f32,
        )
        .map_err(map_err)?;
        let lat = vm.get_latency_samples();
        let mut pad_l = in_l32.clone();
        pad_l.resize(n + lat, 0.0);
        let mut pad_r = in_r32.clone();
        pad_r.resize(n + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad_l, &pad_r, &mut ol, &mut or)
            .map_err(map_err)?;
        let (mut sig_sq, mut err_sq) = (0.0_f64, 0.0_f64);
        for t in warmup..n {
            let dl = tgt_l[t] - f64::from(ol[t + lat]);
            let dr = tgt_r[t] - f64::from(or[t + lat]);
            sig_sq += tgt_l[t] * tgt_l[t] + tgt_r[t] * tgt_r[t];
            err_sq += dl * dl + dr * dr;
        }
        esrs[idx] = if sig_sq <= 1.0e-18 {
            if err_sq <= 1.0e-18 { -120.0 } else { 0.0 }
        } else {
            10.0 * (err_sq / sig_sq).max(1.0e-16).log10()
        };
    }
    Ok(esrs)
}

fn select_quietest_lane_in_quad(model: &SonaModelF64, q: usize) -> usize {
    let mut best_l = 3_usize;
    let mut best_score = f64::INFINITY;
    for l in (0..4).rev() {
        let lane_idx = q * 4 + l;
        let w_sum: f64 = model.w_ro[lane_idx].iter().map(|v| v.abs()).sum();
        let score = model.core_quads[q].adaa_drive[l].abs()
            + model.core_quads[q].wavefolder_mix[l].abs()
            + model.core_quads[q].lru_kappa[l].abs()
            + w_sum;
        if score < best_score {
            best_score = score;
            best_l = l;
        }
    }
    best_l
}

fn configure_spectral_bus_lanes(
    cand: &mut SonaModelF64,
    pivot_hz: f64,
    clear_non_bus_core: bool,
) -> u64 {
    cand.pre_conv_u_gain = [0.0, 0.0];
    cand.pre_conv_hp_gain = [0.0, 0.0];
    cand.direct_s2_u_gain = [0.0, 0.0];
    cand.direct_s2_hp_gain = [0.0, 0.0];
    cand.active_fir_taps = cand.active_fir_taps.max(Tier::Ultra.early_fir_taps());

    if clear_non_bus_core {
        cand.core_quads.fill(CoreQuadF64::default());
        cand.tiles.fill(InterBlockTileF64::default());
        cand.op_p_to_core = [[0.0; 4]; NUM_CORE_QUADS_ULTRA];
        cand.phasor_to_core = [[0.0; 4]; NUM_CORE_QUADS_ULTRA];
        cand.w_ro = [[0.0; 12]; 40];
    } else {
        for row in &mut cand.w_ro {
            row[0..6].fill(0.0);
        }
    }

    let mut lane_mask = if clear_non_bus_core { u64::MAX } else { 0_u64 };
    let core_sr_hz = if cand.sample_rate_hz <= 192_000.0 {
        2.0 * cand.sample_rate_hz.max(8_000.0)
    } else {
        cand.sample_rate_hz
    };
    let svf_g = (core::f64::consts::PI * pivot_hz.clamp(MIN_PIVOT_HZ, MAX_PIVOT_HZ) / core_sr_hz)
        .tan()
        .clamp(1.0e-4, 4.0);

    for q in 0..4 {
        let l_q = if clear_non_bus_core {
            3
        } else {
            select_quietest_lane_in_quad(cand, q)
        };
        lane_mask |= 1_u64 << (q * 4 + l_q);

        if !clear_non_bus_core {
            for (tile_idx, &(src_q, dst_q)) in SONA_INTERBLOCK_TILES.iter().enumerate() {
                if tile_idx >= cand.tiles.len() {
                    break;
                }
                if src_q == q {
                    cand.tiles[tile_idx].w_odd_4x4[l_q].fill(0.0);
                    cand.tiles[tile_idx].w_even_4x4[l_q].fill(0.0);
                    cand.tiles[tile_idx].w_lru_4x4[l_q].fill(0.0);
                }
                if dst_q == q {
                    for row in 0..4 {
                        cand.tiles[tile_idx].w_odd_4x4[row][l_q] = 0.0;
                        cand.tiles[tile_idx].w_even_4x4[row][l_q] = 0.0;
                        cand.tiles[tile_idx].w_lru_4x4[row][l_q] = 0.0;
                    }
                }
            }
            cand.op_p_to_core[q][l_q] = 0.0;
            cand.phasor_to_core[q][l_q] = 0.0;
        }

        let cq = &mut cand.core_quads[q];
        cq.svf_g[l_q] = svf_g;
        cq.svf_k[l_q] = core::f64::consts::SQRT_2;
        cq.svf_k_nl[l_q] = 0.0;
        cq.sag_depth[l_q] = 0.0;
        // Keep ParaLRU strictly zero (`v_eff == +0.0`) on dedicated linear EQ bus lanes so
        // additive `stage_targets[6..=9]` bias never amplifies envelope DC through `w_ro = ±48`.
        cq.lru_alpha_rel[l_q] = 0.0;
        cq.lru_alpha_atk[l_q] = 1.0;
        cq.lru_kappa[l_q] = 0.0;
        cq.lru_bias_drive[l_q] = 0.0;
        cq.wavefolder_mix[l_q] = 0.0;
        cq.glu_mix[l_q] = 0.0;
        cq.lru_duhem_gamma[l_q] = 0.0;
        cq.lru_signed_mix[l_q] = 0.0;
        cq.lru_stereo_link[l_q] = 0.0;
        cq.rect_sign[l_q] = 1.0;
        cq.in_mid_weight[l_q] = 1.0;
        cq.in_side_weight[l_q] = 1.0;
        cq.adaa_drive[l_q] = DEDICATED_ADAA_DRIVE;
        cq.tone_lp[l_q] = if q == 1 { 1.0 } else { 0.0 };
        cq.tone_bp[l_q] = if q == 2 {
            core::f64::consts::SQRT_2
        } else {
            0.0
        };
        cq.tone_hp[l_q] = if q == 0 { 1.0 } else { 0.0 };
        cq.tone_ap[l_q] = 0.0;
        cq.tone_dir[l_q] = if q == 3 { 1.0 } else { 0.0 };

        cand.w_ro[q * 4 + l_q] = [0.0; 12];
        let w_pre = if q == 3 {
            DEDICATED_PRE_DIR_WEIGHT
        } else {
            DEDICATED_PRE_BAND_WEIGHT
        };
        cand.w_ro[q * 4 + l_q][0] = w_pre;
        cand.w_ro[q * 4 + l_q][1] = w_pre;
    }

    lane_mask
}

fn solve_spectral_bus_candidate(
    runner: &TrainRunner,
    base: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    pivot_hz: f64,
    clear_non_bus_core: bool,
    os2x: bool,
) -> Result<(SonaModelF64, [f64; 2]), DnamError> {
    let mut cand = base.clone();
    cand.oversample_upper_tiers_2x = os2x;
    let lane_mask = configure_spectral_bus_lanes(&mut cand, pivot_hz, clear_non_bus_core);
    cand.tier_overrides = [None, None, None, None];
    cand.prefix_override_needed = [false; 4];

    let _rep: Pass3VarProReport = run_pass3_varpro_readout_with_options(
        runner,
        &mut cand,
        pairs,
        warmup,
        Pass3VarProOptions {
            suppress_direct_s2_linear: true,
            suppress_post_core_lane_mask: lane_mask,
        },
    )
    .map_err(map_err)?;

    let esrs = eval_vm_lite_ultra_esr_db(&cand, pairs, warmup)?;
    Ok((cand, esrs))
}

#[inline]
fn esrs_below(esrs: [f64; 2], max_db: f64) -> bool {
    esrs[0].is_finite() && esrs[1].is_finite() && esrs[0] <= max_db && esrs[1] <= max_db
}

#[inline]
fn should_adopt_os2x(cand_2x: [f64; 2], cur: [f64; 2]) -> bool {
    cand_2x[1].is_finite()
        && cand_2x[0].is_finite()
        && (!cur[1].is_finite()
            || (cand_2x[1] < cur[1] - HYBRID_OS2X_MIN_IMPROVE_DB
                && cand_2x[0] <= cur[0] + HYBRID_OS2X_MAX_LITE_REGRESS_DB))
}

/// Configures a 4-block `Arena 0` partition-of-unity `TPT-SVF` + `tone_dir` spectral control bus
/// routed strictly into `pre_conv` (`w_ro[l][0..2]`) using a two-stage parsimonious solver:
/// Stage 1 solves a clean `1×` pure `pre_conv` bus; Stage 2 falls back to hybrid nonlinear +
/// spectral bus only when heavy nonlinearity exceeds pure bus (`REQ-1.6`, `REQ-1.9`).
pub(super) fn try_apply_spectral_control_bus_pass3(
    runner: &TrainRunner,
    model: &mut SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    pivot_hz: f64,
) -> Result<bool, DnamError> {
    let (cand1, c1) =
        solve_spectral_bus_candidate(runner, model, pairs, warmup, pivot_hz, true, false)?;
    if esrs_below(c1, PURE_SPECTRAL_BUS_SUFFICIENT_ESR_DB) {
        *model = cand1;
        return Ok(true);
    }

    let (cand2_1x, c2_1x) =
        solve_spectral_bus_candidate(runner, model, pairs, warmup, pivot_hz, false, false)?;
    let (mut best_hybrid, mut best_hybrid_esr) = (cand2_1x, c2_1x);
    if model.oversample_upper_tiers_2x
        && (!c2_1x[1].is_finite() || c2_1x[1] > HYBRID_OS2X_TRIGGER_ESR_DB)
    {
        let (cand2_2x, c2_2x) =
            solve_spectral_bus_candidate(runner, model, pairs, warmup, pivot_hz, false, true)?;
        if should_adopt_os2x(c2_2x, best_hybrid_esr) {
            best_hybrid = cand2_2x;
            best_hybrid_esr = c2_2x;
        }
    }

    let prefer_pure = c1[0].is_finite()
        && c1[1].is_finite()
        && (!esrs_below(best_hybrid_esr, SPECTRAL_BUS_STAR_ESR_MAX_DB)
            || (c1[1] <= best_hybrid_esr[1] + PURE_BUS_PARSIMONY_MARGIN_DB
                && c1[0] <= best_hybrid_esr[0] + PURE_BUS_PARSIMONY_MARGIN_DB));
    let (chosen, chosen_esr) = if prefer_pure {
        (cand1, c1)
    } else {
        (best_hybrid, best_hybrid_esr)
    };

    if esrs_below(chosen_esr, SPECTRAL_BUS_STAR_ESR_MAX_DB) {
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
        CompositeLossConfig, CompositeLossWeights, SsBroydenConfig, run_pass1_probe,
        run_pass3_varpro_readout,
    };
    use dnam_vm::control::STAGE_TARGET_SLOTS;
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
        let applied = try_apply_spectral_control_bus_pass3(&runner, &mut model, &pairs, 128, pivot)
            .expect("spectral control bus pass3 should succeed");
        assert!(
            applied,
            "expected spectral control bus commit on flat target"
        );
        assert_eq!(model.direct_s2_u_gain, [0.0, 0.0]);
        assert_eq!(model.pre_conv_u_gain, [0.0, 0.0]);
        let [esr_l, esr_u] = eval_vm_lite_ultra_esr_db(&model, &pairs, 128).unwrap();
        assert!(esr_l < -40.0 && esr_u < -40.0, "esr=({esr_l}, {esr_u})");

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
            try_apply_spectral_control_bus_pass3(&runner, &mut model45, &pairs, 128, pivot45)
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
            loss_weights: CompositeLossWeights::from_config(&CompositeLossConfig {
                w_besr: 0.45,
                w_mr_iir: 0.0,
                w_spec_ot: 0.0,
                w_gabor: 0.0,
                w_if_gd: 0.0,
                w_ltas: 0.15,
                w_seg_esr: 0.0,
                w_nyquist: 0.0,
                w_mse: 0.40,
                ..CompositeLossConfig::default()
            }),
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
        let applied =
            try_apply_spectral_control_bus_pass3(&runner, &mut model, &pairs, 128, 1_000.0)
                .expect("hybrid fallback should succeed");
        assert!(applied, "expected Stage 2 hybrid spectral bus commit");
        assert_eq!(model.direct_s2_u_gain, [0.0, 0.0]);
        assert_eq!(model.pre_conv_u_gain, [0.0, 0.0]);
        assert!(
            (model.core_quads[0].adaa_drive[0] - 3.0).abs() < 1.0e-9,
            "Stage 2 hybrid must preserve non-bus nonlinear lane adaa_drive"
        );
        let [_esr_l, esr_u] = eval_vm_lite_ultra_esr_db(&model, &pairs, 128).unwrap();
        assert!(esr_u < -20.0, "esr_u={esr_u}");
    }
}
