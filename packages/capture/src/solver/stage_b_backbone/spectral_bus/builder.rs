#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Dedicated `Arena 0` `TPT-SVF` spectral bus candidate construction and VM UATT fast-cert verification.

use dnam_engine::schema::DnamError;
use dnam_train::perceptual::{UattCertTargetCache, UattFastCertMetrics};
use dnam_train::{
    CoreQuadF64, InterBlockTileF64, NUM_CORE_QUADS_ULTRA, Pass3VarProOptions, Pass3VarProReport,
    Pass5EmitConfig, SonaModelF64, StereoTrainingPairs, TrainRunner, encode_model_to_dnam_bin,
    run_pass3_varpro_readout_with_options,
};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SONA_INTERBLOCK_TILES, SonaVm, Tier};

use super::pivot::{MAX_PIVOT_HZ, MIN_PIVOT_HZ};
use super::{DEDICATED_ADAA_DRIVE, DEDICATED_PRE_BAND_WEIGHT, DEDICATED_PRE_DIR_WEIGHT};

#[inline]
pub(super) fn map_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

pub(super) fn new_spectral_bus_uatt_cache(
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    sample_rate_hz: f64,
) -> Result<UattCertTargetCache, DnamError> {
    let (in_l, in_r, tgt_l, tgt_r) = (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let n = in_l.len().min(in_r.len()).min(tgt_l.len()).min(tgt_r.len());
    let w = warmup.min(n.saturating_sub(1));
    UattCertTargetCache::new(&in_l[w..n], &tgt_l[w..n], &tgt_r[w..n], sample_rate_hz, 0.0)
        .map_err(map_err)
}

pub(super) fn eval_vm_lite_ultra_uatt(
    model: &SonaModelF64,
    pairs: &StereoTrainingPairs<'_>,
    warmup: usize,
    cache: &mut UattCertTargetCache,
) -> Result<[UattFastCertMetrics; 2], DnamError> {
    let (in_l, in_r, tgt_l, tgt_r) = (pairs.in_l, pairs.in_r, pairs.target_l, pairs.target_r);
    let n = in_l.len().min(in_r.len()).min(tgt_l.len()).min(tgt_r.len());
    let w = warmup.min(n.saturating_sub(1));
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
    let mut metrics: [Option<UattFastCertMetrics>; 2] = [None, None];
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
        let pred_l: Vec<f64> = ol[lat + w..lat + n]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let pred_r: Vec<f64> = or[lat + w..lat + n]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        metrics[idx] = Some(
            cache
                .eval_fast_cert_cached(&pred_l, &pred_r)
                .map_err(map_err)?,
        );
    }
    Ok([
        metrics[0].take().expect("Lite fast cert"),
        metrics[1].take().expect("Ultra fast cert"),
    ])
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

pub(super) struct SpectralBusCandSpec<'a> {
    pub pairs: &'a StereoTrainingPairs<'a>,
    pub warmup: usize,
    pub pivot_hz: f64,
    pub clear_non_bus_core: bool,
    pub os2x: bool,
    pub skip_spectral_refine: bool,
}

pub(super) fn solve_spectral_bus_candidate(
    runner: &TrainRunner,
    base: &SonaModelF64,
    spec: SpectralBusCandSpec<'_>,
    cache: &mut UattCertTargetCache,
) -> Result<(SonaModelF64, [UattFastCertMetrics; 2]), DnamError> {
    let mut cand = base.clone();
    cand.oversample_upper_tiers_2x = spec.os2x;
    let lane_mask = configure_spectral_bus_lanes(&mut cand, spec.pivot_hz, spec.clear_non_bus_core);
    cand.tier_overrides = [None, None, None, None];
    cand.prefix_override_needed = [false; 4];

    let _rep: Pass3VarProReport = run_pass3_varpro_readout_with_options(
        runner,
        &mut cand,
        spec.pairs,
        spec.warmup,
        Pass3VarProOptions {
            suppress_direct_s2_linear: true,
            suppress_post_core_lane_mask: lane_mask,
            skip_spectral_refine: spec.skip_spectral_refine,
            ..Pass3VarProOptions::default()
        },
    )
    .map_err(map_err)?;

    let uatt = eval_vm_lite_ultra_uatt(&cand, spec.pairs, spec.warmup, cache)?;
    Ok((cand, uatt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::control::{
        StageTargetBounds, StageTargetSolveConfig, StageTargetSolveInput,
        solve_point_stage_targets_adjoint,
    };
    use dnam_train::solver::pass2_opt::{Pass2OptConfig, run_pass2_optimize};
    use dnam_train::{SsBroydenConfig, UattLossWeights, encode_model_to_dnam_bin, run_pass1_probe};
    use dnam_vm::control::STAGE_TARGET_SLOTS;
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};
    use std::f64::consts::TAU;

    #[test]
    fn test_spectral_bus_builder_os2x_matches_4x_drive_and_pole45_switch() {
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
        let render_os4x = |u0: f64, sw: u8| -> Vec<f64> {
            let gain = 0.65 + 0.25 * u0;
            let mut os = crate::test_utils::TestOversampler4x::default();
            let mut lp = 0.0_f64;
            let pole = if sw == 1 { 0.45 } else { 0.0 };
            dry.iter()
                .map(|&x| {
                    let [nl, _] = os.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                        let g = gain * u;
                        [g - 0.04 * g * g * g, 0.0]
                    });
                    lp = (1.0 - pole) * nl + pole * lp;
                    lp
                })
                .collect()
        };
        let tgt_l = render_os4x(0.0, 0);
        let sw_l = render_os4x(0.0, 1);
        let in_l: Vec<f64> = dry.iter().map(|&x| f64::from(x)).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_l,
            in_r: &in_l,
            target_l: &tgt_l,
            target_r: &tgt_l,
        };
        let runner = TrainRunner::cpu();
        let mut model = run_pass1_probe(&in_l, &in_l, &tgt_l, &tgt_l, sr, 256, 32)
            .map_or_else(|_| SonaModelF64::new(sr), |p| p.1);
        model.oversample_upper_tiers_2x = true;
        let _ = run_pass2_optimize(
            &runner,
            &mut model,
            &pairs,
            Pass2OptConfig {
                warmup_frames: 256,
                num_prescreen_seeds: 2,
                top_k_seeds: 1,
                max_epochs: 1,
                adamw_steps: 1,
                ssbroyden_block_iters: 1,
                diminishing_patience: 1,
                qat_polish_steps: 0,
                use_progressive_matryoshka: false,
                use_pcgrad: false,
                ..Pass2OptConfig::browser_webgpu(sr, 256)
            },
            None,
        );
        let mut cache = new_spectral_bus_uatt_cache(&pairs, 256, sr).unwrap();
        let base_uatt = eval_vm_lite_ultra_uatt(&model, &pairs, 256, &mut cache).unwrap();
        let (cand2_1x, u2_1x) = solve_spectral_bus_candidate(
            &runner,
            &model,
            SpectralBusCandSpec {
                pairs: &pairs,
                warmup: 256,
                pivot_hz: 4_500.0,
                clear_non_bus_core: false,
                os2x: false,
                skip_spectral_refine: true,
            },
            &mut cache,
        )
        .unwrap();
        let (cand2_2x, u2_2x) = solve_spectral_bus_candidate(
            &runner,
            &model,
            SpectralBusCandSpec {
                pairs: &pairs,
                warmup: 256,
                pivot_hz: 4_500.0,
                clear_non_bus_core: false,
                os2x: true,
                skip_spectral_refine: true,
            },
            &mut cache,
        )
        .unwrap();
        assert!(
            u2_2x[0].phase_lock_db < -24.0
                && u2_2x[1].phase_lock_db < -24.0
                && u2_2x[1].tone_ltas_db < 1.0,
            "os2x=true must clear Lite and Ultra < -24 dB & LTAS < 1.0: base={base_uatt:?}, u2_1x={u2_1x:?}, u2_2x={u2_2x:?}, ds1x={:?}, ds2x={:?}, pre2x={:?}, fir0_2x={:?}, wro0_2x={:?}",
            cand2_1x.direct_s2_u_gain,
            cand2_2x.direct_s2_u_gain,
            cand2_2x.pre_conv_u_gain,
            &cand2_2x.fir_l[..4],
            &cand2_2x.w_ro[3][..6],
        );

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
        let rep_sw = solve_point_stage_targets_adjoint(
            &StageTargetSolveInput {
                runner: &runner,
                base: &cand2_2x,
                in_l: &in_l[..2_048],
                in_r: &in_l[..2_048],
                target_l: &sw_l[..2_048],
                target_r: &sw_l[..2_048],
                init_targets: &[0.0; 32],
                z_stage: &[0.0; 8],
                bounds: &StageTargetBounds::canonical(false, 16.0),
            },
            &cfg,
            None,
        )
        .unwrap();
        let bin = encode_model_to_dnam_bin(
            &cand2_2x,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let mut st_sw = [0.0_f32; STAGE_TARGET_SLOTS];
        for i in 0..31 {
            st_sw[i] = rep_sw.stage_targets[i] as f32;
        }
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Ultra, sr as f32)
                .unwrap();
        vm.set_latched_stage_targets_tick(&st_sw, &[0.0; 8]);
        let lat = vm.get_latency_samples();
        let mut pad = dry.clone();
        pad.resize(n + lat, 0.0);
        let (mut ol, mut or) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad, &pad, &mut ol, &mut or).unwrap();
        let pred: Vec<f64> = ol[lat + 256..lat + n]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let mut cache_sw =
            UattCertTargetCache::new(&in_l[256..], &sw_l[256..], &sw_l[256..], sr, 0.0).unwrap();
        let sw_m = cache_sw.eval_fast_cert_cached(&pred, &pred).unwrap();
        assert!(
            sw_m.phase_lock_db < -20.0,
            "pole45 switch on os2x spectral_bus must clear -20 dB: sw_m={sw_m:?}, u2_1x={u2_1x:?}, u2_2x={u2_2x:?}"
        );

        // Compare Stage C point_gn pass1_loss_and_reg (w_mse=0.0, w_dyn_env=0.25, n_adj=1024) on cand2_2x!
        let mut pg_cfg = cfg.clone();
        pg_cfg.loss_weights = UattLossWeights {
            w_phase_lock: 1.0,
            w_ltas_erb: 2.5,
            w_rba: 2.0,
            w_dyn_env: 0.25,
            ..UattLossWeights::zero()
        };
        pg_cfg.warmup_frames = 128;
        let rep_pg = solve_point_stage_targets_adjoint(
            &StageTargetSolveInput {
                runner: &runner,
                base: &cand2_2x,
                in_l: &in_l[..1_024],
                in_r: &in_l[..1_024],
                target_l: &sw_l[..1_024],
                target_r: &sw_l[..1_024],
                init_targets: &[0.0; 32],
                z_stage: &[0.0; 8],
                bounds: &dnam_train::control::StageTargetBounds::canonical_v4(true, 16.0),
            },
            &pg_cfg,
            None,
        )
        .unwrap();
        let mut st_pg = [0.0_f32; STAGE_TARGET_SLOTS];
        for i in 0..31 {
            st_pg[i] = rep_pg.stage_targets[i] as f32;
        }
        vm.reset();
        vm.set_latched_stage_targets_tick(&st_pg, &[0.0; 8]);
        let (mut pgl, mut pgr) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad, &pad, &mut pgl, &mut pgr).unwrap();
        let pred_pg: Vec<f64> = pgl[lat + 256..lat + n]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let pg_m = cache_sw.eval_fast_cert_cached(&pred_pg, &pred_pg).unwrap();
        assert!(
            pg_m.phase_lock_db < -20.0,
            "point_gn loss_weights / 1024 / canonical_v4 failed on pole45: pg_m={pg_m:?}, st_pg={:?}, st_sw={:?}",
            &rep_pg.stage_targets[..12],
            &rep_sw.stage_targets[..12],
        );

        let mut model_sb = model.clone();
        let applied = super::super::try_apply_spectral_control_bus_pass3_with_options(
            &runner,
            &mut model_sb,
            &pairs,
            256,
            4_500.0,
            true,
        )
        .unwrap();
        let sb_uatt = eval_vm_lite_ultra_uatt(&model_sb, &pairs, 256, &mut cache).unwrap();
        assert!(
            applied && sb_uatt[1].phase_lock_db < -24.0 && sb_uatt[1].tone_ltas_db < 1.0,
            "try_apply_spectral_control_bus_pass3_with_options failed or regressed: applied={applied}, base={base_uatt:?}, sb_uatt={sb_uatt:?}, u2_2x={u2_2x:?}"
        );

        let p5 = dnam_train::run_pass5_emit_and_certify(
            &mut model_sb,
            &in_l,
            &in_l,
            &tgt_l,
            &tgt_l,
            256,
            Pass5EmitConfig {
                stereo_out: false,
                single_input: true,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let dec = dnam_train::decode_dnam_bin_to_model(&p5.dnam_bin).unwrap();
        let dry_lr: Vec<[f32; 2]> = dry.iter().map(|&x| [x, 0.0]).collect();
        let wet_lr: Vec<[f32; 2]> = tgt_l.iter().map(|&y| [y as f32, y as f32]).collect();
        let certs = crate::solver::stage_b_backbone::eval_cert::eval_all_four_tier_fast_cert(
            &p5.dnam_bin,
            true,
            false,
            &dry_lr,
            &wet_lr,
        )
        .unwrap();
        let ltas_u = certs[3].as_ref().unwrap().tone_ltas_db;
        let besr_u = certs[3].as_ref().unwrap().phase_lock_db;
        assert!(
            besr_u < -24.0 && ltas_u < 1.0 && dec.core_quads[1].tone_lp[3].abs() > 0.5,
            "Pass5 degraded spectral_bus: besr_u={besr_u}, ltas_u={ltas_u}, tone_lp={:?}, tier_lufs={:?}, certs={certs:?}",
            dec.core_quads[1].tone_lp,
            p5.tier_lufs,
        );
    }

    #[test]
    fn test_l1_pass3_and_mono_pivot_on_4x_drive() {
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
            let s = 0.25 * white
                + 0.25 * (TAU * 110.0 * t).sin()
                + 0.20 * (TAU * 440.0 * t).sin()
                + 0.15 * (TAU * 2_200.0 * t).sin()
                + 0.12 * (TAU * 7_500.0 * t).sin();
            *d = s as f32;
        }
        let render_os4x = |u0: f64, sw: u8| -> Vec<f64> {
            let gain = 0.65 + 0.25 * u0;
            let mut os = crate::test_utils::TestOversampler4x::default();
            let mut lp = 0.0_f64;
            let pole = if sw == 1 { 0.45 } else { 0.0 };
            dry.iter()
                .map(|&x| {
                    let [nl, _] = os.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                        let g = gain * u;
                        [g - 0.04 * g * g * g, 0.0]
                    });
                    lp = (1.0 - pole) * nl + pole * lp;
                    lp
                })
                .collect()
        };
        let tgt_l = render_os4x(0.0, 0);
        let in_l: Vec<f64> = dry.iter().map(|&x| f64::from(x)).collect();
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
                num_prescreen_seeds: 8,
                top_k_seeds: 2,
                max_epochs: 2,
                adamw_steps: 4,
                ssbroyden_block_iters: 2,
                diminishing_patience: 2,
                qat_polish_steps: 1,
                ..Pass2OptConfig::browser_webgpu(sr, 256)
            },
            None,
        );
        dnam_train::run_pass3_varpro_readout_with_options(
            &runner,
            &mut model,
            &pairs,
            256,
            dnam_train::Pass3VarProOptions {
                skip_spectral_refine: false,
                ..dnam_train::Pass3VarProOptions::default()
            },
        )
        .unwrap();
        let p5 = dnam_train::run_pass5_emit_and_certify(
            &mut model,
            &in_l,
            &in_l,
            &tgt_l,
            &tgt_l,
            256,
            Pass5EmitConfig {
                stereo_out: false,
                single_input: true,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let dry_lr: Vec<[f32; 2]> = dry.iter().map(|&x| [x, 0.0]).collect();
        let wet_lr: Vec<[f32; 2]> = tgt_l.iter().map(|&y| [y as f32, y as f32]).collect();
        let certs = crate::solver::stage_b_backbone::eval_cert::eval_all_four_tier_fast_cert(
            &p5.dnam_bin,
            true,
            false,
            &dry_lr,
            &wet_lr,
        )
        .unwrap();
        let l0 = certs[0].as_ref().unwrap();
        let l3 = certs[3].as_ref().unwrap();
        assert!(
            l3.phase_lock_db < -24.0 && l3.tone_ltas_db < 1.0 && l0.tone_ltas_db < 1.0,
            "L1 Pass3+Pass5 regressed: l0={l0:?}, l3={l3:?}, ds={:?}, pre={:?}, fir0={:?}",
            model.direct_s2_u_gain,
            model.pre_conv_u_gain,
            &model.fir_l[..8],
        );

        // Also verify mono STMC pole=0.45 pivot detection + Schoukens coreset slice.
        use crate::proj::directory::StmcHeader128BWire;
        use crate::proj::schema::{DnamProjManifest, StemProvenance, StemRegistryEntry};
        use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
        use crate::stimulus::laws::TopologyProbeMode;
        use crate::stimulus::pipeline::schoukens::build_schoukens_pintelon_coreset_48k;
        use dnam_engine::schema::ControlSchemaDef;
        use std::collections::{BTreeMap, BTreeSet};
        use zerocopy::{FromZeros, IntoBytes};

        let ex = build_schoukens_pintelon_coreset_48k(
            &[0x42; 256],
            TopologyProbeMode::Mono1To1,
            crate::CORESET_FP32_MIN_FRAMES_PER_STEM,
            &BTreeSet::new(),
        );
        let sch_dry = &ex.dry_l[..24_000];
        let mut os_star = crate::test_utils::TestOversampler4x::default();
        let mut os_sw = crate::test_utils::TestOversampler4x::default();
        let mut lp_sw = 0.0_f64;
        let mut sch_star_lr = Vec::with_capacity(sch_dry.len());
        let mut sch_sw_lr = Vec::with_capacity(sch_dry.len());
        for &x in sch_dry {
            let [y0, _] = os_star.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                let g = 0.65 * u;
                [g - 0.04 * g * g * g, 0.0]
            });
            sch_star_lr.push([y0 as f32, y0 as f32]);
            let [y1_nl, _] = os_sw.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                let g = 0.65 * u;
                [g - 0.04 * g * g * g, 0.0]
            });
            lp_sw = 0.55 * y1_nl + 0.45 * lp_sw;
            sch_sw_lr.push([lp_sw as f32, lp_sw as f32]);
        }
        let mut manifest = DnamProjManifest::default_reference();
        let sw_def: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "voicing",
            "name": "Voicing",
            "type": "switch",
            "declared_options": ["Flat", "Warm"],
            "active_options": ["Flat", "Warm"],
            "default": "Flat"
        }))
        .unwrap();
        manifest.base.controls_schema.push(sw_def);
        let mk_entry = |id: &str, chunk_id: u32, is_star: bool| StemRegistryEntry {
            stem_id: id.to_string(),
            chunk_id,
            enabled: true,
            is_star_center: is_star,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "1".repeat(64),
                num_frames: sch_dry.len() as u64,
            },
            user_metadata: BTreeMap::new(),
            extracted_physics: None,
        };
        manifest.stems_registry = vec![
            mk_entry("star_center", 0, true),
            mk_entry("switch_1_opt_1", 1, false),
        ];
        let mk_stmc = |chunk_id: u32, flags: u16, samples: &[[f32; 2]]| -> Vec<u8> {
            let mut out = vec![0_u8; 4_800];
            let mut wire = StmcHeader128BWire::new_zeroed();
            wire.stem_index.set(chunk_id as u16);
            wire.flags.set(flags);
            out[..core::mem::size_of::<StmcHeader128BWire>()].copy_from_slice(wire.as_bytes());
            for &[l, _] in samples {
                out.extend_from_slice(&l.to_le_bytes());
            }
            out
        };
        let mut stmc_by_id = BTreeMap::new();
        stmc_by_id.insert(
            0,
            mk_stmc(0, STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER, &sch_star_lr),
        );
        stmc_by_id.insert(1, mk_stmc(1, STMC_FLAG_ENABLED, &sch_sw_lr));
        let pivot = super::super::detect_offcenter_spectral_pivot_hz(
            &manifest,
            &stmc_by_id,
            &sch_star_lr,
            sch_dry.len(),
        );
        assert!(
            pivot.is_some(),
            "mono STMC pole=0.45 must produce spectral pivot"
        );

        // Verify run_pass2_optimize_with_contrastive (L3 path) + spectral_bus with unified 2x!
        let runner = TrainRunner::cpu();
        let n24 = sch_dry.len();
        let in24: Vec<f64> = sch_dry.iter().copied().map(f64::from).collect();
        let star24: Vec<f64> = sch_star_lr.iter().map(|lr| f64::from(lr[0])).collect();
        let p24 = StereoTrainingPairs {
            in_l: &in24,
            in_r: &in24,
            target_l: &star24,
            target_r: &star24,
        };
        let sw24_l: Vec<f64> = sch_sw_lr[..n24].iter().map(|lr| f64::from(lr[0])).collect();
        let sw24_r: Vec<f64> = sch_sw_lr[..n24].iter().map(|lr| f64::from(lr[1])).collect();
        let contrast_stem = dnam_train::ContrastiveStemPair {
            in_l: &in24,
            in_r: &in24,
            target_l: &sw24_l,
            target_r: &sw24_r,
        };
        let w24 = crate::solver::canonical_besr_warmup(n24);
        let mut m_l3 = run_pass1_probe(p24.in_l, p24.in_r, p24.target_l, p24.target_r, sr, 128, 32)
            .unwrap()
            .1;
        let cfg24 = dnam_train::solver::pass2_opt::Pass2OptConfig {
            num_prescreen_seeds: 4,
            top_k_seeds: 2,
            max_epochs: 2,
            adamw_steps: 4,
            ssbroyden_block_iters: 2,
            diminishing_patience: 2,
            qat_polish_steps: 1,
            use_progressive_matryoshka: true,
            use_pcgrad: true,
            ..dnam_train::solver::pass2_opt::Pass2OptConfig::browser_webgpu(48_000.0, w24)
        };
        dnam_train::run_pass2_optimize_with_contrastive(
            &runner,
            &mut m_l3,
            &p24,
            None,
            Some(dnam_train::ContrastiveStemsSpec {
                stems: &[contrast_stem],
                regime2_range: None,
            }),
            cfg24,
            None,
        )
        .unwrap();
        let applied_l3 = super::super::try_apply_spectral_control_bus_pass3_with_options(
            &runner, &mut m_l3, &p24, w24, 3_904.0, false,
        )
        .unwrap();
        let mut cache24 = new_spectral_bus_uatt_cache(&p24, w24, sr).unwrap();
        let u_l3 = eval_vm_lite_ultra_uatt(&m_l3, &p24, w24, &mut cache24).unwrap();
        assert!(
            applied_l3
                && m_l3.core_quads[1].tone_lp[3].abs() > 0.5
                && u_l3[1].phase_lock_db < -24.0,
            "24k contrastive m2_cfg + spectral_bus failed: applied={applied_l3}, uatt={u_l3:?}, tone_lp={:?}",
            m_l3.core_quads[1].tone_lp,
        );
    }
}
