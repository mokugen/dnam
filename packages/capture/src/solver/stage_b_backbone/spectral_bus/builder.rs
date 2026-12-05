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
        },
    )
    .map_err(map_err)?;

    let uatt = eval_vm_lite_ultra_uatt(&cand, spec.pairs, spec.warmup, cache)?;
    Ok((cand, uatt))
}
