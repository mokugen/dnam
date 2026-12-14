#![forbid(unsafe_code)]
//! Progressive row-partitioned `ControlBusV5Wire` `GRA(u)` training (`t = 0` `Lite` -> `t = 1..3`
//! `Full..Ultra`) preserving strict `0-ULP` `Lite` & lower-tier invariance across full multi-scale
//! horizons (`0` `85 ms` truncation, `ADR-0030`, `REQ-5.6`,
//! `ref[train.pipeline.control-projection-fit]`, `ref[dsp.ctrl.gra.bibo-convex-hull]`).

use dnam_engine::schema::DnamError;
use dnam_train::solver::gra::{GraRowPartitionMask, preserve_full_rank_strip0_latent_basis};
use dnam_train::{
    GraControlStem, GraParamsF64, GraTrainConfig, SonaV5ModelF64, train_gra_hypernetwork_end_to_end,
};
use dnam_vm::Tier;
use dnam_vm::bin::CTRL_BUS_V5_FLAG_ACTIVE;

pub(super) struct ProgressiveStageCFitInput<'a> {
    pub(super) active_tier_for_gra: Tier,
    pub(super) sr_hz: f64,
    pub(super) mono_out: bool,
    pub(super) fast_mode: bool,
    pub(super) arena0_locked_by_stage_b: bool,
    pub(super) gra_stems: &'a [GraControlStem<'a>],
}

#[inline]
fn map_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

/// Fits or polishes `model.control_bus` progressively across `t = 0 -> 1 -> 2 -> 3`:
/// - When `arena0_locked_by_stage_b` is `true` and `CTRL_BUS_V5_FLAG_ACTIVE` is already set,
///   `Arena 0` (`Strip 0` + `GRA` shared trunk + all `Lite`-read `ControlBusV5Wire` rows) remains
///   strictly locked at `0-ULP`, running only row-masked upper-tier (`Full..active_tier`) polish.
/// - When standalone `solve_stage_c_knobs` is called (`!arena0_locked_by_stage_b`), `t = 0` (`Lite`)
///   trains first with full-rank `z_stage[0..16]` & `z_head[0..8]` preservation, locks `Arena 0`,
///   and progressively unlocks `g_strip` & `op_t_q[4t..4t+4]` across `t = 1..=active_tier`.
pub(super) fn run_progressive_stage_c_gra_fit(
    model: &mut SonaV5ModelF64,
    inp: ProgressiveStageCFitInput<'_>,
) -> Result<GraParamsF64, DnamError> {
    let locked_by_b =
        inp.arena0_locked_by_stage_b && (model.control_bus.flags & CTRL_BUS_V5_FLAG_ACTIVE) != 0;

    let (mut cur_gra, mut cur_wire) = if locked_by_b {
        let g = GraParamsF64::from_wire(&model.control_bus).map_err(map_err)?;
        let w = *model.control_bus;
        (g, w)
    } else {
        preserve_full_rank_strip0_latent_basis(&mut model.strips[0]);
        let mask_lite = GraRowPartitionMask::for_tier(Tier::Lite);
        let lite_steps = if inp.fast_mode { 10 } else { 88 };
        let lite_cfg = GraTrainConfig {
            tier: Tier::Lite,
            sample_rate_hz: inp.sr_hz,
            oversample_factor: 2,
            is_stereo: !inp.mono_out,
            steps: lite_steps,
            lr: 3.5e-2,
            optimize_strip_ctrl_weights: true,
            row_mask: Some(mask_lite),
            use_audio_only_divergence_weights: true,
            ..GraTrainConfig::default()
        };
        let mut res_lite =
            train_gra_hypernetwork_end_to_end(model, inp.gra_stems, &lite_cfg).map_err(map_err)?;
        let lite_wire_copy = res_lite.control_bus_wire;
        mask_lite.restore_frozen_wire(&mut res_lite.control_bus_wire, &lite_wire_copy);
        *model.control_bus = res_lite.control_bus_wire;
        (res_lite.gra, res_lite.control_bus_wire)
    };

    // When Stage B already co-trained Arena 0 and unlocked upper tiers across the multi-stem
    // dataset, only run an additional Stage C upper-tier row-masked pass when the project vault
    // contains stems beyond Stage B's coreset cap (`> 13` stems) and `!fast_mode`.
    if inp.fast_mode
        || inp.active_tier_for_gra == Tier::Lite
        || (locked_by_b && inp.gra_stems.len() <= 13)
    {
        *model.control_bus = cur_wire;
        return Ok(cur_gra);
    }

    let upper_steps = if locked_by_b { 8 } else { 18 };
    for (prev_tier, tier) in [
        (Tier::Lite, Tier::Full),
        (Tier::Full, Tier::Pro),
        (Tier::Pro, Tier::Ultra),
    ] {
        if tier.index() > inp.active_tier_for_gra.index() {
            break;
        }
        let prev_strip_count = SonaV5ModelF64::tier_strip_count(prev_tier);
        let saved_lower_strips = model.strips[..prev_strip_count].to_vec();
        let prev_gra = cur_gra.clone();
        let prev_wire = cur_wire;
        let row_mask = GraRowPartitionMask::for_tier(tier);

        *model.control_bus = prev_wire;
        let upper_cfg = GraTrainConfig {
            tier,
            sample_rate_hz: inp.sr_hz,
            oversample_factor: 2,
            is_stereo: !inp.mono_out,
            steps: upper_steps,
            lr: 2.2e-2,
            optimize_strip_ctrl_weights: true,
            row_mask: Some(row_mask),
            use_audio_only_divergence_weights: true,
            ..GraTrainConfig::default()
        };
        let mut res_t =
            train_gra_hypernetwork_end_to_end(model, inp.gra_stems, &upper_cfg).map_err(map_err)?;
        model.strips[..prev_strip_count].clone_from_slice(&saved_lower_strips);
        row_mask.restore_frozen_params(&mut res_t.gra, &prev_gra);
        row_mask.restore_frozen_wire(&mut res_t.control_bus_wire, &prev_wire);
        cur_gra = res_t.gra;
        cur_wire = res_t.control_bus_wire;
        *model.control_bus = cur_wire;
    }

    *model.control_bus = cur_wire;
    Ok(cur_gra)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;
    use std::collections::BTreeMap;

    use dnam_engine::schema::ControlSchemaDef;
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin, set_strip_unity_passthrough};
    use dnam_vm::math::DefaultMathBackend;
    use dnam_vm::{SonaVm, Tier};
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::F32;

    use crate::proj::capsules::build_proj_stmc_capsule;
    use crate::proj::directory::StmcTrajectoryWindow;
    use crate::proj::schema::{DnamProjManifest, StemProvenance, StemRegistryEntry};
    use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER};
    use crate::solver::stage_c_knobs::solve_stage_c_knobs;

    fn encode_fp32_mono(samples: &[f32]) -> Vec<u8> {
        let words: Vec<F32> = samples.iter().copied().map(F32::new).collect();
        words.as_bytes().to_vec()
    }

    #[test]
    fn test_stage_c_stationary_stem_observes_post_4096_macro_horizon_without_85ms_truncation() {
        // Stationary off-center stem of length 12,288 frames (`> 3x` past the retired `4,096`-frame
        // `85 ms` cap!) where dry signal energy enters strictly after frame `5,000` (`> 4,096`).
        // An 85 ms-truncated Stage C sees only silence on `0..4,096` and cannot learn the `+1.0`
        // boost (`2.0x`), whereas un-truncated Stage C observes `5,000..12,288` and recovers it!
        let n = 12_288_usize;
        let stmc_frames = crate::CORESET_FP32_MIN_FRAMES_PER_STEM;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.inputs = 1;
        manifest.base.io_config.output_mode = "mono".into();
        let ctrl: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "c_macro",
            "name": "MacroLevel",
            "type": "range",
            "declared_range": [0.0, 1.0],
            "safe_clamped_range": [0.0, 1.0],
            "default": 0.0
        }))
        .unwrap();
        manifest.base.controls_schema = vec![ctrl];

        let dry_mono: Vec<f32> = (0..stmc_frames)
            .map(|i| {
                if i < 5_000 {
                    0.0
                } else {
                    let t = (i as f64) / 48_000.0;
                    (0.30 * (TAU * 240.0 * t).sin() + 0.20 * (TAU * 920.0 * t).cos()) as f32
                }
            })
            .collect();
        let dry_lr: Vec<[f32; 2]> = dry_mono.iter().map(|&x| [x, x]).collect();
        let wet_star = dry_mono.clone();
        let wet_boost: Vec<f32> = dry_mono.iter().map(|&x| 1.90 * x).collect();

        let prov = StemProvenance {
            input_pcm_sha256: "1".repeat(64),
            target_pcm_sha256: "2".repeat(64),
            num_frames: stmc_frames as u64,
        };
        manifest.stems_registry = vec![
            StemRegistryEntry {
                stem_id: "star".into(),
                chunk_id: 0,
                enabled: true,
                is_star_center: true,
                controls_meta: BTreeMap::from([("c_macro".into(), serde_json::json!(0.0))]),
                provenance: prov.clone(),
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
            StemRegistryEntry {
                stem_id: "boost_late".into(),
                chunk_id: 1,
                enabled: true,
                is_star_center: false,
                controls_meta: BTreeMap::from([("c_macro".into(), serde_json::json!(1.0))]),
                provenance: prov,
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            },
        ];
        let win = StmcTrajectoryWindow {
            control_id: 0,
            ctrl_kind: 0,
            active_opt: 0,
            u_phys: 0.0,
            window_weight: 1.0,
            emr_velocity: 0.0,
        };
        let mut stmc_map = BTreeMap::new();
        stmc_map.insert(
            0,
            build_proj_stmc_capsule(
                0,
                STMC_FLAG_ENABLED | STMC_FLAG_STAR_CENTER,
                1.0,
                0.0,
                &[0; 88],
                0,
                &[win],
                &[0; 4_096],
                &encode_fp32_mono(&wet_star),
            )
            .unwrap(),
        );
        stmc_map.insert(
            1,
            build_proj_stmc_capsule(
                1,
                STMC_FLAG_ENABLED,
                1.0,
                0.0,
                &[0; 88],
                0,
                &[win],
                &[0; 4_096],
                &encode_fp32_mono(&wet_boost),
            )
            .unwrap(),
        );

        let mut model = SonaV5ModelF64::default();
        set_strip_unity_passthrough(&mut model.strips[0]);
        set_strip_unity_passthrough(&mut model.strips[1]);
        model.strips[1].w_ro_lr[0][0] = 0.05;
        model.strips[1].w_ro_lr[1][0] = 0.05;
        let compiled = manifest.base.compile_clamp_descriptors().unwrap();
        model.controls = compiled.iter().map(|d| d.to_wire()).collect();
        let mut dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();

        solve_stage_c_knobs(&manifest, &mut dbin, &stmc_map, &dry_lr, n, false).unwrap();

        let eval_slice = &dry_mono[5_200..9_200];
        let eval_gain = |tier: Tier, u_val: f32| -> f64 {
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&dbin, tier, 48_000.0).unwrap();
            vm.reset_and_set_controls_immediate(&[(0, u_val)]).unwrap();
            let lat = vm.get_latency_samples();
            let mut pad = eval_slice.to_vec();
            pad.resize(eval_slice.len() + lat, 0.0);
            let mut ol = vec![0.0_f32; pad.len()];
            let mut or = vec![0.0_f32; pad.len()];
            vm.process_block(&pad, &pad, &mut ol, &mut or).unwrap();
            let aligned = &ol[lat + 256..lat + eval_slice.len()];
            let ein: f64 = eval_slice[256..]
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum();
            let eout: f64 = aligned.iter().map(|&y| f64::from(y).powi(2)).sum();
            (eout / ein.max(1.0e-12)).sqrt()
        };

        let g_lite_hi = eval_gain(Tier::Lite, 1.0);
        let g_full_hi = eval_gain(Tier::Full, 1.0);
        assert!(
            g_lite_hi > 1.50 && g_full_hi > 1.50,
            "stationary Stage C must observe frames > 4,096 (85 ms) and recover ~1.9x gain: Lite={g_lite_hi:.3}, Full={g_full_hi:.3}"
        );
    }
}
