#![forbid(unsafe_code)]
//! Differentiable `31`-slot reverse-mode adjoint + persistent-`SonaVm` stage-target solver for
//! one Stage C control point (`ref[train.pipeline.control-projection-fit]`).

mod passes;
mod scoring;

use dnam_engine::schema::DnamError;
use dnam_train::control::gra::GraControlSample;
use dnam_train::control::{ControlSpec, FourBandTptBank, StageTargetBounds};
use dnam_train::perceptual::UattRepeatabilityBaseline;
use dnam_train::perceptual::loss::dual_weights::N_DUAL_DOMAINS;
use dnam_train::perceptual::loss::{
    SharedUattLossEvaluator, UattDomainRawLoss, UattLossConfig, build_dry_guide_signal,
};
use dnam_train::{SonaModelF64, StemDivergenceProfile, TrainRunner};
use dnam_vm::control::STAGE_TARGET_SLOTS;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use passes::{refine_full_slots_pass1_and_pass2, run_pass0_broadband_scale};
use scoring::{
    LiteGuardCtx, WindowScoreCtx, compute_stage_slot_sensitivities, eval_vm_window_uatt,
    extract_switch_options, guard_lite_stage_base, inv_tier_trim, is_broadband_dry_window,
    mid_signal, render_vm_with_stage_targets, select_adjoint_window, stage_c_loss_weights,
    window_mean_square_stereo,
};

/// All `31` active dispatch slots (`0..30`, slot `31` reserved `+0.0`).
pub(super) const PASS4_ALL_ACTIVE_SLOTS: [usize; 31] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30,
];
/// Base `16` `W_ctrl` dispatch slots (`0..15`) packed by `fit_and_pack_cp1_audited`.
pub(super) const PASS4_BASE16_ACTIVE_SLOTS: [usize; 16] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const MAX_ADJOINT_CORE_FRAMES: usize = 2_048;
const _: () = assert!(MAX_ADJOINT_CORE_FRAMES == 2_048);

/// Immutable inputs and pre-decoded models passed to [`solve_point_gra_sample`].
pub(super) struct PointSolveInputs<'a> {
    pub runner: &'a TrainRunner,
    pub base_ultra: &'a SonaModelF64,
    pub base_lite: &'a SonaModelF64,
    pub bounds: &'a StageTargetBounds,
    pub max_tier: Tier,
    pub mono_out: bool,
    pub dual_in: bool,
    pub phase_coherent: bool,
    pub sample_rate_hz: f64,
    pub repeatability: Option<&'a UattRepeatabilityBaseline>,
    pub div_profile: StemDivergenceProfile,
    pub dispatch_base16_only: bool,
    pub fast_mode: bool,
    pub dry_win: &'a [[f32; 2]],
    pub wet_win: &'a [[f32; 2]],
    pub phys_controls: Vec<f32>,
    pub specs: &'a [ControlSpec],
    pub bank: &'a FourBandTptBank,
}

impl PointSolveInputs<'_> {
    #[inline]
    pub(super) fn active_slots(&self) -> &'static [usize] {
        if self.dispatch_base16_only {
            &PASS4_BASE16_ACTIVE_SLOTS
        } else {
            &PASS4_ALL_ACTIVE_SLOTS
        }
    }
}

/// Persistent reusable `SonaVm` instances (`0` re-parses across control points and passes).
pub(super) struct PointSolveVms<'a, 'b> {
    pub vm_ultra: &'a mut SonaVm<'b, DefaultMathBackend>,
    pub vm_lite: &'a mut SonaVm<'b, DefaultMathBackend>,
}

/// ControlBus-evaluated `GRA` static latent context (`z_stage`, `g_edge`, `op_t_q`) for a point.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GraPointSeed {
    pub z_stage: [f64; 8],
    pub g_edge: [f64; 6],
    pub op_t_q: [f64; 16],
}

pub(super) struct AdjointStageState {
    pub(super) st: [f64; STAGE_TARGET_SLOTS],
    pub(super) l: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) score: f64,
    pub(super) raw: Option<UattDomainRawLoss>,
}

pub(super) struct AdjWindowSlices<'a> {
    pub(super) in_l32: &'a [f32],
    pub(super) in_r32: &'a [f32],
    pub(super) in_l: &'a [f64],
    pub(super) in_r: &'a [f64],
    pub(super) tgt_l: &'a [f64],
    pub(super) tgt_r: &'a [f64],
    pub(super) wet_m: &'a [f64],
    pub(super) y_star_u: &'a [f64],
    pub(super) y_star_l: &'a [f64],
    pub(super) full_warmup: usize,
    pub(super) warmup_adj: usize,
    pub(super) score_ultra_zero: f64,
    pub(super) broadband_adj: bool,
}

/// Calibrated `GRA` sample paired with normalized stage-slot sensitivity weights (`0..32`).
pub(super) struct PointGraCalibrationSample {
    pub sample: GraControlSample,
    pub stage_slot_weights: [f64; STAGE_TARGET_SLOTS],
}

/// Solves bounded `31`-slot `stage_targets` (`slot 31 == +0.0`), preserves evaluated `GRA` latent
/// context (`z_stage`, `g_edge`, `op_t_q`), and extracts diagonal stage-slot acoustic sensitivities.
pub(super) fn solve_point_gra_sample(
    inp: PointSolveInputs<'_>,
    seed: &GraPointSeed,
    vms: &mut PointSolveVms<'_, '_>,
) -> Result<PointGraCalibrationSample, DnamError> {
    let n = inp.dry_win.len().min(inp.wet_win.len());
    let keep_in_r = inp.dual_in || !inp.mono_out;
    let in_l32: Vec<f32> = inp.dry_win[..n].iter().map(|lr| lr[0]).collect();
    let in_r32: Vec<f32> = inp.dry_win[..n]
        .iter()
        .map(|lr| if keep_in_r { lr[1] } else { lr[0] })
        .collect();
    let in_l64: Vec<f64> = in_l32.iter().map(|&v| f64::from(v)).collect();
    let in_r64: Vec<f64> = in_r32.iter().map(|&v| f64::from(v)).collect();

    let wet_l: Vec<f64> = inp.wet_win[..n].iter().map(|lr| f64::from(lr[0])).collect();
    let wet_r: Vec<f64> = inp.wet_win[..n]
        .iter()
        .map(|lr| f64::from(if inp.mono_out { lr[0] } else { lr[1] }))
        .collect();

    let inv_u = inv_tier_trim(inp.base_ultra, inp.max_tier);
    let adj_tgt_l: Vec<f64> = wet_l.iter().map(|&v| v * inv_u).collect();
    let adj_tgt_r: Vec<f64> = wet_r.iter().map(|&v| v * inv_u).collect();

    let warmup = (n / 8).min(256).min(n.saturating_sub(8));
    let zero_st = [0.0_f64; STAGE_TARGET_SLOTS];
    if n <= warmup + 8 || window_mean_square_stereo(&in_l64, &in_r64, warmup, n - warmup) <= 1.0e-12
    {
        let switch_options = extract_switch_options(inp.specs, &inp.phys_controls);
        return Ok(PointGraCalibrationSample {
            sample: GraControlSample {
                phys_controls: inp.phys_controls,
                switch_options,
                stage_targets_base: zero_st,
                stage_targets_ultra_delta: None,
                z_stage_base: seed.z_stage,
                z_stage_ultra_delta: None,
                g_edge_base: seed.g_edge,
                g_edge_ultra_delta: None,
                op_t_q_base: seed.op_t_q,
                op_t_q_ultra_delta: None,
            },
            stage_slot_weights: zero_st,
        });
    }
    let sr_hz = if inp.sample_rate_hz.is_finite() && inp.sample_rate_hz > 0.0 {
        inp.sample_rate_hz
    } else {
        48_000.0
    };
    let score_weights = stage_c_loss_weights(&inp);
    let score_eval = if wet_l.len() > warmup + 8 {
        let tgt_r = if inp.mono_out {
            &wet_l[..n]
        } else {
            &wet_r[..n]
        };
        let dry_built = build_dry_guide_signal(&in_l64[..n], &in_r64[..n], !inp.dual_in);
        let dry_sq: f64 = dry_built[warmup..n].iter().map(|&v| v * v).sum();
        let dry_guide = if dry_sq > 1.0e-18 {
            dry_built
        } else {
            wet_l[..n].to_vec()
        };
        SharedUattLossEvaluator::new_with_repeatability(
            &dry_guide,
            &wet_l[..n],
            tgt_r,
            inp.repeatability,
            UattLossConfig {
                sample_rate_hz: sr_hz,
                warmup,
                is_stereo: !inp.mono_out,
                single_input: !inp.dual_in,
                weights: score_weights,
                ..UattLossConfig::default()
            },
        )
        .ok()
    } else {
        None
    };
    let active_mask = score_eval
        .as_ref()
        .map_or([false; N_DUAL_DOMAINS], |e| e.active_domain_mask());
    let score_ctx = WindowScoreCtx {
        score_eval,
        weights: score_weights,
        active_mask,
    };

    let (su0, sr_u0) = render_vm_with_stage_targets(vms.vm_ultra, &in_l32, &in_r32, &zero_st)?;
    let y_star_u = mid_signal(&su0, &sr_u0);
    let (score_ultra_zero, raw_ultra_zero) = eval_vm_window_uatt(&score_ctx, &su0, &sr_u0);

    let (sl0, sr0) = render_vm_with_stage_targets(vms.vm_lite, &in_l32, &in_r32, &zero_st)?;
    let y_star_l = mid_signal(&sl0, &sr0);
    let (score_lite_zero, _) = eval_vm_window_uatt(&score_ctx, &sl0, &sr0);

    let os2x_active = inp.base_ultra.sample_rate_hz <= 192_000.0;
    let max_adj_frames = if os2x_active {
        MAX_ADJOINT_CORE_FRAMES / 2
    } else {
        MAX_ADJOINT_CORE_FRAMES
    };
    let (adj_off, n_adj) = select_adjoint_window(&in_l64, &in_r64, n, max_adj_frames);
    let adj_end = adj_off + n_adj;
    let warmup_adj = (n_adj / 8).min(256).min(n_adj.saturating_sub(8));
    let broadband_adj = is_broadband_dry_window(&in_l64[adj_off..adj_end], warmup_adj, sr_hz);
    let wet_m = mid_signal(&wet_l, &wet_r);
    let adj_slices = AdjWindowSlices {
        in_l32: &in_l32,
        in_r32: &in_r32,
        in_l: &in_l64[adj_off..adj_end],
        in_r: &in_r64[adj_off..adj_end],
        tgt_l: &adj_tgt_l[adj_off..adj_end],
        tgt_r: &adj_tgt_r[adj_off..adj_end],
        wet_m: &wet_m,
        y_star_u: &y_star_u,
        y_star_l: &y_star_l,
        full_warmup: warmup,
        warmup_adj,
        score_ultra_zero,
        broadband_adj,
    };

    let zero_state = AdjointStageState {
        st: zero_st,
        l: su0,
        r: sr_u0,
        score: score_ultra_zero,
        raw: raw_ultra_zero,
    };
    let cur = if inp.dispatch_base16_only {
        zero_state
    } else {
        run_pass0_broadband_scale(
            &inp,
            vms.vm_ultra,
            &score_ctx,
            &adj_slices,
            &seed.z_stage,
            zero_state,
        )?
    };

    let (st_final, grad_opt) =
        refine_full_slots_pass1_and_pass2(&inp, vms, &score_ctx, &adj_slices, &seed.z_stage, cur)?;
    let stage_slot_weights =
        compute_stage_slot_sensitivities(&inp, &adj_slices, &seed.z_stage, grad_opt, &st_final);

    let (st_base, st_ultra_delta) = {
        let lite_ctx = LiteGuardCtx {
            inp: &inp,
            in_l32: &in_l32,
            in_r32: &in_r32,
            in_l64: &in_l64,
            in_r64: &in_r64,
            wet_l64: &wet_l,
            wet_r64: &wet_r,
            adj_off,
            n_adj,
            warmup_adj,
            score_lite_zero,
            broadband_adj,
        };
        guard_lite_stage_base(vms.vm_lite, &lite_ctx, &score_ctx, &st_final)?
    };

    let switch_options = extract_switch_options(inp.specs, &inp.phys_controls);

    Ok(PointGraCalibrationSample {
        sample: GraControlSample {
            phys_controls: inp.phys_controls,
            switch_options,
            stage_targets_base: st_base,
            stage_targets_ultra_delta: st_ultra_delta,
            z_stage_base: seed.z_stage,
            z_stage_ultra_delta: None,
            g_edge_base: seed.g_edge,
            g_edge_ultra_delta: None,
            op_t_q_base: seed.op_t_q,
            op_t_q_ultra_delta: None,
        },
        stage_slot_weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::control::{ControlKindSpec, hoist_stage_targets_onto_model};
    use dnam_train::{Pass5EmitConfig, decode_dnam_bin_to_model, encode_model_to_dnam_bin};
    use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
    use std::f64::consts::TAU;

    #[test]
    fn test_solve_point_cp1_sample_recovers_extended_gra_slot_with_persistent_vm() {
        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = 4;
        model.fir_l[0] = 0.5;
        model.fir_r[0] = 0.5;
        model.tank_dry_mix = 0.5;
        model.pre_conv_u_gain = [0.6, 0.6];
        for k in 0..4 {
            model.transport_quads[k].delay_samples = [16.0; 4];
            model.transport_quads[k].g_loop = 0.25;
            model.transport_quads[k].wet_tap_l = [0.25, 0.1, 0.0, 0.0];
            model.transport_quads[k].wet_tap_r = [0.1, 0.25, 0.0, 0.0];
        }

        let mut teacher_targets = [0.0_f64; STAGE_TARGET_SLOTS];
        teacher_targets[0] = 0.4;
        teacher_targets[22] = 0.6; // Extended `GRA` slot: `op_t_dry_mix_mod`.
        let hoisted =
            hoist_stage_targets_onto_model(&model, &teacher_targets, &[0.0; 8], Tier::Ultra);

        let dbin_base = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
        let dbin_teacher =
            encode_model_to_dnam_bin(&hoisted.model, Pass5EmitConfig::default()).unwrap();

        let n = 512usize;
        let dry_lr: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s = (0.3 * (TAU * 220.0 * t).sin() + 0.15 * (TAU * 1100.0 * t).cos()) as f32;
                [s, 0.8 * s]
            })
            .collect();
        let in_l: Vec<f32> = dry_lr.iter().map(|lr| lr[0]).collect();
        let in_r: Vec<f32> = dry_lr.iter().map(|lr| lr[1]).collect();

        let mut vm_teach =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&dbin_teacher, Tier::Ultra, 48_000.0)
                .unwrap();
        let lat = vm_teach.get_latency_samples();
        let mut ext_l = in_l.clone();
        ext_l.resize(n + lat, 0.0);
        let mut ext_r = in_r.clone();
        ext_r.resize(n + lat, 0.0);
        let (mut wl, mut wr) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm_teach
            .process_block(&ext_l, &ext_r, &mut wl, &mut wr)
            .unwrap();
        let wet_lr: Vec<[f32; 2]> = wl[lat..lat + n]
            .iter()
            .zip(&wr[lat..lat + n])
            .map(|(&l, &r)| [l, r])
            .collect();

        let ultra_slice = strip_dnam_bin_to_tier(&dbin_base, Tier::Ultra).unwrap();
        let lite_slice = strip_dnam_bin_to_tier(&dbin_base, Tier::Lite).unwrap();
        let base_ultra = decode_dnam_bin_to_model(ultra_slice).unwrap();
        let base_lite = decode_dnam_bin_to_model(lite_slice).unwrap();
        let runner = TrainRunner::cpu();
        let bank = FourBandTptBank::new(48_000.0);
        let bounds = StageTargetBounds::canonical(true, 16.0);
        let specs = vec![ControlSpec {
            kind: ControlKindSpec::Range {
                declared_min: 0.0,
                declared_max: 1.0,
                default_val: 0.0,
                obs_min: 0.0,
                obs_max: 1.0,
                unique_values: 2,
                lobatto_anchors: [0.0, 0.5, 1.0],
            },
        }];

        let uv = DnamBinView::parse(ultra_slice).unwrap();
        let lv = DnamBinView::parse(lite_slice).unwrap();
        let mut vm_ultra =
            SonaVm::<DefaultMathBackend>::from_view_owned(&uv, Tier::Ultra, 48_000.0, false)
                .unwrap();
        let mut vm_lite =
            SonaVm::<DefaultMathBackend>::from_view_owned(&lv, Tier::Lite, 48_000.0, false)
                .unwrap();

        let mut vms = PointSolveVms {
            vm_ultra: &mut vm_ultra,
            vm_lite: &mut vm_lite,
        };
        let samp = solve_point_gra_sample(
            PointSolveInputs {
                runner: &runner,
                base_ultra: &base_ultra,
                base_lite: &base_lite,
                bounds: &bounds,
                max_tier: Tier::Ultra,
                mono_out: false,
                dual_in: true,
                phase_coherent: true,
                sample_rate_hz: 48_000.0,
                repeatability: None,
                div_profile: super::super::divergence::uniform_fallback_divergence_profile(true),
                dispatch_base16_only: false,
                fast_mode: false,
                dry_win: &dry_lr,
                wet_win: &wet_lr,
                phys_controls: vec![1.0],
                specs: &specs,
                bank: &bank,
            },
            &GraPointSeed::default(),
            &mut vms,
        )
        .expect("31-slot adjoint sample solve should succeed");

        assert_eq!(samp.sample.stage_targets_base[31], 0.0);
        let mut eff_st = [0.0_f64; STAGE_TARGET_SLOTS];
        for i in 0..STAGE_TARGET_SLOTS - 1 {
            eff_st[i] = samp.sample.stage_targets_base[i]
                + samp.sample.stage_targets_ultra_delta.map_or(0.0, |d| d[i]);
        }
        assert!(
            eff_st[22] > 0.10,
            "expected positive slot 22 GRA recovery, got {}",
            eff_st[22]
        );
        let (rl, rr) = render_vm_with_stage_targets(vms.vm_ultra, &in_l, &in_r, &eff_st).unwrap();
        let (mut err_sq, mut ref_sq) = (0.0_f64, 0.0_f64);
        for t in 64..n {
            let tl = f64::from(wet_lr[t][0]);
            let tr = f64::from(wet_lr[t][1]);
            err_sq += (rl[t] - tl).powi(2) + (rr[t] - tr).powi(2);
            ref_sq += tl * tl + tr * tr;
        }
        let err_db = 10.0 * (err_sq / ref_sq.max(1.0e-18)).max(1.0e-16).log10();
        assert!(
            err_db < -30.0,
            "recovered Stage C targets must match teacher < -30 dB, got {err_db} dB"
        );
        assert!(samp.stage_slot_weights[22] > 0.0);
        assert_eq!(samp.stage_slot_weights[31], 0.0);

        // Silent window short-circuit and warm-seed + base16-only mono path smoke.
        let silent = [[0.0_f32; 2]; 64];
        let silent_samp = solve_point_gra_sample(
            PointSolveInputs {
                runner: &runner,
                base_ultra: &base_ultra,
                base_lite: &base_lite,
                bounds: &bounds,
                max_tier: Tier::Pro,
                mono_out: true,
                dual_in: false,
                phase_coherent: true,
                sample_rate_hz: 48_000.0,
                repeatability: None,
                div_profile: super::super::divergence::uniform_fallback_divergence_profile(false),
                dispatch_base16_only: true,
                fast_mode: false,
                dry_win: &silent,
                wet_win: &silent,
                phys_controls: vec![0.5],
                specs: &specs,
                bank: &bank,
            },
            &GraPointSeed::default(),
            &mut vms,
        )
        .unwrap();
        assert_eq!(
            silent_samp.sample.stage_targets_base,
            [0.0; STAGE_TARGET_SLOTS]
        );

        let warm_seed = GraPointSeed {
            z_stage: [0.15; 8],
            g_edge: [0.05; 6],
            op_t_q: [0.05; 16],
        };
        let warm_samp = solve_point_gra_sample(
            PointSolveInputs {
                runner: &runner,
                base_ultra: &base_ultra,
                base_lite: &base_lite,
                bounds: &bounds,
                max_tier: Tier::Pro,
                mono_out: true,
                dual_in: false,
                phase_coherent: true,
                sample_rate_hz: 48_000.0,
                repeatability: None,
                div_profile: super::super::divergence::uniform_fallback_divergence_profile(false),
                dispatch_base16_only: true,
                fast_mode: false,
                dry_win: &dry_lr,
                wet_win: &wet_lr,
                phys_controls: vec![1.0],
                specs: &specs,
                bank: &bank,
            },
            &warm_seed,
            &mut vms,
        )
        .unwrap();
        assert_eq!(warm_samp.sample.stage_targets_base[31], 0.0);
    }

    #[test]
    fn test_point_gn_spectral_bus_pole45_switch_clears_20db() {
        use crate::solver::stage_b_backbone::spectral_bus::try_apply_spectral_control_bus_pass3_with_options;
        use crate::stimulus::laws::TopologyProbeMode;
        use crate::stimulus::pipeline::schoukens::build_schoukens_pintelon_coreset_48k;
        use dnam_train::solver::StereoTrainingPairs;
        use dnam_train::{Pass5EmitConfig, encode_model_to_dnam_bin, run_pass1_probe};
        use dnam_vm::bin::{DnamBinView, strip_dnam_bin_to_tier};
        use std::collections::BTreeSet;

        let ex = build_schoukens_pintelon_coreset_48k(
            &[0x42; 256],
            TopologyProbeMode::Mono1To1,
            crate::CORESET_FP32_MIN_FRAMES_PER_STEM,
            &BTreeSet::new(),
        );
        let n = 4_096_usize;
        let dry = &ex.dry_l[..n];
        let mut os0 = crate::test_utils::TestOversampler4x::default();
        let mut os1 = crate::test_utils::TestOversampler4x::default();
        let mut lp1 = 0.0_f64;
        let mut star_f64 = Vec::with_capacity(n);
        let mut sw_f64 = Vec::with_capacity(n);
        for &x in dry {
            let [y0, _] = os0.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                let g = 0.65 * u;
                [g - 0.04 * g * g * g, 0.0]
            });
            star_f64.push(y0);
            let [y1, _] = os1.process_frame_4x(f64::from(x), 0.0, |_sub, u, _| {
                let g = 0.65 * u;
                [g - 0.04 * g * g * g, 0.0]
            });
            lp1 = 0.55 * y1 + 0.45 * lp1;
            sw_f64.push(lp1);
        }
        let in_f64: Vec<f64> = dry.iter().copied().map(f64::from).collect();
        let pairs = StereoTrainingPairs {
            in_l: &in_f64,
            in_r: &in_f64,
            target_l: &star_f64,
            target_r: &star_f64,
        };
        let runner = TrainRunner::cpu();
        let mut model = run_pass1_probe(&in_f64, &in_f64, &star_f64, &star_f64, 48_000.0, 256, 32)
            .map_or_else(|_| SonaModelF64::new(48_000.0), |p| p.1);
        let applied = try_apply_spectral_control_bus_pass3_with_options(
            &runner, &mut model, &pairs, 256, 3_904.0, true,
        )
        .unwrap();
        assert!(applied);
        let bin = encode_model_to_dnam_bin(
            &model,
            Pass5EmitConfig {
                stereo_out: false,
                single_input: true,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let ultra_sl = strip_dnam_bin_to_tier(&bin, Tier::Ultra).unwrap();
        let lite_sl = strip_dnam_bin_to_tier(&bin, Tier::Lite).unwrap();
        let base_ultra = dnam_train::decode_dnam_bin_to_model(ultra_sl).unwrap();
        let base_lite = dnam_train::decode_dnam_bin_to_model(lite_sl).unwrap();
        let uv = DnamBinView::parse(ultra_sl).unwrap();
        let lv = DnamBinView::parse(lite_sl).unwrap();
        let mut vm_ultra =
            SonaVm::<DefaultMathBackend>::from_view_owned(&uv, Tier::Ultra, 48_000.0, false)
                .unwrap();
        let mut vm_lite =
            SonaVm::<DefaultMathBackend>::from_view_owned(&lv, Tier::Lite, 48_000.0, false)
                .unwrap();
        let mut vms = PointSolveVms {
            vm_ultra: &mut vm_ultra,
            vm_lite: &mut vm_lite,
        };
        let bounds = StageTargetBounds::canonical_v4(true, 16.0);
        let specs = vec![ControlSpec {
            kind: ControlKindSpec::Switch {
                num_options: 2,
                default_opt: 0,
                declared_mask: 0b11,
                observed_mask: 0b11,
            },
        }];
        let bank = FourBandTptBank::new(48_000.0);
        let dry_lr: Vec<[f32; 2]> = dry.iter().map(|&x| [x, 0.0]).collect();
        let wet_lr: Vec<[f32; 2]> = sw_f64.iter().map(|&y| [y as f32, y as f32]).collect();
        let solved = solve_point_gra_sample(
            PointSolveInputs {
                runner: &runner,
                base_ultra: &base_ultra,
                base_lite: &base_lite,
                bounds: &bounds,
                max_tier: Tier::Ultra,
                mono_out: true,
                dual_in: false,
                phase_coherent: true,
                sample_rate_hz: 48_000.0,
                repeatability: None,
                div_profile: super::super::divergence::uniform_fallback_divergence_profile(false),
                dispatch_base16_only: false,
                fast_mode: false,
                dry_win: &dry_lr,
                wet_win: &wet_lr,
                phys_controls: vec![1.0],
                specs: &specs,
                bank: &bank,
            },
            &GraPointSeed::default(),
            &mut vms,
        )
        .unwrap();
        let mut eff_st = [0.0_f64; STAGE_TARGET_SLOTS];
        for i in 0..STAGE_TARGET_SLOTS - 1 {
            eff_st[i] = solved.sample.stage_targets_base[i]
                + solved
                    .sample
                    .stage_targets_ultra_delta
                    .map_or(0.0, |d| d[i]);
        }
        let (ol, _or) = render_vm_with_stage_targets(vms.vm_ultra, dry, dry, &eff_st).unwrap();
        let w = 256_usize;
        let mut cache = crate::metrics::UattCertTargetCache::new(
            &in_f64[w..],
            &sw_f64[w..],
            &sw_f64[w..],
            48_000.0,
            0.0,
        )
        .unwrap();
        let fast = cache.eval_fast_cert_cached(&ol[w..], &ol[w..]).unwrap();
        assert!(
            fast.phase_lock_db < -20.0 && fast.tone_ltas_db < 1.5,
            "solve_point_gra_sample failed on pole45: fast={fast:?}, eff_st={eff_st:?}, base={:?}, delta={:?}",
            solved.sample.stage_targets_base,
            solved.sample.stage_targets_ultra_delta,
        );

        // Now test P=2 GRA packing with [star(0,0), range(-0.8,0), range(+0.8,0), switch(0,1)]!
        let specs2 = vec![
            ControlSpec {
                kind: ControlKindSpec::Range {
                    declared_min: -1.0,
                    declared_max: 1.0,
                    default_val: 0.0,
                    obs_min: -1.0,
                    obs_max: 1.0,
                    unique_values: 3,
                    lobatto_anchors: [-1.0, 0.0, 1.0],
                },
            },
            specs[0].clone(),
        ];
        let mut s_sw = solved.sample.clone();
        s_sw.phys_controls = vec![0.0, 1.0];
        s_sw.switch_options = vec![0, 1];
        let s_star = dnam_train::control::gra::GraControlSample {
            phys_controls: vec![0.0, 0.0],
            switch_options: vec![0, 0],
            stage_targets_base: [0.0; 32],
            stage_targets_ultra_delta: None,
            z_stage_base: [0.0; 8],
            z_stage_ultra_delta: None,
            g_edge_base: [0.0; 6],
            g_edge_ultra_delta: None,
            op_t_q_base: [0.0; 16],
            op_t_q_ultra_delta: None,
        };
        // Test P=2 GRA packing with 12 asymmetric sweep points (fitting Ultra GRA since M=14 > lite_m) + switch(0,1)!
        let mut p2_samples = vec![s_star.clone()];
        let mut p2_weights = vec![[0.0; 32]];
        for k in 0..12 {
            let u = -1.0 + 2.0 * (k as f64) / 11.0;
            let mut s = s_star.clone();
            s.phys_controls = vec![u as f32, 0.0];
            s.stage_targets_base[22] = if u < 0.0 { 0.22 * u } else { 0.14 * u };
            s.stage_targets_base[30] = if u < 0.0 { 0.13 * u } else { 0.10 * u };
            p2_samples.push(s);
            let mut w_row = [0.0; 32];
            w_row[22] = 1.0;
            w_row[30] = 1.0;
            p2_weights.push(w_row);
        }
        p2_samples.push(s_sw);
        p2_weights.push(solved.stage_slot_weights);
        let p1 = dnam_train::control::audit_phase1_controls(
            &specs2,
            &dnam_train::control::StageStabilityConstraint::default(),
        )
        .unwrap();
        let rw = dnam_train::control::gra::RowSensitivityWeights::from_stage_slot_sensitivities(
            p2_weights,
        );
        let gra = dnam_train::control::gra::fit_and_pack_gra_audited_with_weights(
            &specs2,
            &p1,
            &p2_samples,
            &[],
            dnam_train::control::gra::GraFitConfig::default(),
            Some(&rw),
        )
        .unwrap();
        let mut bin_p2 = bin.clone();
        super::super::wire_patch::patch_dnam_bin_control_bus(
            &mut bin_p2,
            Some(&p1),
            Some(&gra.cp1),
            true,
        )
        .unwrap();
        let mut vm_p2 =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_p2, Tier::Ultra, 48_000.0)
                .unwrap();
        vm_p2
            .reset_and_set_controls_immediate(&[(0, 0.0), (1, 1.0)])
            .unwrap();
        let lat_p2 = vm_p2.get_latency_samples();
        let mut pad_p2 = dry.to_vec();
        pad_p2.resize(n + lat_p2, 0.0);
        let (mut o_p2, mut or_p2) = (vec![0.0_f32; n + lat_p2], vec![0.0_f32; n + lat_p2]);
        vm_p2
            .process_block(&pad_p2, &pad_p2, &mut o_p2, &mut or_p2)
            .unwrap();
        let pred_p2: Vec<f64> = o_p2[lat_p2..lat_p2 + n]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let fast_p2 = cache
            .eval_fast_cert_cached(&pred_p2[w..], &pred_p2[w..])
            .unwrap();
        assert!(
            fast_p2.phase_lock_db < -20.0 && fast_p2.tone_ltas_db < 1.5,
            "GRA P=2 failed on pole45: fast_p2={fast_p2:?}, eff_st={eff_st:?}, gra_mse=({}, {})",
            gra.fit_mse_base,
            gra.fit_mse_ultra,
        );

        // Now test solve_point_gra_sample with specs2 (Range + Switch) and solve_stage_c_knobs_with_options!
        let solved2 = solve_point_gra_sample(
            PointSolveInputs {
                runner: &runner,
                base_ultra: &base_ultra,
                base_lite: &base_lite,
                bounds: &bounds,
                max_tier: Tier::Ultra,
                mono_out: true,
                dual_in: false,
                phase_coherent: true,
                sample_rate_hz: 48_000.0,
                repeatability: None,
                div_profile: super::super::divergence::uniform_fallback_divergence_profile(false),
                dispatch_base16_only: false,
                fast_mode: false,
                dry_win: &dry_lr,
                wet_win: &wet_lr,
                phys_controls: vec![0.0, 1.0],
                specs: &specs2,
                bank: &bank,
            },
            &GraPointSeed::default(),
            &mut vms,
        )
        .unwrap();
        let mut eff2 = [0.0_f64; STAGE_TARGET_SLOTS];
        for i in 0..STAGE_TARGET_SLOTS - 1 {
            eff2[i] = solved2.sample.stage_targets_base[i]
                + solved2
                    .sample
                    .stage_targets_ultra_delta
                    .map_or(0.0, |d| d[i]);
        }
        let (ol2, _) = render_vm_with_stage_targets(vms.vm_ultra, dry, dry, &eff2).unwrap();
        let fast2 = cache.eval_fast_cert_cached(&ol2[w..], &ol2[w..]).unwrap();
        assert!(
            fast2.phase_lock_db < -20.0 && fast2.tone_ltas_db < 1.5,
            "P=2 solve_point_gra_sample failed: fast2={fast2:?}, eff2={eff2:?}, sw_wts={:?}",
            solved2.stage_slot_weights,
        );
    }
}
