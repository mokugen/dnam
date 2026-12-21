#![forbid(unsafe_code)]
//! Stage A -> Stage B [`StageAPhysicsSeed`] (`{T, P, Q}`) and cross-stem
//! `anchor_bla_spectra` (`{ReferencePivot} U K_anchor`) handoff for
//! [`super::solve_stage_b_backbone_with_pass1`] (`ADR-0030`, `REQ-1.6`, `REQ-1.9`,
//! `ref[train.pipeline.physics-probe]`, `ref[train.pipeline.backbone-trajectory-opt]`).

use dnam_train::{
    BlaStimulusFraming, ConstructiveBoosterConfig, ErbSpectrum2048, NUM_ERB_VF_BINS,
    estimate_erb_bla_spectrum,
};

use crate::proj::schema::DnamProjManifest;
use crate::solver::stage_a_probe::StageAPhysicsSeed;

use super::contrastive_stems::ContrastiveStemAudio;
use super::stat_helpers::{
    TRAIN_CORE_PDC_LIVE_2X, build_precomputed_bla_spectrum, build_stereo_buffers,
};

const MAX_ANCHOR_BLA_STEMS: usize = 16;
const MAX_WELCH_STEM_FRAMES: usize = 16_384;

/// Full-length and fit-windowed `ReferencePivot` audio coordinates passed to
/// [`populate_stage_b_seed_and_wh_handoff`].
pub(super) struct StageBHandoffAudio<'a> {
    pub(super) dry_lr: &'a [[f32; 2]],
    pub(super) wet_lr: &'a [[f32; 2]],
    pub(super) active_samples: usize,
    pub(super) fit_start: usize,
    pub(super) fit_samples: usize,
}

/// Populates `booster_cfg` with:
/// 1. Stage A's [`StageAPhysicsSeed`] (`initial_physics_seed`: `{T, P, Q}`),
/// 2. Off-center stationary `anchor_bla_spectra` across `contrastive_stems` when `P >= 1`, and
/// 3. Window-consistent `precomputed_bla_spec` + `bla_framing` (clearing `bla_framing` while
///    preserving `precomputed_bla_spec` and `anchor_bla_spectra` whenever `fit_samples` is
///    sub-windowed below `Regime 1`, so `Strip 0` post-clip `[L_4 -> M_4 -> L_5]` and pre-clip
///    `L_0..L_1` always factorize as a matched pair).
pub(super) fn populate_stage_b_seed_and_wh_handoff(
    booster_cfg: &mut ConstructiveBoosterConfig,
    manifest: &DnamProjManifest,
    audio: &StageBHandoffAudio<'_>,
    precomputed_pass1: Option<&StageAPhysicsSeed>,
    contrastive_stems: &[ContrastiveStemAudio],
    bla_framing: Option<&BlaStimulusFraming>,
) {
    if let Some(seed) = precomputed_pass1 {
        booster_cfg.initial_physics_seed = Some(Box::new(seed.model.clone()));
    }

    if !manifest.base.controls_schema.is_empty() && !contrastive_stems.is_empty() {
        booster_cfg.anchor_bla_spectra = build_offcenter_anchor_bla_spectra(
            manifest,
            audio.dry_lr,
            audio.active_samples,
            contrastive_stems,
            bla_framing,
        );
    }

    let Some(framing) = bla_framing else {
        return;
    };
    booster_cfg.precomputed_bla_spec = build_precomputed_bla_spectrum(
        manifest,
        audio.dry_lr,
        audio.wet_lr,
        audio.active_samples,
        framing,
    );

    let default_end = framing
        .period_fft_len
        .unwrap_or(16_384)
        .min(audio.active_samples);
    let (s_start, s_end) = framing.sample_range.unwrap_or((0, default_end));
    let fit_covers_regime1 = audio.fit_start <= s_start
        && audio.fit_start.saturating_add(audio.fit_samples)
            >= s_end.saturating_add(TRAIN_CORE_PDC_LIVE_2X);

    if fit_covers_regime1 {
        let mut adjusted = framing.clone();
        adjusted.sample_range = Some((s_start - audio.fit_start, s_end - audio.fit_start));
        booster_cfg.bla_framing = Some(adjusted);
    } else {
        // Sub-windowed fast fit (`fit_samples < s_end + PDC`): clear `bla_framing` so `booster`
        // never indexes `s_start..s_end` out of bounds on the truncated window, while keeping
        // `precomputed_bla_spec` and `anchor_bla_spectra` intact so `booster` never divides `H_pre`
        // out of `Strip 0` `[L_4 -> M_4 -> L_5]` without simultaneously warm-starting `L_0..L_1`.
        booster_cfg.bla_framing = None;
    }
}

fn build_offcenter_anchor_bla_spectra(
    manifest: &DnamProjManifest,
    dry_lr: &[[f32; 2]],
    active_samples: usize,
    contrastive_stems: &[ContrastiveStemAudio],
    bla_framing: Option<&BlaStimulusFraming>,
) -> Vec<ErbSpectrum2048> {
    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let sr_hz = f64::from(manifest.base.sample_rate_train_hz.max(8_000));
    let mut out = Vec::with_capacity(contrastive_stems.len().min(MAX_ANCHOR_BLA_STEMS));

    for stem in contrastive_stems.iter().take(MAX_ANCHOR_BLA_STEMS) {
        if let Some(framing) = bla_framing {
            let need_end = framing
                .sample_range
                .map_or(0, |(_, e)| e)
                .max(framing.period_fft_len.unwrap_or(0));
            if stem.wet_lr.len() >= need_end.max(64)
                && dry_lr.len() >= need_end.max(64)
                && let Some(spec) = build_precomputed_bla_spectrum(
                    manifest,
                    dry_lr,
                    &stem.wet_lr,
                    active_samples,
                    framing,
                )
            {
                out.push(spec);
                continue;
            }
        }
        let n_stem = active_samples
            .min(dry_lr.len())
            .min(stem.wet_lr.len())
            .min(MAX_WELCH_STEM_FRAMES);
        if n_stem < 256 {
            continue;
        }
        let (dl, dr, tl, tr) =
            build_stereo_buffers(dry_lr, &stem.wet_lr, mono_out, dual_in, n_stem);
        if let Ok(spec) = estimate_erb_bla_spectrum(&dl, &dr, &tl, &tr, sr_hz, NUM_ERB_VF_BINS) {
            out.push(spec);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use core::f64::consts::{PI, TAU};

    use dnam_engine::schema::ControlSchemaDef;
    use dnam_train::{SonaV5ModelF64, decode_dnam_bin_to_v5_model};

    use crate::proj::schema::DnamProjManifest;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use crate::solver::progress::TrainerProgressHandle;
    use crate::solver::stage_a_probe::{StageAConfig, run_stage_a_physics_probe_with_result};
    use crate::solver::stage_b_backbone::{
        ContrastiveStemAudio, StageBBackboneSpec, StageBSolveConfig,
        solve_stage_b_backbone_with_pass1,
    };
    use crate::solver::{ComputeBackendPreference, SolverQualityMode};

    fn fast_test_stage_b_cfg() -> StageBSolveConfig {
        StageBSolveConfig {
            gram_frame_stride: 4,
            preserve_existing_backbone: false,
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 0,
            },
            backend_preference: ComputeBackendPreference::Cpu,
            rep_profiles: None,
            finalize_pass5: false,
        }
    }

    fn apply_svf_notch(sig: &[f64], fc_hz: f64, sr: f64, depth: f64) -> Vec<f64> {
        let g = (PI * fc_hz / sr).tan();
        let k = 0.55;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
        sig.iter()
            .map(|&u| {
                let v3 = u - s2;
                let v1 = a1 * s1 + a2 * v3;
                let v2 = s2 + a2 * s1 + a3 * v3;
                s1 = 2.0 * v1 - s1;
                s2 = 2.0 * v2 - s2;
                u - depth * k * v1
            })
            .collect()
    }

    fn apply_4x12_cab(sig: &[f64], sr: f64) -> Vec<f64> {
        let g_hp = (PI * 110.0 / sr).tan();
        let k_hp = 0.80;
        let a1_h = 1.0 / (1.0 + g_hp * (g_hp + k_hp));
        let a2_h = g_hp * a1_h;
        let a3_h = g_hp * a2_h;

        let g_lp = (PI * 3_300.0 / sr).tan();
        let k_lp = 0.90;
        let a1_l = 1.0 / (1.0 + g_lp * (g_lp + k_lp));
        let a2_l = g_lp * a1_l;
        let a3_l = g_lp * a2_l;

        let (mut h1, mut h2, mut l1, mut l2) = (0.0, 0.0, 0.0, 0.0);
        sig.iter()
            .map(|&u| {
                let vh3 = u - h2;
                let vh1 = a1_h * h1 + a2_h * vh3;
                let vh2 = h2 + a2_h * h1 + a3_h * vh3;
                h1 = 2.0 * vh1 - h1;
                h2 = 2.0 * vh2 - h2;
                let hp = u - k_hp * vh1 - vh2;

                let vl3 = hp - l2;
                let vl1 = a1_l * l1 + a2_l * vl3;
                let vl2 = l2 + a2_l * l1 + a3_l * vl3;
                l1 = 2.0 * vl1 - l1;
                l2 = 2.0 * vl2 - l2;
                vl2
            })
            .collect()
    }

    fn synth_stage_ab_broadband(sr: f64, n: usize) -> (Vec<f64>, Vec<[f32; 2]>) {
        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let dry_f64: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let wn = (((rng >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5) * 0.25;
                0.34 * (TAU * 175.0 * t).sin()
                    + 0.24 * (TAU * 680.0 * t).cos()
                    + 0.18 * (TAU * 2_250.0 * t).sin()
                    + wn
            })
            .collect();
        let dry_lr: Vec<[f32; 2]> = dry_f64.iter().map(|&v| [v as f32, v as f32]).collect();
        (dry_f64, dry_lr)
    }

    #[test]
    fn test_stage_a_to_stage_b_pooled_q_handoff_preserves_and_refines_bitcrusher() {
        let sr = 48_000.0;
        let n = 4_096_usize;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();
        let (dry_f64, dry_lr) = synth_stage_ab_broadband(sr, n);

        let mut held = dry_f64[0];
        let mut prev_tick = -1_i64;
        let wet_q: Vec<[f32; 2]> = dry_f64
            .iter()
            .enumerate()
            .map(|(t, &x)| {
                let tick = ((t as f64) * (3_200.0 / sr)).floor() as i64;
                if tick != prev_tick {
                    held = x;
                    prev_tick = tick;
                }
                let q = ((held * 16.0).round() / 16.0) as f32;
                [q, q]
            })
            .collect();
        let mut dbin_q = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let (_, pass1_q) = run_stage_a_physics_probe_with_result(
            &manifest,
            &mut dbin_q,
            &dry_lr,
            &wet_q,
            None,
            StageAConfig {
                preserve_existing_backbone: false,
                vp_gn_steps: 1,
            },
        );
        assert!(pass1_q.as_ref().unwrap().model.pooled_q.pre_mix > 0.5);
        solve_stage_b_backbone_with_pass1(
            &manifest,
            &mut dbin_q,
            &dry_lr,
            &wet_q,
            StageBBackboneSpec {
                active_frames_hint: n,
                config: fast_test_stage_b_cfg(),
                precomputed_pass1: pass1_q,
                contrastive_stems: Vec::new(),
                star_regime_offsets: None,
                repeatability_baseline: None,
                bla_framing: None,
                series_constraints: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        let m_q = decode_dnam_bin_to_v5_model(&dbin_q).unwrap();
        assert!(
            m_q.pooled_q.pre_mix > 0.10 || m_q.pooled_q.post_mix > 0.10,
            "Stage B dropped PooledBusQ mix: {:?}",
            m_q.pooled_q
        );
        assert!((m_q.pooled_q.zoh_rate_hz - 3_200.0).abs() < 400.0);
    }

    #[test]
    fn test_stage_a_to_stage_b_pooled_p_sub_octave_handoff_preserves_divider() {
        let sr = 48_000.0;
        let n = 4_096_usize;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();

        let dry_sub: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let v = (0.50 * (TAU * 220.0 * (i as f64) / sr).sin()) as f32;
                [v, v]
            })
            .collect();
        let wet_sub: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let v = (0.50 * (TAU * 220.0 * t).sin()
                    + 0.30 * (TAU * 110.0 * t).sin()
                    + 0.15 * (TAU * 55.0 * t).sin()) as f32;
                [v, v]
            })
            .collect();
        let mut dbin_p = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let (_, pass1_p) = run_stage_a_physics_probe_with_result(
            &manifest,
            &mut dbin_p,
            &dry_sub,
            &wet_sub,
            None,
            StageAConfig {
                preserve_existing_backbone: false,
                vp_gn_steps: 1,
            },
        );
        assert!(pass1_p.as_ref().unwrap().model.pooled_p.crossbar_op_gains[0] > 0.2);
        solve_stage_b_backbone_with_pass1(
            &manifest,
            &mut dbin_p,
            &dry_sub,
            &wet_sub,
            StageBBackboneSpec {
                active_frames_hint: n,
                config: fast_test_stage_b_cfg(),
                precomputed_pass1: pass1_p,
                contrastive_stems: Vec::new(),
                star_regime_offsets: None,
                repeatability_baseline: None,
                bla_framing: None,
                series_constraints: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        let m_p = decode_dnam_bin_to_v5_model(&dbin_p).unwrap();
        assert!(m_p.pooled_p.crossbar_op_gains[0] > 0.02);
        assert!(m_p.pooled_p.op_p_alpha_oct.abs() > 0.02);
    }

    #[test]
    fn test_stage_a_to_stage_b_modulated_chorus_op_t_handoff_preserves_lfo_quad() {
        let sr = 48_000.0;
        let n_ch = 16_384_usize;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();
        let (dry_ch_f64, dry_ch) = synth_stage_ab_broadband(sr, n_ch);

        let wet_ch: Vec<[f32; 2]> = (0..n_ch)
            .map(|i| {
                let d = 180.0 + 14.0 * (TAU * 2.1 * (i as f64) / sr).sin();
                let di = d.floor() as usize;
                let frac = d - (di as f64);
                let del = if i > di + 1 {
                    (1.0 - frac) * dry_ch_f64[i - di] + frac * dry_ch_f64[i - di - 1]
                } else {
                    0.0
                };
                let v = (0.65 * dry_ch_f64[i] + 0.55 * del) as f32;
                [v, v]
            })
            .collect();
        let mut dbin_t = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let (_, pass1_t) = run_stage_a_physics_probe_with_result(
            &manifest,
            &mut dbin_t,
            &dry_ch,
            &wet_ch,
            None,
            StageAConfig {
                preserve_existing_backbone: false,
                vp_gn_steps: 1,
            },
        );
        assert!(pass1_t.as_ref().unwrap().model.transport_quads[0].lfo_rate_hz > 0.5);
        solve_stage_b_backbone_with_pass1(
            &manifest,
            &mut dbin_t,
            &dry_ch,
            &wet_ch,
            StageBBackboneSpec {
                active_frames_hint: n_ch,
                config: fast_test_stage_b_cfg(),
                precomputed_pass1: pass1_t,
                contrastive_stems: Vec::new(),
                star_regime_offsets: None,
                repeatability_baseline: None,
                bla_framing: None,
                series_constraints: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();
        let m_t = decode_dnam_bin_to_v5_model(&dbin_t).unwrap();
        assert!(m_t.transport_quads[0].lfo_rate_hz > 0.5);
    }

    #[test]
    fn test_populate_stage_b_seed_and_wh_handoff_covers_full_and_subwindowed_regime1_framing() {
        use super::{StageBHandoffAudio, populate_stage_b_seed_and_wh_handoff};
        use crate::solver::stage_a_probe::{Pass1PhysicsHint, StageAPhysicsSeed};
        use dnam_train::{BlaStimulusFraming, ConstructiveBoosterConfig};

        let sr = 48_000.0;
        let n_per = 4_096_usize;
        let n_tot = 2 * n_per + 64;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();
        let ctrl: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "ctrl_0",
            "name": "Param0",
            "type": "range",
            "declared_range": [0.0, 10.0],
            "safe_clamped_range": [0.0, 10.0],
            "default": 5.0
        }))
        .unwrap();
        manifest.base.controls_schema.push(ctrl);

        let excited: Vec<usize> = (1..260).map(|m| 2 * m + 1).collect();
        let mut dry_per = vec![0.0_f64; n_per];
        let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
        for (idx, &k) in excited.iter().enumerate() {
            let ph = ((idx as f64) * phi).fract() * TAU;
            let amp = 0.08 / ((idx + 4) as f64).sqrt();
            for (t, slot) in dry_per.iter_mut().enumerate() {
                *slot += amp * (TAU * (k as f64) * (t as f64) / (n_per as f64) + ph).cos();
            }
        }
        let dry_f64: Vec<f64> = (0..n_tot).map(|i| dry_per[i % n_per]).collect();
        let pre_hp: Vec<f64> = {
            let g = (PI * 720.0 / sr).tan();
            let mut s = 0.0_f64;
            dry_f64
                .iter()
                .map(|&u| {
                    let v = (u - s) / (1.0 + g);
                    let lp = g * v + s;
                    s = g * v + lp;
                    u - lp
                })
                .collect()
        };
        let clipped: Vec<f64> = pre_hp.iter().map(|&x| (4.5 * x).tanh()).collect();
        let wet_f64 = apply_4x12_cab(&clipped, sr);
        let dry_lr: Vec<[f32; 2]> = dry_f64.iter().map(|&v| [v as f32, v as f32]).collect();
        let wet_lr: Vec<[f32; 2]> = wet_f64.iter().map(|&v| [v as f32, v as f32]).collect();
        let anc_wet: Vec<[f32; 2]> =
            apply_4x12_cab(&apply_svf_notch(&dry_f64, 1_500.0, sr, 0.8), sr)
                .into_iter()
                .map(|v| [v as f32, v as f32])
                .collect();
        let stems = vec![ContrastiveStemAudio {
            stem_id: "anc0".into(),
            phys_controls: vec![8.0],
            wet_lr: anc_wet,
        }];
        let framing = BlaStimulusFraming {
            period_fft_len: Some(n_per),
            sample_range: Some((n_per, 2 * n_per)),
            excited_bins: Some(excited),
        };
        let seed = StageAPhysicsSeed {
            model: SonaV5ModelF64::new(sr),
            hint: Pass1PhysicsHint::default(),
            active_post_modal_count: 0,
        };

        // Full-Regime-1 fit window: `bla_framing` and `anchor_bla_spectra` are preserved.
        let mut cfg_full = ConstructiveBoosterConfig::default();
        populate_stage_b_seed_and_wh_handoff(
            &mut cfg_full,
            &manifest,
            &StageBHandoffAudio {
                dry_lr: &dry_lr,
                wet_lr: &wet_lr,
                active_samples: n_tot,
                fit_start: 0,
                fit_samples: n_tot,
            },
            Some(&seed),
            &stems,
            Some(&framing),
        );
        assert!(cfg_full.initial_physics_seed.is_some());
        assert_eq!(cfg_full.anchor_bla_spectra.len(), 1);
        assert!(cfg_full.bla_framing.is_some());

        // Sub-windowed fit (`fit_samples = 2,048 < 2 * n_per`): clears `bla_framing` while
        // keeping `precomputed_bla_spec` and `anchor_bla_spectra` intact for matched
        // `(wh.post_spec, wh.pre_spec)` factorization inside `run_constructive_strip_booster`.
        let mut cfg_sub = ConstructiveBoosterConfig::default();
        populate_stage_b_seed_and_wh_handoff(
            &mut cfg_sub,
            &manifest,
            &StageBHandoffAudio {
                dry_lr: &dry_lr,
                wet_lr: &wet_lr,
                active_samples: n_tot,
                fit_start: 0,
                fit_samples: 2_048,
            },
            Some(&seed),
            &stems,
            Some(&framing),
        );
        assert!(cfg_sub.bla_framing.is_none());
        assert!(cfg_sub.precomputed_bla_spec.is_some());
        assert_eq!(cfg_sub.anchor_bla_spectra.len(), 1);
    }

    #[test]
    fn test_stage_b_contrastive_stems_anchor_bla_handoff_routes_movable_eq_notch_to_pre_l0() {
        let sr = 48_000.0;
        let n = 4_096_usize;
        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "mono".into();
        let ctrl: ControlSchemaDef = serde_json::from_value(serde_json::json!({
            "id": "ctrl_0",
            "name": "Param0",
            "type": "range",
            "declared_range": [0.0, 10.0],
            "safe_clamped_range": [0.0, 10.0],
            "default": 5.0
        }))
        .unwrap();
        manifest.base.controls_schema.push(ctrl);

        let mut rng = 0x9988_7766_5544_3322_u64;
        let dry_f64: Vec<f64> = (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((rng >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5) * 0.55
            })
            .collect();
        let dry_lr: Vec<[f32; 2]> = dry_f64.iter().map(|&v| [v as f32, v as f32]).collect();

        let mk_wet = |notch_hz: f64| -> Vec<[f32; 2]> {
            let eq = apply_svf_notch(&dry_f64, notch_hz, sr, 0.92);
            let clipped: Vec<f64> = eq.iter().map(|&x| (2.4 * x).tanh()).collect();
            let cab = apply_4x12_cab(&clipped, sr);
            cab.into_iter().map(|v| [v as f32, v as f32]).collect()
        };
        let wet_star = mk_wet(680.0);
        let stems = vec![
            ContrastiveStemAudio {
                stem_id: "anc_lo".into(),
                phys_controls: vec![1.0],
                wet_lr: mk_wet(230.0),
            },
            ContrastiveStemAudio {
                stem_id: "anc_hi".into(),
                phys_controls: vec![9.0],
                wet_lr: mk_wet(2_400.0),
            },
        ];

        let cfg_fast = StageBSolveConfig {
            quality_mode: SolverQualityMode::ThresholdStop {
                target_slack_milli_db: 0,
                max_polish_iters: 0,
            },
            ..fast_test_stage_b_cfg()
        };

        let mut dbin_no_anc = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        solve_stage_b_backbone_with_pass1(
            &manifest,
            &mut dbin_no_anc,
            &dry_lr,
            &wet_star,
            StageBBackboneSpec {
                active_frames_hint: n,
                config: cfg_fast,
                precomputed_pass1: None,
                contrastive_stems: Vec::new(),
                star_regime_offsets: None,
                repeatability_baseline: None,
                bla_framing: None,
                series_constraints: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();

        let mut dbin_with_anc = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let out_with_anc = solve_stage_b_backbone_with_pass1(
            &manifest,
            &mut dbin_with_anc,
            &dry_lr,
            &wet_star,
            StageBBackboneSpec {
                active_frames_hint: n,
                config: cfg_fast,
                precomputed_pass1: None,
                contrastive_stems: stems,
                star_regime_offsets: None,
                repeatability_baseline: None,
                bla_framing: None,
                series_constraints: None,
            },
            &TrainerProgressHandle::default(),
        )
        .unwrap();

        // Evaluate pre-clip `ControlBus`-modulatable `Strip 0` `L_0` (`stages_l[0]`) dip at
        // 680 Hz relative to 1,350 Hz across single-stem vs. cross-stem `anchor_bla_spectra`.
        let pre_l0_dip_db = |dbin: &[u8]| -> f64 {
            let m = decode_dnam_bin_to_v5_model(dbin).unwrap();
            let fs_core = sr * (m.oversample_factor.max(1) as f64);
            let st = &m.strips[0].stages_l[0];
            let eval_l0_db = |f_hz: f64| -> f64 {
                let s_im = (PI * f_hz / fs_core).tan();
                let mut mag_sq_sum = 0.0_f64;
                for l in 0..4 {
                    let fc = st.log2_fc_hz[l].exp2().clamp(10.0, 0.48 * fs_core);
                    let g = (PI * fc / fs_core).tan();
                    let k = st.k[l];
                    let g2 = g * g;
                    let den_re = g2 - s_im * s_im;
                    let den_im = k * g * s_im;
                    let d2 = (den_re * den_re + den_im * den_im).max(1.0e-24);
                    let bp_re = (g * s_im * den_im) / d2;
                    let bp_im = (g * s_im * den_re) / d2;
                    let lp_re = (g2 * den_re) / d2;
                    let lp_im = (-g2 * den_im) / d2;
                    let re = st.c_u[l] + st.c_bp[l] * bp_re + st.c_lp[l] * lp_re;
                    let im = st.c_bp[l] * bp_im + st.c_lp[l] * lp_im;
                    mag_sq_sum += 0.25 * (re * re + im * im);
                }
                10.0 * mag_sq_sum.max(1.0e-18).log10()
            };
            eval_l0_db(680.0) - eval_l0_db(1_350.0)
        };
        let l0_single = pre_l0_dip_db(&dbin_no_anc);
        let l0_common = pre_l0_dip_db(&dbin_with_anc);
        let m_with_anc = decode_dnam_bin_to_v5_model(&dbin_with_anc).unwrap();
        assert!(
            m_with_anc.control_bus.is_active(),
            "Circuit-Union Stage B handoff must activate ControlBusAfarsV5Wire when contrastive_stems are supplied"
        );
        assert!(
            l0_common < l0_single - 6.0,
            "cross-stem anchor_bla_spectra must route >= 6 dB of movable 680 Hz notch into pre-clip L_0: l0_single={l0_single:.2} dB, l0_common={l0_common:.2} dB"
        );
        assert!(
            out_with_anc
                .prefix_phase_lock_db
                .iter()
                .all(|v| v.is_finite() && *v < -15.0),
            "expected finite < -15 dB PhaseLock_dB across all 4 tiers, got {:?}",
            out_with_anc.prefix_phase_lock_db
        );
    }
}
