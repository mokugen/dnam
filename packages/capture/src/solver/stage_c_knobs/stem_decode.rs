#![forbid(unsafe_code)]
//! Shared enabled-`STMC` stem decoding and `Kronecker z_head` + `SO(7)` SpinQuant + `CTLC`
//! writeback helpers shared between Path 1 (`stage_c_knobs`) and unified Path 2
//! (`matryoshka_solve`) (`ADR-0030`, `REQ-1.6`, `REQ-5.6`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;
use dnam_train::{
    AfarsControlMeta, AfarsControlStem, KroneckerZHeadPolishConfig, PerSettingSolveResult,
    SonaV5EvalConfig, SonaV5ModelF64, SpinQuantGaugeConfig, SweepWindowSlice,
    apply_so7_spinquant_gauge_and_dual_babai, compute_strip0_regularized_metric_gram,
    polish_afars_z_head_kronecker_from_stems, writeback_afars_z_head_to_settings,
};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, ControlBusAfarsV5Wire};
use dnam_vm::control::ControlClampDescriptor;

use super::board_prep::{
    build_sweep_window_slices, normalize_phys_controls_to_sw_and_u, stage_c_stationary_stem_cap,
};
use super::bus_helpers::{
    decode_coreset_lr, default_origin_control_values, parse_stem_control_values,
};
use crate::proj::capsules::verify_proj_stmc_capsule;
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

/// Decoded, PDC-shifted per-stem target buffers and normalized control pose.
pub(crate) struct OwnedAfarsStem {
    pub(crate) chunk_id: u32,
    pub(crate) is_reference_pivot: bool,
    pub(crate) is_sweep: bool,
    pub(crate) target_l: Vec<f64>,
    pub(crate) target_r: Vec<f64>,
    pub(crate) switch_opts: [u8; 16],
    pub(crate) u_norm: [f32; 16],
    pub(crate) sweep_windows: Vec<SweepWindowSlice>,
}

/// Complete decoded stem bundle + aligned dry stereo excitation for `AFARS` / Matryoshka solving.
pub(crate) struct DecodedAfarsStems {
    pub(crate) compiled_descs: Vec<ControlClampDescriptor>,
    pub(crate) meta: AfarsControlMeta,
    pub(crate) owned_stems: Vec<OwnedAfarsStem>,
    pub(crate) in_l: Vec<f64>,
    pub(crate) in_r: Vec<f64>,
    pub(crate) decode_dry_len: usize,
    pub(crate) fast_fit_len: usize,
    pub(crate) min_fit_len: usize,
}

impl DecodedAfarsStems {
    /// Returns `true` when at least one enabled off-pivot stem is decoded.
    #[inline]
    #[must_use]
    pub(crate) fn has_non_star(&self) -> bool {
        self.owned_stems.iter().any(|s| !s.is_reference_pivot)
    }

    /// Borrows decoded stems as `dnam_train::AfarsControlStem` slices aligned to `self.in_l/in_r`.
    #[must_use]
    pub(crate) fn as_control_stems(&self) -> Vec<AfarsControlStem<'_>> {
        self.owned_stems
            .iter()
            .map(|s| {
                let n = s.target_l.len().min(self.decode_dry_len);
                AfarsControlStem {
                    stem_index: s.chunk_id as u16,
                    is_reference_pivot: s.is_reference_pivot,
                    is_sweep: s.is_sweep,
                    enabled: true,
                    stem_weight: 1.0,
                    switch_opts: s.switch_opts,
                    u_norm: s.u_norm,
                    dry_l: &self.in_l[..n],
                    dry_r: &self.in_r[..n],
                    target_l: &s.target_l[..n],
                    target_r: &s.target_r[..n],
                    sweep_windows: &s.sweep_windows,
                    freeze_hold_window: None,
                }
            })
            .collect()
    }
}

/// Decodes all enabled `STMC` stems matching `ReferencePivot`'s `INPC` dry stimulus into
/// PDC-aligned `f64` stereo buffers and canonical `MODE_A_SWEEP` knot windows.
pub(crate) fn decode_enabled_afars_stems(
    manifest: &DnamProjManifest,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    dry_lr: &[[f32; 2]],
    active_frames_hint: usize,
    fast_mode: bool,
) -> Result<DecodedAfarsStems, DnamError> {
    let compiled_descs = manifest.base.compile_clamp_descriptors()?;
    let wire_descs: Vec<_> = compiled_descs.iter().map(|d| d.to_wire()).collect();
    let meta = AfarsControlMeta::from_descriptors(&wire_descs);

    let mono_out = manifest.base.io_config.output_mode == "mono";
    let dual_in = manifest.base.io_config.inputs >= 2;
    let avail = dry_lr.len();
    let active_len = if active_frames_hint == 0 {
        avail
    } else {
        active_frames_hint.min(avail)
    };
    let fast_fit_len = active_len.min(1_536);
    let min_fit_len = if fast_mode { fast_fit_len } else { active_len };
    if min_fit_len < 128 {
        return Ok(DecodedAfarsStems {
            compiled_descs,
            meta,
            owned_stems: Vec::new(),
            in_l: Vec::new(),
            in_r: Vec::new(),
            decode_dry_len: 0,
            fast_fit_len,
            min_fit_len,
        });
    }

    let keep_in_r = dual_in || !mono_out;
    let base_ctrls = default_origin_control_values(manifest);
    let star_input_sha = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .map(|s| s.provenance.input_pcm_sha256.as_str())
        .filter(|h| !h.is_empty());
    let matches_inpc_dry = |stem: &crate::proj::schema::StemRegistryEntry| -> bool {
        match star_input_sha {
            Some(ref_sha) if !stem.provenance.input_pcm_sha256.is_empty() => {
                stem.provenance.input_pcm_sha256 == ref_sha
            }
            _ => true,
        }
    };
    let any_sweep_enabled = manifest.stems_registry.iter().any(|stem| {
        stem.enabled
            && matches_inpc_dry(stem)
            && stmc_by_id
                .get(&stem.chunk_id)
                .and_then(|raw| verify_proj_stmc_capsule(raw).ok())
                .is_some_and(|sv| (sv.flags & STMC_FLAG_MODE_A_SWEEP) != 0)
    });

    let mut owned_stems: Vec<OwnedAfarsStem> = Vec::new();
    let mut max_stem_len = 0_usize;
    for stem in manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled && matches_inpc_dry(s))
    {
        let Some(stmc_raw) = stmc_by_id.get(&stem.chunk_id) else {
            continue;
        };
        let Ok(sv) = verify_proj_stmc_capsule(stmc_raw) else {
            continue;
        };
        let ch = if (sv.flags & STMC_FLAG_STEREO) != 0 {
            2
        } else {
            1
        };
        let is_sweep = (sv.flags & STMC_FLAG_MODE_A_SWEEP) != 0;
        let wet_lr = decode_coreset_lr(sv.wet_coreset_fp32, ch);
        let full_wet_len = wet_lr.len();
        let prov_frames = usize::try_from(stem.provenance.num_frames).unwrap_or(0);
        let stem_active_len = if active_frames_hint == 0 && prov_frames >= 128 {
            prov_frames.min(active_len)
        } else {
            active_len
        };
        let stem_cap = stage_c_stationary_stem_cap(
            is_sweep,
            stem.is_reference_pivot,
            any_sweep_enabled,
            fast_mode,
            stem_active_len,
            fast_fit_len,
        );
        let n_s = full_wet_len.min(stem_cap);
        if n_s < 128 {
            continue;
        }
        max_stem_len = max_stem_len.max(n_s);
        let target_l_raw: Vec<f64> = wet_lr[..n_s].iter().map(|lr| f64::from(lr[0])).collect();
        let target_r_raw: Vec<f64> = wet_lr[..n_s]
            .iter()
            .map(|lr| f64::from(if mono_out { lr[0] } else { lr[1] }))
            .collect();
        let target_l = crate::solver::stage_b_backbone::shift_v5_target_by_pdc(
            &target_l_raw,
            crate::solver::stage_b_backbone::V5_TRAIN_PDC_2X,
        );
        let target_r = crate::solver::stage_b_backbone::shift_v5_target_by_pdc(
            &target_r_raw,
            crate::solver::stage_b_backbone::V5_TRAIN_PDC_2X,
        );
        let phys_f32 = parse_stem_control_values(manifest, &stem.controls_meta, &base_ctrls);
        let (switch_opts, u_norm) =
            normalize_phys_controls_to_sw_and_u(&compiled_descs, &meta, &phys_f32);
        let mut sweep_windows = if is_sweep {
            build_sweep_window_slices(
                &sv.windows,
                &phys_f32,
                &dry_lr[..n_s.min(avail)],
                n_s,
                &compiled_descs,
                &meta,
            )
        } else {
            Vec::new()
        };
        if fast_mode && sweep_windows.len() > 5 {
            let mut dedup: Vec<SweepWindowSlice> = Vec::with_capacity(5);
            for w in &sweep_windows {
                let is_dup = dedup.iter().any(|prev| {
                    prev.switch_opts == w.switch_opts
                        && prev
                            .u_norm
                            .iter()
                            .zip(&w.u_norm)
                            .all(|(&a, &b)| (a - b).abs() <= 1.0e-3)
                });
                if !is_dup {
                    dedup.push(*w);
                    if dedup.len() == 5 {
                        break;
                    }
                }
            }
            if dedup.len() >= 2 {
                sweep_windows = dedup;
            }
        }
        owned_stems.push(OwnedAfarsStem {
            chunk_id: stem.chunk_id,
            is_reference_pivot: stem.is_reference_pivot,
            is_sweep,
            target_l,
            target_r,
            switch_opts,
            u_norm,
            sweep_windows,
        });
    }

    let decode_dry_len = max_stem_len.min(avail);
    let in_l: Vec<f64> = dry_lr[..decode_dry_len]
        .iter()
        .map(|lr| f64::from(lr[0]))
        .collect();
    let in_r: Vec<f64> = dry_lr[..decode_dry_len]
        .iter()
        .map(|lr| f64::from(if keep_in_r { lr[1] } else { lr[0] }))
        .collect();

    Ok(DecodedAfarsStems {
        compiled_descs,
        meta,
        owned_stems,
        in_l,
        in_r,
        decode_dry_len,
        fast_fit_len,
        min_fit_len,
    })
}

/// Audio/eval settings for [`apply_kronecker_spinquant_and_writeback`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct KroneckerSpinQuantSpec {
    pub(crate) sr_hz: f64,
    pub(crate) warmup_fit: usize,
    pub(crate) is_stereo: bool,
}

/// Runs `< 1 ms` Block-Kronecker `z_head` Functional-`VarPro` polish, `SO(7)` SpinQuant gauge +
/// dual `fp16` Babai (`Head 0` pinned `0-ULP`), and de-blurred `CTLC` settings writeback on
/// `model` and `settings` (preserving physical backbone `0-ULP` on Path 1 `add_capture`).
pub(crate) fn apply_kronecker_spinquant_and_writeback(
    model: &mut SonaV5ModelF64,
    wire: &mut ControlBusAfarsV5Wire,
    stems: &[AfarsControlStem<'_>],
    meta: &AfarsControlMeta,
    settings: &mut [PerSettingSolveResult],
    absorbed_z_head: &mut [f64; AFARS_Z_HEAD_DIM],
    spec: KroneckerSpinQuantSpec,
) {
    let k_cfg = KroneckerZHeadPolishConfig {
        tier: Tier::Lite,
        sample_rate_hz: spec.sr_hz,
        oversample_factor: 2,
        warmup_frames: spec.warmup_fit,
        is_stereo: spec.is_stereo,
        ..KroneckerZHeadPolishConfig::default()
    };
    let mut per_setting_diag_a =
        polish_afars_z_head_kronecker_from_stems(model, wire, stems, meta, &k_cfg)
            .map_or_else(|_| Vec::new(), |r| r.per_setting_diag_a);
    *model.control_bus = *wire;

    if let Some(star) = stems
        .iter()
        .find(|s| s.is_reference_pivot && s.enabled)
        .or_else(|| stems.first())
    {
        let eval_lite = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: spec.sr_hz,
            oversample_factor: 2,
            ..SonaV5EvalConfig::default()
        };
        if let Ok((gram_l, gram_r)) = compute_strip0_regularized_metric_gram(
            model,
            star,
            &eval_lite,
            spec.warmup_fit,
            spec.is_stereo,
        ) {
            let sq_cfg = SpinQuantGaugeConfig {
                tier: Tier::Lite,
                pin_head0: true,
                ..SpinQuantGaugeConfig::default()
            };
            if let Ok(rep) = apply_so7_spinquant_gauge_and_dual_babai(
                model,
                wire,
                &gram_l,
                gram_r.as_deref(),
                spec.is_stereo,
                meta,
                &sq_cfg,
                Some(settings),
                Some(absorbed_z_head),
            ) && rep.accepted
            {
                for (_, d) in &mut per_setting_diag_a {
                    let prev = *d;
                    for i in 0..7 {
                        let mut acc = 0.0_f64;
                        for j in 0..7 {
                            let qij = rep.rotation.q[i][j];
                            acc += qij * qij * f64::from(prev[1 + j]).max(1.0e-4);
                        }
                        d[1 + i] = (acc as f32).clamp(1.0e-4, 1.0e6);
                    }
                }
            }
            *model.control_bus = *wire;
        }
    }

    writeback_afars_z_head_to_settings(
        wire,
        Tier::Lite,
        absorbed_z_head,
        &per_setting_diag_a,
        settings,
    );
}
