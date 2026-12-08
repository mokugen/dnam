#![forbid(unsafe_code)]
//! Multi-stem point & Mode A sweep collection plus `StarCenter` anchor preservation for Stage C
//! (`solver::stage_c_knobs::collect`).

mod anchor;

use std::collections::BTreeMap;

pub(super) use anchor::ensure_star_center_anchor_gra;

use super::sweep_windows::{
    SweepStemInputs, build_mode_a_sweep_schedule, extract_sweep_windows_for_stem,
};
use super::{
    A5_ACTIVE_BURST_END, A5_STATIONARY_FIT_LEN, A5_STATIONARY_OFFSET, decode_coreset_lr,
    parse_stem_control_values,
};
use crate::proj::capsules::{StmcTrajectoryWindow, verify_proj_stmc_capsule};
use crate::proj::schema::DnamProjManifest;
use crate::proj::{STMC_FLAG_MODE_A_SWEEP, STMC_FLAG_STEREO};

/// Pending Stage C control point sliced from an enabled capture stem (`Mode A` sweep or static).
pub(super) struct PendingPoint {
    pub(super) dry_off: usize,
    pub(super) len: usize,
    pub(super) wet_lr: Vec<[f32; 2]>,
    pub(super) phys_controls: Vec<f32>,
}

/// Full active trajectory metadata for an enabled `MODE_A_SWEEP` stem (`ref[train.pipeline.control-projection-fit]`).
pub(super) struct ModeASweepStem {
    pub(super) n_active: usize,
    pub(super) wet_lr: Vec<[f32; 2]>,
}

/// Aggregated observations extracted across all enabled stems in `manifest`.
pub(super) struct CollectedStageCPoints {
    pub(super) observed_points: Vec<Vec<f32>>,
    pub(super) pending: Vec<PendingPoint>,
    pub(super) parsed_windows: Vec<Vec<StmcTrajectoryWindow>>,
    pub(super) mode_a_sweeps: Vec<ModeASweepStem>,
}

struct StemPointExtract {
    observed_points: Vec<Vec<f32>>,
    pending: Vec<PendingPoint>,
    parsed_windows: Vec<StmcTrajectoryWindow>,
    mode_a_sweep: Option<ModeASweepStem>,
}

fn extract_points_for_stem(
    manifest: &DnamProjManifest,
    stem: &crate::proj::schema::StemRegistryEntry,
    stmc_raw: &[u8],
    dry_lr: &[[f32; 2]],
    base_ctrls: &[f32],
    [n_active, n_fit_static, n_fit_sweep]: [usize; 3],
) -> Option<StemPointExtract> {
    let stmc_view = verify_proj_stmc_capsule(stmc_raw).ok()?;
    let ch = if (stmc_view.flags & STMC_FLAG_STEREO) != 0 {
        2
    } else {
        1
    };
    let wet_lr = decode_coreset_lr(stmc_view.wet_coreset_fp32, ch);
    let base_meta_ctrls = parse_stem_control_values(manifest, &stem.controls_meta, base_ctrls);
    let parsed_windows = stmc_view.windows.clone();
    let mode_a_sweep = ((stmc_view.flags & STMC_FLAG_MODE_A_SWEEP) != 0
        && !dry_lr.is_empty()
        && !wet_lr.is_empty())
    .then(|| build_mode_a_sweep_schedule(&stmc_view.windows, &base_meta_ctrls))
    .filter(|sched| sched.m_max >= 2)
    .map(|_| {
        let sweep_n = n_active.min(wet_lr.len()).min(dry_lr.len());
        ModeASweepStem {
            n_active: sweep_n,
            wet_lr: wet_lr[..sweep_n].to_vec(),
        }
    });

    let (mut observed_points, mut pending) = (Vec::new(), Vec::new());
    let (mut pairs, mut extracted) = (Vec::new(), Vec::new());
    let sweep_inp = SweepStemInputs {
        dry_lr,
        wet_lr: &wet_lr,
        n_fit: n_fit_sweep,
        n_active,
        windows: &stmc_view.windows,
        base_meta_ctrls: &base_meta_ctrls,
    };
    if !dry_lr.is_empty() && extract_sweep_windows_for_stem(&sweep_inp, &mut pairs, &mut extracted)
    {
        for win in extracted {
            let win_dry = &dry_lr[win.start_frame..win.start_frame + n_fit_sweep];
            let dry_msq = win_dry
                .iter()
                .map(|&[l, r]| 0.5 * (f64::from(l).powi(2) + f64::from(r).powi(2)))
                .sum::<f64>()
                / (n_fit_sweep.max(1) as f64);
            if dry_msq.sqrt() <= 1.0e-5 {
                continue;
            }
            observed_points.push(win.phys_controls.clone());
            pending.push(PendingPoint {
                dry_off: win.start_frame,
                len: n_fit_sweep,
                wet_lr: wet_lr[win.start_frame..win.start_frame + n_fit_sweep].to_vec(),
                phys_controls: win.phys_controls,
            });
        }
    } else if !stem.is_star_center && wet_lr.len() >= 64 && !dry_lr.is_empty() {
        observed_points.push(base_meta_ctrls.clone());
        let (dry_off, len) = if (A5_ACTIVE_BURST_END..48_000).contains(&n_active)
            && dry_lr.len() >= A5_STATIONARY_OFFSET + A5_STATIONARY_FIT_LEN
            && wet_lr.len() >= A5_STATIONARY_OFFSET + A5_STATIONARY_FIT_LEN
        {
            (A5_STATIONARY_OFFSET, A5_STATIONARY_FIT_LEN)
        } else {
            (0, wet_lr.len().min(n_fit_static).min(dry_lr.len()))
        };
        pending.push(PendingPoint {
            dry_off,
            len,
            wet_lr: wet_lr[dry_off..dry_off + len].to_vec(),
            phys_controls: base_meta_ctrls,
        });
    }

    Some(StemPointExtract {
        observed_points,
        pending,
        parsed_windows,
        mode_a_sweep,
    })
}

/// Collects trajectory windows and pending fit points across all enabled stems (`star_center`
/// Mode A sweeps + off-center stems) so neither sweep metadata nor control points are dropped.
pub(super) fn collect_stage_c_points(
    manifest: &DnamProjManifest,
    stmc_by_id: &BTreeMap<u32, Vec<u8>>,
    dry_lr: &[[f32; 2]],
    base_ctrls: &[f32],
    active_frames_hint: usize,
) -> CollectedStageCPoints {
    let n_active = if active_frames_hint == 0 {
        dry_lr.len()
    } else {
        active_frames_hint.min(dry_lr.len())
    };
    let n_fit_static = if n_active >= 48_000 {
        4_096
    } else {
        2_048.min(n_active)
    };
    let n_fit_sweep = 2_048.min(n_active);
    let stem_inputs: Vec<_> = manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled)
        .filter_map(|s| stmc_by_id.get(&s.chunk_id).map(|raw| (s, raw.as_slice())))
        .collect();
    let run_stem = |&(s, raw): &(&crate::proj::schema::StemRegistryEntry, &[u8])| {
        extract_points_for_stem(
            manifest,
            s,
            raw,
            dry_lr,
            base_ctrls,
            [n_active, n_fit_static, n_fit_sweep],
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    let extracts: Vec<_> = if stem_inputs.len() > 1 && !dry_lr.is_empty() {
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(stem_inputs.len());
        let chunk_size = stem_inputs.len().div_ceil(workers);
        std::thread::scope(|s| {
            let mut chunks = stem_inputs.chunks(chunk_size);
            let first = chunks.next().unwrap_or(&[]);
            let handles: Vec<_> = chunks
                .map(|sub| s.spawn(move || sub.iter().map(run_stem).collect::<Vec<_>>()))
                .collect();
            let mut out: Vec<_> = first.iter().map(run_stem).collect();
            for h in handles {
                if let Ok(v) = h.join() {
                    out.extend(v);
                }
            }
            out
        })
    } else {
        stem_inputs.iter().map(run_stem).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let extracts: Vec<_> = stem_inputs.iter().map(run_stem).collect();

    let (mut observed_points, mut pending, mut parsed_windows, mut mode_a_sweeps) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for ext in extracts.into_iter().flatten() {
        observed_points.extend(ext.observed_points);
        pending.extend(ext.pending);
        parsed_windows.push(ext.parsed_windows);
        if let Some(sw) = ext.mode_a_sweep {
            mode_a_sweeps.push(sw);
        }
    }
    CollectedStageCPoints {
        observed_points,
        pending,
        parsed_windows,
        mode_a_sweeps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stage_c_p6_bilinear_and_switches_accuracy() {
        use crate::proj::capsules::build_proj_stmc_capsule;
        use crate::proj::schema::{StemProvenance, StemRegistryEntry};
        use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER, STMC_FLAG_STEREO};
        use crate::solver::stage_c_knobs::solve_stage_c_knobs;
        use dnam_train::control::cp1::pack_cp1_slots_into_wire;
        use dnam_train::{Pass5EmitConfig, SonaModelF64, encode_model_to_dnam_bin};
        use dnam_vm::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin};
        use dnam_vm::control::Cp1ContributorSlot;
        use dnam_vm::math::DefaultMathBackend;
        use dnam_vm::{SonaVm, Tier};
        use std::f64::consts::TAU;

        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = 8;
        model.fir_l[0] = 0.45;
        model.fir_r[0] = 0.45;
        model.fir_l[1] = 0.2;
        model.fir_r[1] = 0.2;
        model.tank_dry_mix = 0.5;
        model.pre_conv_u_gain = [0.6, 0.6];
        for k in 0..4 {
            model.transport_quads[k].delay_samples = [16.0; 4];
            model.transport_quads[k].g_loop = 0.25;
            model.transport_quads[k].wet_tap_l = [0.25, 0.1, 0.0, 0.0];
            model.transport_quads[k].wet_tap_r = [0.1, 0.25, 0.0, 0.0];
        }
        let base_dbin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();

        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "stereo".to_string();
        manifest.base.controls_schema = vec![
            serde_json::from_value(serde_json::json!({
                "id": "drive_asym", "name": "drive_asym", "type": "range",
                "lobatto_degree": 3, "declared_range": [-1.0, 1.0],
                "safe_clamped_range": [-1.0, 1.0], "default": -0.35
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "tone_asym", "name": "tone_asym", "type": "range",
                "lobatto_degree": 3, "declared_range": [-1.0, 1.0],
                "safe_clamped_range": [-1.0, 1.0], "default": 0.40
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "mode_sw0", "name": "mode_sw0", "type": "switch",
                "declared_options": ["Clean", "Crunch", "Lead"],
                "active_options": ["Clean", "Crunch", "Lead"], "default": "Clean"
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "bright_sw1", "name": "bright_sw1", "type": "switch",
                "declared_options": ["Dark", "Normal", "Bright"],
                "active_options": ["Dark", "Normal", "Bright"], "default": "Normal"
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "knob_4", "name": "knob_4", "type": "range",
                "lobatto_degree": 3, "declared_range": [0.0, 10.0],
                "safe_clamped_range": [0.0, 10.0], "default": 5.0
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "knob_5", "name": "knob_5", "type": "range",
                "lobatto_degree": 3, "declared_range": [0.0, 10.0],
                "safe_clamped_range": [0.0, 10.0], "default": 5.0
            }))
            .unwrap(),
        ];

        let range_slot = |c_idx: u16, d: usize, l0: f32, l1: f32, vb0: f32| {
            let mut s = Cp1ContributorSlot::zero();
            s.lanes = 2;
            s.control_idx = c_idx;
            s.aux = 0xFF;
            s.main_base[0][d] = l0;
            s.main_base[1][d] = l1;
            s.emb = [1.0, 0.0, 0.0];
            s.v_base[0] = vb0;
            s
        };
        let mut slots = vec![
            range_slot(0, 0, 0.90, 0.35, 0.90),
            range_slot(1, 1, -0.80, 0.30, 0.80),
            range_slot(5, 2, 0.60, -0.25, 0.0),
        ];
        for &(c_idx, opt_idx, m2) in &[
            (2u16, 1u8, 0.75_f32),
            (2, 2, -0.65),
            (3, 0, -0.55),
            (3, 2, 0.60),
        ] {
            let mut sw = Cp1ContributorSlot::zero();
            sw.lanes = 1;
            sw.ctrl_kind = 1;
            sw.control_idx = c_idx;
            sw.aux = opt_idx;
            sw.main_base[0][2] = m2;
            sw.emb = [1.0, 0.0, 0.0];
            slots.push(sw);
        }
        let descs: Vec<_> = manifest
            .base
            .compile_clamp_descriptors()
            .unwrap()
            .into_iter()
            .map(|d| d.to_wire())
            .collect();
        let bv = DnamBinView::parse(&base_dbin).unwrap();
        let mut a0 = *bv.arena0;
        let a1 = *bv.arena1.unwrap();
        let a2 = *bv.arena2.unwrap();
        let mut a3 = *bv.arena3.unwrap();
        use dnam_vm::control::bus::load::wire_gra::encode_overflow_gra_stream_into;
        use dnam_vm::control::gra::{GraBaseWeights, GraTierProfile};
        let mut cp1_ov = pack_cp1_slots_into_wire(
            &slots,
            6,
            false,
            &mut a0.control_bus_lite,
            &mut a3.control_bus_ultra_delta,
        )
        .unwrap();
        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.xi_dim = 12;
        gra.has_rat_direct = true;
        gra.w_in[0][0] = 0.9;
        gra.w_in[0][4] = 0.75;
        gra.w_in[0][6] = -0.55;
        gra.w_in[1][2] = -0.8;
        gra.w_in[1][10] = 0.6;
        gra.w_num[1][0] = 1.0;
        gra.w_num[2][1] = 1.0;
        gra.w_rat_direct[0][1] = 0.25;
        gra.w_rat_direct[2][1] = 0.22;
        gra.w_rat_direct[1][2] = 0.24;
        gra.w_rat_direct[10][2] = 0.20;
        gra.w_rat_direct[11][1] = 0.24;
        gra.enforce_anchor_invariant();
        let mut gra_buf = [0_u8; 4_096];
        let gra_len = encode_overflow_gra_stream_into(Some(&gra), None, &mut gra_buf).unwrap();
        cp1_ov.extend_from_slice(&gra_buf[..gra_len]);
        let teacher_dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: bv.header.reference_sample_rate_hz.get(),
            header_flags: bv.header.flags.get(),
            ext_ring_pow2_frames: bv.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: bv.runtime_meta.ext_ring_lines,
            ext_ring_format: bv.runtime_meta.ext_ring_format,
            declared_max_delay_48k: bv.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: bv.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: bv.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: bv.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: bv.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: bv.runtime_meta.content_hash_prefix,
            controls: &descs,
            cp1_overflow: &cp1_ov,
            tsyn: bv.tsyn_entries,
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();

        let n = 512usize;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                let s = (0.28 * (TAU * 190.0 * t).sin() + 0.14 * (TAU * 1350.0 * t).cos()) as f32;
                [s, 0.85 * s]
            })
            .collect();
        let in_l: Vec<f32> = dry.iter().map(|lr| lr[0]).collect();
        let in_r: Vec<f32> = dry.iter().map(|lr| lr[1]).collect();
        let render = |dbin_bytes: &[u8], ctrls: &[(usize, f32)]| -> Vec<[f32; 2]> {
            let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
                dbin_bytes,
                Tier::Ultra,
                48_000.0,
            )
            .unwrap();
            vm.set_controls_batch(ctrls).unwrap();
            let lat = vm.get_latency_samples();
            let (mut el, mut er) = (in_l.clone(), in_r.clone());
            el.resize(n + lat, 0.0);
            er.resize(n + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0; n + lat], vec![0.0; n + lat]);
            vm.process_block(&el, &er, &mut ol, &mut or).unwrap();
            (0..n).map(|i| [ol[i + lat], or[i + lat]]).collect()
        };

        let star = [-0.35_f32, 0.40, 0.0, 1.0, 5.0, 5.0];
        let mut stmc_by_id = BTreeMap::new();
        let mut registry = Vec::new();
        type PointSpec = (&'static str, bool, Vec<(usize, f32)>);
        let points: Vec<PointSpec> = vec![
            ("star_0", true, vec![]),
            ("c0_lo", false, vec![(0, -1.0)]),
            ("c0_hi", false, vec![(0, 1.0)]),
            ("c1_lo", false, vec![(1, -1.0)]),
            ("c1_hi", false, vec![(1, 1.0)]),
            ("last_lo", false, vec![(5, 0.0)]),
            ("last_hi", false, vec![(5, 10.0)]),
            ("sw0_crunch", false, vec![(2, 1.0)]),
            ("sw0_lead", false, vec![(2, 2.0)]),
            ("sw1_dark", false, vec![(3, 0.0)]),
            ("sw1_bright", false, vec![(3, 2.0)]),
            ("had_pp", false, vec![(0, 1.0), (1, 1.0)]),
            ("had_pm", false, vec![(0, 1.0), (1, -1.0)]),
            ("had_mp", false, vec![(0, -1.0), (1, 1.0)]),
            ("had_mm", false, vec![(0, -1.0), (1, -1.0)]),
        ];
        for (cid, (sid, is_star, ovs)) in points.iter().enumerate() {
            let mut full: Vec<(usize, f32)> = star.iter().copied().enumerate().collect();
            let mut meta = BTreeMap::new();
            let mut wins = Vec::new();
            for (idx, cdef) in manifest.base.controls_schema.iter().enumerate() {
                let v = ovs
                    .iter()
                    .find_map(|&(i, val)| (i == idx).then_some(val))
                    .unwrap_or(star[idx]);
                full[idx] = (idx, v);
                match cdef.kind {
                    dnam_engine::schema::ControlKind::Range => {
                        meta.insert(cdef.id.clone(), serde_json::json!(f64::from(v)));
                    }
                    dnam_engine::schema::ControlKind::Switch => {
                        let name = &cdef.declared_options.as_ref().unwrap()[v.round() as usize];
                        meta.insert(cdef.id.clone(), serde_json::json!(name));
                    }
                }
            }
            for &(i, val) in ovs {
                let is_sw = i == 2 || i == 3;
                wins.push(StmcTrajectoryWindow {
                    control_id: i as u16,
                    ctrl_kind: u8::from(is_sw),
                    active_opt: if is_sw { val.round() as u8 } else { 0xFF },
                    u_phys: val,
                    window_weight: 1.0,
                    emr_velocity: 0.0,
                });
            }
            if wins.is_empty() {
                wins.push(StmcTrajectoryWindow {
                    control_id: 0,
                    ctrl_kind: 0,
                    active_opt: 0xFF,
                    u_phys: star[0],
                    window_weight: 1.0,
                    emr_velocity: 0.0,
                });
            }
            let wet = render(&teacher_dbin, &full);
            let mut wet_bytes = Vec::with_capacity(n * 8);
            for &[l, r] in &wet {
                wet_bytes.extend_from_slice(&l.to_le_bytes());
                wet_bytes.extend_from_slice(&r.to_le_bytes());
            }
            wet_bytes.resize(crate::CORESET_FP32_FRAMES_PER_STEM * 8, 0);
            let fl = STMC_FLAG_ENABLED
                | STMC_FLAG_STEREO
                | if *is_star { STMC_FLAG_STAR_CENTER } else { 0 };
            stmc_by_id.insert(
                cid as u32,
                build_proj_stmc_capsule(
                    cid as u16,
                    fl,
                    1.0,
                    0.0,
                    &[0; 88],
                    0,
                    &wins,
                    &[0; 4_096],
                    &wet_bytes,
                )
                .unwrap(),
            );
            registry.push(StemRegistryEntry {
                stem_id: (*sid).to_string(),
                chunk_id: cid as u32,
                enabled: true,
                is_star_center: *is_star,
                controls_meta: meta,
                provenance: StemProvenance {
                    input_pcm_sha256: "0".repeat(64),
                    target_pcm_sha256: "1".repeat(64),
                    num_frames: n as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            });
        }
        manifest.stems_registry = registry;
        let mut student_dbin = base_dbin;
        solve_stage_c_knobs(&manifest, &mut student_dbin, &stmc_by_id, &dry, n, false).unwrap();

        for test_ovs in [
            vec![(0usize, 1.0_f32), (1, 1.0)],
            vec![(0, 1.0), (1, -1.0)],
            vec![(2, 2.0), (3, 0.0)],
            vec![(5, 10.0)],
        ] {
            let mut full: Vec<(usize, f32)> = star.iter().copied().enumerate().collect();
            for &(i, v) in &test_ovs {
                full[i] = (i, v);
            }
            let yt = render(&teacher_dbin, &full);
            let ys = render(&student_dbin, &full);
            let num: f64 = yt
                .iter()
                .zip(&ys)
                .map(|(a, b)| f64::from(a[0] - b[0]).powi(2) + f64::from(a[1] - b[1]).powi(2))
                .sum();
            let den: f64 = yt
                .iter()
                .map(|a| f64::from(a[0]).powi(2) + f64::from(a[1]).powi(2))
                .sum::<f64>()
                .max(1.0e-18);
            let esr_db = 10.0 * (num / den).max(1.0e-18).log10();
            assert!(esr_db < -28.0, "corner {test_ovs:?} ESR={esr_db:.2} dB");
        }
    }

    #[test]
    fn test_stage_c_core_quad_kautz_unseen_two_switch_2048() {
        use crate::proj::capsules::build_proj_stmc_capsule;
        use crate::proj::schema::{StemProvenance, StemRegistryEntry};
        use crate::proj::{STMC_FLAG_ENABLED, STMC_FLAG_STAR_CENTER, STMC_FLAG_STEREO};
        use crate::solver::stage_c_knobs::solve_stage_c_knobs;
        use dnam_train::control::cp1::pack_cp1_slots_into_wire;
        use dnam_train::{Pass5EmitConfig, SonaModelF64, encode_model_to_dnam_bin};
        use dnam_vm::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin};
        use dnam_vm::control::Cp1ContributorSlot;
        use dnam_vm::math::DefaultMathBackend;
        use dnam_vm::{SonaVm, Tier};

        let mut model = SonaModelF64::new(48_000.0);
        model.active_fir_taps = 4;
        model.fir_l[0] = 0.25;
        model.fir_r[0] = 0.25;
        model.active_kautz_pairs = 4;
        for m in 0..4 {
            model.kautz[m].r_low = 0.91 - 0.04 * (m as f64);
            model.kautz[m].theta = 0.14 + 0.11 * (m as f64);
            model.kautz[m].b_gamma = 0.35;
            model.kautz[m].c_re_l = 0.18;
            model.kautz[m].c_im_l = -0.10;
            model.kautz[m].c_re_r = -0.10;
            model.kautz[m].c_im_r = 0.18;
        }
        for q in 0..4 {
            model.core_quads[q].svf_g = [0.18, 0.30, 0.45, 0.65];
            model.core_quads[q].svf_k = [0.85, 1.0, 0.9, 1.1];
            model.core_quads[q].tone_lp = [0.35; 4];
            model.core_quads[q].tone_bp = [0.25; 4];
            model.core_quads[q].in_mid_weight = [0.4; 4];
            model.core_quads[q].adaa_drive = [0.6; 4];
            for k in 0..4 {
                model.w_ro[q * 4 + k][0] = 0.04;
                model.w_ro[q * 4 + k][1] = -0.03;
            }
        }
        let base_dbin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();

        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.io_config.output_mode = "stereo".to_string();
        manifest.base.controls_schema = vec![
            serde_json::from_value(serde_json::json!({
                "id": "ctrl_a", "name": "ctrl_a", "type": "range",
                "lobatto_degree": 3, "declared_range": [-1.0, 1.0],
                "safe_clamped_range": [-1.0, 1.0], "default": 0.0
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "ctrl_b", "name": "ctrl_b", "type": "range",
                "lobatto_degree": 3, "declared_range": [-1.0, 1.0],
                "safe_clamped_range": [-1.0, 1.0], "default": 0.0
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "sw_core", "name": "sw_core", "type": "switch",
                "declared_options": ["Clean", "Crunch", "Lead"],
                "active_options": ["Clean", "Crunch", "Lead"], "default": "Clean"
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "id": "sw_tone", "name": "sw_tone", "type": "switch",
                "declared_options": ["Dark", "Normal", "Bright"],
                "active_options": ["Dark", "Normal", "Bright"], "default": "Normal"
            }))
            .unwrap(),
        ];

        // Disjoint switch mechanisms: sw_core (idx 2) -> CoreQuad slots (d=0), sw_tone (idx 3) -> Kautz (d=1).
        let mut slots = Vec::new();
        for &(c_idx, opt_idx, d_idx, amp) in &[
            (2u16, 1u8, 0usize, 0.55_f32),
            (2, 2, 0, -0.60),
            (3, 0, 1, -0.50),
            (3, 2, 1, 0.55),
        ] {
            let mut sw = Cp1ContributorSlot::zero();
            sw.lanes = 1;
            sw.ctrl_kind = 1;
            sw.control_idx = c_idx;
            sw.aux = opt_idx;
            sw.main_base[0][d_idx] = amp;
            sw.emb = [1.0, 0.0, 0.0];
            slots.push(sw);
        }
        let descs: Vec<_> = manifest
            .base
            .compile_clamp_descriptors()
            .unwrap()
            .into_iter()
            .map(|d| d.to_wire())
            .collect();
        let bv = DnamBinView::parse(&base_dbin).unwrap();
        let mut a0 = *bv.arena0;
        let a1 = *bv.arena1.unwrap();
        let a2 = *bv.arena2.unwrap();
        let mut a3 = *bv.arena3.unwrap();
        use dnam_vm::control::bus::load::wire_gra::encode_overflow_gra_stream_into;
        use dnam_vm::control::gra::{GraBaseWeights, GraTierProfile};
        let mut cp1_ov = pack_cp1_slots_into_wire(
            &slots,
            4,
            false,
            &mut a0.control_bus_lite,
            &mut a3.control_bus_ultra_delta,
        )
        .unwrap();
        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.xi_dim = 8;
        gra.has_rat_direct = true;
        gra.w_in[0][0] = 0.8;
        gra.w_in[0][4] = 0.55;
        gra.w_in[0][5] = -0.60;
        gra.w_in[1][2] = 0.8;
        gra.w_in[1][6] = -0.50;
        gra.w_in[1][7] = 0.55;
        gra.w_num[1][0] = 1.0;
        gra.w_num[2][1] = 1.0;
        gra.w_rat_direct[0][1] = 0.45;
        gra.w_rat_direct[2][1] = 0.35;
        gra.w_rat_direct[10][2] = 0.40;
        gra.w_rat_direct[11][2] = 0.30;
        gra.enforce_anchor_invariant();
        let mut gra_buf = [0_u8; 4_096];
        let gra_len = encode_overflow_gra_stream_into(Some(&gra), None, &mut gra_buf).unwrap();
        cp1_ov.extend_from_slice(&gra_buf[..gra_len]);

        let teacher_dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: bv.header.reference_sample_rate_hz.get(),
            header_flags: bv.header.flags.get(),
            ext_ring_pow2_frames: bv.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: bv.runtime_meta.ext_ring_lines,
            ext_ring_format: bv.runtime_meta.ext_ring_format,
            declared_max_delay_48k: bv.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: bv.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: bv.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: bv.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: bv.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: bv.runtime_meta.content_hash_prefix,
            controls: &descs,
            cp1_overflow: &cp1_ov,
            tsyn: bv.tsyn_entries,
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();

        let n = 2_048usize;
        let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
        let dry: Vec<[f32; 2]> = (0..n)
            .map(|_| {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let u = ((rng_state >> 11) as f64) / ((1_u64 << 53) as f64);
                let s = (0.35 * (2.0 * u - 1.0)) as f32;
                [s, 0.9 * s]
            })
            .collect();
        let render = |dbin_bytes: &[u8], ctrls: &[(usize, f32)]| -> Vec<[f32; 2]> {
            let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
                dbin_bytes,
                Tier::Ultra,
                48_000.0,
            )
            .unwrap();
            vm.set_controls_batch(ctrls).unwrap();
            let lat = vm.get_latency_samples();
            let (mut el, mut er): (Vec<f32>, Vec<f32>) =
                dry.iter().map(|lr| (lr[0], lr[1])).unzip();
            el.resize(n + lat, 0.0);
            er.resize(n + lat, 0.0);
            let (mut ol, mut or) = (vec![0.0; n + lat], vec![0.0; n + lat]);
            vm.process_block(&el, &er, &mut ol, &mut or).unwrap();
            (0..n).map(|i| [ol[i + lat], or[i + lat]]).collect()
        };

        let star = [0.0_f32, 0.0, 0.0, 1.0];
        let mut stmc_by_id = BTreeMap::new();
        let mut registry = Vec::new();
        struct SwitchSamplePoint<'a> {
            stem_id: &'a str,
            is_star: bool,
            overrides: Vec<(usize, f32)>,
        }
        let points: [SwitchSamplePoint<'_>; 7] = [
            SwitchSamplePoint {
                stem_id: "star_0",
                is_star: true,
                overrides: vec![],
            },
            SwitchSamplePoint {
                stem_id: "c0_lo",
                is_star: false,
                overrides: vec![(0, -1.0)],
            },
            SwitchSamplePoint {
                stem_id: "c0_hi",
                is_star: false,
                overrides: vec![(0, 1.0)],
            },
            SwitchSamplePoint {
                stem_id: "sw0_crunch",
                is_star: false,
                overrides: vec![(2, 1.0)],
            },
            SwitchSamplePoint {
                stem_id: "sw0_lead",
                is_star: false,
                overrides: vec![(2, 2.0)],
            },
            SwitchSamplePoint {
                stem_id: "sw1_dark",
                is_star: false,
                overrides: vec![(3, 0.0)],
            },
            SwitchSamplePoint {
                stem_id: "sw1_bright",
                is_star: false,
                overrides: vec![(3, 2.0)],
            },
        ];
        for (
            cid,
            SwitchSamplePoint {
                stem_id: sid,
                is_star,
                overrides: ovs,
            },
        ) in points.iter().enumerate()
        {
            let mut full: Vec<(usize, f32)> = star.iter().copied().enumerate().collect();
            let mut meta = BTreeMap::new();
            let mut wins = Vec::new();
            for (idx, cdef) in manifest.base.controls_schema.iter().enumerate() {
                let v = ovs
                    .iter()
                    .find_map(|&(i, val)| (i == idx).then_some(val))
                    .unwrap_or(star[idx]);
                full[idx] = (idx, v);
                match cdef.kind {
                    dnam_engine::schema::ControlKind::Range => {
                        meta.insert(cdef.id.clone(), serde_json::json!(f64::from(v)));
                    }
                    dnam_engine::schema::ControlKind::Switch => {
                        let name = &cdef.declared_options.as_ref().unwrap()[v.round() as usize];
                        meta.insert(cdef.id.clone(), serde_json::json!(name));
                    }
                }
            }
            for &(i, val) in ovs {
                let is_sw = i >= 2;
                wins.push(StmcTrajectoryWindow {
                    control_id: i as u16,
                    ctrl_kind: u8::from(is_sw),
                    active_opt: if is_sw { val.round() as u8 } else { 0xFF },
                    u_phys: val,
                    window_weight: 1.0,
                    emr_velocity: 0.0,
                });
            }
            if wins.is_empty() {
                wins.push(StmcTrajectoryWindow {
                    control_id: 0,
                    ctrl_kind: 0,
                    active_opt: 0xFF,
                    u_phys: star[0],
                    window_weight: 1.0,
                    emr_velocity: 0.0,
                });
            }
            let wet = render(&teacher_dbin, &full);
            let mut wet_bytes = Vec::with_capacity(n * 8);
            for &[l, r] in &wet {
                wet_bytes.extend_from_slice(&l.to_le_bytes());
                wet_bytes.extend_from_slice(&r.to_le_bytes());
            }
            wet_bytes.resize(crate::CORESET_FP32_FRAMES_PER_STEM * 8, 0);
            let fl = STMC_FLAG_ENABLED
                | STMC_FLAG_STEREO
                | if *is_star { STMC_FLAG_STAR_CENTER } else { 0 };
            stmc_by_id.insert(
                cid as u32,
                build_proj_stmc_capsule(
                    cid as u16,
                    fl,
                    1.0,
                    0.0,
                    &[0; 88],
                    0,
                    &wins,
                    &[0; 4_096],
                    &wet_bytes,
                )
                .unwrap(),
            );
            registry.push(StemRegistryEntry {
                stem_id: (*sid).to_string(),
                chunk_id: cid as u32,
                enabled: true,
                is_star_center: *is_star,
                controls_meta: meta,
                provenance: StemProvenance {
                    input_pcm_sha256: "0".repeat(64),
                    target_pcm_sha256: "1".repeat(64),
                    num_frames: n as u64,
                },
                user_metadata: BTreeMap::new(),
                extracted_physics: None,
            });
        }
        manifest.stems_registry = registry;
        let mut student_dbin = base_dbin;
        solve_stage_c_knobs(&manifest, &mut student_dbin, &stmc_by_id, &dry, n, false).unwrap();

        for test_ovs in [
            vec![(2usize, 2.0_f32)],
            vec![(3, 0.0)],
            vec![(2, 2.0), (3, 0.0)],
        ] {
            let mut full: Vec<(usize, f32)> = star.iter().copied().enumerate().collect();
            for &(i, v) in &test_ovs {
                full[i] = (i, v);
            }
            let yt = render(&teacher_dbin, &full);
            let ys = render(&student_dbin, &full);
            let num: f64 = yt
                .iter()
                .zip(&ys)
                .map(|(a, b)| f64::from(a[0] - b[0]).powi(2) + f64::from(a[1] - b[1]).powi(2))
                .sum();
            let den: f64 = yt
                .iter()
                .map(|a| f64::from(a[0]).powi(2) + f64::from(a[1]).powi(2))
                .sum::<f64>()
                .max(1.0e-18);
            let esr_db = 10.0 * (num / den).max(1.0e-18).log10();
            assert!(esr_db < -28.0, "corner {test_ovs:?} ESR={esr_db:.2} dB");
        }
    }
}
