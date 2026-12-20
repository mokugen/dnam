#![forbid(unsafe_code)]
//! Layer 0 `.dnam-bin` (`"DNBN"`) compilation, transport delay-history synchronization, and
//! resting `[STAB-ZERO-DC]` verification for `proj::bundle` (`ref[container.proj.wght-and-export]`).

use std::collections::BTreeMap;

use dnam_engine::Tier;
use dnam_engine::container::extract_dnam_bin;
use dnam_engine::schema::{
    ControlCalibrationRole, ControlKind, DelayHistoryEntry, DnamError, DnamJsonHeader,
    TempoSubdivision,
};
use dnam_kernels::{MAX_PARALRU_R_F32, fp16_to_f32};
use dnam_vm::SonaVm;
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput,
    DnamBinView, TRANSPORT_FLAG_EXT_F32, TempoSyncEntryWire, TransportQuadWire, encode_dnam_bin,
};
use dnam_vm::math::DefaultMathBackend;
use sha2::{Digest, Sha256};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, IntoBytes};

use super::super::schema::DnamProjManifest;

#[inline]
pub(super) fn map_vm_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

fn quad_max_samples_48k(quad: &TransportQuadWire) -> u64 {
    let mut max_req = 0_u64;
    for lane in 0..4 {
        let d = quad.delay_samples[lane].get();
        let delay = if d.is_finite() { d.max(0.0) } else { 0.0 };
        let span = quad.ramp_spans_samples[lane].get();
        let half_span = if span.is_finite() {
            0.5 * span.abs()
        } else {
            0.0
        };
        let depth_raw = fp16_to_f32(quad.lfo_depths_fp16[lane].get());
        let depth = if depth_raw.is_finite() {
            depth_raw.abs()
        } else {
            0.0
        };
        let req = (delay + half_span + depth).ceil().max(4.0) as u64 + 6;
        max_req = max_req.max(req);
    }
    max_req
}

/// Synchronizes `header.delay_histories` (`owner: "transport"`) from a validated `.dnam-bin`
/// image so engine hosts pre-allocate extended ring buffers without RT allocation
/// (`ref[dsp.op-t.ring.declaration]`, `ref[container.dnam.delay-histories]`).
pub(crate) fn sync_manifest_transport_delay_history(
    header: &mut DnamJsonHeader,
    dnam_bin_bytes: &[u8],
) {
    header.delay_histories.retain(|d| d.owner != "transport");
    let Ok(view) = DnamBinView::parse(dnam_bin_bytes) else {
        return;
    };
    let max_tier = view.retained_tier.index();
    let tier_names = ["lite", "full", "pro", "ultra"];
    let quads: [Option<&TransportQuadWire>; 4] = [
        Some(&view.arena0.transport_lite),
        view.arena1.map(|a| &a.transport_full),
        view.arena2.map(|a| &a.transport_pro),
        view.arena3.map(|a| &a.transport_ultra),
    ];

    for (q_idx, q_opt) in quads.iter().enumerate() {
        let Some(quad) = q_opt else {
            continue;
        };
        let req = quad_max_samples_48k(quad);
        let use_f32 = (quad.flags & TRANSPORT_FLAG_EXT_F32) != 0;
        if req <= 128 && !use_f32 {
            continue;
        }
        let mut refs = BTreeMap::new();
        for tier_name in tier_names.iter().take(max_tier + 1).skip(q_idx) {
            refs.insert((*tier_name).to_string(), format!("{req}"));
        }
        header.delay_histories.push(DelayHistoryEntry {
            id: format!("transport.quad{q_idx}"),
            owner: "transport".to_string(),
            kind: "fractional".to_string(),
            introduced_tier: tier_names[q_idx].to_string(),
            sample_format: if use_f32 { "f32" } else { "fp16" }.to_string(),
            reference_samples: refs,
        });
    }
}

/// Verifies `[STAB-ZERO-DC]` resting output invariance (`<= 1.0e-5`, `-100 dBFS`) on `SonaVm`
/// across retained `Lite` (and `Ultra` when present) tiers of a `.dnam-bin` program.
pub fn verify_dnam_bin_zero_dc(dnam_bin_bytes: &[u8]) -> Result<(), DnamError> {
    let view = DnamBinView::parse(dnam_bin_bytes).map_err(map_vm_err)?;
    let check_tiers: &[Tier] = if view.retained_tier == Tier::Ultra {
        &[Tier::Lite, Tier::Ultra]
    } else {
        &[Tier::Lite]
    };
    for &tier in check_tiers {
        let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(&view, tier, 48_000.0, false)
            .map_err(map_vm_err)?;
        vm.reset();
        for _ in 0..4 {
            let (yl, yr) = vm.step_frame(0.0, 0.0).map_err(map_vm_err)?;
            if !yl.is_finite() || !yr.is_finite() || yl.abs() > 1.0e-5 || yr.abs() > 1.0e-5 {
                return Err(DnamError::SchemaValidationError(format!(
                    "WGHT {tier:?} violates [STAB-ZERO-DC]: resting DC output ({yl:.2e}, {yr:.2e}) > 1e-5"
                )));
            }
        }
    }
    Ok(())
}

/// Verifies `[STAB-ZERO-DC]` on an open runtime `.dnam` container (`WGHT` chunk).
pub fn verify_wght_zero_dc(wght_dnam: &[u8]) -> Result<(), DnamError> {
    let dbin = extract_dnam_bin(wght_dnam)?;
    verify_dnam_bin_zero_dc(dbin)
}

/// Canonical default `"TSYN"` subdivision index (`Quarter = 5`, matching `TempoSubdivision::ALL`).
const TSYN_SUBDIV_QUARTER: u8 = 5;

/// Parameters for constructing a validated `40 B` [`TempoSyncEntryWire`] row.
pub(crate) struct TsynEntrySpec {
    pub ctrl_idx: u16,
    pub is_freq_hz: bool,
    pub default_subdiv: u8,
    pub div_ratio: f32,
    pub bpm_factor: f32,
    pub lobatto_anchors: [f32; 3],
    pub declared_range: (f32, f32),
    pub clamp_only: bool,
}

/// Constructs a validated `40 B` [`TempoSyncEntryWire`] row (`ref[dsp.tempo.subdivisions]`).
pub(crate) fn build_tsyn_entry_wire(spec: TsynEntrySpec) -> Option<TempoSyncEntryWire> {
    if !spec.div_ratio.is_finite()
        || spec.div_ratio <= 0.0
        || !spec.bpm_factor.is_finite()
        || spec.bpm_factor <= 0.0
        || !spec.declared_range.0.is_finite()
        || !spec.declared_range.1.is_finite()
        || spec.declared_range.0 > spec.declared_range.1
        || spec.lobatto_anchors.iter().any(|v| !v.is_finite())
        || spec.default_subdiv > 11
    {
        return None;
    }
    Some(TempoSyncEntryWire {
        ctrl_idx: U16::new(spec.ctrl_idx),
        switch_ctrl_idx: U16::new(0),
        switch_opt_idx: 0,
        has_switch_cond: 0,
        mode: u8::from(spec.is_freq_hz),
        default_subdiv: spec.default_subdiv,
        flags: U32::new(if spec.clamp_only {
            dnam_vm::bin::TSYN_FLAG_CLAMP_ONLY
        } else {
            0
        }),
        div_ratio: F32::new(spec.div_ratio),
        bpm_factor: F32::new(spec.bpm_factor),
        lobatto_anchors: spec.lobatto_anchors.map(F32::new),
        declared_min: F32::new(spec.declared_range.0),
        declared_max: F32::new(spec.declared_range.1),
    })
}

/// Compiles `"TSYN"` tempo-sync entries declared on `manifest.base.controls_schema` calibration blocks.
pub(crate) fn compile_tsyn_entries_from_schema(
    manifest: &DnamProjManifest,
) -> Vec<TempoSyncEntryWire> {
    let mut rows = Vec::new();
    for (ctrl_idx, ctrl) in manifest.base.controls_schema.iter().enumerate() {
        if ctrl.kind != ControlKind::Range {
            continue;
        }
        let Some(ref cal) = ctrl.calibration else {
            continue;
        };
        let Some(subdiv) = cal.tempo_sync_default_subdivision else {
            continue;
        };
        let is_freq_hz = match cal.role {
            ControlCalibrationRole::DelayTimeMs | ControlCalibrationRole::GrainSizeMs => false,
            ControlCalibrationRole::LfoRateHz => true,
            _ => continue,
        };
        let subdiv_idx = TempoSubdivision::ALL
            .iter()
            .position(|&s| s == subdiv)
            .unwrap_or(TSYN_SUBDIV_QUARTER as usize) as u8;
        let div_ratio = subdiv.beat_multiplier();
        let decl = ctrl.declared_range.unwrap_or([0.0, 1.0]);
        let d_min = decl[0];
        let d_max = decl[1].max(d_min);
        let default_anchors =
            cal.lobatto_physical_anchors
                .unwrap_or([d_min, 0.5 * (d_min + d_max), d_max]);
        if let Some(row) = build_tsyn_entry_wire(TsynEntrySpec {
            ctrl_idx: ctrl_idx as u16,
            is_freq_hz,
            default_subdiv: subdiv_idx,
            div_ratio,
            bpm_factor: 1.0,
            lobatto_anchors: default_anchors,
            declared_range: (d_min, d_max),
            clamp_only: false,
        }) {
            rows.push(row);
        }
    }
    rows
}

/// Compiles raw `SONA v5.0` `Arena 0..3` bytes (`15,552 / 18,496 / 23,936 / 33,728 B`)
/// into a validated Layer 0 `.dnam-bin` (`"DNBN"`) image (or returns a pre-encoded `.dnam-bin`).
pub(crate) fn compile_arena_to_dnam_bin(
    manifest: &DnamProjManifest,
    arena_or_dbin: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let tsyn = compile_tsyn_entries_from_schema(manifest);
    compile_arena_with_tsyn_to_dnam_bin(manifest, arena_or_dbin, &tsyn)
}

/// Compiles raw `SONA v5.0` `Arena 0..3` bytes and optional `"TSYN"` tempo rows
/// into a validated Layer 0 `.dnam-bin` (`"DNBN"`) image.
pub(crate) fn compile_arena_with_tsyn_to_dnam_bin(
    manifest: &DnamProjManifest,
    arena_or_dbin: &[u8],
    tsyn: &[TempoSyncEntryWire],
) -> Result<Vec<u8>, DnamError> {
    if arena_or_dbin.len() >= 4 && &arena_or_dbin[0..4] == b"DNBN" {
        let _ = DnamBinView::parse(arena_or_dbin).map_err(map_vm_err)?;
        return Ok(arena_or_dbin.to_vec());
    }
    if arena_or_dbin.len() < ARENA_TIER_BYTES[0] {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_TIER_BYTES[0],
            actual: arena_or_dbin.len(),
        });
    }
    let a0 = Arena0LiteWire::ref_from_bytes(&arena_or_dbin[..ARENA_TIER_BYTES[0]])
        .map_err(|_| DnamError::SchemaValidationError("invalid Arena0LiteWire".to_string()))?;
    let a1 = if arena_or_dbin.len() == ARENA_TIER_BYTES[1]
        || arena_or_dbin.len() == ARENA_TIER_BYTES[2]
        || arena_or_dbin.len() == ARENA_TIER_BYTES[3]
    {
        Some(
            Arena1FullDeltaWire::ref_from_bytes(
                &arena_or_dbin[ARENA_TIER_BYTES[0]..ARENA_TIER_BYTES[1]],
            )
            .map_err(|_| {
                DnamError::SchemaValidationError("invalid Arena1FullDeltaWire".to_string())
            })?,
        )
    } else if arena_or_dbin.len() == ARENA_TIER_BYTES[0] {
        None
    } else {
        return Err(DnamError::SchemaValidationError(format!(
            "arena length {} must match canonical SONA tier end ({:?})",
            arena_or_dbin.len(),
            ARENA_TIER_BYTES
        )));
    };
    let a2 = (arena_or_dbin.len() >= ARENA_TIER_BYTES[2])
        .then(|| {
            Arena2ProDeltaWire::ref_from_bytes(
                &arena_or_dbin[ARENA_TIER_BYTES[1]..ARENA_TIER_BYTES[2]],
            )
        })
        .transpose()
        .map_err(|_| DnamError::SchemaValidationError("invalid Arena2ProDeltaWire".to_string()))?;
    let a3 = (arena_or_dbin.len() >= ARENA_TIER_BYTES[3])
        .then(|| {
            Arena3UltraDeltaWire::ref_from_bytes(
                &arena_or_dbin[ARENA_TIER_BYTES[2]..ARENA_TIER_BYTES[3]],
            )
        })
        .transpose()
        .map_err(|_| {
            DnamError::SchemaValidationError("invalid Arena3UltraDeltaWire".to_string())
        })?;

    let compiled_descs = manifest.base.compile_clamp_descriptors()?;
    let wire_descs: Vec<_> = compiled_descs.iter().map(|d| d.to_wire()).collect();

    let mut quads: Vec<&TransportQuadWire> = vec![&a0.transport_lite];
    if let Some(q1) = a1 {
        quads.push(&q1.transport_full);
    }
    if let Some(q2) = a2 {
        quads.push(&q2.transport_pro);
    }
    if let Some(q3) = a3 {
        quads.push(&q3.transport_ultra);
    }
    let any_ext = quads
        .iter()
        .any(|q| (q.flags & TRANSPORT_FLAG_EXT_F32) != 0);
    let max_req = quads
        .iter()
        .map(|q| quad_max_samples_48k(q))
        .max()
        .unwrap_or(16)
        .clamp(16, 1_048_576) as u32;
    let max_delay_48k = quads
        .iter()
        .flat_map(|q| q.delay_samples.iter().map(|d| d.get()))
        .fold(16.0_f32, f32::max)
        .ceil()
        .clamp(16.0, 240_000.0) as u32;
    let ext_pow2 = if any_ext || max_req > 128 {
        (max_req.max(256).next_power_of_two().trailing_zeros() as u8).clamp(8, 20)
    } else {
        0
    };
    let (ext_lines, ext_fmt) = if ext_pow2 > 0 {
        (16_u8, u8::from(any_ext))
    } else {
        (0_u8, 0_u8)
    };

    let mut hasher = Sha256::new();
    hasher.update(b"DNAM-BIN-CONTENT-V5\0");
    hasher.update(a0.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    let mut prefix8 = [0_u8; 8];
    prefix8.copy_from_slice(&digest[..8]);

    let mut header_flags = 0_u16;
    if manifest.base.io_config.output_mode != "mono" {
        header_flags |= DNBN_FLAG_STEREO_OUT;
    }
    if manifest.base.io_config.inputs == 1 {
        header_flags |= DNBN_FLAG_SINGLE_INPUT;
    }
    let dc_pole = a0.transport_lite.r_dc.get().clamp(0.95, MAX_PARALRU_R_F32);
    let tail_ms = manifest.base.io_config.tail_time_ms.clamp(0.0, 60_000.0);

    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: manifest.base.sample_rate_train_hz,
        header_flags,
        ext_ring_pow2_frames: ext_pow2,
        ext_ring_lines: ext_lines,
        ext_ring_format: ext_fmt,
        declared_max_delay_48k: max_delay_48k,
        dc_blocker_pole_5hz: dc_pole,
        tail_time_ms: tail_ms,
        switch_xfade_samples: 64,
        content_hash_prefix: prefix8,
        controls: &wire_descs,
        tsyn,
        arena0: a0,
        arena1: a1,
        arena2: a2,
        arena3: a3,
    })
    .map_err(map_vm_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::bin::{
        AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire, StripLParam,
    };
    use dnam_vm::math::fp16_to_f32;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16};

    #[test]
    fn test_quad_max_samples_and_compile_with_tsyn_gra_roundtrip() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.transport_lite.delay_samples = [F32::new(80.0); 4];
        a0.transport_lite.ramp_spans_samples = [
            F32::new(100.0),
            F32::new(20.0),
            F32::new(0.0),
            F32::new(0.0),
        ];
        a0.transport_lite.lfo_depths_fp16 = [
            U16::new(f32_to_fp16(12.0)),
            U16::new(0),
            U16::new(0),
            U16::new(0),
        ];
        // 80 + 0.5*100 + 12 = 142 => +6 = 148 samples (exceeds 128 without ramp span!).
        assert_eq!(quad_max_samples_48k(&a0.transport_lite), 148);

        let mut manifest = DnamProjManifest::default_reference();
        manifest.base.controls_schema = vec![
            serde_json::from_value(serde_json::json!({
                "id": "delay_ms",
                "name": "Delay",
                "type": "range",
                "declared_range": [20.0, 2000.0],
                "default": 250.0,
                "calibration": {
                    "role": "delay_time_ms",
                    "lobatto_physical_anchors": [20.0, 250.0, 2000.0],
                    "tempo_sync_default_subdivision": "1/4"
                }
            }))
            .expect("range schema parses"),
        ];
        let schema_tsyn = compile_tsyn_entries_from_schema(&manifest);
        assert_eq!(schema_tsyn.len(), 1);
        assert_eq!(schema_tsyn[0].bpm_factor.get(), 1.0);

        let tsyn_row = build_tsyn_entry_wire(TsynEntrySpec {
            ctrl_idx: 0,
            is_freq_hz: false,
            default_subdiv: TSYN_SUBDIV_QUARTER,
            div_ratio: 1.0,
            bpm_factor: 1.0,
            lobatto_anchors: [20.0, 250.0, 2_000.0],
            declared_range: (20.0, 2_000.0),
            clamp_only: true,
        })
        .expect("tsyn row builds");
        let mut cb = ControlBusAfarsV5Wire::active_empty();
        let tid0 = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 4,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap();
        let tid1 = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap();
        cb.hdr.num_targets = 2;
        cb.target_ids[0] = U16::new(tid0.0);
        cb.target_ids[1] = U16::new(tid1.0);
        cb.recompute_tier_target_ends().unwrap();
        cb.hdr.num_curves_1d = 1;
        cb.hdr.num_terms_1d = 2;
        cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            2,
        )
        .unwrap();
        let mut t0 = AfarsSpline1DTermWire::new_zeroed();
        t0.target_slot = 0;
        t0.curve_idx = 0;
        t0.y_knots_fp16[2] = U16::new(f32_to_fp16(0.25));
        let mut t1 = AfarsSpline1DTermWire::new_zeroed();
        t1.target_slot = 1;
        t1.curve_idx = 0;
        t1.y_knots_fp16[2] = U16::new(f32_to_fp16(-0.5));
        cb.terms_1d[0] = t0;
        cb.terms_1d[1] = t1;
        a0.control_bus = cb;

        let dbin = compile_arena_with_tsyn_to_dnam_bin(&manifest, a0.as_bytes(), &[tsyn_row])
            .expect("compile with tsyn + afars should succeed");

        let dbin_schema_tsyn = compile_arena_to_dnam_bin(&manifest, a0.as_bytes())
            .expect("compile with schema tsyn should succeed");
        assert_eq!(
            DnamBinView::parse(&dbin_schema_tsyn)
                .unwrap()
                .tsyn_entries
                .len(),
            1
        );

        let view = DnamBinView::parse(&dbin).unwrap();
        assert_eq!(view.runtime_meta.ext_ring_pow2_frames, 8);
        assert_eq!(view.tsyn_entries.len(), 1);
        assert_eq!(view.tsyn_entries[0].ctrl_idx.get(), 0);
        let dec_cb = view.arena0.control_bus;
        assert!(dec_cb.is_active());
        assert!((fp16_to_f32(dec_cb.terms_1d[0].y_knots_fp16[2].get()) - 0.25).abs() < 1.0e-3);
        assert!((fp16_to_f32(dec_cb.terms_1d[1].y_knots_fp16[2].get()) + 0.5).abs() < 1.0e-3);

        let mut hdr = manifest.base.clone();
        sync_manifest_transport_delay_history(&mut hdr, &dbin);
        assert_eq!(hdr.delay_histories.len(), 1);
        assert_eq!(
            hdr.delay_histories[0]
                .reference_samples
                .get("lite")
                .map(String::as_str),
            Some("148")
        );
    }
}
