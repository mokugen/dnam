#![forbid(unsafe_code)]
#![allow(dead_code)]
//! Shared Layer 1 `SONA` (`v5.0`) container and `.dnam-bin` fixture builders for engine tests and benches.

use std::collections::BTreeMap;

use dnam_engine::Tier;
use dnam_engine::container::{
    DnamPreamble, StructuredConditionalBound, StructuredConditionalCurve,
    build_dnam_container_from_dnam_bin, build_dnam_container_with_dbin, crc32c_update,
};
use dnam_engine::schema::{
    ControlCalibration, ControlCalibrationRole, ControlKind, ControlSchemaDef, ControlUiHints,
    DnamJsonHeader, PresetDef, TempoSubdivision,
};
use dnam_kernels::{TANK_MAX_SIGMA_SAT_FP16, f32_to_fp16};
use dnam_vm::bin::{
    ARENA_TIER_BYTES, AfarsDynTermWire, AfarsTargetId, AfarsTargetKind, Arena0LiteWire,
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlBusAfarsV5Wire,
    DNBN_FLAG_AUTO_UNITY, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV,
    DnamBinBuildInput, DnamBinHeaderWire, PIPE_CANONICAL_V5_SONA, SONA_CELL_MAGIC,
    SONA_V5_CELL_VERSION_MAJOR, SonaV5AtomicStripWire, StripDParam, StripSParam,
    TempoSyncEntryWire, TransportQuadWire, TransportReflectionBank16Wire, encode_dnam_bin,
};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromBytes, FromZeros, IntoBytes};

pub fn put_f32(buf: &mut [u8], off: usize, val: f32) {
    let bytes = val.to_le_bytes();
    buf[off..off + 4].copy_from_slice(&bytes);
}

pub fn read_f32(buf: &[u8], off: usize) -> f32 {
    F32::read_from_prefix(&buf[off..]).map_or(0.0, |(v, _)| v.get())
}

pub fn build_dnam_bin_lite_with_afars_slot0(
    header: &DnamJsonHeader,
    a0: &Arena0LiteWire,
    weight: f32,
) -> Vec<u8> {
    let mut a0_mod = *a0;
    let cb = &mut a0_mod.control_bus;
    *cb = ControlBusAfarsV5Wire::active_empty();
    let tid = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap();
    cb.target_ids[0] = U16::new(tid.raw());
    cb.hdr.num_targets = 1;
    cb.recompute_tier_target_ends().unwrap();
    cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        1,
    )
    .unwrap();
    cb.hdr.num_curves_1d = 1;
    cb.hdr.num_terms_1d = 1;
    cb.terms_1d[0].target_slot = 0;
    cb.terms_1d[0].curve_idx = 0;
    cb.terms_1d[0].y_knots_fp16[0] = U16::new(f32_to_fp16(-weight));
    cb.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(weight));
    cb.terms_1d[0].s_knots_fp16[0] = U16::new(f32_to_fp16(weight));
    cb.terms_1d[0].s_knots_fp16[1] = U16::new(f32_to_fp16(weight));
    cb.terms_1d[0].s_knots_fp16[2] = U16::new(f32_to_fp16(weight));
    cb.validate().expect("valid AFARS slot0 table");
    let descriptors = header
        .compile_clamp_descriptors()
        .expect("valid clamp descriptors");
    let wire_ctrls: Vec<_> = descriptors.iter().map(|d| d.to_wire()).collect();
    let tsyn = build_tsyn_entries(header);
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: header.sample_rate_train_hz,
        header_flags: header_dnbn_flags(header),
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: header.transport.dc_blocker_pole,
        tail_time_ms: header.io_config.tail_time_ms,
        switch_xfade_samples: header.transport.switch_xfade_samples,
        content_hash_prefix: [0; 8],
        controls: &wire_ctrls,
        tsyn: &tsyn,
        arena0: &a0_mod,
        arena1: None,
        arena2: None,
        arena3: None,
    })
    .expect("valid .dnam-bin with AFARS")
}

pub fn build_sona_header() -> DnamJsonHeader {
    let cal_anchors = vec![StructuredConditionalCurve {
        when: vec![("mode".to_string(), "warm".to_string())],
        anchors: [5.0, 200.0, 800.0],
    }];

    let drive_ctrl = ControlSchemaDef {
        id: "drive".to_string(),
        name: "Drive".to_string(),
        kind: ControlKind::Range,
        unit: Some("dB".to_string()),
        lobatto_degree: Some(2),
        anchor_nodes_norm: Some(vec![0.0, -1.0, 1.0]),
        declared_range: Some([0.0, 10.0]),
        safe_clamped_range: Some([0.5, 9.5]),
        default: serde_json::json!(5.0),
        conditional_bounds: vec![StructuredConditionalBound {
            when: vec![("mode".to_string(), "warm".to_string())],
            min: None,
            max: Some(8.5),
        }],
        represented_switch_options: None,
        declared_options: None,
        active_options: None,
        clamp_warning: None,
        calibration: None,
        ui_hints: ControlUiHints::default(),
        user_metadata: BTreeMap::new(),
    };
    let mode_switch = ControlSchemaDef {
        id: "mode".to_string(),
        name: "Mode".to_string(),
        kind: ControlKind::Switch,
        unit: None,
        lobatto_degree: None,
        anchor_nodes_norm: None,
        declared_range: None,
        safe_clamped_range: None,
        default: serde_json::json!("bright"),
        conditional_bounds: Vec::new(),
        represented_switch_options: None,
        declared_options: Some(vec!["warm".to_string(), "bright".to_string()]),
        active_options: Some(vec!["warm".to_string(), "bright".to_string()]),
        clamp_warning: None,
        calibration: None,
        ui_hints: ControlUiHints::default(),
        user_metadata: BTreeMap::new(),
    };
    let delay_ctrl = ControlSchemaDef {
        id: "delay_ms".to_string(),
        name: "Delay".to_string(),
        kind: ControlKind::Range,
        unit: Some("ms".to_string()),
        lobatto_degree: Some(2),
        anchor_nodes_norm: Some(vec![0.0, -1.0, 1.0]),
        declared_range: Some([10.0, 800.0]),
        safe_clamped_range: Some([20.0, 500.0]),
        default: serde_json::json!(120.0),
        conditional_bounds: Vec::new(),
        represented_switch_options: None,
        declared_options: None,
        active_options: None,
        clamp_warning: None,
        calibration: Some(ControlCalibration {
            role: ControlCalibrationRole::DelayTimeMs,
            lobatto_physical_anchors: Some([20.0, 120.0, 500.0]),
            conditional_physical_anchors: cal_anchors,
            tempo_sync_default_subdivision: Some(TempoSubdivision::Quarter),
        }),
        ui_hints: ControlUiHints::default(),
        user_metadata: BTreeMap::new(),
    };
    let mut preset_ctrls = BTreeMap::new();
    preset_ctrls.insert("drive".to_string(), serde_json::json!(7.2));
    preset_ctrls.insert("mode".to_string(), serde_json::json!("warm"));
    preset_ctrls.insert("delay_ms".to_string(), serde_json::json!(240.0));
    let preset = PresetDef {
        id: "tight_lead".to_string(),
        name: "Tight Lead".to_string(),
        description: Some("SONA v5.0 test preset".to_string()),
        controls: preset_ctrls,
        user_metadata: BTreeMap::new(),
    };

    let mut header = DnamJsonHeader::default_reference();
    header.metadata.name = "SONA Extended Coverage Rig".to_string();
    header.metadata.created_at = "2026-11-18T00:00:00Z".to_string();
    header.io_config.capabilities.supports_trails = true;
    header.io_config.capabilities.tempo_sync_capable = true;
    header.controls_schema = vec![drive_ctrl, mode_switch, delay_ctrl];
    header.presets = vec![preset];
    header
}

fn fill_strip(strip: &mut SonaV5AtomicStripWire, s_idx: usize, linear_s2: bool) {
    *strip = SonaV5AtomicStripWire::identity();
    for l in 0..4 {
        let in_w = if l == 0 {
            0.55 + 0.02 * (s_idx as f32)
        } else {
            0.12 * if ((s_idx + l) & 1) == 0 { 1.0 } else { -1.0 }
        };
        strip.w_in_mid_fp16[l] = U16::new(f32_to_fp16(in_w));
        strip.w_in_side_fp16[l] = U16::new(f32_to_fp16(0.5 * in_w));
        if s_idx > 0 {
            let hwy_w = 0.06 * if ((s_idx + l) & 1) == 0 { 1.0 } else { -1.0 };
            strip.w_hwy_mid_fp16[l] = U16::new(f32_to_fp16(hwy_w));
            strip.w_hwy_side_fp16[l] = U16::new(f32_to_fp16(0.5 * hwy_w));
        }
        let vt_w = 0.04 * if (l & 1) == 0 { 1.0 } else { -1.0 };
        strip.w_vt_mid_fp16[l] = U16::new(f32_to_fp16(vt_w));
        strip.w_vt_side_fp16[l] = U16::new(f32_to_fp16(0.5 * vt_w));
    }
    for c in 0..4 {
        for l in 0..4 {
            strip.stages_l[c].log2_fc_hz[l] = F32::new(8.5 + 0.35 * (l as f32) + 0.1 * (c as f32));
            strip.stages_l[c].k_fp16[l] = U16::new(f32_to_fp16(core::f32::consts::FRAC_1_SQRT_2));
            strip.stages_l[c].c_lp_fp16[l] = U16::new(f32_to_fp16(0.25));
            strip.stages_l[c].c_bp_fp16[l] = U16::new(f32_to_fp16(0.15));
            strip.stages_l[c].c_u_fp16[l] = U16::new(f32_to_fp16(0.60));
            strip.stages_d[c].tau_atk_inv_hz[l] = F32::new(if linear_s2 { 0.0 } else { 180.0 });
            strip.stages_d[c].tau_rel_inv_hz[l] = F32::new(if linear_s2 { 0.0 } else { 25.0 });
            strip.stages_d[c].beta_signed_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.25 }));
            strip.stages_d[c].beta_rect_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.45 }));
            strip.stages_d[c].stereo_link_fp16[l] = U16::new(f32_to_fp16(0.25));
            strip.stages_d[c].vca_slope_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.20 }));
            strip.stages_d[c].b_dyn_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.04 }));
            strip.stages_s[c].drive_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.85 }));
            strip.stages_s[c].g_even_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.12 }));
            strip.stages_s[c].wf_mix_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 0.0 } else { 0.08 }));
            strip.stages_s[c].lin_mix_fp16[l] =
                U16::new(f32_to_fp16(if linear_s2 { 1.0 } else { 0.25 }));
        }
        for src in 0..4 {
            for dst in 0..4 {
                let v = if src == dst { 0.75 } else { 0.06 };
                strip.stages_m[c].cols_fp16[src][dst] = U16::new(f32_to_fp16(v));
            }
        }
        strip.stages_m[c].ms_couple_fp16 = U16::new(f32_to_fp16(0.10));
    }
    for tail_idx in 0..2 {
        let c = 4 + tail_idx;
        for l in 0..4 {
            let ch = (s_idx * 2 + tail_idx) * 4 + l;
            strip.stages_l[c].log2_fc_hz[l] = F32::new(6.25 + 0.20 * ((ch % 16) as f32));
            strip.stages_l[c].k_fp16[l] = U16::new(f32_to_fp16(0.42 + 0.04 * (l as f32)));
            strip.stages_l[c].c_lp_fp16[l] = U16::new(f32_to_fp16(0.28));
            strip.stages_l[c].c_bp_fp16[l] = U16::new(f32_to_fp16(0.18));
            strip.stages_l[c].c_u_fp16[l] = U16::new(f32_to_fp16(0.54));
            strip.post_s3_b_modal_f32[tail_idx * 4 + l] =
                F32::new(0.45 + 0.005 * ((ch % 16) as f32));
        }
    }
    for src in 0..4 {
        for dst in 0..4 {
            let v = if src == dst { 0.78 } else { 0.05 };
            strip.stages_m[4].cols_fp16[src][dst] = U16::new(f32_to_fp16(v));
        }
    }
    strip.stages_m[4].ms_couple_fp16 = U16::new(f32_to_fp16(0.08));
    for ch in 0..2 {
        for f in 0..28 {
            let w = 0.04 * (1.0 + 0.05 * (s_idx as f32)) * (((f + ch + s_idx) % 5) as f32 - 1.5);
            strip.w_ro_lr_f32[ch][f] = F32::new(w);
        }
    }
    for m in 0..8 {
        for ch in 0..2 {
            for f in 0..28 {
                let scale = if f < 8 { 0.015 } else { 0.006 };
                let v = scale * (((m + ch + f + s_idx) % 5) as f32 - 2.0);
                strip.w_ro_head_fp16[m][ch][f] = U16::new(f32_to_fp16(v));
            }
        }
    }
}

fn fill_reflection_bank(
    bank: &mut TransportReflectionBank16Wire,
    tier_idx: usize,
    mute_s4_taps: bool,
) {
    *bank = TransportReflectionBank16Wire::new_zeroed();
    if mute_s4_taps {
        return;
    }
    for t in 0..16 {
        let delay_samp = (2 + tier_idx * 16 + t) as f32 + 0.25 * ((t % 4) as f32);
        bank.delay_samples_48k[t] = F32::new(delay_samp);
        bank.damp_log2_fc_hz[t] = F32::new(11.0 + 0.25 * ((t % 8) as f32));
        bank.gain_l_f32[t] = F32::new(0.035 * (((t + tier_idx) % 5) as f32 - 1.75));
        bank.gain_r_f32[t] = F32::new(0.030 * (((t + tier_idx + 2) % 5) as f32 - 1.75));
    }
}

fn fill_transport_quad(tq: &mut TransportQuadWire, tier_idx: usize, mute_s4_taps: bool) {
    let base_delay = 24.0 + 17.0 * (tier_idx as f32);
    for l in 0..4 {
        tq.delay_samples[l] = F32::new(base_delay + 7.0 * (l as f32));
        tq.ramp_spans_samples[l] = F32::new(64.0);
        tq.lfo_depths_fp16[l] = U16::new(f32_to_fp16(if mute_s4_taps { 0.0 } else { 1.5 }));
        tq.input_gains_fp16[l] = U16::new(f32_to_fp16(0.5));
        let tap = if mute_s4_taps { 0.0 } else { 0.25 };
        tq.wet_tap_l_fp16[l] = U16::new(f32_to_fp16(tap));
        tq.wet_tap_r_fp16[l] = U16::new(f32_to_fp16(-tap * 0.8));
        tq.allpass_g_fp16[l] = U16::new(f32_to_fp16(0.35));
        tq.allpass_delays[l] = (13 + l * 6) as u8;
    }
    tq.g_loop = F32::new(if mute_s4_taps { 0.0 } else { 0.72 });
    tq.r_dc = F32::new(dnam_vm::math::TANK_DC_BLOCKER_48K_F32);
    tq.damp_pole = F32::new(0.85);
    tq.lfo_rate_hz = F32::new(1.4 + 0.2 * (tier_idx as f32));
    tq.sigma_knee_fp16 = U16::new(TANK_MAX_SIGMA_SAT_FP16);
    tq.freeze_mix_fp16 = U16::new(f32_to_fp16(if mute_s4_taps { 0.0 } else { 0.25 }));
    tq.flags = 0;
}

pub fn build_sona_wires(
    controls: &[ControlSchemaDef],
    max_tier: Tier,
    linear_s2: bool,
    mute_s4_taps: bool,
    populate_ctrl_bus: bool,
) -> (
    Arena0LiteWire,
    Arena1FullDeltaWire,
    Arena2ProDeltaWire,
    Arena3UltraDeltaWire,
) {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let tier_mask = (1_u16 << (max_tier as usize + 1)) - 1;
    a0.meta_and_pooled_pq.cell_desc.magic = SONA_CELL_MAGIC;
    a0.meta_and_pooled_pq.cell_desc.version_major = U16::new(SONA_V5_CELL_VERSION_MAJOR);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(tier_mask);
    a0.meta_and_pooled_pq.cell_desc.oversample_factor = U16::new(2);
    a0.meta_and_pooled_pq.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    a0.meta_and_pooled_pq.tier_gain_trim = [1.0, 0.99, 0.98, 0.97].map(F32::new);
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.15), F32::new(0.12)];
    a0.meta_and_pooled_pq.phasor_freq_hz = [0.6, 1.3, 0.25, 0.0].map(F32::new);
    a0.meta_and_pooled_pq.phasor_init_phase_q32 = [0x1000_0000, 0x2000_0000, 0, 0].map(U32::new);
    a0.meta_and_pooled_pq.crossbar_op_gains_fp16 =
        [f32_to_fp16(0.15), f32_to_fp16(0.10)].map(U16::new);
    a0.meta_and_pooled_pq.temporal_route.quad_uin_send_fp16 =
        U16::new(f32_to_fp16(if mute_s4_taps { 0.0 } else { 0.35 }));
    for t in 0..16 {
        let tap = if mute_s4_taps { 0.0 } else { 0.05 };
        a0.meta_and_pooled_pq.temporal_route.opt_to_lr_fp16[t] = [
            U16::new(f32_to_fp16(tap)),
            U16::new(f32_to_fp16(-tap * 0.8)),
        ];
    }

    fill_strip(&mut a0.strip_0, 0, linear_s2);
    fill_reflection_bank(&mut a0.reflections_lite, 0, mute_s4_taps);
    fill_transport_quad(&mut a0.transport_lite, 0, mute_s4_taps);

    if populate_ctrl_bus && !controls.is_empty() {
        let cb = &mut a0.control_bus;
        *cb = ControlBusAfarsV5Wire::active_empty();
        let mut range_ctrls: Vec<(usize, f32)> = Vec::new();
        let mut switch_ctrls: Vec<(usize, u8, u8)> = Vec::new();
        let mut sw_mask = 0_u16;
        for (idx, ctrl) in controls.iter().take(16).enumerate() {
            match ctrl.kind {
                ControlKind::Range => {
                    let [lo, hi] = ctrl.declared_range.unwrap_or([0.0, 1.0]);
                    let def = ctrl.default.as_f64().unwrap_or(0.5 * f64::from(lo + hi)) as f32;
                    let norm = if hi > lo {
                        (2.0 * (def - lo) / (hi - lo) - 1.0).clamp(-0.9, 0.9)
                    } else {
                        0.0
                    };
                    range_ctrls.push((idx, norm));
                }
                ControlKind::Switch => {
                    sw_mask |= 1_u16 << idx;
                    let opts = ctrl.declared_options.as_deref().unwrap_or(&[]);
                    let def_idx = ctrl
                        .default
                        .as_str()
                        .and_then(|s| opts.iter().position(|o| o == s))
                        .unwrap_or(0) as u8;
                    cb.hdr.default_switch_opts[idx] = def_idx;
                    let alt_idx = if def_idx == 0 { 1 } else { 0 };
                    if (alt_idx as usize) < opts.len() {
                        switch_ctrls.push((idx, def_idx, alt_idx));
                    }
                }
            }
        }
        cb.hdr.switch_ctrl_mask = U16::new(sw_mask);

        // Tier-sorted unaliased targets spanning Lite (0..3), Full (3..4), Pro (4..6), Ultra (6..8),
        // covering both scalar strip gains and sign-odd single-lane params (`BDyn`, `BetaSigned`, `GEven`).
        let kinds = [
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 1,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 1,
                lane: 2,
                param: StripSParam::GEven,
            },
            AfarsTargetKind::StripLog2Gain { strip: 1 },
            AfarsTargetKind::StripLog2Gain { strip: 2 },
            AfarsTargetKind::StripD {
                strip: 3,
                cell: 0,
                lane: 0,
                param: StripDParam::BetaSigned,
            },
            AfarsTargetKind::StripLog2Gain { strip: 4 },
            AfarsTargetKind::StripS {
                strip: 6,
                cell: 2,
                lane: 3,
                param: StripSParam::GEven,
            },
        ];
        for (slot, &kind) in kinds.iter().enumerate() {
            cb.target_ids[slot] = U16::new(AfarsTargetId::encode(kind).unwrap().raw());
        }
        cb.hdr.num_targets = kinds.len() as u8;
        cb.recompute_tier_target_ends().unwrap();

        if let Some(&(sw_idx, _def, alt)) = switch_ctrls.first() {
            cb.hdr.num_sw_rows = 1;
            cb.sw_rows[0].match_mask = U16::new(1_u16 << sw_idx);
            cb.sw_rows[0].match_opts[sw_idx] = alt;
            cb.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.25));
            cb.sw_rows[0].deltas_fp16[1] = U16::new(f32_to_fp16(0.08));
            cb.sw_rows[0].deltas_fp16[4] = U16::new(f32_to_fp16(0.18));
            cb.sw_rows[0].deltas_fp16[6] = U16::new(f32_to_fp16(0.15));
            for m in 0..8 {
                let sgn = if (m & 1) == 0 { 1.0 } else { -1.0 };
                cb.sw_z_head_fp16[0][m] =
                    U16::new(f32_to_fp16(0.018 * sgn * (1.0 + 0.1 * (m as f32))));
            }
        }

        if let Some(&(r0, u0)) = range_ctrls.first() {
            cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
                r0 as u8,
                &[-1.0, u0, 1.0],
                1,
                &[1.2, 0.85],
                None,
                0,
                4,
            )
            .unwrap();
            cb.hdr.num_curves_1d = 1;
            cb.hdr.num_terms_1d = 4;
            let specs = [
                (0_u8, [-0.35_f32, 0.0, 0.45], [0.25_f32, 0.40, 0.30]),
                (1_u8, [-0.06, 0.0, 0.08], [0.05, 0.07, 0.04]),
                (4_u8, [-0.20, 0.0, 0.30], [0.15, 0.25, 0.20]),
                (6_u8, [-0.15, 0.0, 0.25], [0.10, 0.20, 0.15]),
            ];
            for (t, &(slot, ys, ss)) in specs.iter().enumerate() {
                cb.terms_1d[t].target_slot = slot;
                cb.terms_1d[t].curve_idx = 0;
                for k in 0..3 {
                    cb.terms_1d[t].y_knots_fp16[k] = U16::new(f32_to_fp16(ys[k]));
                    cb.terms_1d[t].s_knots_fp16[k] = U16::new(f32_to_fp16(ss[k]));
                }
            }
            for m in 0..8 {
                let sgn = ((m as f32) - 3.5) * 0.25;
                cb.curve1d_z_head_fp16[0][0][m] = U16::new(f32_to_fp16(-0.024 * sgn));
                cb.curve1d_z_head_fp16[0][1][m] = U16::new(0); // DefaultOrigin anchor === 0.0
                cb.curve1d_z_head_fp16[0][2][m] = U16::new(f32_to_fp16(0.028 * sgn));
                cb.curve1d_z_head_fp16[0][5][m] = U16::new(f32_to_fp16(0.014 * sgn));
                cb.curve1d_z_head_fp16[0][6][m] = U16::new(f32_to_fp16(0.018 * sgn));
                cb.curve1d_z_head_fp16[0][7][m] = U16::new(f32_to_fp16(0.015 * sgn));
            }
        }

        if range_ctrls.len() >= 2 {
            let (r0, u0) = range_ctrls[0];
            let (r1, u1) = range_ctrls[1];
            cb.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
                &[r0 as u8, r1 as u8],
                &[u0, u1],
                &[1.0, 1.0],
                &[1.1, 0.9],
                None,
                0,
                2,
            )
            .unwrap();
            cb.hdr.num_cliques = 1;
            cb.hdr.num_clique_terms = 2;
            cb.clique_terms[0].target_slot = 2;
            cb.clique_terms[0].clique_idx = 0;
            cb.clique_terms[1].target_slot = 5;
            cb.clique_terms[1].clique_idx = 0;
            for oct in 0..4 {
                let v = 0.05 * ((oct as f32) - 1.25);
                cb.clique_terms[0].coeffs_fp16[oct] = U16::new(f32_to_fp16(v));
                cb.clique_terms[1].coeffs_fp16[oct] = U16::new(f32_to_fp16(-0.8 * v));
                for m in 0..8 {
                    let sgn = if ((m >> 1) & 1) == 0 { 1.0 } else { -1.0 };
                    cb.clique_z_head_fp16[0][oct][m] =
                        U16::new(f32_to_fp16(0.012 * ((oct as f32) - 1.5) * sgn));
                }
            }
        }

        cb.hdr.dyn_gate_base_fp16[0] = U16::new(f32_to_fp16(1.0));
        cb.hdr.dyn_gate_base_fp16[4] = U16::new(f32_to_fp16(0.5));
        cb.hdr.lfo_active_mask = 0x01;
        cb.hdr.lfo_base_hz[0] = F32::new(1.5);
        cb.hdr.num_dyn_terms = 2;
        cb.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 1,
            dyn_ch: 4,
            weight_fp16: U16::new(f32_to_fp16(0.05)),
        };
        cb.dyn_terms[1] = AfarsDynTermWire {
            target_slot: 7,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.04)),
        };
        for m in 0..8 {
            let sgn = if m < 4 { 1.0 } else { -1.0 };
            cb.dyn_z_head_fp16[0][m] = U16::new(f32_to_fp16(0.014 * sgn));
            cb.dyn_z_head_fp16[4][m] = U16::new(f32_to_fp16(0.010 * sgn));
        }
        cb.validate()
            .expect("valid populated AFARS test control bus");
    }

    let mut a1 = Arena1FullDeltaWire::default_v5();
    fill_strip(&mut a1.strip_1, 1, linear_s2);
    fill_reflection_bank(&mut a1.reflections_full, 1, mute_s4_taps);
    fill_transport_quad(&mut a1.transport_full, 1, mute_s4_taps);

    let mut a2 = Arena2ProDeltaWire::default_v5();
    fill_strip(&mut a2.strips_pro[0], 2, linear_s2);
    fill_strip(&mut a2.strips_pro[1], 3, linear_s2);
    fill_reflection_bank(&mut a2.reflections_pro, 2, mute_s4_taps);
    fill_transport_quad(&mut a2.transport_pro, 2, mute_s4_taps);

    let mut a3 = Arena3UltraDeltaWire::default_v5();
    for i in 0..4 {
        fill_strip(&mut a3.strips_ultra[i], 4 + i, linear_s2);
    }
    fill_reflection_bank(&mut a3.reflections_ultra, 3, mute_s4_taps);
    fill_transport_quad(&mut a3.transport_ultra, 3, mute_s4_taps);

    (a0, a1, a2, a3)
}

pub fn assemble_arena_bytes(
    a0: &Arena0LiteWire,
    a1: &Arena1FullDeltaWire,
    a2: &Arena2ProDeltaWire,
    a3: &Arena3UltraDeltaWire,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(ARENA_TIER_BYTES[3]);
    out.extend_from_slice(a0.as_bytes());
    out.extend_from_slice(a1.as_bytes());
    out.extend_from_slice(a2.as_bytes());
    out.extend_from_slice(a3.as_bytes());
    out
}

pub fn header_dnbn_flags(header: &DnamJsonHeader) -> u16 {
    let mut flags = 0u16;
    if header.io_config.inputs == 1 {
        flags |= DNBN_FLAG_SINGLE_INPUT;
    }
    if header.io_config.output_mode != "mono" {
        flags |= DNBN_FLAG_STEREO_OUT;
    }
    if header.io_config.capabilities.wet_polarity_inverted {
        flags |= DNBN_FLAG_WET_POLARITY_INV;
    }
    if header.io_config.leveling.auto_unity_enabled {
        flags |= DNBN_FLAG_AUTO_UNITY;
    }
    flags
}

pub fn build_tsyn_entries(header: &DnamJsonHeader) -> Vec<TempoSyncEntryWire> {
    let mut entries = Vec::new();
    for (idx, ctrl) in header.controls_schema.iter().enumerate() {
        let Some(ref cal) = ctrl.calibration else {
            continue;
        };
        let Some(mode) = (match cal.role {
            ControlCalibrationRole::DelayTimeMs | ControlCalibrationRole::GrainSizeMs => Some(0u8),
            ControlCalibrationRole::LfoRateHz => Some(1u8),
            _ => None,
        }) else {
            continue;
        };
        let anchors = cal.lobatto_physical_anchors.unwrap_or([20.0, 120.0, 500.0]);
        let declared = ctrl.declared_range.unwrap_or([anchors[0], anchors[2]]);
        let subdiv = cal
            .tempo_sync_default_subdivision
            .unwrap_or(TempoSubdivision::Quarter);
        entries.push(TempoSyncEntryWire {
            ctrl_idx: U16::new(idx as u16),
            switch_ctrl_idx: U16::new(0),
            switch_opt_idx: 0,
            has_switch_cond: 0,
            mode,
            default_subdiv: subdiv as u8,
            flags: U32::new(0),
            div_ratio: F32::new(1.0),
            bpm_factor: F32::new(1.0),
            lobatto_anchors: anchors.map(F32::new),
            declared_min: F32::new(declared[0]),
            declared_max: F32::new(declared[1]),
        });
    }
    entries
}

pub fn build_dnam_bin_from_header_wires(
    header: &DnamJsonHeader,
    max_tier: Tier,
    arenas: (
        &Arena0LiteWire,
        Option<&Arena1FullDeltaWire>,
        Option<&Arena2ProDeltaWire>,
        Option<&Arena3UltraDeltaWire>,
    ),
) -> Vec<u8> {
    let (a0, a1, a2, a3) = arenas;
    let descriptors = header
        .compile_clamp_descriptors()
        .expect("valid clamp descriptors");
    let wire_ctrls: Vec<_> = descriptors.iter().map(|d| d.to_wire()).collect();
    let tsyn = build_tsyn_entries(header);
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: header.sample_rate_train_hz,
        header_flags: header_dnbn_flags(header),
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: header.transport.dc_blocker_pole,
        tail_time_ms: header.io_config.tail_time_ms,
        switch_xfade_samples: header.transport.switch_xfade_samples,
        content_hash_prefix: [0; 8],
        controls: &wire_ctrls,
        tsyn: &tsyn,
        arena0: a0,
        arena1: (max_tier >= Tier::Full).then_some(a1).flatten(),
        arena2: (max_tier >= Tier::Pro).then_some(a2).flatten(),
        arena3: (max_tier >= Tier::Ultra).then_some(a3).flatten(),
    })
    .expect("valid .dnam-bin")
}

pub fn build_sona_container_from_header_options(
    header: &mut DnamJsonHeader,
    max_tier: Tier,
    linear_s2: bool,
    mute_s4_taps: bool,
    _unused_flag: bool,
    _unused_slice: &[()],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (a0, a1, a2, a3) = build_sona_wires(
        &header.controls_schema,
        max_tier,
        linear_s2,
        mute_s4_taps,
        true,
    );
    let full_arena = assemble_arena_bytes(&a0, &a1, &a2, &a3);
    let dbin =
        build_dnam_bin_from_header_wires(header, max_tier, (&a0, Some(&a1), Some(&a2), Some(&a3)));
    let container = build_dnam_container_from_dnam_bin(header, &dbin).expect("valid hybrid .dnam");
    (
        full_arena[..max_tier.expected_arena_bytes()].to_vec(),
        dbin,
        container,
    )
}

pub fn build_sona_extended_container(linear_s2: bool, mute_s4_taps: bool) -> Vec<u8> {
    let mut header = build_sona_header();
    build_sona_container_from_header_options(
        &mut header,
        Tier::Ultra,
        linear_s2,
        mute_s4_taps,
        false,
        &[],
    )
    .2
}

pub fn build_populated_sona_container() -> (DnamJsonHeader, Vec<u8>, Vec<u8>) {
    let mut header = build_sona_header();
    let (arena, _dbin, container) =
        build_sona_container_from_header_options(&mut header, Tier::Ultra, false, false, true, &[]);
    (header, arena, container)
}

pub fn build_hybrid_container_for_arena(
    header: &mut DnamJsonHeader,
    template_dbin: &[u8],
    plaintext_arena: &[u8],
    stored_arena: &[u8],
    encrypted_arena: bool,
) -> Vec<u8> {
    let (hdr_wire, _) = DnamBinHeaderWire::read_from_prefix(template_dbin).expect("DNBN header");
    let arena0_off = hdr_wire.arena0_offset.get() as usize;
    let mut dbin_prefix = template_dbin[..arena0_off].to_vec();
    let mut patched_hdr = hdr_wire;
    let retained_tier = ARENA_TIER_BYTES
        .iter()
        .position(|&b| b == plaintext_arena.len())
        .expect("canonical arena len");
    let orig_max = hdr_wire.max_present_tier as usize;
    if orig_max <= retained_tier {
        patched_hdr.max_present_tier = retained_tier as u8;
        let expected_mask = (1_u16 << (retained_tier + 1)) - 1;
        patched_hdr.flags = U16::new((patched_hdr.flags.get() & !0x000F) | expected_mask);
    }
    let loop_max = (patched_hdr.max_present_tier as usize).max(retained_tier);
    for t in 0..4 {
        if t <= retained_tier {
            let end = ARENA_TIER_BYTES[t];
            patched_hdr.tier_end_offsets[t] = U32::new((arena0_off + end) as u32);
            patched_hdr.tier_arena_crc32c[t] = U32::new(crc32c_update(0, &plaintext_arena[..end]));
        } else if t <= loop_max {
            let end = ARENA_TIER_BYTES[t];
            patched_hdr.tier_end_offsets[t] = U32::new((arena0_off + end) as u32);
        } else {
            patched_hdr.tier_end_offsets[t] = U32::new(0);
            patched_hdr.tier_arena_crc32c[t] = U32::new(0);
        }
    }
    dbin_prefix[0..64].copy_from_slice(patched_hdr.as_bytes());
    let prefix_crc = crc32c_update(crc32c_update(0, &dbin_prefix[0..20]), &dbin_prefix[24..]);
    patched_hdr.prefix_crc32c = U32::new(prefix_crc);
    dbin_prefix[0..64].copy_from_slice(patched_hdr.as_bytes());

    let container = build_dnam_container_with_dbin(
        header,
        plaintext_arena,
        stored_arena,
        &dbin_prefix,
        encrypted_arena,
    )
    .expect("valid hybrid .dnam for modified arena");
    let preamble = DnamPreamble::from_bytes(&container).expect("valid preamble");
    assert!(preamble.dbin_prefix_bytes > 0);
    container
}

#[cfg(feature = "crypto")]
pub fn build_creator_dau2_container_from_dnam_bin(
    header: &DnamJsonHeader,
    dbin: &[u8],
    creator_seed: &[u8; 32],
    with_dmu1_presets: bool,
) -> (Vec<u8>, Vec<[u8; 32]>, Vec<u8>) {
    use dnam_engine::container::{
        DEFAULT_DMU1_TRAILER_CAPACITY, V4_HEADER_OFFSET, V4_PREAMBLE_SIZE, V4ContainerBuildSpec,
        build_dmu1_mutable_frame, build_v4_dnam_container_with_dbin,
        validate_v4_dnam_layout_with_max_profile,
    };
    use dnam_engine::provenance::{
        COMPOSITE_SIG_BYTES, Dau2Envelope, RustCryptoProvider, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        build_creator_manifest_v2, build_plaintext_shared_v1_with_dbin,
        compute_plaintext_prefixes_v1, sha256_digest,
    };
    use dnam_vm::bin::DnamBinView;

    let creator_pk =
        RustCryptoProvider::composite_pubkey_from_seed(creator_seed).expect("composite pk");
    let view = DnamBinView::parse(dbin).expect("valid dnam-bin");
    let arena0_off = view.header.arena0_offset.get() as usize;
    let dbin_prefix = &dbin[..arena0_off];
    let arena_all = &dbin[arena0_off..];
    let max_t = view.retained_tier as usize;
    let mut prev = 0usize;
    let mut tier_slices = Vec::with_capacity(max_t + 1);
    for &end in &ARENA_TIER_BYTES[..=max_t] {
        tier_slices.push(&arena_all[prev..end]);
        prev = end;
    }

    let mut hdr_val = serde_json::to_value(header).expect("serialize header");
    if let Some(root) = hdr_val.as_object_mut() {
        root.remove("presets");
        root.remove("user_metadata");
        root.remove("stem_user_metadata");
    }
    let hdr_json = DnamJsonHeader::validate_and_normalize_json_str(&hdr_val.to_string())
        .expect("normalized JCS header");
    let hdr_bytes = hdr_json.into_bytes();

    let mutable_frame = if with_dmu1_presets && !header.presets.is_empty() {
        let mut dmu = serde_json::Map::new();
        dmu.insert(
            "presets".to_string(),
            serde_json::to_value(&header.presets).expect("presets json"),
        );
        let dmu_bytes = serde_json::to_vec(&serde_json::Value::Object(dmu)).expect("dmu bytes");
        Some(build_dmu1_mutable_frame(&dmu_bytes, DEFAULT_DMU1_TRAILER_CAPACITY).expect("dmu1"))
    } else {
        None
    };

    let dummy_dau = Dau2Envelope {
        creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        auth_kind: 0,
        creator_pubkey: creator_pk.clone(),
        creator_max_tier: max_t as u8,
        master_prefixes: vec![[0u8; 32]; max_t + 1],
        creator_signature: vec![0u8; COMPOSITE_SIG_BYTES],
        buyer_sig_suite_id: None,
        marketplace_pubkey: None,
        policy_bytes: Vec::new(),
        buyer_max_tier: None,
        buyer_prefixes: Vec::new(),
        marketplace_signature: None,
    };
    let dummy_auth = dummy_dau.to_bytes().expect("dummy dau");
    let mut out = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        protection_profile: 0,
        header_bytes: &hdr_bytes,
        shared_bytes: &[],
        auth_bytes: &dummy_auth,
        dbin_prefix_bytes: dbin_prefix,
        tier_slices: &tier_slices,
        mutable_frame_bytes: mutable_frame.as_deref(),
        auth_kind: 0,
    })
    .expect("build creator dau2 container");

    let layout = validate_v4_dnam_layout_with_max_profile(&out, 1).expect("valid dau2 layout");
    let shared_master = build_plaintext_shared_v1_with_dbin(
        &out[..V4_PREAMBLE_SIZE],
        &out[V4_PREAMBLE_SIZE..V4_HEADER_OFFSET],
        &[],
        &out[layout.dbin_extent.0..layout.dbin_extent.0 + layout.dbin_extent.1],
    );
    let hdr_sha = sha256_digest(&hdr_bytes);
    let l_master = compute_plaintext_prefixes_v1(
        b"DNAM-MASTER-PREFIX-V1",
        &hdr_sha,
        &shared_master,
        &tier_slices,
    )
    .expect("master prefixes");
    let manifest = build_creator_manifest_v2(
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        &creator_pk,
        &hdr_sha,
        &l_master,
    )
    .expect("manifest");
    let sig = RustCryptoProvider::composite_sign(creator_seed, &manifest).expect("composite sign");
    let signed_auth = Dau2Envelope {
        master_prefixes: l_master.clone(),
        creator_signature: sig.clone(),
        ..dummy_dau
    }
    .to_bytes()
    .expect("signed dau2");
    out[layout.auth_extent.0..layout.auth_extent.0 + signed_auth.len()]
        .copy_from_slice(&signed_auth);
    (out, l_master, sig)
}
