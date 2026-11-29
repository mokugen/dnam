//! Host Tempo & Musical Subdivision Synchronization (`TempoSyncState`).

use crate::schema::{DnamJsonHeader, TempoSubdivision};

/// Host tempo synchronization and tap-tempo tracking state.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoSyncState {
    /// Active host tempo in Beats Per Minute (BPM).
    pub current_bpm: f32,
    /// Sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Tap tempo circular buffer of frame intervals.
    tap_intervals: [u32; 4],
    tap_idx: usize,
    last_tap_frame: Option<u64>,
    pub(crate) total_frames: u64,
}

impl Default for TempoSyncState {
    fn default() -> Self {
        Self::new()
    }
}

impl TempoSyncState {
    /// Creates a default [`TempoSyncState`] at 120.0 BPM and 48,000 Hz.
    pub const fn new() -> Self {
        Self {
            current_bpm: 120.0,
            sample_rate_hz: 48_000,
            tap_intervals: [0; 4],
            tap_idx: 0,
            last_tap_frame: None,
            total_frames: 0,
        }
    }

    /// Resets tap-tempo history.
    pub fn reset(&mut self) {
        self.tap_intervals = [0; 4];
        self.tap_idx = 0;
        self.last_tap_frame = None;
        self.total_frames = 0;
    }

    /// Sets the host BPM.
    pub fn set_bpm(&mut self, bpm: f32) {
        self.current_bpm = bpm.clamp(20.0, 400.0);
    }

    /// Advances frame counter by `num_frames`.
    #[inline]
    pub fn advance_frames(&mut self, num_frames: usize) {
        self.total_frames = self.total_frames.saturating_add(num_frames as u64);
    }

    /// Registers a tap event and updates `current_bpm` from the interval moving average.
    pub fn register_tap(&mut self) -> f32 {
        let now = self.total_frames;
        if let Some(last) = self.last_tap_frame
            && now > last
        {
            let interval = (now - last).min(u32::MAX as u64) as u32;
            let min_interval = self.sample_rate_hz / 7; // Max ~420 BPM
            let max_interval = self.sample_rate_hz.saturating_mul(3); // Min ~20 BPM
            if interval > max_interval {
                // Pause > 3s starts a fresh tap-tempo sequence without stale interval history
                self.tap_intervals = [0; 4];
                self.tap_idx = 0;
            } else if interval >= min_interval {
                self.tap_intervals[self.tap_idx] = interval;
                self.tap_idx = (self.tap_idx + 1) % 4;

                let mut sum = 0u32;
                let mut count = 0u32;
                for &intv in &self.tap_intervals {
                    if intv > 0 {
                        sum += intv;
                        count += 1;
                    }
                }
                if count > 0 {
                    let inv_sum = dnam_vm::math::rcp_nr6_f64(sum as f64) as f32;
                    let bpm = 60.0 * (self.sample_rate_hz as f32) * (count as f32) * inv_sum;
                    self.current_bpm = bpm.clamp(20.0, 400.0);
                }
            }
        }
        self.last_tap_frame = Some(now);
        self.current_bpm
    }

    /// Synchronizes all calibrated controls in `header` matching `(bpm, subdivision_override)`.
    pub fn resolve_sync_updates(
        header: &DnamJsonHeader,
        bpm: f32,
        subdivision_override: Option<TempoSubdivision>,
        fold_octave: bool,
    ) -> alloc::vec::Vec<(usize, f32)> {
        let mut buf = [(0usize, 0.0f32); 512];
        let n = Self::resolve_sync_updates_into(
            header,
            bpm,
            subdivision_override,
            fold_octave,
            &mut buf,
        );
        buf[..n].to_vec()
    }

    /// Zero-allocation helper that writes `(ctrl_idx, physical_value)` tempo updates into `out`.
    pub fn resolve_sync_updates_into(
        header: &DnamJsonHeader,
        bpm: f32,
        subdivision_override: Option<TempoSubdivision>,
        fold_octave: bool,
        out: &mut [(usize, f32)],
    ) -> usize {
        let mut clamp_mask = 0u16;
        Self::resolve_sync_updates_with_clamp_mask_into(
            header,
            bpm,
            subdivision_override,
            fold_octave,
            out,
            &mut clamp_mask,
        )
    }

    /// Zero-allocation helper that writes `(ctrl_idx, physical_value)` tempo updates into `out`
    /// and sets bits in `clamp_mask` for any control whose target was clamped to its reachable bound
    /// (`ref[dsp.ctrl.range.f32-rank-bounds]`, `ref[dsp.tempo.physical-inversion]`).
    pub fn resolve_sync_updates_with_clamp_mask_into(
        header: &DnamJsonHeader,
        bpm: f32,
        subdivision_override: Option<TempoSubdivision>,
        fold_octave: bool,
        out: &mut [(usize, f32)],
        clamp_mask: &mut u16,
    ) -> usize {
        let mut count = 0;
        for (ctrl_idx, ctrl_def) in header.controls_schema.iter().enumerate() {
            let Some(ref cal) = ctrl_def.calibration else {
                continue;
            };
            let Some((switch_sel, normalized_u, was_clamped)) =
                cal.resolve_tempo_sync_borrowed(bpm, subdivision_override, fold_octave)
            else {
                continue;
            };
            if was_clamped && ctrl_idx < 16 {
                *clamp_mask |= 1u16 << ctrl_idx;
            }
            if let Some((sw_id, opt_label)) = switch_sel
                && let Some((sw_idx, sw_def)) = header
                    .controls_schema
                    .iter()
                    .enumerate()
                    .find(|(_, c)| c.id == sw_id)
                && let Some(ref opts) = sw_def.declared_options
                && let Some(opt_idx) = opts.iter().position(|o| o == opt_label)
                && count < out.len()
            {
                out[count] = (sw_idx, opt_idx as f32);
                count += 1;
            }
            if count < out.len() {
                let decl = ctrl_def.declared_range.unwrap_or([0.0, 10.0]);
                let phys = decl[0] + 0.5 * (normalized_u + 1.0) * (decl[1] - decl[0]);
                out[count] = (ctrl_idx, phys);
                count += 1;
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tempo_sync_tap_and_bpm() {
        let mut tempo = TempoSyncState::default();
        tempo.set_bpm(130.0);
        assert_eq!(tempo.current_bpm, 130.0);
        // BPM clamping [20.0, 400.0]
        tempo.set_bpm(5.0);
        assert_eq!(tempo.current_bpm, 20.0);
        tempo.set_bpm(999.0);
        assert_eq!(tempo.current_bpm, 400.0);

        tempo.reset();
        tempo.sample_rate_hz = 48_000;
        // Tap at 120 BPM: interval = 48,000 * 60 / 120 = 24,000 frames (4 taps wrap circular buffer)
        tempo.register_tap();
        for _ in 0..5 {
            tempo.advance_frames(24_000);
            let bpm = tempo.register_tap();
            assert!((bpm - 120.0).abs() < 1e-2);
        }

        // Out-of-bounds tap interval (e.g. 10 frames, > 420 BPM) is ignored and preserves BPM
        tempo.advance_frames(10);
        let bpm_after_glitch = tempo.register_tap();
        assert!((bpm_after_glitch - 120.0).abs() < 1e-2);

        // Pause > 3s (> 144,000 frames) clears stale tap_intervals so new sequence locks immediately to 90 BPM
        tempo.advance_frames(200_000);
        tempo.register_tap();
        tempo.advance_frames(32_000); // 90 BPM at 48 kHz = 32,000 frames
        let bpm_new_seq = tempo.register_tap();
        assert!((bpm_new_seq - 90.0).abs() < 1e-2);

        tempo.reset();
        assert_eq!(tempo.total_frames, 0);
        assert_eq!(tempo.last_tap_frame, None);
    }

    use crate::engine::DnamEngine;
    use crate::provenance::VerificationStatus;
    use crate::schema::{
        BlendMode, ControlCalibration, ControlCalibrationRole, ControlKind, ControlSchemaDef,
        ControlUiHints, PresetDef,
    };
    use crate::test_support::build_test_dnam_container;
    use crate::types::Tier;
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use dnam_vm::math::ScalarBackend;

    #[test]
    fn test_dnam_engine_presets_and_reload_errors() {
        let mut header = DnamJsonHeader::default_reference();
        header.controls_schema = alloc::vec![
            ControlSchemaDef {
                id: String::from("gain"),
                name: String::from("Gain"),
                kind: ControlKind::Range,
                unit: None,
                lobatto_degree: Some(2),
                anchor_nodes_norm: None,
                declared_range: Some([0.0, 10.0]),
                safe_clamped_range: Some([1.0, 9.0]),
                default: serde_json::json!(5.0),
                conditional_bounds: alloc::vec::Vec::new(),
                represented_switch_options: None,
                declared_options: None,
                active_options: None,
                clamp_warning: None,
                calibration: None,
                ui_hints: ControlUiHints::default(),
                user_metadata: BTreeMap::new(),
            },
            ControlSchemaDef {
                id: String::from("channel"),
                name: String::from("Channel"),
                kind: ControlKind::Switch,
                unit: None,
                lobatto_degree: None,
                anchor_nodes_norm: None,
                declared_range: None,
                safe_clamped_range: None,
                default: serde_json::json!("Clean"),
                conditional_bounds: alloc::vec::Vec::new(),
                represented_switch_options: None,
                declared_options: Some(alloc::vec![String::from("Clean"), String::from("Lead")]),
                active_options: Some(alloc::vec![String::from("Clean"), String::from("Lead")]),
                clamp_warning: None,
                calibration: None,
                ui_hints: ControlUiHints::default(),
                user_metadata: BTreeMap::new(),
            },
        ];
        header.presets = alloc::vec![PresetDef {
            id: String::from("lead_boost"),
            name: String::from("Lead Boost"),
            description: None,
            controls: BTreeMap::from([
                (String::from("gain"), serde_json::json!(8.0)),
                (String::from("channel"), serde_json::json!("Lead")),
            ]),
            user_metadata: BTreeMap::new(),
        }];

        let container = build_test_dnam_container(&mut header, Tier::Ultra, false);

        let mut engine =
            DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Ultra, 48_000).unwrap();
        assert_eq!(engine.tier(), Tier::Ultra);
        assert_eq!(engine.sample_rate_hz(), 48_000);
        assert_eq!(engine.zoh().host_rate_hz, 48_000.0);
        assert!(engine.header().is_some());
        assert_eq!(engine.preamble().num_controls, 2);
        assert_eq!(engine.verification_status(), &VerificationStatus::Unsigned);

        engine.apply_preset("lead_boost").unwrap();
        assert!(engine.apply_preset("missing").is_err());

        let mut cap_engine = DnamEngine::<ScalarBackend>::with_max_capacity();
        assert!(cap_engine.apply_preset("lead_boost").is_err());
        cap_engine
            .reload_model_in_place(&container, Tier::Full, 48_000)
            .unwrap();
        assert_eq!(cap_engine.tier(), Tier::Full);

        assert!(
            cap_engine
                .reload_model_in_place(&container[..4096], Tier::Lite, 48_000)
                .is_err()
        );
        let mut bad_crc = container.clone();
        bad_crc[60] ^= 0xFF;
        assert!(
            cap_engine
                .reload_model_in_place(&bad_crc, Tier::Lite, 48_000)
                .is_err()
        );
        let mut enc_flag = container.clone();
        enc_flag[6] |= (crate::container::FLAG_ENCRYPTED_ARENA & 0xFF) as u8;
        enc_flag[7] |= ((crate::container::FLAG_ENCRYPTED_ARENA >> 8) & 0xFF) as u8;
        assert!(
            cap_engine
                .reload_model_in_place(&enc_flag, Tier::Lite, 48_000)
                .is_err()
        );

        let mut owned_eng =
            DnamEngine::<ScalarBackend>::from_bytes_owned(&container, Tier::Lite, 48_000).unwrap();
        assert_eq!(owned_eng.tier(), Tier::Lite);
        assert!(
            owned_eng
                .reload_model_in_place_owned(&enc_flag, Tier::Lite, 48_000)
                .is_err()
        );

        // Exercise set_max_supported_tier clamping active tier
        engine.set_max_supported_tier(Tier::Lite);
        assert_eq!(engine.tier(), Tier::Lite);

        // Exercise configure_host_mix_and_leveling & sync_tempo on empty engine (header == None)
        let mut empty_eng = DnamEngine::<ScalarBackend>::new_empty(Tier::Lite);
        empty_eng.configure_host_mix_and_leveling(0.5, 0.0, false);
        assert_eq!(empty_eng.sync_tempo(120.0, None, false), 0);
    }

    #[test]
    fn test_dnam_engine_leveling_blend_trails_tempo_and_stereo_mode() {
        let mut header = DnamJsonHeader::default_reference();
        header.io_config.capabilities.blend_mode = BlendMode::HostParallel;
        header.io_config.capabilities.wet_polarity_inverted = true;
        header.io_config.capabilities.supports_trails = true;
        header.io_config.capabilities.tempo_sync_capable = true;
        header.io_config.leveling.auto_unity_enabled = true;
        header.io_config.leveling.calibrated_trim_db = 6.0206; // ~2.0x linear gain

        let cond_anchors = alloc::vec![
            crate::container::StructuredConditionalCurve {
                when: alloc::vec![(String::from("range"), String::from("0.01-0.1s"))],
                anchors: [10.0, 55.0, 100.0],
            },
            crate::container::StructuredConditionalCurve {
                when: alloc::vec![(String::from("range"), String::from("0.1-1s"))],
                anchors: [100.0, 550.0, 1000.0],
            },
            crate::container::StructuredConditionalCurve {
                when: alloc::vec![(String::from("range"), String::from("1-2s"))],
                anchors: [1000.0, 1500.0, 2000.0],
            },
        ];

        header.controls_schema = alloc::vec![
            ControlSchemaDef {
                id: String::from("time"),
                name: String::from("Time"),
                kind: ControlKind::Range,
                unit: Some(String::from("ms")),
                lobatto_degree: Some(2),
                anchor_nodes_norm: None,
                declared_range: Some([0.0, 10.0]),
                safe_clamped_range: Some([0.0, 10.0]),
                default: serde_json::json!(5.0),
                conditional_bounds: alloc::vec::Vec::new(),
                represented_switch_options: None,
                declared_options: None,
                active_options: None,
                clamp_warning: None,
                calibration: Some(ControlCalibration {
                    role: ControlCalibrationRole::DelayTimeMs,
                    lobatto_physical_anchors: None,
                    conditional_physical_anchors: cond_anchors,
                    tempo_sync_default_subdivision: Some(TempoSubdivision::EighthDotted),
                }),
                ui_hints: ControlUiHints::default(),
                user_metadata: BTreeMap::new(),
            },
            ControlSchemaDef {
                id: String::from("range"),
                name: String::from("Range"),
                kind: ControlKind::Switch,
                unit: None,
                lobatto_degree: None,
                anchor_nodes_norm: None,
                declared_range: None,
                safe_clamped_range: None,
                default: serde_json::json!("0.1-1s"),
                conditional_bounds: alloc::vec::Vec::new(),
                represented_switch_options: None,
                declared_options: Some(alloc::vec![
                    String::from("0.01-0.1s"),
                    String::from("0.1-1s"),
                    String::from("1-2s"),
                ]),
                active_options: Some(alloc::vec![
                    String::from("0.01-0.1s"),
                    String::from("0.1-1s"),
                    String::from("1-2s"),
                ]),
                clamp_warning: None,
                calibration: None,
                ui_hints: ControlUiHints::default(),
                user_metadata: BTreeMap::new(),
            },
            ControlSchemaDef {
                id: String::from("mode"),
                name: String::from("Mode"),
                kind: ControlKind::Switch,
                unit: None,
                lobatto_degree: None,
                anchor_nodes_norm: None,
                declared_range: None,
                safe_clamped_range: None,
                default: serde_json::json!("Stereo"),
                conditional_bounds: alloc::vec::Vec::new(),
                represented_switch_options: None,
                declared_options: Some(alloc::vec![String::from("Mono"), String::from("Stereo")]),
                active_options: Some(alloc::vec![String::from("Mono"), String::from("Stereo")]),
                clamp_warning: None,
                calibration: Some(ControlCalibration {
                    role: ControlCalibrationRole::StereoMode,
                    lobatto_physical_anchors: None,
                    conditional_physical_anchors: alloc::vec::Vec::new(),
                    tempo_sync_default_subdivision: None,
                }),
                ui_hints: ControlUiHints::default(),
                user_metadata: BTreeMap::new(),
            },
        ];

        let container = build_test_dnam_container(&mut header, Tier::Ultra, true);
        let mut engine =
            DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Lite, 48_000).unwrap();

        engine.configure_host_mix_and_leveling(0.5, 0.0, true);
        assert!((engine.mix_dry_gain - 0.5).abs() < 1e-4);
        assert!((engine.mix_wet_gain - 1.0).abs() < 1e-3);
        assert!((engine.telemetry_snapshot().mix_wet_gain - (-1.0)).abs() < 1e-3);
        engine.configure_host_mix_and_leveling(0.5, 0.0, false);

        assert!((engine.stereo_width() - 1.0).abs() < 1e-6);
        engine.set_control_immediate(2, 0.0);
        assert!(engine.stereo_width().abs() < 1e-6);
        // Process block with stereo_width == 0.0 (stereo width folding active)
        let mut l_fold = [0.0_f32; 4];
        let mut r_fold = [0.0_f32; 4];
        engine.process_block(
            &[0.25, -0.5, 0.75, -0.25],
            &[-0.25, 0.5, -0.75, 0.25],
            &mut l_fold,
            &mut r_fold,
        );
        engine.reset_to_dc_equilibrium();
        engine.set_control_immediate(2, 1.0);
        assert!((engine.stereo_width() - 1.0).abs() < 1e-6);

        let updated = engine.sync_tempo(120.0, Some(TempoSubdivision::HalfDotted), false);
        assert_eq!(updated, 2);
        let snap = engine.telemetry_snapshot();
        assert!((snap.clamped_controls[0] - 5.0).abs() < 1e-3);
        assert!((snap.clamped_controls[1] - 2.0).abs() < 1e-3);

        // Direct resolve_sync_updates + resolve_sync_updates_into + extreme-BPM clamp mask + >3s pause tap reset
        let direct = TempoSyncState::resolve_sync_updates(&header, 120.0, None, false);
        assert_eq!(direct.len(), 2);
        let mut buf = [(0usize, 0.0_f32); 16];
        let into_n =
            TempoSyncState::resolve_sync_updates_into(&header, 120.0, None, false, &mut buf);
        assert_eq!(into_n, 2);
        let mut mask = 0u16;
        let clamped_n = TempoSyncState::resolve_sync_updates_with_clamp_mask_into(
            &header,
            5.0,
            Some(TempoSubdivision::HalfDotted),
            false,
            &mut buf,
            &mut mask,
        );
        assert_eq!(clamped_n, 2);

        let mut tap_state = TempoSyncState::new();
        tap_state.register_tap();
        tap_state.advance_frames(24_000);
        let bpm1 = tap_state.register_tap();
        assert!((bpm1 - 120.0).abs() < 1.0);
        tap_state.advance_frames(200_000); // > 3s resets interval history
        tap_state.register_tap();

        engine.set_bypass(true, false);
        assert_eq!(engine.bypass_state(), (true, false));
        let mut l_out = [0.0_f32; 4];
        let mut r_out = [0.0_f32; 4];
        engine.process_block(
            &[0.25, -0.5, 0.75, -0.25],
            &[-0.25, 0.5, -0.75, 0.25],
            &mut l_out,
            &mut r_out,
        );
        assert_eq!(l_out, [0.25, -0.5, 0.75, -0.25]);
        assert_eq!(r_out, [-0.25, 0.5, -0.75, 0.25]);

        engine.set_bypass(true, true);
        assert_eq!(engine.bypass_state(), (true, true));
        engine.process_block(
            &[0.25, -0.5, 0.75, -0.25],
            &[-0.25, 0.5, -0.75, 0.25],
            &mut l_out,
            &mut r_out,
        );
        assert_eq!(l_out, [0.25, -0.5, 0.75, -0.25]);
    }

    #[test]
    fn test_sync_tempo_without_header_tsyn_subdivision_override_and_beat_phase() {
        use crate::DynamicDnamEngine;
        use crate::container::build_dnam_container_from_dnam_bin;
        use crate::host::DnamHostHandle;
        use dnam_vm::bin::{
            Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT,
            DnamBinBuildInput, TempoSyncEntryWire, encode_dnam_bin,
        };
        use dnam_vm::control::TransportJumpPolicy;
        use zerocopy::FromZeros;
        use zerocopy::byteorder::little_endian::{F32, U16, U32};

        let mut header = DnamJsonHeader::default_reference();
        header.io_config.capabilities.tempo_sync_capable = true;
        header.controls_schema = alloc::vec![ControlSchemaDef {
            id: String::from("delay_ms"),
            name: String::from("Delay"),
            kind: ControlKind::Range,
            unit: Some(String::from("ms")),
            lobatto_degree: Some(2),
            anchor_nodes_norm: Some(alloc::vec![0.0, -1.0, 1.0]),
            declared_range: Some([20.0, 1000.0]),
            safe_clamped_range: Some([20.0, 1000.0]),
            default: serde_json::json!(200.0),
            conditional_bounds: alloc::vec![],
            represented_switch_options: None,
            declared_options: None,
            active_options: None,
            clamp_warning: None,
            calibration: Some(ControlCalibration {
                role: ControlCalibrationRole::DelayTimeMs,
                lobatto_physical_anchors: Some([20.0, 510.0, 1000.0]),
                conditional_physical_anchors: alloc::vec![],
                tempo_sync_default_subdivision: Some(TempoSubdivision::Quarter),
            }),
            ui_hints: ControlUiHints::default(),
            user_metadata: BTreeMap::new(),
        }];
        let descriptors = header.compile_clamp_descriptors().unwrap();
        let wire_ctrls: alloc::vec::Vec<_> = descriptors.iter().map(|d| d.to_wire()).collect();
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
        let a1 = Arena1FullDeltaWire::new_zeroed();
        let a2 = Arena2ProDeltaWire::new_zeroed();
        let a3 = Arena3UltraDeltaWire::new_zeroed();
        let tsyn = [TempoSyncEntryWire {
            ctrl_idx: U16::new(0),
            switch_ctrl_idx: U16::new(0),
            switch_opt_idx: 0,
            has_switch_cond: 0,
            mode: 0,
            default_subdiv: TempoSubdivision::Quarter as u8,
            flags: U32::new(0),
            div_ratio: F32::new(1.0),
            bpm_factor: F32::new(1.0),
            lobatto_anchors: [20.0, 510.0, 1000.0].map(F32::new),
            declared_min: F32::new(20.0),
            declared_max: F32::new(1000.0),
        }];
        let dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: header.sample_rate_train_hz,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: header.transport.dc_blocker_pole,
            tail_time_ms: header.io_config.tail_time_ms,
            ro_pole_48k: header.linear_readout.ro_pole_48k,
            switch_xfade_samples: header.transport.switch_xfade_samples,
            content_hash_prefix: [0; 8],
            controls: &wire_ctrls,
            cp1_overflow: &[],
            tsyn: &tsyn,
            cext: None,
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();
        let container = build_dnam_container_from_dnam_bin(&mut header, &dbin).unwrap();

        // Reload into preallocated engine so header() is None and TSYN handles tempo sync.
        let mut engine = DnamEngine::<ScalarBackend>::with_max_capacity();
        engine
            .reload_model_in_place(&container, Tier::Lite, 48_000)
            .unwrap();
        assert!(engine.header().is_none());

        assert_eq!(engine.sync_tempo(120.0, None, false), 1);
        assert!(
            (engine.clamped_control_values()[0] - 500.0).abs() < 1.0,
            "Quarter at 120 BPM should resolve to 500 ms, got {}",
            engine.clamped_control_values()[0]
        );

        assert_eq!(
            engine.sync_tempo(120.0, Some(TempoSubdivision::Eighth), false),
            1
        );
        assert!(
            (engine.clamped_control_values()[0] - 250.0).abs() < 1.0,
            "Eighth override without header should resolve to 250 ms, got {}",
            engine.clamped_control_values()[0]
        );

        let _ = engine.sync_transport_beat_phase(
            1.25,
            132.0,
            Some(TempoSubdivision::Eighth),
            0,
            TransportJumpPolicy::ImmediatePhaseLock,
        );
        assert!((engine.telemetry_snapshot().tempo_bpm - 132.0).abs() < 1.0e-3);

        let mut dyn_eng = DynamicDnamEngine::from_bytes(&container, Tier::Lite, 48_000).unwrap();
        let _ = dyn_eng.sync_transport_beat_phase(
            2.5,
            140.0,
            Some(TempoSubdivision::Quarter),
            0,
            TransportJumpPolicy::SmoothRelock,
        );

        let host = DnamHostHandle::from_bytes_owned(&container, Tier::Lite, 48_000).unwrap();
        let _ = host.sync_transport_beat_phase(
            3.0,
            128.0,
            Some(TempoSubdivision::Sixteenth),
            0,
            TransportJumpPolicy::ImmediatePhaseLock,
        );
        assert!((host.telemetry_snapshot().tempo_bpm - 128.0).abs() < 1.0e-3);
    }
}
