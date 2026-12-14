//! Isolated offline-bounce toggling and PDC-stripped rendering over `bounce_vm`.

use dnam_vm::graph::slab::ctrl_latch::latch_immediate_at_init_or_reset;

use super::super::process::{StereoShellParams, process_stereo_vm_block};
use super::super::{DnamEngine, EngineBackend};
use crate::types::Tier;

const MAX_BOUNCE_PDC_SCRATCH: usize = 64;

impl<'a, B: EngineBackend> DnamEngine<'a, B> {
    /// Reconfigures `RenderMode` (`Live` vs `Master`) without wiping recursive DSP state or
    /// control values (`0` heap allocations).
    #[inline]
    pub(crate) fn reconfigure_for_bounce_toggle(&mut self) -> bool {
        if self.vm.set_offline_bounce(self.offline_bounce).is_err() {
            return false;
        }
        let target_tier = self.effective_tier();
        if self.vm.slab().lite.tier != target_tier && self.vm.switch_tier(target_tier).is_err() {
            return false;
        }
        let zoh = self.vm.slab().cold().zoh;
        let pdc = self.vm.get_latency_samples();
        self.patchbay.reconfigure_sample_rate(zoh.f_s_vm, pdc);
        self.sync_immediate_control_state();
        true
    }

    /// Renders a complete stereo buffer in isolated `RenderMode::Master` mode, stripping the
    /// active core-oversampler PDC lead-in while preserving all live [`SonaVm`],
    /// [`HostShellPatchbay`], tempo, and preview state on `self` (`0` runtime heap allocations).
    pub fn render_offline_bounce(
        &mut self,
        left_in: &[f32],
        right_in: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) {
        let bounce_tier = if self.preview_mode {
            Tier::Lite
        } else if self.maximize_tier_on_bounce {
            self.max_available_tier.min(self.max_supported_tier)
        } else {
            self.tier
                .min(self.max_available_tier)
                .min(self.max_supported_tier)
        };

        let _ = self.bounce_vm.set_offline_bounce(true);
        let target_sr = self.tempo_state.sample_rate_hz as f32;
        if (self.bounce_vm.slab().cold().zoh.host_rate_hz - target_sr).abs() > 0.5 {
            let _ = self.bounce_vm.retime_sample_rate(target_sr);
        }
        let _ = self.bounce_vm.switch_tier(bounce_tier);
        self.bounce_vm.reset();

        // Copy live physical control positions into isolated bounce VM (`0` mutation on live VM).
        if let (Some(live_bus), Some(bounce_bus)) = (
            self.vm.slab().cold().ctrl_bus.as_ref(),
            self.bounce_vm.slab_mut().cold_mut().ctrl_bus.as_mut(),
        ) {
            let n = live_bus
                .num_controls
                .min(bounce_bus.num_controls)
                .min(live_bus.backing.raw_values.len())
                .min(bounce_bus.backing.raw_values.len());
            bounce_bus.backing.raw_values[..n].copy_from_slice(&live_bus.backing.raw_values[..n]);
            bounce_bus.is_dirty = true;
        }
        latch_immediate_at_init_or_reset(self.bounce_vm.slab_mut());

        let n = left_in
            .len()
            .min(right_in.len())
            .min(left_out.len())
            .min(right_out.len());
        let pdc = self
            .bounce_vm
            .get_latency_samples()
            .min(MAX_BOUNCE_PDC_SCRATCH);
        let mut sink_l = [0.0_f32; MAX_BOUNCE_PDC_SCRATCH];
        let mut sink_r = [0.0_f32; MAX_BOUNCE_PDC_SCRATCH];
        let zeros = [0.0_f32; MAX_BOUNCE_PDC_SCRATCH];

        let mut bounce_preview_guard = self.preview_guard.clone();
        if self.preview_mode {
            bounce_preview_guard.reset();
        }
        let mut dummy_sat = 0_u32;
        let mut dummy_drive = 0.0_f32;
        let mut params = StereoShellParams {
            bypassed: self.bypassed,
            trails_enabled: self.trails_enabled,
            single_input: self.single_input,
            stereo_width: self.patchbay.ms_width,
            mix_dry_gain: self.mix_dry_gain,
            mix_wet_gain: self.mix_wet_gain,
            wet_polarity_inverted: self.json_wet_polarity_inverted(),
            preview_mode: self.preview_mode,
            preview_guard: if self.preview_mode {
                Some(&mut bounce_preview_guard)
            } else {
                None
            },
            saturation_flags: &mut dummy_sat,
            last_block_max_drive: &mut dummy_drive,
        };

        if pdc == 0 {
            process_stereo_vm_block(
                &mut self.bounce_vm,
                &left_in[..n],
                &right_in[..n],
                &mut left_out[..n],
                &mut right_out[..n],
                &mut params,
            );
        } else if n <= pdc {
            process_stereo_vm_block(
                &mut self.bounce_vm,
                &left_in[..n],
                &right_in[..n],
                &mut sink_l[..n],
                &mut sink_r[..n],
                &mut params,
            );
            let rem = pdc - n;
            if rem > 0 {
                process_stereo_vm_block(
                    &mut self.bounce_vm,
                    &zeros[..rem],
                    &zeros[..rem],
                    &mut sink_l[..rem],
                    &mut sink_r[..rem],
                    &mut params,
                );
            }
            process_stereo_vm_block(
                &mut self.bounce_vm,
                &zeros[..n],
                &zeros[..n],
                &mut left_out[..n],
                &mut right_out[..n],
                &mut params,
            );
        } else {
            process_stereo_vm_block(
                &mut self.bounce_vm,
                &left_in[..pdc],
                &right_in[..pdc],
                &mut sink_l[..pdc],
                &mut sink_r[..pdc],
                &mut params,
            );
            let body_len = n - pdc;
            process_stereo_vm_block(
                &mut self.bounce_vm,
                &left_in[pdc..n],
                &right_in[pdc..n],
                &mut left_out[..body_len],
                &mut right_out[..body_len],
                &mut params,
            );
            process_stereo_vm_block(
                &mut self.bounce_vm,
                &zeros[..pdc],
                &zeros[..pdc],
                &mut left_out[body_len..n],
                &mut right_out[body_len..n],
                &mut params,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::DnamJsonHeader;
    use crate::test_support::build_test_dnam_container;
    use dnam_vm::math::ScalarBackend;

    #[test]
    fn test_render_offline_bounce_preserves_live_state_and_toggles_bounce_cleanly() {
        let mut header = DnamJsonHeader::default_reference();
        let container = build_test_dnam_container(&mut header, Tier::Ultra, true);

        let mut engine =
            DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Lite, 48_000).unwrap();
        let mut ref_engine =
            DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Lite, 48_000).unwrap();

        let in_l = [0.2_f32; 32];
        let in_r = [-0.15_f32; 32];
        let (mut out_l1, mut out_r1) = ([0.0_f32; 32], [0.0_f32; 32]);
        let (mut ref_l1, mut ref_r1) = ([0.0_f32; 32], [0.0_f32; 32]);
        engine.process_block(&in_l, &in_r, &mut out_l1, &mut out_r1);
        ref_engine.process_block(&in_l, &in_r, &mut ref_l1, &mut ref_r1);

        let tick_before = engine.vm.slab().lite.sample_tick;
        let (mut b_l, mut b_r) = ([0.0_f32; 64], [0.0_f32; 64]);
        let in_l64 = [0.2_f32; 64];
        let in_r64 = [-0.15_f32; 64];
        engine.render_offline_bounce(&in_l64, &in_r64, &mut b_l, &mut b_r);
        assert_eq!(engine.vm.slab().lite.sample_tick, tick_before);
        assert!(!engine.offline_bounce);
        assert_eq!(engine.zoh().render_mode, dnam_vm::RenderMode::Live);
        assert_eq!(engine.latency_samples(), 20);
        assert!(b_l.iter().all(|v| v.is_finite()) && b_r.iter().all(|v| v.is_finite()));

        let (mut out_l2, mut out_r2) = ([0.0_f32; 32], [0.0_f32; 32]);
        let (mut ref_l2, mut ref_r2) = ([0.0_f32; 32], [0.0_f32; 32]);
        engine.process_block(&in_l, &in_r, &mut out_l2, &mut out_r2);
        ref_engine.process_block(&in_l, &in_r, &mut ref_l2, &mut ref_r2);
        for i in 0..32 {
            assert_eq!(out_l2[i].to_bits(), ref_l2[i].to_bits());
            assert_eq!(out_r2[i].to_bits(), ref_r2[i].to_bits());
        }

        engine.set_offline_bounce(true);
        assert_eq!(engine.zoh().render_mode, dnam_vm::RenderMode::Master);
        assert_eq!(engine.latency_samples(), 38);
        engine.set_offline_bounce(false);
        assert_eq!(engine.zoh().render_mode, dnam_vm::RenderMode::Live);
        assert_eq!(engine.latency_samples(), 20);
    }

    #[test]
    fn test_render_offline_bounce_four_polarity_truth_table() {
        use crate::test_support::build_spatial_test_dnam_container_with_dnbn_polarity;

        let render_case = |dnbn_inv: bool, json_inv: bool| {
            let mut hdr = DnamJsonHeader::default_reference();
            hdr.io_config.capabilities.wet_polarity_inverted = json_inv;
            let bytes = build_spatial_test_dnam_container_with_dnbn_polarity(
                &mut hdr,
                Tier::Lite,
                dnbn_inv,
            );
            let mut eng =
                DnamEngine::<ScalarBackend>::from_bytes(&bytes, Tier::Lite, 48_000).unwrap();
            let in_l = [0.35_f32; 32];
            let in_r = [-0.2_f32; 32];
            let (mut out_l, mut out_r) = ([0.0_f32; 32], [0.0_f32; 32]);
            eng.render_offline_bounce(&in_l, &in_r, &mut out_l, &mut out_r);
            (out_l, out_r)
        };

        let (l_ff, r_ff) = render_case(false, false);
        let (l_tf, r_tf) = render_case(true, false);
        let (l_ft, r_ft) = render_case(false, true);
        let (l_tt, r_tt) = render_case(true, true);
        assert!(l_ff.iter().any(|&v| v.abs() > 1.0e-4));
        for i in 0..32 {
            assert!((l_tf[i] + l_ff[i]).abs() < 1.0e-5);
            assert!((l_ft[i] + l_ff[i]).abs() < 1.0e-5);
            assert!((l_tt[i] + l_ff[i]).abs() < 1.0e-5);
            assert!((r_tf[i] + r_ff[i]).abs() < 1.0e-5);
            assert!((r_ft[i] + r_ff[i]).abs() < 1.0e-5);
            assert!((r_tt[i] + r_ff[i]).abs() < 1.0e-5);
        }
    }

    #[test]
    fn test_render_offline_bounce_384k_pdc_zero_and_192k_master_mode() {
        use crate::host::DnamHostHandle;
        use crate::test_support::build_spatial_test_dnam_container_with_dnbn_polarity;

        let mut header = DnamJsonHeader::default_reference();
        let container =
            build_spatial_test_dnam_container_with_dnbn_polarity(&mut header, Tier::Lite, false);

        for (sr_hz, expected_live_pdc, expected_master_pdc) in [
            (192_000_u32, 20_usize, 32_usize),
            (384_000_u32, 3_usize, 3_usize),
        ] {
            let mut eng =
                DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Lite, sr_hz).unwrap();
            let mut master_ref =
                DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Lite, sr_hz).unwrap();
            assert_eq!(eng.latency_samples(), expected_live_pdc);
            master_ref.set_offline_bounce(true);
            assert_eq!(master_ref.latency_samples(), expected_master_pdc);
            assert_eq!(master_ref.zoh().render_mode, dnam_vm::RenderMode::Master);

            let in_l: alloc::vec::Vec<f32> = (0..128)
                .map(|i| {
                    0.4 * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / (sr_hz as f32))
                        .sin()
                })
                .collect();
            let in_r: alloc::vec::Vec<f32> = (0..128)
                .map(|i| {
                    -0.3 * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / (sr_hz as f32))
                        .cos()
                })
                .collect();
            let (mut b_l, mut b_r) = (alloc::vec![0.0_f32; 128], alloc::vec![0.0_f32; 128]);
            let (mut r_l, mut r_r) = (alloc::vec![0.0_f32; 128], alloc::vec![0.0_f32; 128]);
            eng.render_offline_bounce(&in_l, &in_r, &mut b_l, &mut b_r);
            master_ref.process_block(&in_l, &in_r, &mut r_l, &mut r_r);
            assert!(b_l.iter().any(|&v| v.abs() > 1.0e-5));
            let pdc = expected_master_pdc;
            for i in 0..(128 - pdc) {
                assert_eq!(b_l[i].to_bits(), r_l[i + pdc].to_bits());
                assert_eq!(b_r[i].to_bits(), r_r[i + pdc].to_bits());
            }
            assert_eq!(eng.latency_samples(), expected_live_pdc);
        }

        let host_384k = DnamHostHandle::from_bytes_owned(&container, Tier::Lite, 384_000).unwrap();
        assert_eq!(host_384k.latency_samples(), 3);
        let in_l = [0.25_f32; 64];
        let in_r = [-0.15_f32; 64];
        let (mut hl, mut hr) = ([0.0_f32; 64], [0.0_f32; 64]);
        host_384k.render_offline_bounce(&in_l, &in_r, &mut hl, &mut hr);
        assert!(hl.iter().any(|&v| v.abs() > 1.0e-5) && hr.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_render_offline_bounce_first_call_tier_downgrade_zero_ulp_vs_master_vm() {
        use crate::container::build_dnam_container_from_dnam_bin;
        use crate::extract_dnam_bin;
        use dnam_kernels::f32_to_fp16;
        use dnam_vm::SonaVm;
        use dnam_vm::bin::{
            Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT,
            DnamBinBuildInput, DnamBinView, encode_dnam_bin,
        };
        use zerocopy::byteorder::little_endian::{F32, U16};

        let mut hdr = DnamJsonHeader::default_reference();
        hdr.io_config.tail_time_ms = 120.0;
        hdr.io_config.capabilities.default_blend = 1.0;
        hdr.io_config.leveling.auto_unity_enabled = false;
        hdr.linear_readout.ro_pole_48k = 0.99;

        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.8), F32::new(0.7)];
        a0.strip_0.w_in_mid_fp16 = [0.6, 0.3, 0.1, 0.05].map(|v| U16::new(f32_to_fp16(v)));
        a0.strip_0.w_in_side_fp16 = [0.25, -0.15, 0.05, -0.05].map(|v| U16::new(f32_to_fp16(v)));
        a0.strip_0.stages_l[0].c_lp_fp16 = [U16::new(f32_to_fp16(0.4)); 4];
        a0.strip_0.stages_l[0].c_u_fp16 = [U16::new(f32_to_fp16(0.8)); 4];
        a0.strip_0.stages_d[0].tau_atk_inv_hz = [F32::new(120.0); 4];
        a0.strip_0.stages_d[0].tau_rel_inv_hz = [F32::new(20.0); 4];
        a0.strip_0.stages_d[0].beta_rect_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        a0.strip_0.stages_s[0].drive_fp16 = [U16::new(f32_to_fp16(1.2)); 4];
        a0.strip_0.stages_s[0].lin_mix_fp16 = [U16::new(f32_to_fp16(0.3)); 4];
        a0.strip_0.w_ro_lr_f32[0][0] = F32::new(0.4);
        a0.strip_0.w_ro_lr_f32[0][1] = F32::new(0.3);
        a0.reflections_lite.delay_samples_48k[0] = F32::new(2.0);
        a0.reflections_lite.damp_log2_fc_hz[0] = F32::new(12.5);
        a0.reflections_lite.gain_l_f32[0] = F32::new(0.25);
        a0.reflections_lite.gain_r_f32[0] = F32::new(0.20);
        a0.transport_lite.delay_samples = [42.5, 48.0, 56.0, 64.0].map(F32::new);
        a0.transport_lite.g_loop = F32::new(0.55);
        a0.transport_lite.input_gains_fp16 =
            [0.5, 0.35, -0.25, 0.3].map(|v| U16::new(f32_to_fp16(v)));
        a0.transport_lite.wet_tap_l_fp16 =
            [0.4, -0.25, 0.3, 0.15].map(|v| U16::new(f32_to_fp16(v)));
        a0.transport_lite.wet_tap_r_fp16 =
            [-0.25, 0.45, 0.15, 0.3].map(|v| U16::new(f32_to_fp16(v)));

        let mut a1 = Arena1FullDeltaWire::default_v5();
        a1.strip_1.stages_l[0].log2_fc_hz = [F32::new(9.2); 4];
        let mut a2 = Arena2ProDeltaWire::default_v5();
        a2.strips_pro[0].stages_l[0].log2_fc_hz = [F32::new(9.5); 4];
        let mut a3 = Arena3UltraDeltaWire::default_v5();
        a3.strips_ultra[0].stages_l[0].log2_fc_hz = [F32::new(8.8); 4];

        let dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: hdr.transport.dc_blocker_pole,
            tail_time_ms: hdr.io_config.tail_time_ms,
            switch_xfade_samples: hdr.transport.switch_xfade_samples,
            content_hash_prefix: [0; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();
        let dnam_bytes = build_dnam_container_from_dnam_bin(&mut hdr, &dbin).unwrap();
        let bin_view = DnamBinView::parse(extract_dnam_bin(&dnam_bytes).unwrap()).unwrap();

        for (sr_hz, expected_pdc) in [(44_100_u32, 38_usize), (384_000_u32, 3_usize)] {
            let mut eng =
                DnamEngine::<ScalarBackend>::from_bytes(&dnam_bytes, Tier::Lite, sr_hz).unwrap();
            assert_eq!(eng.max_available_tier(), Tier::Ultra);
            eng.set_maximize_tier_on_bounce(false);

            let n = 128_usize;
            let in_l: alloc::vec::Vec<f32> = (0..n)
                .map(|i| {
                    0.45 * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / (sr_hz as f32))
                        .sin()
                })
                .collect();
            let in_r: alloc::vec::Vec<f32> = (0..n)
                .map(|i| {
                    -0.35
                        * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / (sr_hz as f32))
                            .cos()
                })
                .collect();
            let (mut b_l, mut b_r) = (alloc::vec![0.0_f32; n], alloc::vec![0.0_f32; n]);
            eng.render_offline_bounce(&in_l, &in_r, &mut b_l, &mut b_r);
            assert!(b_l[..48].iter().any(|&v| v.abs() > 1.0e-4));

            let mut ref_vm =
                SonaVm::<ScalarBackend>::from_view_owned(&bin_view, Tier::Lite, sr_hz as f32, true)
                    .unwrap();
            let pdc = ref_vm.get_latency_samples();
            assert_eq!(pdc, expected_pdc);
            let mut pad_in_l = in_l.clone();
            let mut pad_in_r = in_r.clone();
            pad_in_l.resize(n + pdc, 0.0);
            pad_in_r.resize(n + pdc, 0.0);
            let (mut vm_l, mut vm_r) =
                (alloc::vec![0.0_f32; n + pdc], alloc::vec![0.0_f32; n + pdc]);
            ref_vm
                .process_block(&pad_in_l, &pad_in_r, &mut vm_l, &mut vm_r)
                .unwrap();

            let mut max_diff = 0.0_f32;
            for i in 0..n {
                max_diff = max_diff
                    .max((b_l[i] - vm_l[i + pdc]).abs())
                    .max((b_r[i] - vm_r[i + pdc]).abs());
                assert_eq!(
                    b_l[i].to_bits(),
                    vm_l[i + pdc].to_bits(),
                    "sr={sr_hz} sample {i} L mismatch: bounce={} vm={}",
                    b_l[i],
                    vm_l[i + pdc]
                );
                assert_eq!(
                    b_r[i].to_bits(),
                    vm_r[i + pdc].to_bits(),
                    "sr={sr_hz} sample {i} R mismatch: bounce={} vm={}",
                    b_r[i],
                    vm_r[i + pdc]
                );
            }
            assert_eq!(max_diff, 0.0);
        }
    }

    #[test]
    fn test_render_offline_bounce_zero_ulp_streaming_parity_44k_to_384k() {
        use crate::test_support::build_spatial_test_dnam_container;

        let mut header = DnamJsonHeader::default_reference();
        let container = build_spatial_test_dnam_container(&mut header, Tier::Full);

        for &(sr_hz, expected_live_pdc, expected_master_pdc) in &[
            (44_100_u32, 20_usize, 38_usize),
            (48_000, 20, 38),
            (88_200, 20, 38),
            (96_000, 20, 38),
            (176_400, 20, 32),
            (192_000, 20, 32),
            (352_800, 3, 3),
            (384_000, 3, 3),
        ] {
            let mut eng_bounce =
                DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Full, sr_hz).unwrap();
            let mut eng_stream =
                DnamEngine::<ScalarBackend>::from_bytes(&container, Tier::Full, sr_hz).unwrap();
            assert_eq!(eng_bounce.latency_samples(), expected_live_pdc);
            eng_stream.set_offline_bounce(true);
            assert_eq!(eng_stream.latency_samples(), expected_master_pdc);

            let n = 128_usize;
            let in_l: alloc::vec::Vec<f32> =
                (0..n).map(|i| 0.35 * ((i as f32) * 0.17).sin()).collect();
            let in_r: alloc::vec::Vec<f32> = (0..n)
                .map(|i| -0.25 * ((i as f32) * 0.13 + 0.4).cos())
                .collect();
            let (mut b_l, mut b_r) = (alloc::vec![0.0_f32; n], alloc::vec![0.0_f32; n]);
            eng_bounce.render_offline_bounce(&in_l, &in_r, &mut b_l, &mut b_r);

            let mut pad_l = in_l.clone();
            let mut pad_r = in_r.clone();
            pad_l.resize(n + expected_master_pdc, 0.0);
            pad_r.resize(n + expected_master_pdc, 0.0);
            let (mut s_l, mut s_r) = (
                alloc::vec![0.0_f32; n + expected_master_pdc],
                alloc::vec![0.0_f32; n + expected_master_pdc],
            );
            eng_stream.process_block(&pad_l, &pad_r, &mut s_l, &mut s_r);

            assert!(b_l.iter().any(|&v| v.abs() > 1.0e-4));
            for i in 0..n {
                assert_eq!(
                    b_l[i].to_bits(),
                    s_l[i + expected_master_pdc].to_bits(),
                    "0-ULP streaming-to-bounce mismatch L @ sr={sr_hz} i={i}"
                );
                assert_eq!(
                    b_r[i].to_bits(),
                    s_r[i + expected_master_pdc].to_bits(),
                    "0-ULP streaming-to-bounce mismatch R @ sr={sr_hz} i={i}"
                );
            }
        }
    }
}
