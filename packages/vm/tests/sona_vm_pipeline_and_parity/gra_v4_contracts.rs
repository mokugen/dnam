//! End-to-end `ControlBus v4 (GRA)`, dual-envelope (`"GRA\0"` / `"GRA0"`), `4`-frame micro-ramp,
//! `K_ctrl(44.1k) = 16`, `slot 31 L/R`, `g_edge[0..6]`, `op_t_q[0..16]`, `TSYN` `Q64`/`Q32` phase lock,
//! `subdivision_override`, and `REQ-5.6` stripped-Lite contracts (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_vm::bin::{
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT,
    DnamBinBuildInput, TempoSyncEntryWire, encode_dnam_bin_into,
};
use dnam_vm::control::bus::load::wire_gra::{
    GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD, GRA_INLINE_MAGIC, GraInlineScalarsWire, decode_gra_weights,
    encode_inline_gra0_lite, encode_overflow_gra_stream_into, encode_profile_block_into,
    encoded_profile_block_len, validate_inline_gra0, validate_overflow_gra_stream,
};
use dnam_vm::control::{
    ControlClampDescriptor, GraBaseWeights, GraTierProfile, GraUltraWeights, TransportJumpPolicy,
    control_stride_for_rate, micro_ramp_alpha_chunk,
};
use dnam_vm::math::f32_to_fp16;
use dnam_vm::types::VmError;
use dnam_vm::{DefaultMathBackend, SonaVm, Tier, strip_dnam_bin_to_tier};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromZeros, IntoBytes};

use super::helpers::{make_core_quad, make_transport_quad, stereo_test_signal};

fn build_gra_fixture_bin(include_ultra: bool, with_tsyn: bool) -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.crossbar.cell_desc.tier_flags = U16::new(if include_ultra { 0x000F } else { 0x0001 });
    a0.core_quads[0] = make_core_quad(0);
    a0.conv_fir_lite.fir_l[0] = F32::new(0.6);
    a0.conv_fir_lite.fir_r[0] = F32::new(0.6);
    a0.transport_lite = make_transport_quad(0);
    a0.linear_readout_lite.direct_s2_u_gain = [F32::new(0.5), F32::new(0.5)];
    a0.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(1.0));
    a0.control_bus_lite.lfo_dphi_train = [F32::new(0.0), F32::new(0.0)];

    let mut base_gra = GraBaseWeights::zeros(GraTierProfile::Lite);
    base_gra.active = true;
    base_gra.xi_dim = 2;
    base_gra.trust_radius = 2.0;
    base_gra.anchor_margin = 1.0;
    base_gra.w_in[0][0] = 0.8;
    base_gra.w_in[1][1] = 0.6;
    base_gra.w_g[0][0] = 0.5;
    base_gra.w_v[0][0] = 0.5;
    base_gra.w_o[0][0] = 0.35;
    base_gra.w_num[1][0] = 1.4;
    base_gra.v_proto[1][0] = 0.75; // svf_g_oct
    base_gra.v_proto[1][10] = -0.5; // unramped kautz_oct
    base_gra.v_proto[1][11] = 0.4; // unramped kautz_damp
    base_gra.v_proto[1][14] = 0.6; // unramped psi
    base_gra.v_proto[1][31] = 1.0; // slot 31 L (+1 oct = 2x)
    base_gra.v_proto[1][32] = -1.0; // slot 31 R (-1 oct = 0.5x)
    base_gra.v_proto[1][dnam_vm::control::gra::GRA_OFF_G_STRIP] = 0.5; // g_strip[0] (+0.5 -> 1.5)
    base_gra.v_proto[1][dnam_vm::control::gra::GRA_OFF_OP_T_Q] = -0.4; // op_t_q[0] (quad 0 delay oct)
    base_gra.v_proto[1][dnam_vm::control::gra::GRA_OFF_OP_T_Q + 1] = 0.2; // op_t_q[1] (quad 0 g_loop delta)
    base_gra.enforce_anchor_invariant();

    let mut ultra_gra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    ultra_gra.active = include_ultra;
    ultra_gra.xi_dim = 2;
    ultra_gra.trust_radius = 2.0;
    ultra_gra.anchor_margin = 1.0;
    ultra_gra.w_in[0][0] = 0.8;
    ultra_gra.w_num[1][0] = 1.6;
    ultra_gra.v_proto[1][31] = 1.5;
    ultra_gra.v_proto[1][32] = -1.5;
    ultra_gra.enforce_anchor_invariant();

    let mut stream = [0_u8; 16_384];
    let stream_len = encode_overflow_gra_stream_into(
        Some(&base_gra),
        if include_ultra {
            Some(&ultra_gra)
        } else {
            None
        },
        &mut stream,
    )
    .unwrap();

    let desc0 = ControlClampDescriptor::range(100.0, 1000.0, 550.0, 1, [0.0; 3]).to_wire();
    let controls = [desc0];
    let mut tsyn_row = TempoSyncEntryWire::new_zeroed();
    tsyn_row.ctrl_idx = U16::new(0);
    tsyn_row.mode = 0; // PeriodMs
    tsyn_row.flags = U32::new(1);
    tsyn_row.declared_min = F32::new(100.0);
    tsyn_row.declared_max = F32::new(1000.0);
    tsyn_row.div_ratio = F32::new(1.0);
    tsyn_row.bpm_factor = F32::new(1.0);
    tsyn_row.lobatto_anchors = [F32::new(100.0), F32::new(550.0), F32::new(1000.0)];
    let tsyn = if with_tsyn { &[tsyn_row][..] } else { &[] };

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    a1.core_quads[0] = make_core_quad(4);
    a2.core_quads[0] = make_core_quad(6);
    a3.core_quads[0] = make_core_quad(8);

    let input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 4_096,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        ro_pole_48k: 0.99,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &controls,
        cp1_overflow: &stream[..stream_len],
        tsyn,
        cext: None,
        arena0: &a0,
        arena1: if include_ultra { Some(&a1) } else { None },
        arena2: if include_ultra { Some(&a2) } else { None },
        arena3: if include_ultra { Some(&a3) } else { None },
    };
    let mut buf = vec![0_u8; 65_536];
    let len = encode_dnam_bin_into(&input, &mut buf).unwrap();
    buf.truncate(len);
    buf
}

#[test]
fn test_gra_overflow_and_req56_stripped_lite_zero_ulp_equivalence() {
    let full_bin = build_gra_fixture_bin(true, true);
    let stripped_lite = strip_dnam_bin_to_tier(&full_bin, Tier::Lite).unwrap();
    assert!(stripped_lite.len() < full_bin.len());

    let mut vm_full =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&full_bin, Tier::Lite, 44_100.0).unwrap();
    let mut vm_strip =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(stripped_lite, Tier::Lite, 44_100.0)
            .unwrap();

    assert_eq!(control_stride_for_rate(44_100.0), 16);
    assert_eq!(micro_ramp_alpha_chunk(16), 0.25);

    vm_full.set_control_physical(0, 1000.0).unwrap();
    vm_strip.set_control_physical(0, 1000.0).unwrap();

    let (in_l, in_r) = stereo_test_signal(64, 7);
    let (mut out_fl, mut out_fr) = ([0.0_f32; 64], [0.0_f32; 64]);
    let (mut out_sl, mut out_sr) = ([0.0_f32; 64], [0.0_f32; 64]);
    vm_full
        .process_block(&in_l, &in_r, &mut out_fl, &mut out_fr)
        .unwrap();
    vm_strip
        .process_block(&in_l, &in_r, &mut out_sl, &mut out_sr)
        .unwrap();

    for i in 0..64 {
        assert_eq!(out_fl[i].to_bits(), out_sl[i].to_bits(), "REQ-5.6 L@{i}");
        assert_eq!(out_fr[i].to_bits(), out_sr[i].to_bits(), "REQ-5.6 R@{i}");
    }
    // Active slot 31 L/R differential stereo AM scaling (`L > R`) + g_edge + op_t_q latched!
    let lr = vm_strip.slab().cold().latched_slot31_lr;
    assert!(lr[0] > 1.0 && lr[1] < 1.0, "slot31_lr={lr:?}");
    assert!(vm_strip.slab().cold().g_edge_eff[0] > 1.0);
    assert!(vm_strip.slab().cold().latched_op_t_q[0] < 0.0);
}

#[test]
fn test_gra_chunk_split_zero_ulp_parity_44k1_and_inline_gra0() {
    let bin = build_gra_fixture_bin(false, false);
    let (in_l, in_r) = stereo_test_signal(96, 13);

    let run_with_sched = |sched: &[usize]| -> (Vec<f32>, Vec<f32>) {
        let mut vm =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 44_100.0).unwrap();
        vm.set_control_physical(0, 950.0).unwrap();
        let mut out_l = vec![0.0_f32; 96];
        let mut out_r = vec![0.0_f32; 96];
        let mut idx = 0_usize;
        let mut si = 0_usize;
        while idx < 96 {
            let chunk = sched[si % sched.len()].min(96 - idx);
            si += 1;
            if chunk == 1 {
                let (yl, yr) = vm.step_frame(in_l[idx], in_r[idx]).unwrap();
                out_l[idx] = yl;
                out_r[idx] = yr;
            } else {
                vm.process_block(
                    &in_l[idx..idx + chunk],
                    &in_r[idx..idx + chunk],
                    &mut out_l[idx..idx + chunk],
                    &mut out_r[idx..idx + chunk],
                )
                .unwrap();
            }
            idx += chunk;
        }
        (out_l, out_r)
    };

    let (ref_l, ref_r) = run_with_sched(&[1]);
    for sched in &[&[4][..], &[7][..], &[16][..], &[3, 5, 11, 13][..]] {
        let (gl, gr) = run_with_sched(sched);
        for i in 0..96 {
            assert_eq!(gl[i].to_bits(), ref_l[i].to_bits(), "sched={sched:?} L@{i}");
            assert_eq!(gr[i].to_bits(), ref_r[i].to_bits(), "sched={sched:?} R@{i}");
        }
    }

    // Inline `"GRA0"` self-contained Lite loading (`reserved_gra_scalars[16] + gra_lite[768]`).
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let mut gra0 = GraBaseWeights::zeros(GraTierProfile::Lite);
    gra0.active = true;
    gra0.xi_dim = 1;
    gra0.w_in[0][0] = 0.8;
    gra0.w_num[1][0] = 1.0;
    gra0.v_proto[1][31] = 0.5;
    gra0.v_proto[1][32] = -0.5;
    gra0.enforce_anchor_invariant();
    let _ = encode_inline_gra0_lite(&gra0, 67, false, &mut a0.control_bus_lite).unwrap();

    let desc0 = ControlClampDescriptor::range(-1.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();
    let ctrls = [desc0];
    let in_inline = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 4_096,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        ro_pole_48k: 0.99,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &ctrls,
        cp1_overflow: &[],
        tsyn: &[],
        cext: None,
        arena0: &a0,
        arena1: None,
        arena2: None,
        arena3: None,
    };
    let mut inline_buf = vec![0_u8; 16_384];
    let inline_len = encode_dnam_bin_into(&in_inline, &mut inline_buf).unwrap();
    let mut vm_inline = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        &inline_buf[..inline_len],
        Tier::Lite,
        48_000.0,
    )
    .unwrap();
    vm_inline.set_control_physical(0, 1.0).unwrap();
    let _ = vm_inline.step_frame(0.0, 0.0).unwrap();
    let s31 = vm_inline.slab().cold().latched_slot31_lr;
    assert!(s31[0] > 1.0 && s31[1] < 1.0, "inline GRA0 slot31={s31:?}");
}

#[test]
fn test_tsyn_q64_q32_phase_lock_and_subdivision_override_end_to_end() {
    let bin = build_gra_fixture_bin(false, true);
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();

    // Quarter note (`subdiv 4` = 1:1) vs Eighth note (`subdiv 7` = 1:2 -> half period).
    let n_q = vm.apply_tempo_bpm_with_subdiv(120.0, Some(4));
    assert_eq!(n_q, 1);
    let ctrl_q = vm
        .slab()
        .cold()
        .ctrl_bus
        .as_ref()
        .unwrap()
        .backing
        .raw_values[0];
    assert!((ctrl_q - 500.0).abs() < 1.0e-2, "quarter@120bpm={ctrl_q}");

    let n_8 = vm.apply_tempo_bpm_with_subdiv(120.0, Some(7));
    assert_eq!(n_8, 1);
    let ctrl_8 = vm
        .slab()
        .cold()
        .ctrl_bus
        .as_ref()
        .unwrap()
        .backing
        .raw_values[0];
    assert!((ctrl_8 - 250.0).abs() < 1.0e-2, "eighth@120bpm={ctrl_8}");

    // Q64/Q32 phase lock at beat 0.25 (quarter note -> exact 0x4000_0000 = 90 deg).
    let locked_imm = vm.sync_transport_beat_phase(
        0.25,
        120.0,
        Some(4),
        0,
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(locked_imm, 0x4000_0000);

    // Eighth note at beat 0.25 -> 0.5 cycles (`0x8000_0000`).
    let locked_8 = vm.sync_transport_beat_phase(
        0.25,
        120.0,
        Some(7),
        0,
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(locked_8, 0x8000_0000);

    // SmoothRelock moves boundedly toward target without instant jump.
    let locked_smooth =
        vm.sync_transport_beat_phase(0.0, 120.0, Some(4), 0, TransportJumpPolicy::SmoothRelock);
    assert_ne!(locked_smooth, 0x8000_0000);
}

#[test]
fn test_post_idle_unaligned_sample_tick_microramp_latches_and_matches_zero_ulp() {
    let bin = build_gra_fixture_bin(false, false);
    let k_ctrl = control_stride_for_rate(48_000.0) as usize;
    assert_eq!(k_ctrl, 16);
    let active_frames = k_ctrl + 4;

    for offline in [false, true] {
        for idle_frames in [1_usize, 2, 3, 17] {
            let total_frames = idle_frames + active_frames;
            let (in_l, in_r) = stereo_test_signal(total_frames, 31 + idle_frames as u32);

            // Reference: single-frame `step_frame`.
            let mut vm_step =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0)
                    .unwrap();
            if offline {
                vm_step.set_offline_bounce(true).unwrap();
            }
            let (mut step_l, mut step_r) =
                (vec![0.0_f32; total_frames], vec![0.0_f32; total_frames]);
            for i in 0..idle_frames {
                let (yl, yr) = vm_step.step_frame(in_l[i], in_r[i]).unwrap();
                step_l[i] = yl;
                step_r[i] = yr;
            }
            assert!(
                !vm_step
                    .slab()
                    .cold()
                    .ctrl_bus
                    .as_ref()
                    .unwrap()
                    .should_tick()
            );
            vm_step.set_control_physical(0, 1000.0).unwrap();
            for i in idle_frames..total_frames {
                let (yl, yr) = vm_step.step_frame(in_l[i], in_r[i]).unwrap();
                step_l[i] = yl;
                step_r[i] = yr;
            }

            let bus_step = vm_step.slab().cold().ctrl_bus.as_ref().unwrap();
            assert!(!bus_step.should_tick(), "idle={idle_frames}");
            assert!(!vm_step.slab().cold().ctrl_latch_pending);
            for slot in 0..32 {
                assert!(
                    (vm_step.slab().cold().latched_stage_params[slot]
                        - bus_step.current_stage_params[slot])
                        .abs()
                        < 1.0e-6,
                    "offline={offline} idle={idle_frames} slot={slot} latched={} target={}",
                    vm_step.slab().cold().latched_stage_params[slot],
                    bus_step.current_stage_params[slot]
                );
            }
            assert!(
                vm_step.slab().cold().latched_stage_params[0] > 0.05,
                "expected non-zero SVF target after post-idle latch"
            );

            // Compare `process_block(4)` and `process_block(17)` schedules against `step_frame`.
            for blk_sz in [4_usize, 17] {
                let mut vm_blk =
                    SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0)
                        .unwrap();
                if offline {
                    vm_blk.set_offline_bounce(true).unwrap();
                }
                let mut blk_l = vec![0.0_f32; total_frames];
                let mut blk_r = vec![0.0_f32; total_frames];
                vm_blk
                    .process_block(
                        &in_l[..idle_frames],
                        &in_r[..idle_frames],
                        &mut blk_l[..idle_frames],
                        &mut blk_r[..idle_frames],
                    )
                    .unwrap();
                vm_blk.set_control_physical(0, 1000.0).unwrap();

                let mut cursor = idle_frames;
                while cursor < total_frames {
                    let n = blk_sz.min(total_frames - cursor);
                    vm_blk
                        .process_block(
                            &in_l[cursor..cursor + n],
                            &in_r[cursor..cursor + n],
                            &mut blk_l[cursor..cursor + n],
                            &mut blk_r[cursor..cursor + n],
                        )
                        .unwrap();
                    cursor += n;
                }

                for i in 0..total_frames {
                    assert_eq!(
                        blk_l[i].to_bits(),
                        step_l[i].to_bits(),
                        "offline={offline} idle={idle_frames} blk={blk_sz} L@{i}"
                    );
                    assert_eq!(
                        blk_r[i].to_bits(),
                        step_r[i].to_bits(),
                        "offline={offline} idle={idle_frames} blk={blk_sz} R@{i}"
                    );
                }
                let bus_blk = vm_blk.slab().cold().ctrl_bus.as_ref().unwrap();
                for slot in 0..32 {
                    assert!(
                        (vm_blk.slab().cold().latched_stage_params[slot]
                            - bus_blk.current_stage_params[slot])
                            .abs()
                            < 1.0e-6
                    );
                }
            }
        }
    }
}

#[test]
fn test_inline_gra0_compact_ultra_vs_dense_overflow_and_missing_arena3() {
    let a0 = DnamBinBuildInput::default_arena0_lite().control_bus_lite;
    let mut base = GraBaseWeights::zeros(GraTierProfile::Lite);
    base.active = true;
    base.xi_dim = 1;

    // Compact Ultra (`active_protos == 1`, `<= 2,432 B`) fits inline `gra_ultra_delta`,
    // while `HAS_ULTRA_PAYLOAD` with `a3_cb == None` fails closed.
    let mut ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    ultra.active = true;
    ultra.xi_dim = 1;
    ultra.w_in[0][0] = 0.5;
    let compact_u_len = encoded_profile_block_len(&ultra, 67, false);
    assert!(compact_u_len <= 2_432, "compact_u_len={compact_u_len}");

    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    let written_u = encode_profile_block_into(
        &ultra,
        67,
        false,
        &mut a3.control_bus_ultra_delta.gra_ultra_delta,
    )
    .unwrap();
    assert_eq!(written_u, compact_u_len);

    let mut a0_u_inline = a0;
    let hdr_u = GraInlineScalarsWire {
        magic: GRA_INLINE_MAGIC,
        profile_code: GraTierProfile::Ultra as u8,
        flags: GRA_INLINE_FLAG_HAS_ULTRA_PAYLOAD,
        xi_dim: 1,
        payload_blocks_pad: 0,
        payload_bytes: U16::new(written_u as u16),
        reserved_u16: U16::new(0),
        trust_radius_fp16: U16::new(f32_to_fp16(ultra.trust_radius)),
        anchor_margin_fp16: U16::new(f32_to_fp16(ultra.anchor_margin)),
    };
    hdr_u
        .write_to_prefix(&mut a0_u_inline.reserved_gra_scalars)
        .unwrap();

    assert_eq!(
        validate_inline_gra0(&a0_u_inline, None),
        Err(VmError::InvalidArenaHeader)
    );
    validate_inline_gra0(&a0_u_inline, Some(&a3.control_bus_ultra_delta)).unwrap();

    let mut dec_base = GraBaseWeights::zeros(GraTierProfile::Lite);
    let mut dec_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    let mut has_ultra = false;
    decode_gra_weights(
        &a0_u_inline,
        Some(&a3.control_bus_ultra_delta),
        &[],
        &mut dec_base,
        &mut dec_ultra,
        &mut has_ultra,
    )
    .unwrap();
    assert!(has_ultra && dec_ultra.active && dec_ultra.w_in[0][0] == 0.5);

    // Dense Ultra (`active_protos >= 2`, `>= 2,486 B`) exceeds 2,432 B and uses `"GRA\0"` overflow.
    ultra.v_proto[1][0] = 0.25;
    let dense_u_len = encoded_profile_block_len(&ultra, 67, false);
    assert!(dense_u_len > 2_432, "dense_u_len={dense_u_len}");
    let mut dense_buf = [0_u8; 8_192];
    let ov_len =
        encode_overflow_gra_stream_into(Some(&base), Some(&ultra), &mut dense_buf).unwrap();
    validate_overflow_gra_stream(&dense_buf[..ov_len]).unwrap();
}
