//! End-to-end unified Arena 0 `ControlBus v5.0 (AFARS, 128 unaliased targets + 8-D z_head)` contracts:
//! `4`-frame micro-ramp across `136` floats (`34 x Vec4`), `K_ctrl(44.1k)=16` .. `K_ctrl(384k)=128`,
//! `slot 31 L/R`, `log2_g_strip[0..8]`, `op_t_q[0..16]`, `TSYN` `Q64`/`Q32` phase lock,
//! `subdivision_override`, and `REQ-5.6` stripped-Lite equivalence (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AfarsTargetId, AfarsTargetKind, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, ControlBusAfarsV5Wire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput,
    OpTQuadParam, StripLParam, TempoSyncEntryWire, encode_dnam_bin_into,
};
use dnam_vm::control::{
    ControlClampDescriptor, TransportJumpPolicy, control_stride_for_rate, micro_ramp_alpha_chunk,
};
use dnam_vm::math::f32_to_fp16;
use dnam_vm::{DefaultMathBackend, SonaVm, Tier, strip_dnam_bin_to_tier};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use super::helpers::{make_strip, make_transport_quad, stereo_test_signal};

fn build_afars_fixture_bin(include_ultra: bool, with_tsyn: bool) -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.cell_desc.tier_flags =
        U16::new(if include_ultra { 0x000F } else { 0x0001 });
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.5), F32::new(0.5)];
    a0.strip_0 = make_strip(0);
    a0.transport_lite = make_transport_quad(0);

    // Tier-0 targets (slots 0..7) + Tier-1 target (slot 7: Strip 1 Log2Gain) for REQ-5.6 check!
    let targets: [(AfarsTargetKind, f32); 8] = [
        (
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            0.75,
        ),
        (
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::FbPsi,
            },
            0.60,
        ),
        (AfarsTargetKind::Slot31 { ch: 0 }, 1.0),
        (AfarsTargetKind::Slot31 { ch: 1 }, -1.0),
        (AfarsTargetKind::StripLog2Gain { strip: 0 }, 0.5),
        (
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::DelayOct,
            },
            -0.4,
        ),
        (
            AfarsTargetKind::OpTQuad {
                quad: 0,
                param: OpTQuadParam::GLoop,
            },
            0.2,
        ),
        (AfarsTargetKind::StripLog2Gain { strip: 1 }, -0.75),
    ];
    let n_targets = if include_ultra { 8 } else { 7 };
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE;
    afars.hdr.num_targets = n_targets as u8;
    afars.hdr.tier_target_end = [7, n_targets as u8, n_targets as u8, n_targets as u8];
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = n_targets as u8;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        n_targets as u8,
    )
    .unwrap();
    for (slot, &(kind, w)) in targets.iter().take(n_targets).enumerate() {
        afars.target_ids[slot] = U16::new(AfarsTargetId::encode(kind).unwrap().0);
        afars.terms_1d[slot].target_slot = slot as u8;
        afars.terms_1d[slot].y_knots_fp16 =
            [-w, 0.0, w, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
    }
    a0.control_bus = afars;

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
    a1.strip_1 = make_strip(1);
    a2.strips_pro = [make_strip(2), make_strip(3)];
    a3.strips_ultra = [make_strip(4), make_strip(5), make_strip(6), make_strip(7)];

    let input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 4_096,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &controls,
        tsyn,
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
fn test_gra_unified_arena0_and_req56_stripped_lite_zero_ulp_equivalence() {
    let full_bin = build_afars_fixture_bin(true, true);
    let stripped_lite = strip_dnam_bin_to_tier(&full_bin, Tier::Lite).unwrap();
    assert!(stripped_lite.len() < full_bin.len());

    let mut vm_full =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&full_bin, Tier::Lite, 44_100.0).unwrap();
    let mut vm_strip =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(stripped_lite, Tier::Lite, 44_100.0)
            .unwrap();

    assert_eq!(control_stride_for_rate(44_100.0), 16);
    assert_eq!(micro_ramp_alpha_chunk(16), 0.25);
    assert_eq!(control_stride_for_rate(384_000.0), 128);
    assert_eq!(micro_ramp_alpha_chunk(128), 0.03125);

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
    let lr = vm_strip
        .slab()
        .lite
        .slot31_lr_gain_fp16
        .map(dnam_vm::math::fp16_to_f32);
    assert!(lr[0] > 1.0 && lr[1] < 1.0, "slot31_lr={lr:?}");
    assert!(vm_strip.slab().lite.strip0_params.g_strip > 1.0);
    assert!(vm_strip.slab().cold().latched_target_deltas[5] < 0.0);
}

#[test]
fn test_gra_chunk_split_zero_ulp_parity_44k1_and_unified_arena0_bus() {
    let bin = build_afars_fixture_bin(false, false);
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
}

#[test]
fn test_tsyn_q64_q32_phase_lock_and_subdivision_override_end_to_end() {
    let bin = build_afars_fixture_bin(false, true);
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();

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

    let locked_imm = vm.sync_transport_beat_phase(
        0.25,
        120.0,
        Some(4),
        0,
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(locked_imm, 0x4000_0000);

    let locked_8 = vm.sync_transport_beat_phase(
        0.25,
        120.0,
        Some(7),
        0,
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(locked_8, 0x8000_0000);

    let locked_smooth =
        vm.sync_transport_beat_phase(0.0, 120.0, Some(4), 0, TransportJumpPolicy::SmoothRelock);
    assert_ne!(locked_smooth, 0x8000_0000);
}

#[test]
fn test_post_idle_unaligned_sample_tick_microramp_latches_and_matches_zero_ulp() {
    let bin = build_afars_fixture_bin(false, false);
    let k_ctrl = control_stride_for_rate(48_000.0) as usize;
    assert_eq!(k_ctrl, 16);
    let active_frames = k_ctrl + 4;

    for offline in [false, true] {
        for idle_frames in [1_usize, 2, 3, 17] {
            let total_frames = idle_frames + active_frames;
            let (in_l, in_r) = stereo_test_signal(total_frames, 31 + idle_frames as u32);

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
            let n_act = bus_step.active_target_count();
            for slot in 0..n_act {
                assert!(
                    (vm_step.slab().cold().latched_target_deltas[slot]
                        - bus_step.current_targets()[slot])
                        .abs()
                        < 1.0e-6,
                    "offline={offline} idle={idle_frames} slot={slot}"
                );
            }
            assert!(
                vm_step.slab().cold().latched_target_deltas[0] > 0.05,
                "expected non-zero SVF target after post-idle latch"
            );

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
                for slot in 0..bus_blk.active_target_count() {
                    assert!(
                        (vm_blk.slab().cold().latched_target_deltas[slot]
                            - bus_blk.current_targets()[slot])
                            .abs()
                            < 1.0e-6
                    );
                }
            }
        }
    }
}
