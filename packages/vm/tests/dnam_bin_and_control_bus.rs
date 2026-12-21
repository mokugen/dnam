//! End-to-end integration and `proptest!` verification suite for `dnam-vm` `.dnam-bin` (`"DNBN"`
//! v5.0), zero-mutation `REQ-5.6` stripping, `!alloc` vs `alloc` unified Arena 0 `11,968 B`
//! `ControlBusAfarsV5Wire`, `384 kHz` strides, `"TSYN"`, `SO(8)` / `SO(4)` `z_head` gauge
//! invariance across `y_knots` + `s_knots`, switch micro-ramp, and `0-ULP` `DefaultOrigin` equivalence (`ADR-0030`).

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_FLAG_QUAD_LFO, AFARS_MAX_TARGETS, AFARS_RAMP_ALIGNED_LEN,
    AfarsTargetId, AfarsTargetKind, CONTROL_BUS_AFARS_WIRE_BYTES, ControlBusAfarsV5Wire,
    DNBN_FLAG_STEREO_OUT, OpTQuadParam, SONA_V5_META_AND_POOLED_PQ_BYTES, SONA_V5_STRIP_WIRE_BYTES,
    SonaV5AtomicStripWire, SonaV5MetaAndPooledPQWire, StripLParam, TRANSPORT_FLAG_EXT_F32,
    TransportQuadWire,
};
use dnam_vm::control::bus::laws::{
    eval_crossbar_wet_scale, eval_d0_front_vca_log_bias_slot30, eval_highway_intertier_gain_mod,
    eval_highway_vt_return_mod, eval_op_t_freeze_mix_eff, eval_op_t_refl_gain_mod,
    eval_sensory_vca_bias_slot30,
};
use dnam_vm::math::{exp2_signed_oct_f32, f32_to_fp16};
use dnam_vm::{
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlBus, ControlBusBacking,
    ControlClampDescriptor, DnamBinBuildInput, DnamBinView, ScalarBackend, TempoSyncEntryWire,
    Tier, VmError, computed_dnam_bin_byte_len, encode_dnam_bin, encode_dnam_bin_into,
    eval_3node_calibration_f64, eval_tsyn_target_value, invert_tsyn_lobatto_anchors,
    strip_dnam_bin_to_tier,
};
use proptest::prelude::*;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

fn build_rich_ultra_fixture(rot_q_head: Option<[[f32; 4]; 4]>) -> Vec<u8> {
    assert_eq!(
        core::mem::size_of::<SonaV5MetaAndPooledPQWire>(),
        SONA_V5_META_AND_POOLED_PQ_BYTES
    );
    assert_eq!(
        core::mem::size_of::<SonaV5AtomicStripWire>(),
        SONA_V5_STRIP_WIRE_BYTES
    );
    assert_eq!(
        core::mem::size_of::<ControlBusAfarsV5Wire>(),
        CONTROL_BUS_AFARS_WIRE_BYTES
    );
    assert_eq!(core::mem::size_of::<TransportQuadWire>(), 192);

    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
    a0.meta_and_pooled_pq.cell_desc.oversample_factor = U16::new(2);
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.15), F32::new(-0.15)];
    a0.strip_0.w_in_mid_fp16 = [f32_to_fp16(1.0); 4].map(U16::new);
    a0.strip_0.w_in_side_fp16 = [f32_to_fp16(0.5); 4].map(U16::new);
    a0.transport_lite.sigma_knee_fp16 = U16::new(f32_to_fp16(0.75));
    a0.transport_lite.freeze_mix_fp16 = U16::new(f32_to_fp16(0.25));

    let a1 = Arena1FullDeltaWire::new_zeroed();
    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    let a3 = Arena3UltraDeltaWire::new_zeroed();
    // Mark Quad 2 ext_f32 to test OR propagation to DBRM::ext_ring_format.
    a2.transport_pro.flags = TRANSPORT_FLAG_EXT_F32;

    let mut c0 = ControlClampDescriptor::range(100.0, 1_000.0, 550.0, 3, [0.0, -0.5, 0.5]);
    c0.cond_rules[0] = dnam_vm::ConditionalClampRule {
        switch_ctrl_idx: 2,
        switch_opt_idx: 1,
        rule_op: 1,
        bound_val: 750.0,
    };
    let c1 = ControlClampDescriptor::range(-12.0, 12.0, 0.0, 2, [0.0, -0.75, 0.75]);
    let c2 = ControlClampDescriptor::switch(2, 0b11, 0);
    let controls = [c0.to_wire(), c1.to_wire(), c2.to_wire()];

    // Tier-0 slots 0..3 (Strip 0 L_0 Log2Fc, Quad 0 GLoop, Quad 0 WetScale) + Tier-1 slot 3 (Strip 1 Log2Gain).
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE;
    afars.hdr.switch_ctrl_mask = U16::new(1 << 2);
    afars.hdr.lfo_skew_fp16 = [0.5, -0.5, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
    let kinds = [
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::GLoop,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::WetScale,
        },
        AfarsTargetKind::StripLog2Gain { strip: 1 },
    ];
    afars.hdr.num_targets = 4;
    afars.hdr.tier_target_end = [3, 4, 4, 4];
    for (i, &k) in kinds.iter().enumerate() {
        afars.target_ids[i] = U16::new(AfarsTargetId::encode(k).unwrap().0);
    }
    afars.hdr.num_curves_1d = 2;
    afars.hdr.num_terms_1d = 4;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.15, 0.85],
        None,
        0,
        3,
    )
    .unwrap();
    afars.terms_1d[0].target_slot = 0;
    afars.terms_1d[0].y_knots_fp16 = [-0.5, 0.0, 0.5, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
    afars.terms_1d[1].target_slot = 1;
    afars.terms_1d[1].y_knots_fp16 = [-0.4, 0.0, 0.4, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
    afars.terms_1d[2].target_slot = 2;
    afars.terms_1d[2].y_knots_fp16 = [-0.6, 0.0, 0.6, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));

    afars.curves_1d[1] = ControlBusAfarsV5Wire::build_curve_1d_header(
        1,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        3,
        1,
    )
    .unwrap();
    afars.terms_1d[3].curve_idx = 1;
    afars.terms_1d[3].target_slot = 3;
    afars.terms_1d[3].y_knots_fp16 = [-0.35, 0.0, 0.35, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));

    // Populate dense curve1d_z_head_fp16[0] across BOTH y_knots (0..5) and s_knots (5..10) to test SO(4) rotation!
    let mut head_y = [0.3_f32, -0.2, 0.15, 0.25];
    let mut head_s = [0.12_f32, 0.08, -0.10, 0.06];
    if let Some(q) = rot_q_head {
        let orig_y = head_y;
        let orig_s = head_s;
        for i in 0..4 {
            head_y[i] = q[i][0] * orig_y[0]
                + q[i][1] * orig_y[1]
                + q[i][2] * orig_y[2]
                + q[i][3] * orig_y[3];
            head_s[i] = q[i][0] * orig_s[0]
                + q[i][1] * orig_s[1]
                + q[i][2] * orig_s[2]
                + q[i][3] * orig_s[3];
        }
    }
    for m in 0..4 {
        // y_knots: k=0 (-head_y), k=1 (0.0 anchor), k=2 (+head_y); s_knots: k=5,6,7 (+head_s).
        afars.curve1d_z_head_fp16[0][0][m] = U16::new(f32_to_fp16(-head_y[m]));
        afars.curve1d_z_head_fp16[0][2][m] = U16::new(f32_to_fp16(head_y[m]));
        afars.curve1d_z_head_fp16[0][5][m] = U16::new(f32_to_fp16(head_s[m]));
        afars.curve1d_z_head_fp16[0][6][m] = U16::new(f32_to_fp16(head_s[m]));
        afars.curve1d_z_head_fp16[0][7][m] = U16::new(f32_to_fp16(head_s[m]));
    }
    a0.control_bus = afars;

    let tsyn = [
        TempoSyncEntryWire {
            ctrl_idx: U16::new(0),
            switch_ctrl_idx: U16::new(2),
            switch_opt_idx: 0,
            has_switch_cond: 1,
            mode: 0,
            default_subdiv: 4,
            flags: U32::new(0),
            div_ratio: F32::new(1.0),
            bpm_factor: F32::new(1.0),
            lobatto_anchors: [F32::new(100.0), F32::new(400.0), F32::new(1_000.0)],
            declared_min: F32::new(100.0),
            declared_max: F32::new(1_000.0),
        },
        TempoSyncEntryWire {
            ctrl_idx: U16::new(0),
            switch_ctrl_idx: U16::new(2),
            switch_opt_idx: 1,
            has_switch_cond: 1,
            mode: 0,
            default_subdiv: 4,
            flags: U32::new(1), // CLAMP_ONLY
            div_ratio: F32::new(1.0),
            bpm_factor: F32::new(1.0),
            lobatto_anchors: [F32::new(100.0), F32::new(350.0), F32::new(750.0)],
            declared_min: F32::new(100.0),
            declared_max: F32::new(750.0),
        },
    ];

    let input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 10,
        ext_ring_lines: 4,
        ext_ring_format: 0,
        declared_max_delay_48k: 8_192,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 1_500.0,
        switch_xfade_samples: 128,
        content_hash_prefix: [9, 8, 7, 6, 5, 4, 3, 2],
        controls: &controls,
        tsyn: &tsyn,
        arena0: &a0,
        arena1: Some(&a1),
        arena2: Some(&a2),
        arena3: Some(&a3),
    };
    encode_dnam_bin(&input).unwrap()
}

/// verify[container.dnam.vm-binary]
#[test]
fn test_ultra_roundtrip_strip_to_lite_bind_latency_and_fail_closed_corruption() {
    let a0 = DnamBinBuildInput::default_arena0_lite();
    let lite_input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: 0,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 4_096,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[],
        tsyn: &[],
        arena0: &a0,
        arena1: None,
        arena2: None,
        arena3: None,
    };
    let expected_lite_len = computed_dnam_bin_byte_len(&lite_input).unwrap();
    let mut lite_buf = vec![0u8; expected_lite_len];
    assert_eq!(
        encode_dnam_bin_into(&lite_input, &mut lite_buf).unwrap(),
        expected_lite_len
    );

    let ultra_bytes = build_rich_ultra_fixture(None);
    let view = DnamBinView::parse(&ultra_bytes).unwrap();
    assert_eq!(view.retained_tier, Tier::Ultra);
    assert_eq!(view.header.version_major.get(), 5);
    assert_eq!(view.header.version_minor.get(), 0);
    assert_eq!(view.runtime_meta.ext_ring_format, 1);
    let a0_wire = view.arena0;
    assert_eq!(
        a0_wire.meta_and_pooled_pq.g_di_lr.map(F32::get),
        [0.15, -0.15]
    );
    assert_eq!(
        a0_wire.transport_lite.sigma_knee_fp16.get(),
        f32_to_fp16(0.75)
    );
    assert_eq!(
        a0_wire.transport_lite.freeze_mix_fp16.get(),
        f32_to_fp16(0.25)
    );

    // Measure hot zero-copy binding latency over 10,000 iterations.
    let mut samples_ns = Vec::with_capacity(10_000);
    for _ in 0..10_000 {
        let start = Instant::now();
        let v = DnamBinView::bind_prevalidated(black_box(&ultra_bytes)).unwrap();
        black_box(v.retained_tier);
        samples_ns.push(start.elapsed().as_nanos());
    }
    samples_ns.sort_unstable();
    let median_ns = samples_ns[5_000];
    if cfg!(not(debug_assertions)) {
        assert!(
            median_ns < 50,
            "bind_prevalidated median latency {median_ns} ns exceeded 50 ns budget"
        );
    } else {
        assert!(median_ns < 50_000);
    }

    // Zero-mutation REQ-5.6 tier stripping: Ultra -> Pro -> Full -> Lite retains full D=16 ControlBus.
    let lite_slice = strip_dnam_bin_to_tier(&ultra_bytes, Tier::Lite).unwrap();
    let pro_slice = strip_dnam_bin_to_tier(&ultra_bytes, Tier::Pro).unwrap();
    assert_eq!(&lite_slice[..128], &ultra_bytes[..128]);
    let view_pro = DnamBinView::parse(pro_slice).unwrap();
    let view_lite = DnamBinView::parse(lite_slice).unwrap();
    assert_eq!(view_pro.retained_tier, Tier::Pro);
    assert_eq!(view_lite.retained_tier, Tier::Lite);
    assert_eq!(
        strip_dnam_bin_to_tier(lite_slice, Tier::Full).unwrap_err(),
        VmError::InvalidTier
    );

    // Verify stripped Lite matches Ultra on all Tier-0 targets (0..3) and zeroes Tier-1 slot 3 (REQ-5.6)!
    let mut bus_u =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view, Tier::Ultra, 48_000.0).unwrap();
    let mut bus_l =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view_lite, Tier::Lite, 48_000.0).unwrap();
    bus_u.set_controls_batch(&[(0, 820.0), (1, 6.0)]).unwrap();
    bus_l.set_controls_batch(&[(0, 820.0), (1, 6.0)]).unwrap();
    bus_u.tick_control_boundary(None);
    bus_l.tick_control_boundary(None);
    assert_eq!(bus_l.active_target_count(), 3);
    assert_eq!(bus_u.active_target_count(), 4);
    assert_eq!(&bus_u.target_deltas()[..3], &bus_l.target_deltas()[..3]);
    assert_eq!(bus_l.target_deltas()[3], 0.0);
    assert_ne!(bus_u.target_deltas()[3], 0.0);
    assert_eq!(bus_u.z_head_full(), bus_l.z_head_full());

    // Fail-closed legacy v4.0 major version rejection.
    let mut legacy_v4 = ultra_bytes.clone();
    legacy_v4[4] = 4;
    legacy_v4[5] = 0;
    assert_eq!(
        DnamBinView::parse(&legacy_v4).unwrap_err(),
        VmError::UnsupportedVersion
    );
    assert_eq!(
        DnamBinView::bind_prevalidated(&legacy_v4).unwrap_err(),
        VmError::UnsupportedVersion
    );

    // Fail-closed corruption checks.
    let mut bad_pad = ultra_bytes.clone();
    let tsyn_pad =
        view.runtime_meta.tsyn_offset.get() as usize + view.runtime_meta.tsyn_len.get() as usize;
    bad_pad[tsyn_pad] = 0x5A;
    assert_eq!(
        DnamBinView::parse(&bad_pad).unwrap_err(),
        VmError::NonZeroAlignmentPadding
    );

    let mut bad_prefix_crc = ultra_bytes.clone();
    let a0_off = view.header.arena0_offset.get() as usize;
    bad_prefix_crc[tsyn_pad - 1] ^= 1;
    assert_eq!(
        DnamBinView::parse(&bad_prefix_crc).unwrap_err(),
        VmError::PrefixCrcMismatch
    );

    let mut bad_crc = ultra_bytes.clone();
    bad_crc[a0_off + 200] ^= 1;
    assert_eq!(
        DnamBinView::parse(&bad_crc).unwrap_err(),
        VmError::TierArenaCrcMismatch
    );

    let mut bad_freeze = ultra_bytes.clone();
    bad_freeze[10] |= 0x20; // evicted freeze bit 5
    assert_eq!(
        DnamBinView::parse(&bad_freeze).unwrap_err(),
        VmError::InvalidHeaderFlagsOrReserved
    );

    let mut bad_len = ultra_bytes;
    bad_len.pop();
    assert_eq!(
        DnamBinView::parse(&bad_len).unwrap_err(),
        VmError::LengthTierMismatch
    );
}

#[test]
fn test_default_origin_0ulp_sweeps_no_alloc_parity_and_so4_head_invariance() {
    let bytes = build_rich_ultra_fixture(None);
    let view = DnamBinView::parse(&bytes).unwrap();

    let mut bus_alloc = ControlBus::<dnam_vm::DefaultMathBackend>::from_dnam_bin_owned(
        &view,
        Tier::Ultra,
        48_000.0,
    )
    .unwrap();
    let mut bus_scalar =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view, Tier::Ultra, 48_000.0).unwrap();

    // Borrowed !alloc backing produces bit-identical results.
    let mut descs = [ControlClampDescriptor::empty(); 4];
    let mut raw = [0.0; 4];
    let mut clamped = [0.0; 4];
    let mut norm = [0.0; 4];
    let mut sw = [0u8; 4];
    let backing = ControlBusBacking::from_slices(
        &mut descs,
        &mut raw,
        &mut clamped,
        &mut norm,
        &mut sw,
        view.tsyn_entries,
    )
    .unwrap();
    let mut bus_no_alloc = ControlBus::<dnam_vm::DefaultMathBackend>::from_dnam_bin(
        &view,
        Tier::Ultra,
        48_000.0,
        backing,
    )
    .unwrap();

    assert_eq!(*bus_alloc.target_deltas(), [0.0; AFARS_MAX_TARGETS]);
    assert_eq!(bus_alloc.z_head_full(), [0.0; 8]);

    // Sweep controls 200 times and return to DefaultOrigin (default_pose (s_0, u_0)).
    for step in 0..200 {
        let v0 = 150.0 + ((step * 37) % 800) as f32;
        let v1 = -10.0 + ((step * 13) % 21) as f32;
        bus_alloc.set_controls_batch(&[(0, v0), (1, v1)]).unwrap();
        bus_alloc.tick_control_boundary(None);
        bus_scalar.set_controls_batch(&[(0, v0), (1, v1)]).unwrap();
        bus_scalar.tick_control_boundary(None);
        bus_no_alloc
            .set_controls_batch(&[(0, v0), (1, v1)])
            .unwrap();
        bus_no_alloc.tick_control_boundary(None);
        assert_eq!(bus_alloc.target_deltas(), bus_no_alloc.target_deltas());
        for (&a, &s) in bus_alloc
            .target_deltas()
            .iter()
            .zip(bus_scalar.target_deltas().iter())
        {
            assert!((a - s).abs() < 1.0e-6);
        }
    }

    // Uniform anti-zipper ramping across active target slots 0, 1, and 2 without instant snap laglessness.
    let prev_slot0 = bus_alloc.current_targets()[0];
    let prev_slot1 = bus_alloc.current_targets()[1];
    let prev_slot2 = bus_alloc.current_targets()[2];
    bus_alloc
        .set_controls_batch(&[(0, 1_000.0), (1, -12.0)])
        .unwrap();
    bus_alloc.step_frame(None);
    assert!(bus_alloc.ramp_bank.delta[0].abs() > 0.0);
    assert!(bus_alloc.ramp_bank.delta[1].abs() > 0.0);
    assert!(bus_alloc.ramp_bank.delta[2].abs() > 0.0);
    assert!(
        (bus_alloc.current_targets()[0] - prev_slot0).abs()
            < (bus_alloc.target_deltas()[0] - prev_slot0).abs()
    );
    assert!(
        (bus_alloc.current_targets()[1] - prev_slot1).abs()
            < (bus_alloc.target_deltas()[1] - prev_slot1).abs()
    );
    assert!(
        (bus_alloc.current_targets()[2] - prev_slot2).abs()
            < (bus_alloc.target_deltas()[2] - prev_slot2).abs()
    );
    assert_eq!(
        eval_crossbar_wet_scale(bus_alloc.current_targets()[2]),
        1.0 + bus_alloc.current_targets()[2]
    );
    assert_eq!(eval_op_t_freeze_mix_eff(0.25, 2.0, false), 1.0);
    assert_eq!(eval_op_t_freeze_mix_eff(0.25, -2.0, true), 1.0);
    assert!((eval_highway_intertier_gain_mod(1.0) - 2.0).abs() < 1.0e-6);
    assert!((eval_highway_intertier_gain_mod(5.0) - exp2_signed_oct_f32(1.5)).abs() < 1.0e-6);
    assert_eq!(eval_highway_vt_return_mod(0.0), 1.0);
    assert_eq!(eval_op_t_refl_gain_mod(0.0), 1.0);
    assert_eq!(eval_d0_front_vca_log_bias_slot30(-8.0), -5.0);
    assert_eq!(eval_sensory_vca_bias_slot30(-2.5), -1.0);

    // Return to DefaultOrigin -> exact 0-ULP +0.0 targets immediately!
    bus_alloc
        .set_controls_batch(&[(0, 550.0), (1, 0.0), (2, 0.0)])
        .unwrap();
    bus_alloc.tick_control_boundary(None);
    for &t in &bus_alloc.ramp_bank.target {
        assert_eq!(t.to_bits(), 0);
    }
    bus_alloc.reset();
    assert_eq!(bus_alloc.z_head_full(), [0.0; 8]);

    // SO(4) orthogonal rotation on dense curve1d_z_head (y_knots + s_knots) leaves physical targets
    // 0-ULP invariant and preserves ||z_head||_2!
    let q_rot = [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.6, -0.8],
        [0.0, 0.0, 0.8, 0.6],
    ];
    let bytes_rot = build_rich_ultra_fixture(Some(q_rot));
    let view_rot = DnamBinView::parse(&bytes_rot).unwrap();
    let mut bus_orig =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view, Tier::Ultra, 48_000.0).unwrap();
    let mut bus_rot =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view_rot, Tier::Ultra, 48_000.0).unwrap();

    bus_orig
        .set_controls_batch(&[(0, 820.0), (1, 6.0)])
        .unwrap();
    bus_orig.tick_control_boundary(None);
    bus_rot.set_controls_batch(&[(0, 820.0), (1, 6.0)]).unwrap();
    bus_rot.tick_control_boundary(None);

    // Physical target slots are 0-ULP identical!
    for i in 0..4 {
        assert_eq!(
            bus_orig.target_deltas()[i].to_bits(),
            bus_rot.target_deltas()[i].to_bits()
        );
    }
    let zh_orig = bus_orig.z_head_full();
    let zh_rot = bus_rot.z_head_full();
    let norm_orig: f32 = zh_orig.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_rot: f32 = zh_rot.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm_orig > 0.05);
    assert!((norm_orig - norm_rot).abs() < 1.0e-3);
}

#[test]
fn test_tsyn_conditional_multi_row_20_to_400_bpm_and_384khz_stride() {
    let bytes = build_rich_ultra_fixture(None);
    let view = DnamBinView::parse(&bytes).unwrap();
    let mut bus =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view, Tier::Full, 44_100.0).unwrap();
    assert_eq!(bus.ctrl_stride, 16);

    // Verify 384 kHz retime uses K_ctrl = 128 and alpha_chunk = 0.03125.
    bus.retime_sample_rate(384_000.0);
    assert_eq!(bus.ctrl_stride, 128);
    assert_eq!(bus.alpha_ramp, 0.03125);
    bus.retime_sample_rate(44_100.0);
    assert_eq!(bus.ctrl_stride, 16);

    // Default unthrottled switch setting -> row 0 [100, 400, 1000] ms.
    bus.set_control_physical(2, 0.0).unwrap();
    assert_eq!(bus.apply_tempo_bpm(120.0), 1);
    bus.tick_control_boundary(None);
    let ms0 = eval_tsyn_target_value(&view.tsyn_entries[0], 120.0);
    assert!((ms0 - 500.0).abs() < 1.0e-2);
    let u0 = invert_tsyn_lobatto_anchors([100.0, 400.0, 1_000.0], ms0);
    let rec0 = eval_3node_calibration_f64([100.0, 400.0, 1_000.0], f64::from(u0));
    assert!((rec0 - f64::from(ms0)).abs() < 1.0e-2);

    // Clamped short-delay switch setting -> conditional clamp max = 750 ms + row 1 [100, 350, 750].
    bus.set_control_physical(2, 1.0).unwrap();
    assert_eq!(bus.apply_tempo_bpm(20.0), 1);
    bus.tick_control_boundary(None);
    assert!(bus.backing.clamped_values[0] <= 750.0);
}

proptest! {
    #[test]
    fn prop_tsyn_period_and_frequency_roundtrip(bpm in 20.0_f32..400.0, mode in 0_u8..=1) {
        let entry = TempoSyncEntryWire {
            ctrl_idx: U16::new(0),
            switch_ctrl_idx: U16::new(0),
            switch_opt_idx: 0,
            has_switch_cond: 0,
            mode,
            default_subdiv: 4,
            flags: U32::new(0),
            div_ratio: F32::new(1.0),
            bpm_factor: F32::new(1.0),
            lobatto_anchors: [F32::new(0.25), F32::new(400.0), F32::new(1_000.0)],
            declared_min: F32::new(0.25),
            declared_max: F32::new(1_000.0),
        };
        let target = eval_tsyn_target_value(&entry, bpm);
        prop_assert!((0.25..=1_000.0).contains(&target));
        let u = invert_tsyn_lobatto_anchors([0.25, 400.0, 1_000.0], target);
        prop_assert!((-1.0..=1.0).contains(&u));
        let rec = eval_3node_calibration_f64([0.25, 400.0, 1_000.0], f64::from(u)) as f32;
        prop_assert!((rec - target).abs() < 5.0e-2);
    }
}

/// verify[container.dnam.vm-binary]
#[test]
fn test_dnam_bin_parse_bind_and_strip_error_paths() {
    let bytes = build_rich_ultra_fixture(None);
    let view = DnamBinView::parse(&bytes).unwrap();

    // Corrupt prefix CRC-32C field -> PrefixCrcMismatch in parse.
    let mut bad_prefix_crc = bytes.clone();
    bad_prefix_crc[20] ^= 0xFF;
    assert_eq!(
        DnamBinView::parse(&bad_prefix_crc).unwrap_err(),
        dnam_vm::types::VmError::PrefixCrcMismatch
    );

    // Corrupt arena byte -> TierArenaCrcMismatch.
    let mut bad_arena_crc = bytes.clone();
    let end = bad_arena_crc.len() - 1;
    bad_arena_crc[end] ^= 0xFF;
    assert_eq!(
        DnamBinView::parse(&bad_arena_crc).unwrap_err(),
        dnam_vm::types::VmError::TierArenaCrcMismatch
    );

    // Truncated length -> LengthTierMismatch for both parse and bind_prevalidated.
    assert_eq!(
        DnamBinView::parse(&bytes[..bytes.len() - 64]).unwrap_err(),
        dnam_vm::types::VmError::LengthTierMismatch
    );
    assert_eq!(
        DnamBinView::bind_prevalidated(&bytes[..bytes.len() - 64]).unwrap_err(),
        dnam_vm::types::VmError::LengthTierMismatch
    );
    assert_eq!(
        DnamBinView::bind_prevalidated(&bytes[..64]).unwrap_err(),
        dnam_vm::types::VmError::TruncatedPrefix
    );

    // Strip to Full, then verify stripping stripped Full up to Pro fails with InvalidTier.
    let stripped_full = dnam_vm::bin::strip_dnam_bin_to_tier(&bytes, Tier::Full).unwrap();
    assert_eq!(
        DnamBinView::bind_prevalidated(stripped_full)
            .unwrap()
            .retained_tier,
        Tier::Full
    );
    assert_eq!(
        dnam_vm::bin::strip_dnam_bin_to_tier(stripped_full, Tier::Pro).unwrap_err(),
        dnam_vm::types::VmError::InvalidTier
    );

    // bind_prevalidated fail-fast header rejections (magic, version, invalid tier, length mismatch).
    let mut bad_bind = bytes.clone();
    bad_bind[0] = 0;
    assert_eq!(
        DnamBinView::bind_prevalidated(&bad_bind).unwrap_err(),
        dnam_vm::types::VmError::InvalidMagic
    );
    bad_bind = bytes.clone();
    bad_bind[24] = 130; // unaligned arena0_offset
    assert_eq!(
        DnamBinView::bind_prevalidated(&bad_bind).unwrap_err(),
        dnam_vm::types::VmError::InvalidRegionLayout
    );
    bad_bind = bytes.clone();
    bad_bind[8] = 4; // max_present_tier > 3
    assert_eq!(
        DnamBinView::bind_prevalidated(&bad_bind).unwrap_err(),
        dnam_vm::types::VmError::InvalidTier
    );
    bad_bind = bytes.clone();
    bad_bind[8] = 0; // max_present_tier = 0 while bytes.len() == tier_end_offsets[3]
    assert_eq!(
        DnamBinView::bind_prevalidated(&bad_bind).unwrap_err(),
        dnam_vm::types::VmError::LengthTierMismatch
    );
    let _ = view;
}

/// verify[dsp.ctrl.dispatch.modulation-laws]
#[test]
fn test_control_bus_skewed_lfo_uniform_ramping_and_table4_bounds() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
    // Route LFO 0 cos (ch 0), LFO 1 cos (ch 2), env 0 (ch 8), env 3 (ch 11) via AFARS dyn_terms.
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    afars.hdr.lfo_active_mask = 0b0011;
    afars.hdr.lfo_base_hz = [16.0, 16.0, 0.0, 0.0].map(F32::new);
    afars.hdr.lfo_skew_fp16 = [1.0, -1.0, 0.0, 0.0].map(|v| U16::new(f32_to_fp16(v)));
    afars.hdr.dyn_gate_base_fp16[0] = U16::new(f32_to_fp16(1.0));
    afars.hdr.dyn_gate_base_fp16[2] = U16::new(f32_to_fp16(1.0));
    afars.hdr.dyn_gate_base_fp16[8] = U16::new(f32_to_fp16(1.0));
    afars.hdr.dyn_gate_base_fp16[11] = U16::new(f32_to_fp16(1.0));
    afars.hdr.num_targets = 3;
    afars.hdr.tier_target_end = [3; 4];
    let kinds = [
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::GLoop,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::WetScale,
        },
    ];
    for (i, &k) in kinds.iter().enumerate() {
        afars.target_ids[i] = U16::new(AfarsTargetId::encode(k).unwrap().0);
    }
    afars.hdr.num_dyn_terms = 4;
    afars.dyn_terms[0].target_slot = 0;
    afars.dyn_terms[0].dyn_ch = 0;
    afars.dyn_terms[0].weight_fp16 = U16::new(f32_to_fp16(1.0));
    afars.dyn_terms[1].target_slot = 2;
    afars.dyn_terms[1].dyn_ch = 2;
    afars.dyn_terms[1].weight_fp16 = U16::new(f32_to_fp16(1.0));
    afars.dyn_terms[2].target_slot = 0;
    afars.dyn_terms[2].dyn_ch = 8;
    afars.dyn_terms[2].weight_fp16 = U16::new(f32_to_fp16(0.5));
    afars.dyn_terms[3].target_slot = 1;
    afars.dyn_terms[3].dyn_ch = 11;
    afars.dyn_terms[3].weight_fp16 = U16::new(f32_to_fp16(-1.0));
    a0.control_bus = afars;

    let a1 = Arena1FullDeltaWire::new_zeroed();
    let a2 = Arena2ProDeltaWire::new_zeroed();
    let a3 = Arena3UltraDeltaWire::new_zeroed();

    let input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[],
        tsyn: &[],
        arena0: &a0,
        arena1: Some(&a1),
        arena2: Some(&a2),
        arena3: Some(&a3),
    };
    let bytes = encode_dnam_bin(&input).unwrap();
    let view = DnamBinView::parse(&bytes).unwrap();
    let mut bus =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view, Tier::Ultra, 48_000.0).unwrap();

    // At reset: phase=0 => (c, s) = (1, 0), skewed q2 = [1 + 1*(2*1-1), 0, 1 + (-1)*(2*1-1), 0] = [2, 0, 0, 0].
    assert!((bus.target_deltas()[0] - 2.0).abs() < 1.0e-6);
    assert_eq!(bus.target_deltas()[2], 0.0);

    // Step through enough ticks for cos to sweep [-1, 1] at 16 Hz and verify skewed q2[0] / q2[2].
    let (mut min_q2_0, mut max_q2_0) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_q2_2, mut max_q2_2) = (f32::INFINITY, f32::NEG_INFINITY);
    for _ in 0..200 {
        let env = [0.6, 0.2, 0.4, 0.8];
        bus.tick_control_boundary(Some(env));
        assert_eq!(bus.env_states, env);
        let q2_0 = bus.target_deltas()[0] - 0.5 * env[0];
        let q2_2 = bus.target_deltas()[2];
        min_q2_0 = min_q2_0.min(q2_0);
        max_q2_0 = max_q2_0.max(q2_0);
        min_q2_2 = min_q2_2.min(q2_2);
        max_q2_2 = max_q2_2.max(q2_2);
    }
    assert!(min_q2_0 < -1.0 && max_q2_0 > 1.5);
    assert!(min_q2_2 < -1.5 && max_q2_2 > 1.0);

    // Passing None sets env_states directly to 0.0.
    bus.tick_control_boundary(None);
    assert_eq!(bus.env_states, [0.0; 4]);

    // Drive slot 0 and slot 1 via sensory envelope through step_frame(Some(det_env)) and verify deterministic ramping.
    bus.reset();
    let first = *bus.step_frame(Some([0.8, 0.1, 0.2, 0.5])).unwrap();
    assert!(bus.target_deltas()[0] > 0.39);
    assert!((bus.target_deltas()[1] - (-0.5)).abs() < 1.0e-6);
    assert!(first[1] < 0.0 && first[1] > -0.5);
}

#[test]
fn test_inactive_afars_zeroes_all_136_dispatch_targets_and_ramp_lanes() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
    let a1 = Arena1FullDeltaWire::new_zeroed();
    let a2 = Arena2ProDeltaWire::new_zeroed();
    let a3 = Arena3UltraDeltaWire::new_zeroed();

    let desc = ControlClampDescriptor::range(0.0, 1.0, 0.5, 1, [0.0; 3]).to_wire();
    let bytes = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls: &[desc],
        tsyn: &[],
        arena0: &a0,
        arena1: Some(&a1),
        arena2: Some(&a2),
        arena3: Some(&a3),
    })
    .unwrap();
    let view = DnamBinView::parse(&bytes).unwrap();
    let mut bus =
        ControlBus::<ScalarBackend>::from_dnam_bin_owned(&view, Tier::Ultra, 48_000.0).unwrap();
    assert!(!bus.afars.is_active());

    bus.set_control_physical(0, 1.0).unwrap();
    bus.tick_control_boundary(Some([0.5; 4]));

    assert_eq!(*bus.target_deltas(), [0.0; AFARS_MAX_TARGETS]);
    assert_eq!(bus.z_head_full(), [0.0; 8]);
    assert_eq!(bus.ramp_bank.target, [0.0; AFARS_RAMP_ALIGNED_LEN]);
}
