//! Deterministic `SONA v5.0` fixture builders and `!alloc` stack runners for `dnam-vm` integration suites.

#![forbid(unsafe_code)]

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_FLAG_QUAD_LFO, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    DNBN_FLAG_STEREO_OUT, OpTQuadParam, PIPE_CANONICAL_V5_SONA, SONA_META_AFARS_CONTROL_BUS,
    SONA_META_OS2X, SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS, SonaV5AtomicStripWire,
    StripLParam, TRANSPORT_FLAG_EXT_F32, TransportReflectionBank16Wire,
};
use dnam_vm::math::{TANK_DC_BLOCKER_48K_F32, f32_to_fp16};
use dnam_vm::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
    ConditionalClampRule, ControlBusBacking, ControlClampDescriptor, DefaultMathBackend,
    DnamBinBuildInput, SonaColdTail, SonaVm, SonaVmBacking, TempoSyncEntryWire, Tier,
    TransportQuadWire, encode_dnam_bin,
};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

pub(crate) fn encode_afars_v5_targets(targets: &[(AfarsTargetKind, f32)]) -> ControlBusAfarsV5Wire {
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE;
    let n = targets.len().min(dnam_vm::AFARS_MAX_TARGETS);
    afars.hdr.num_targets = n as u8;
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = n as u8;

    let mut sorted: Vec<(u8, u16, f32)> = targets
        .iter()
        .take(n)
        .map(|&(k, w)| {
            let id = AfarsTargetId::encode(k).expect("valid AFARS target kind");
            (id.owner_tier(), id.0, w)
        })
        .collect();
    sorted.sort_by_key(|&(t, id, _)| (t, id));

    let mut counts = [0_u8; 4];
    for (slot, &(t, raw_id, w)) in sorted.iter().enumerate() {
        afars.target_ids[slot] = U16::new(raw_id);
        for ti in usize::from(t)..4 {
            counts[ti] = counts[ti].saturating_add(1);
        }
        afars.terms_1d[slot].target_slot = slot as u8;
        afars.terms_1d[slot].y_knots_fp16 = [-w, 0.0, w, 0.0, 0.0].map(fp16_val);
    }
    afars.hdr.tier_target_end = counts;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        n as u8,
    )
    .unwrap();
    afars
}

pub(crate) fn le_f32<const N: usize>(vals: [f32; N]) -> [F32; N] {
    core::array::from_fn(|i| F32::new(vals[i]))
}

pub(crate) fn fp16_arr<const N: usize>(vals: [f32; N]) -> [U16; N] {
    core::array::from_fn(|i| U16::new(f32_to_fp16(vals[i])))
}

pub(crate) fn fp16_val(v: f32) -> U16 {
    U16::new(f32_to_fp16(v))
}

pub(crate) fn assert_finite_non_silent(l: &[f32], r: &[f32], label: &str) {
    assert!(
        l.iter().chain(r.iter()).all(|v| v.is_finite()),
        "non-finite output in {label}"
    );
    let energy: f64 = l
        .iter()
        .chain(r.iter())
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    assert!(
        energy > 1.0e-6,
        "unexpectedly silent output in {label}: energy={energy}"
    );
}

pub(crate) fn stereo_test_signal(len: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
    let mut in_l = Vec::with_capacity(len);
    let mut in_r = Vec::with_capacity(len);
    let phase_off = (seed as f32) * 0.13;
    for i in 0..len {
        let t = (i as f32) / 48_000.0;
        let l = 0.35 * (2.0 * core::f32::consts::PI * 220.0 * t + phase_off).sin()
            + 0.12 * (2.0 * core::f32::consts::PI * 660.0 * t).cos();
        let r = 0.32 * (2.0 * core::f32::consts::PI * 277.18 * t - phase_off).sin()
            + 0.14 * (2.0 * core::f32::consts::PI * 554.37 * t).cos();
        in_l.push(l);
        in_r.push(r);
    }
    (in_l, in_r)
}

pub(crate) fn encode_lite_fixture(
    arena0: &Arena0LiteWire,
    header_flags: u16,
    controls: &[dnam_vm::bin::ControlClampDescriptorWire],
) -> Vec<u8> {
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [0; 8],
        controls,
        tsyn: &[],
        arena0,
        arena1: None,
        arena2: None,
        arena3: None,
    })
    .expect("encode Lite v5 fixture")
}

pub(crate) fn make_strip(idx: usize) -> SonaV5AtomicStripWire {
    let mut s = SonaV5AtomicStripWire::identity();
    let shift = 0.25 * (idx as f32);
    s.w_in_mid_fp16 = fp16_arr([0.22, -0.18, 0.25, -0.15]);
    s.w_in_side_fp16 = fp16_arr([0.08, 0.06, -0.07, 0.05]);
    if idx > 0 {
        s.w_hwy_mid_fp16 = fp16_arr([0.14, -0.10, 0.12, -0.08]);
        s.w_hwy_side_fp16 = fp16_arr([0.05, 0.04, -0.03, 0.04]);
    }
    s.stages_l[0].log2_fc_hz = le_f32([8.0 + shift, 9.0 + shift, 10.0 + shift, 11.0 + shift]);
    s.stages_l[0].k_fp16 = fp16_arr([0.65, 0.72, 0.80, 0.90]);
    s.stages_l[0].c_lp_fp16 = fp16_arr([0.35, 0.30, 0.25, 0.20]);
    s.stages_l[0].c_bp_fp16 = fp16_arr([0.20, 0.25, 0.20, 0.15]);
    s.stages_l[0].c_u_fp16 = fp16_arr([0.20, 0.18, 0.20, 0.22]);
    s.stages_d[0].tau_rel_inv_hz = le_f32([60.0, 75.0, 90.0, 105.0]);
    s.stages_d[0].tau_atk_inv_hz = le_f32([500.0, 600.0, 700.0, 800.0]);
    s.stages_d[0].stereo_link_fp16 = fp16_arr([0.15, 0.20, 0.10, 0.25]);
    s.stages_s[0].drive_fp16 = fp16_arr([0.30, 0.35, 0.28, 0.32]);
    s.stages_s[0].wf_mix_fp16 = fp16_arr([0.04, 0.03, 0.05, 0.04]);
    s.stages_s[0].lin_mix_fp16 = [U16::new(0); 4];
    s.stages_s[0].rect_sign_mask = U16::new(0b0101);
    s.stages_l[4].log2_fc_hz = le_f32([8.5 + 0.2 * shift, 9.5 + 0.2 * shift, 10.5, 11.5]);
    s.stages_l[4].k_fp16 = fp16_arr([0.45, 0.55, 0.65, 0.75]);
    s.stages_l[4].c_bp_fp16 = fp16_arr([0.25; 4]);
    s.stages_l[4].c_u_fp16 = fp16_arr([0.75; 4]);
    s.stages_l[5].log2_fc_hz = le_f32([9.2, 10.2, 11.2, 12.2]);
    s.stages_l[5].k_fp16 = fp16_arr([0.35, 0.45, 0.55, 0.65]);
    s.stages_l[5].c_lp_fp16 = fp16_arr([0.30; 4]);
    s.stages_l[5].c_u_fp16 = fp16_arr([0.70; 4]);
    let sign = if (idx & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
    for l in 0..4 {
        s.w_ro_lr_f32[0][l] = F32::new(0.06 * sign);
        s.w_ro_lr_f32[1][l] = F32::new(0.05 * sign);
        s.w_ro_lr_f32[0][16 + l] = F32::new(0.08 * sign);
        s.w_ro_lr_f32[1][16 + l] = F32::new(0.07 * sign);
        s.w_ro_lr_f32[0][24 + l] = F32::new(0.03 * sign);
        s.w_ro_lr_f32[1][24 + l] = F32::new(0.025 * sign);
    }
    s
}

pub(crate) fn make_refl_bank(bank_idx: usize) -> TransportReflectionBank16Wire {
    let mut b = TransportReflectionBank16Wire::new_zeroed();
    let base = 2.0 + 16.0 * (bank_idx as f32);
    for i in 0..16 {
        let sign = if (i & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        b.delay_samples_48k[i] = F32::new(base + (i as f32) * 1.5);
        b.damp_log2_fc_hz[i] = F32::new(11.5);
        b.gain_l_f32[i] = F32::new(0.03 * sign);
        b.gain_r_f32[i] = F32::new(-0.025 * sign);
    }
    b
}

pub(crate) fn make_transport_quad(q: usize) -> TransportQuadWire {
    const DELAYS: [[f32; 4]; 4] = [
        [17.0, 23.0, 31.0, 41.0],
        [47.0, 53.0, 59.0, 67.0],
        [71.0, 79.0, 83.0, 89.0],
        [97.0, 101.0, 107.0, 113.0],
    ];
    let flags = if q == 0 { 0 } else { TRANSPORT_FLAG_EXT_F32 };
    TransportQuadWire {
        delay_samples: le_f32(DELAYS[q]),
        ramp_spans_samples: le_f32([4.0, 5.0, 6.0, 7.0]),
        g_loop: F32::new(0.42),
        r_dc: F32::new(TANK_DC_BLOCKER_48K_F32),
        damp_pole: F32::new(0.25),
        lfo_rate_hz: F32::new(1.4 + 0.35 * (q as f32)),
        ramp_rate_hz: F32::new(0.75 + 0.15 * (q as f32)),
        reserved_52_56: F32::new(0.0),
        lfo_depths_fp16: fp16_arr([0.45, 0.40, 0.35, 0.30]),
        lfo_phase_off_q16: [0x0000_u16, 0x4000, 0x8000, 0xC000].map(U16::new),
        ramp_phase_off_q16: [0x1000_u16, 0x5000, 0x9000, 0xD000].map(U16::new),
        input_gains_fp16: fp16_arr([0.45, 0.35, 0.30, 0.25]),
        wet_tap_l_fp16: fp16_arr([0.14, -0.10, 0.12, -0.08]),
        wet_tap_r_fp16: fp16_arr([-0.09, 0.15, -0.07, 0.13]),
        allpass_g_fp16: if q == 0 {
            fp16_arr([0.35, -0.28, 0.24, -0.18])
        } else {
            fp16_arr([0.0; 4])
        },
        fb_psi_fp16: fp16_val(0.20 + 0.08 * (q as f32)),
        sigma_knee_fp16: fp16_val(0.85),
        freeze_mix_fp16: fp16_val(0.15 * (q as f32)),
        window_depth_fp16: fp16_val(0.45),
        scat_psi_fp16: fp16_val(0.35 - 0.08 * (q as f32)),
        allpass_delays: if q == 0 { [11, 17, 23, 31] } else { [0; 4] },
        flags,
        reserved: 0,
        ..TransportQuadWire::new_zeroed()
    }
}

pub(crate) fn configure_default_meta(a0: &mut Arena0LiteWire, tier_flags: u16) {
    let meta_flags = SONA_META_OS2X
        | SONA_META_AFARS_CONTROL_BUS
        | SONA_META_TRANSPORT_TAP_GAINS
        | SONA_META_TRANSPORT_LFO;
    a0.meta_and_pooled_pq.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(tier_flags);
    a0.meta_and_pooled_pq.cell_desc.oversample_factor = U16::new(2);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.g_di_lr = le_f32([0.60, 0.60]);
    a0.meta_and_pooled_pq.crossbar_op_gains_fp16 = fp16_arr([0.14, 0.10]);
    a0.meta_and_pooled_pq.carrier_basis_w_fp16 = [
        fp16_arr([0.14, -0.09, 0.11, -0.07]),
        fp16_arr([-0.08, 0.12, -0.06, 0.10]),
        fp16_arr([0.06, 0.05, -0.09, 0.04]),
    ];
    a0.meta_and_pooled_pq.quantizer.gamma_bc = F32::new(0.08);
    a0.meta_and_pooled_pq.quantizer.zoh_rate_hz = F32::new(45_600.0);
    a0.meta_and_pooled_pq.quantizer.beta_q_fp16 = fp16_val(0.10);
    a0.meta_and_pooled_pq.phasor_freq_hz = le_f32([1.5, 3.2, 5.1, 7.3]);
    a0.meta_and_pooled_pq.phasor_init_phase_q32 =
        [0, 0x4000_0000, 0x8000_0000, 0xC000_0000].map(U32::new);
    for i in 0..16 {
        let s = if (i & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        a0.meta_and_pooled_pq.temporal_route.opt_to_lr_fp16[i] =
            [fp16_val(0.03 * s), fp16_val(-0.03 * s)];
    }
}

pub(crate) fn build_full_pipeline_ultra_fixture() -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    configure_default_meta(&mut a0, 0x000F);
    a0.strip_0 = make_strip(0);
    a0.reflections_lite = make_refl_bank(0);
    a0.transport_lite = make_transport_quad(0);

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.strip_1 = make_strip(1);
    a1.reflections_full = make_refl_bank(1);
    a1.transport_full = make_transport_quad(1);

    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    a2.strips_pro = [make_strip(2), make_strip(3)];
    a2.reflections_pro = make_refl_bank(2);
    a2.transport_pro = make_transport_quad(2);

    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    a3.strips_ultra = [make_strip(4), make_strip(5), make_strip(6), make_strip(7)];
    a3.reflections_ultra = make_refl_bank(3);
    a3.transport_ultra = make_transport_quad(3);

    // 4 controls: c0 (deg 3 -> 3), c1 (deg 1 -> 1), c2 (deg 1 -> 1), c3 (3-way switch -> 2) => xi_dim = 7.
    let mut c0 = ControlClampDescriptor::range(20.0, 2_000.0, 500.0, 3, [0.0, -0.5, 0.5]);
    c0.cond_rules[0] = ConditionalClampRule {
        switch_ctrl_idx: 3,
        switch_opt_idx: 1,
        rule_op: 1,
        bound_val: 1_200.0,
    };
    let c1 = ControlClampDescriptor::range(0.0, 1.0, 1.0, 1, [0.0, 0.0, 0.0]);
    let c2 = ControlClampDescriptor::range(0.0, 1.0, 0.0, 1, [0.0, 0.0, 0.0]);
    let c3 = ControlClampDescriptor::switch(3, 0b111, 0);
    let controls = [c0.to_wire(), c1.to_wire(), c2.to_wire(), c3.to_wire()];

    let tsyn = [TempoSyncEntryWire {
        ctrl_idx: U16::new(0),
        switch_ctrl_idx: U16::new(3),
        switch_opt_idx: 0,
        has_switch_cond: 0,
        mode: 1,
        default_subdiv: 4,
        flags: U32::new(0),
        div_ratio: F32::new(1.0),
        bpm_factor: F32::new(1.0),
        lobatto_anchors: le_f32([20.0, 500.0, 2_000.0]),
        declared_min: F32::new(20.0),
        declared_max: F32::new(2_000.0),
    }];

    // Unified Arena 0 AFARS (controls c0, c1, c2 + dynamic LFO 0 cos -> Quad 0 wet_scale):
    // Slot 0: Strip 0 L_0 lane 0 Log2Fc (driven by c0)
    // Slot 1: Strip 0 L_0 lane 0 K (driven by c1)
    // Slot 2: Op-T Quad 0 GLoop (driven by c1, 4-frame micro-ramped)
    // Slot 3: Op-T Quad 0 FbPsi (driven by c0 + c2, 3 kHz slew)
    // Slot 4: Op-T Quad 0 WetScale (driven by LFO 0 cos)
    // Slot 5: GlobalHighwayIntertier (driven by c0)
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    afars.hdr.lfo_active_mask = 0b0011;
    afars.hdr.lfo_base_hz = le_f32([1.9, 4.3, 0.0, 0.0]);
    afars.hdr.lfo_skew_fp16 = fp16_arr([0.25, -0.25, 0.0, 0.0]);
    afars.hdr.dyn_gate_base_fp16[0] = fp16_val(1.0);
    afars.hdr.switch_ctrl_mask = U16::new(1 << 3);
    let kinds = [
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::K,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::GLoop,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::FbPsi,
        },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::WetScale,
        },
        AfarsTargetKind::GlobalHighwayIntertier,
    ];
    afars.hdr.num_targets = kinds.len() as u8;
    afars.hdr.tier_target_end = [kinds.len() as u8; 4];
    for (i, &k) in kinds.iter().enumerate() {
        afars.target_ids[i] = U16::new(AfarsTargetId::encode(k).unwrap().0);
    }
    afars.hdr.num_curves_1d = 3;
    afars.hdr.num_terms_1d = 6;
    // Curve 0 (c0, anchor at u_default): drives slots 0 (Log2Fc), 3 (FbPsi), 5 (GlobalHighwayIntertier).
    let c0_u0 = (c0.scale_norm * c0.default_val + c0.offset_norm).clamp(-1.0, 1.0);
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, c0_u0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        3,
    )
    .unwrap();
    afars.terms_1d[0].target_slot = 0;
    afars.terms_1d[0].y_knots_fp16 = fp16_arr([-0.16, 0.0, 0.16, 0.0, 0.0]);
    afars.terms_1d[1].target_slot = 3;
    afars.terms_1d[1].y_knots_fp16 = fp16_arr([-0.15, 0.0, 0.15, 0.0, 0.0]);
    afars.terms_1d[2].target_slot = 5;
    afars.terms_1d[2].y_knots_fp16 = fp16_arr([-0.10, 0.0, 0.10, 0.0, 0.0]);
    // Curve 1 (c1, default=1.0 -> u_anchor=+1.0!): drives slots 1 (K) and 2 (GLoop).
    afars.curves_1d[1] = ControlBusAfarsV5Wire::build_curve_1d_header(
        1,
        &[-1.0, 0.0, 1.0],
        2,
        &[1.0, 1.0],
        None,
        3,
        2,
    )
    .unwrap();
    afars.terms_1d[3].curve_idx = 1;
    afars.terms_1d[3].target_slot = 1;
    afars.terms_1d[3].y_knots_fp16 = fp16_arr([-0.12, -0.06, 0.0, 0.0, 0.0]);
    afars.terms_1d[4].curve_idx = 1;
    afars.terms_1d[4].target_slot = 2;
    afars.terms_1d[4].y_knots_fp16 = fp16_arr([-0.25, -0.12, 0.0, 0.0, 0.0]);
    // Curve 2 (c2, default=0.0 -> u_anchor=-1.0!): drives slot 3 (FbPsi).
    afars.curves_1d[2] = ControlBusAfarsV5Wire::build_curve_1d_header(
        2,
        &[-1.0, 0.0, 1.0],
        0,
        &[1.0, 1.0],
        None,
        5,
        1,
    )
    .unwrap();
    afars.terms_1d[5].curve_idx = 2;
    afars.terms_1d[5].target_slot = 3;
    afars.terms_1d[5].y_knots_fp16 = fp16_arr([0.0, 0.15, 0.30, 0.0, 0.0]);

    afars.hdr.num_dyn_terms = 1;
    afars.dyn_terms[0].target_slot = 4;
    afars.dyn_terms[0].dyn_ch = 0;
    afars.dyn_terms[0].weight_fp16 = fp16_val(0.05);
    a0.control_bus = afars;

    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 10,
        ext_ring_lines: 4,
        ext_ring_format: 1,
        declared_max_delay_48k: 200,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 1_500.0,
        switch_xfade_samples: 64,
        content_hash_prefix: [1, 2, 3, 4, 5, 6, 7, 8],
        controls: &controls,
        tsyn: &tsyn,
        arena0: &a0,
        arena1: Some(&a1),
        arena2: Some(&a2),
        arena3: Some(&a3),
    })
    .expect("encode full pipeline ultra v5 fixture")
}

pub(crate) fn run_no_alloc_lite(
    lite_bytes: &[u8],
    in_l: &[f32; 64],
    in_r: &[f32; 64],
) -> ([f32; 64], [f32; 64], [f32; 64], [f32; 64]) {
    let mut out_l_open = [0.0_f32; 64];
    let mut out_r_open = [0.0_f32; 64];
    let mut out_l_pre = [0.0_f32; 64];
    let mut out_r_pre = [0.0_f32; 64];

    for (pass, (dst_l, dst_r)) in [
        (&mut out_l_open, &mut out_r_open),
        (&mut out_l_pre, &mut out_r_pre),
    ]
    .into_iter()
    .enumerate()
    {
        let mut cold_tail = [SonaColdTail::<DefaultMathBackend>::empty()];
        let mut descs = [ControlClampDescriptor::empty(); 8];
        let (mut raw, mut clamped, mut norm, mut switches) =
            ([0.0_f32; 8], [0.0_f32; 8], [0.0_f32; 8], [0_u8; 8]);
        let tsyn_rows = [TempoSyncEntryWire::new_zeroed(); 4];
        let mut transport_fp16_q0 = [0_u16; 1_024 * 4];
        let mut transport_sch_q0 = [0.0_f32; 512];

        let ctrl = ControlBusBacking::from_slices(
            &mut descs,
            &mut raw,
            &mut clamped,
            &mut norm,
            &mut switches,
            &tsyn_rows,
        )
        .expect("stack ctrl backing");
        let backing = SonaVmBacking {
            control_bus: ctrl,
            refl_ext_ring: &mut [],
            transport_ext_fp16: [&mut transport_fp16_q0, &mut [], &mut [], &mut []],
            transport_ext_f32: [&mut [], &mut [], &mut [], &mut []],
            transport_schroeder: [&mut transport_sch_q0, &mut [], &mut [], &mut []],
            cold_tail: &mut cold_tail,
        };
        let mut vm = if pass == 0 {
            SonaVm::<DefaultMathBackend>::open_dnam_bin(lite_bytes, Tier::Lite, 48_000.0, backing)
        } else {
            SonaVm::<DefaultMathBackend>::open_dnam_bin_prevalidated(
                lite_bytes,
                Tier::Lite,
                48_000.0,
                backing,
            )
        }
        .expect("no-alloc lite VM open");
        vm.process_block(in_l, in_r, dst_l, dst_r)
            .expect("no-alloc lite process_block");
    }

    (out_l_open, out_r_open, out_l_pre, out_r_pre)
}

fn build_q_matrix_so4(theta: f32) -> [[f32; 4]; 4] {
    let (s, c) = theta.sin_cos();
    [
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, c, -s],
        [0.0, 0.0, s, c],
    ]
}

fn mat4_mul_vec(m: &[[f32; 4]; 4], v: &[f32; 4]) -> [f32; 4] {
    core::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] + m[i][3] * v[3])
}

pub(crate) fn build_so4_qbuyer_pair(theta: f32) -> (Vec<u8>, Vec<u8>) {
    let q = build_q_matrix_so4(theta);
    let in_mid = [0.40_f32, 0.16, 0.36, 0.12];
    let pre_ro = [0.25_f32, -0.20, 0.18, -0.15];
    let dir_ro = [0.30_f32, -0.24, 0.22, -0.18];

    let build_arena = |im: [f32; 4], pr: [f32; 4], dr: [f32; 4]| -> Arena0LiteWire {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.strip_0.w_in_mid_fp16 = fp16_arr(im);
        a0.strip_0.stages_l[0].log2_fc_hz = le_f32([10.0; 4]);
        a0.strip_0.stages_l[0].k_fp16 = fp16_arr([0.707; 4]);
        a0.strip_0.stages_l[0].c_lp_fp16 = fp16_arr([0.5; 4]);
        a0.strip_0.stages_l[0].c_u_fp16 = fp16_arr([1.0; 4]);
        a0.strip_0.stages_s[0].lin_mix_fp16 = fp16_arr([1.0; 4]);
        for l in 0..4 {
            a0.strip_0.w_ro_lr_f32[0][l] = F32::new(pr[l]);
            a0.strip_0.w_ro_lr_f32[1][l] = F32::new(pr[l]);
            a0.strip_0.w_ro_lr_f32[0][16 + l] = F32::new(dr[l]);
            a0.strip_0.w_ro_lr_f32[1][16 + l] = F32::new(dr[l]);
        }
        a0.reflections_lite.delay_samples_48k[0] = F32::new(2.0);
        a0.reflections_lite.gain_l_f32[0] = F32::new(0.25);
        a0.reflections_lite.gain_r_f32[0] = F32::new(0.25);
        a0.transport_lite.delay_samples = le_f32([16.0; 4]);
        a0.transport_lite.g_loop = F32::new(0.25);
        a0.transport_lite.input_gains_fp16 = fp16_arr([0.25; 4]);
        a0.transport_lite.wet_tap_l_fp16 = fp16_arr([0.20; 4]);
        a0.transport_lite.wet_tap_r_fp16 = fp16_arr([0.20; 4]);
        a0.transport_lite.sigma_knee_fp16 = fp16_val(0.9);
        a0.meta_and_pooled_pq.g_di_lr = le_f32([0.02, 0.02]);
        a0
    };

    let a_orig = build_arena(in_mid, pre_ro, dir_ro);
    let a_rot = build_arena(
        mat4_mul_vec(&q, &in_mid),
        mat4_mul_vec(&q, &pre_ro),
        mat4_mul_vec(&q, &dir_ro),
    );
    (
        encode_lite_fixture(&a_orig, DNBN_FLAG_STEREO_OUT, &[]),
        encode_lite_fixture(&a_rot, DNBN_FLAG_STEREO_OUT, &[]),
    )
}
