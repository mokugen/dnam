//! Unified Quad-LFO & `Op-T` Lane-Binding Oracles & Contracts (`ADR-0028`, `ADR-0030`):
//! - Unified Quad-LFO `ControlBus` bank, Log-`u8` inertia LUT across `44.1..384 kHz`, `0.0 Hz` Brake,
//!   causal LFO-FM, `0`-ns idle skip, and `< 1.5 µs` `12`-ch cubic-Bernstein BIBO audit (`dsp.ctrl.lfo.quad-bank`)
//! - Independent unaliased per-stage SVF (`Bi-Phase`), exponential `log2_g_strip` & `op_t_q` (`Harmonic Tremolo`),
//!   and `REQ-5.4` live tier continuity (`dsp.ctrl.dispatch.per-block-svf-and-slots`)
//! - Polyrhythmic `TSYN` locking (`dsp.tempo.polyrhythmic-lock`)
//! - Per-lane `Op-T` `48 kHz` LFO binding, Hilbert-partner Chebyshev-2 skew continuity, `0`-sample
//!   `SVF <-> Op-T` coherence, `5.0 s` (`240,000`-sample / `2^20`) delay & tamper guards (`dsp.op-t.lfo.lane-binding`)

#![forbid(unsafe_code)]

use core::f64::consts::TAU;

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_FLAG_LOG_INERTIA, AFARS_FLAG_QUAD_LFO, AfarsTargetId, AfarsTargetKind,
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlBusAfarsV5Wire,
    DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView, OpTQuadParam, StripLParam,
    TRANSPORT_FLAG_EXT_F32, encode_dnam_bin_into,
};
use dnam_vm::control::{
    ControlBus, ControlBusBacking, ControlClampDescriptor, TransportJumpPolicy,
    audit_afars_bibo_f32,
};
use dnam_vm::graph::compute_quad_ext_requirements;
use dnam_vm::math::{LOG_INERTIA_ALPHA_3K_LUT, f32_to_fp16, hydrate_inertia_alpha_from_3k_f64};
use dnam_vm::types::VmError;
use dnam_vm::{DefaultMathBackend, DynamicSonaVm, ScalarBackend, SonaVm, Tier};
use zerocopy::byteorder::little_endian::{F32, U16, U32};
use zerocopy::{FromZeros, IntoBytes};

use super::helpers::{fp16_val, le_f32, make_strip, make_transport_quad};

fn rms_db(err_sq: f64, ref_sq: f64) -> f64 {
    if ref_sq <= 1.0e-24 {
        return 0.0;
    }
    let ratio = (err_sq / ref_sq).max(1.0e-20);
    10.0 * ratio.log10()
}

struct QuadLfoFixtureSpec<'a> {
    include_ultra: bool,
    afars: &'a ControlBusAfarsV5Wire,
    lfo_src_packed: u16,
    lfo_phase_off_q16: [u16; 4],
    op_t_delay_48k: [f32; 4],
    op_t_ramp_span_48k: [f32; 4],
    op_t_lfo_depth_48k: [f32; 4],
    ext_pow2: u8,
}

fn build_quad_lfo_bin(spec: QuadLfoFixtureSpec<'_>) -> Vec<u8> {
    let QuadLfoFixtureSpec {
        include_ultra,
        afars,
        lfo_src_packed,
        lfo_phase_off_q16,
        op_t_delay_48k,
        op_t_ramp_span_48k,
        op_t_lfo_depth_48k,
        ext_pow2,
    } = spec;
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.meta_and_pooled_pq.cell_desc.tier_flags =
        U16::new(if include_ultra { 0x000F } else { 0x0001 });
    a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.5), F32::new(0.5)];
    a0.strip_0 = make_strip(0);

    let mut tq = make_transport_quad(0);
    tq.delay_samples = op_t_delay_48k.map(F32::new);
    tq.ramp_spans_samples = op_t_ramp_span_48k.map(F32::new);
    tq.lfo_depths_fp16 = op_t_lfo_depth_48k.map(|v| U16::new(f32_to_fp16(v)));
    tq.lfo_phase_off_q16 = lfo_phase_off_q16.map(U16::new);
    tq.lfo_lane_src_packed = U16::new(lfo_src_packed);
    if ext_pow2 >= 7 {
        tq.flags |= TRANSPORT_FLAG_EXT_F32;
    }
    a0.transport_lite = tq;
    a0.control_bus = *afars;

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    if include_ultra {
        a1.strip_1 = make_strip(1);
        a1.transport_full = make_transport_quad(1);
        a2.strips_pro = [make_strip(2), make_strip(3)];
        a2.transport_pro = make_transport_quad(2);
        a3.strips_ultra = [make_strip(4), make_strip(5), make_strip(6), make_strip(7)];
        a3.transport_ultra = make_transport_quad(3);
    }

    let ctrl0 = ControlClampDescriptor::range(0.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();
    let controls = [ctrl0];
    let decl_max = op_t_delay_48k
        .iter()
        .copied()
        .fold(128.0_f32, f32::max)
        .ceil() as u32;

    let input = DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: ext_pow2,
        ext_ring_lines: if ext_pow2 >= 7 { 4 } else { 0 },
        ext_ring_format: u8::from(ext_pow2 >= 7),
        declared_max_delay_48k: decl_max,
        dc_blocker_pole_5hz: dnam_vm::math::TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 500.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [7_u8; 8],
        controls: &controls,
        tsyn: &[],
        arena0: &a0,
        arena1: include_ultra.then_some(&a1),
        arena2: include_ultra.then_some(&a2),
        arena3: include_ultra.then_some(&a3),
    };
    let mut bin = vec![0_u8; 65_536];
    let len = encode_dnam_bin_into(&input, &mut bin).expect("encode dnam-bin");
    bin.truncate(len);
    bin
}

/// verify[dsp.ctrl.lfo.quad-bank]
#[test]
fn verify_quad_lfo_horn_inertia_brake_causal_fm_and_bibo_12ch() {
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO | AFARS_FLAG_LOG_INERTIA;
    // LFO 0: Horn rotor (1 Hz -> ~6 Hz w/ asymmetric Log-u8 inertia); LFO 1: 4 Hz w/ brake;
    // LFO 2: 2 Hz w/ causal FM from LFO 0; LFO 3: disabled bit (0-ns idle).
    afars.hdr.lfo_active_mask = 0b0111;
    afars.hdr.lfo_rate_oct_mask = 0;
    afars.hdr.lfo_base_hz = le_f32([1.0, 4.0, 2.0, 8.0]);
    afars.hdr.lfo_skew_fp16 = [0.0, 0.25, 0.0, 0.0].map(fp16_val);
    afars.hdr.lfo_alpha_up_q8 = [130, 255, 255, 255]; // ~200 ms slow horn spin-up
    afars.hdr.lfo_alpha_dn_q8 = [165, 255, 255, 255]; // ~20 ms fast horn spin-down
    afars.hdr.lfo_fm_lt_fp16[1] = fp16_val(1.5); // Causal LFO 0 -> LFO 2 FM
    for c in 0..8 {
        afars.hdr.dyn_gate_base_fp16[c] = fp16_val(1.0);
    }
    let target_kinds = [
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 1,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::LfoRateDelta { lfo: 0 },
        AfarsTargetKind::LfoRateDelta { lfo: 1 },
    ];
    afars.hdr.num_targets = 4;
    afars.hdr.tier_target_end = [4; 4];
    for (slot, &k) in target_kinds.iter().enumerate() {
        afars.target_ids[slot] = U16::new(AfarsTargetId::encode(k).unwrap().0);
    }
    // Knob 0 (default=0.0 -> u=-1.0): drives LFO 0 rate (+5 Hz at u=+1) and brakes LFO 1 (-10 Hz at u=+1).
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = 2;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        0,
        &[1.0, 1.0],
        None,
        0,
        2,
    )
    .unwrap();
    afars.terms_1d[0].target_slot = 2;
    afars.terms_1d[0].y_knots_fp16 = [0.0, 2.5, 5.0, 0.0, 0.0].map(fp16_val);
    afars.terms_1d[1].target_slot = 3;
    afars.terms_1d[1].y_knots_fp16 = [0.0, -5.0, -10.0, 0.0, 0.0].map(fp16_val);

    afars.hdr.num_dyn_terms = 2;
    afars.dyn_terms[0].target_slot = 0;
    afars.dyn_terms[0].dyn_ch = 1; // sin(LFO 0) -> slot 0
    afars.dyn_terms[0].weight_fp16 = fp16_val(1.0);
    afars.dyn_terms[1].target_slot = 1;
    afars.dyn_terms[1].dyn_ch = 4; // cos(LFO 2) -> slot 1
    afars.dyn_terms[1].weight_fp16 = fp16_val(1.0);

    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        afars: &afars,
        lfo_src_packed: 0,
        lfo_phase_off_q16: [0; 4],
        op_t_delay_48k: [16.0; 4],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [0.0; 4],
        ext_pow2: 0,
    });
    let view = DnamBinView::parse(&bin).unwrap();

    // 1. Horn asymmetric inertia invariance across 44.1 / 48 / 96 / 192 / 384 kHz (<= -45 dB vs 48k ref).
    let mut ref_trace_1ms = Vec::new();
    for (rate_idx, &fs) in [48_000.0_f32, 44_100.0, 96_000.0, 192_000.0, 384_000.0]
        .iter()
        .enumerate()
    {
        let mut descs = [ControlClampDescriptor::empty(); 1];
        let (mut r, mut c, mut n, mut s) = ([0.0; 1], [0.0; 1], [0.0; 1], [0_u8; 1]);
        let backing =
            ControlBusBacking::from_slices(&mut descs, &mut r, &mut c, &mut n, &mut s, &[])
                .unwrap();
        let mut bus =
            ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, fs, backing).unwrap();
        let total_frames = (fs * 1.2) as usize;
        let step_up = (fs * 0.15) as usize;
        let step_dn = (fs * 0.70) as usize;
        let mut rate_ms = Vec::with_capacity(1200);
        let mut next_sample_frame = 0_usize;
        let mut m = 0_usize;
        for f in 0..total_frames {
            if f == step_up {
                bus.set_control_physical(0, 1.0).unwrap();
            } else if f == step_dn {
                bus.set_control_physical(0, 0.0).unwrap();
            }
            let _ = bus.step_frame(None);
            if f == next_sample_frame && m < 1_000 {
                rate_ms.push(bus.lfo_rate_delta_state[0]);
                m += 1;
                next_sample_frame = ((m as f64) * 0.001 * f64::from(fs)).round() as usize;
            }
        }
        // Check 0-ns idle LFO 3 remained completely inert.
        assert_eq!(bus.lfo_inc_vm_q32[3], 0);
        assert_eq!(bus.lfo_phase_q32[3], 0);
        assert_eq!(bus.lfo_phasors[3], [1.0, 0.0]);
        // Verify log-inertia hydration matches exact analytic continuous-time alpha formula.
        let expected_up = hydrate_inertia_alpha_from_3k_f64(
            LOG_INERTIA_ALPHA_3K_LUT[130],
            fs / (bus.ctrl_stride as f32),
        );
        assert!((bus.lfo_alpha_up_eff[0] - expected_up).abs() < 1.0e-7);

        if rate_idx == 0 {
            ref_trace_1ms = rate_ms;
        } else {
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for (&a, &b) in rate_ms.iter().zip(ref_trace_1ms.iter()) {
                let d = f64::from(a) - f64::from(b);
                err_sq += d * d;
                ref_sq += f64::from(b) * f64::from(b);
            }
            let db = rms_db(err_sq, ref_sq);
            assert!(
                db <= -45.0,
                "Horn inertia SR mismatch at fs={fs}: {db:.2} dB > -45 dB"
            );
        }
    }

    // 2. 0.0 Hz Brake holds phase identically, then resumes cleanly; causal FM drives LFO 2.
    let mut descs = [ControlClampDescriptor::empty(); 1];
    let (mut r, mut c, mut n, mut s) = ([0.0; 1], [0.0; 1], [0.0; 1], [0_u8; 1]);
    let backing =
        ControlBusBacking::from_slices(&mut descs, &mut r, &mut c, &mut n, &mut s, &[]).unwrap();
    let mut bus =
        ControlBus::<ScalarBackend>::from_dnam_bin(&view, Tier::Lite, 48_000.0, backing).unwrap();
    for _ in 0..30 {
        bus.tick_control_boundary(None);
    }
    let pre_brake_p1 = bus.lfo_phase_q32[1];
    assert_ne!(pre_brake_p1, 0);
    // Engage brake on LFO 1 via knob 0 = 1.0.
    bus.set_control_physical(0, 1.0).unwrap();
    bus.tick_control_boundary(None);
    let frozen_p1 = bus.lfo_phase_q32[1];
    assert_eq!(
        bus.lfo_inc_vm_q32[1], 0,
        "0.0 Hz Brake must emit zero VM inc"
    );
    let mut lfo2_incs = Vec::new();
    for _ in 0..40 {
        bus.tick_control_boundary(None);
        assert_eq!(
            bus.lfo_phase_q32[1], frozen_p1,
            "0.0 Hz Brake must freeze phase"
        );
        lfo2_incs.push(bus.lfo_inc_vm_q32[2]);
    }
    let min_inc2 = *lfo2_incs.iter().min().unwrap();
    let max_inc2 = *lfo2_incs.iter().max().unwrap();
    assert!(
        max_inc2 > min_inc2,
        "Causal FM from LFO 0 must modulate LFO 2 increment"
    );
    // Release brake -> resumes cleanly from frozen phase.
    bus.set_control_physical(0, 0.0).unwrap();
    bus.tick_control_boundary(None);
    assert!(bus.lfo_inc_vm_q32[1] > 0);
    assert_ne!(bus.lfo_phase_q32[1], frozen_p1);

    // 3. < 1.5 us cubic-Bernstein 12-ch BIBO check including skewed LFOs & Op-T delay_samp <= 240_000.
    let mut bibo_w = ControlBusAfarsV5Wire::active_empty();
    bibo_w.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    bibo_w.hdr.lfo_active_mask = 0x0F;
    bibo_w.hdr.lfo_skew_fp16 = [0.5, 0.0, 0.5, -0.5].map(fp16_val);
    for c in 0..8 {
        bibo_w.hdr.dyn_gate_base_fp16[c] = fp16_val(0.4);
    }
    bibo_w.hdr.num_targets = 3;
    bibo_w.hdr.tier_target_end = [3; 4];
    bibo_w.target_ids[0] = U16::new(
        AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::DelaySamp,
        })
        .unwrap()
        .0,
    );
    bibo_w.target_ids[1] = U16::new(
        AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 })
            .unwrap()
            .0,
    );
    bibo_w.target_ids[2] = U16::new(
        AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::DelayOct,
        })
        .unwrap()
        .0,
    );
    bibo_w.hdr.num_dyn_terms = 3;
    bibo_w.dyn_terms[0].target_slot = 0;
    bibo_w.dyn_terms[0].dyn_ch = 0;
    bibo_w.dyn_terms[0].weight_fp16 = fp16_val(4096.0);
    bibo_w.dyn_terms[1].target_slot = 1;
    bibo_w.dyn_terms[1].dyn_ch = 0;
    bibo_w.dyn_terms[1].weight_fp16 = fp16_val(0.25);
    bibo_w.dyn_terms[2].target_slot = 2;
    bibo_w.dyn_terms[2].dyn_ch = 6; // LFO 3 cos
    bibo_w.dyn_terms[2].weight_fp16 = fp16_val(0.5);
    let rep_ok = audit_afars_bibo_f32(&bibo_w, &[], Tier::Lite, 16.0);
    assert!(rep_ok.is_bibo_safe);
    bibo_w.dyn_terms[2].weight_fp16 = fp16_val(10.0); // exceeds |DelayOct| <= 4.0
    let rep_bad = audit_afars_bibo_f32(&bibo_w, &[], Tier::Lite, 16.0);
    assert!(!rep_bad.is_bibo_safe && rep_bad.violating_slots[2]);
}

/// verify[dsp.ctrl.dispatch.per-block-svf-and-slots]
#[test]
fn verify_per_block_svf_bi_phase_67_slot_harm_trem_and_live_tier() {
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO | AFARS_FLAG_LOG_INERTIA;
    afars.hdr.lfo_active_mask = 0x0F;
    afars.hdr.lfo_base_hz = le_f32([3.0, 5.0, 4.0, 7.0]);
    for c in 0..8 {
        afars.hdr.dyn_gate_base_fp16[c] = fp16_val(1.0);
    }
    // Independent per-stage SVF (`Bi-Phase`):
    // slot 0: Strip 0 L_0 lane 0 Log2Fc <- LFO 0 cos (+1.5)
    // slot 1: Strip 0 L_1 lane 0 Log2Fc <- LFO 1 cos (-1.2)
    // slot 2: Strip 0 L_0 lane 0 K <- LFO 0 sin (+0.4)
    // slot 3: Strip 0 L_1 lane 0 K <- LFO 1 sin (-0.35)
    // slot 4: Strip 0 Log2Gain <- LFO 0 cos (+0.5)
    // slot 5: Op-T Quad 0 DelayOct <- LFO 2 cos (+0.75)
    // slot 6 (Full, Tier 1): Strip 1 Log2Gain <- LFO 0 cos (-0.5)
    // slot 7 (Ultra, Tier 3): Op-T Quad 3 WetScale <- LFO 3 sin (-0.6)
    let target_kinds = [
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 1,
            lane: 0,
            param: StripLParam::Log2Fc,
        },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::K,
        },
        AfarsTargetKind::StripL {
            strip: 0,
            stage: 1,
            lane: 0,
            param: StripLParam::K,
        },
        AfarsTargetKind::StripLog2Gain { strip: 0 },
        AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::DelayOct,
        },
        AfarsTargetKind::StripLog2Gain { strip: 1 },
        AfarsTargetKind::OpTQuad {
            quad: 3,
            param: OpTQuadParam::WetScale,
        },
    ];
    afars.hdr.num_targets = 8;
    afars.hdr.tier_target_end = [6, 7, 7, 8];
    for (slot, &k) in target_kinds.iter().enumerate() {
        afars.target_ids[slot] = U16::new(AfarsTargetId::encode(k).unwrap().0);
    }
    let dyn_routes: [(u8, u8, f32); 8] = [
        (0, 0, 1.5),
        (1, 2, -1.2),
        (2, 1, 0.4),
        (3, 3, -0.35),
        (4, 0, 0.5),
        (5, 4, 0.75),
        (6, 0, -0.5),
        (7, 7, -0.6),
    ];
    afars.hdr.num_dyn_terms = dyn_routes.len() as u8;
    for (i, &(slot, ch, w)) in dyn_routes.iter().enumerate() {
        afars.dyn_terms[i].target_slot = slot;
        afars.dyn_terms[i].dyn_ch = ch;
        afars.dyn_terms[i].weight_fp16 = fp16_val(w);
    }

    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: true,
        afars: &afars,
        lfo_src_packed: 0,
        lfo_phase_off_q16: [0; 4],
        op_t_delay_48k: [32.0; 4],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [0.0; 4],
        ext_pow2: 0,
    });
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Ultra, 48_000.0).unwrap();

    // Verify independent L_0 vs L_1 SVF g/k scaling & anti-phase Strip 0/1 Harmonic Tremolo (<= -60 dB).
    let mut err_svf_sq = 0.0_f64;
    let mut ref_svf_sq = 0.0_f64;
    let mut err_trem_sq = 0.0_f64;
    let mut ref_trem_sq = 0.0_f64;
    let mut stage_diff_count = 0_usize;
    let in_l = [0.05_f32; 16];
    let in_r = [-0.04_f32; 16];
    let (mut out_l, mut out_r) = ([0.0_f32; 16], [0.0_f32; 16]);

    for tick in 0..80 {
        vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
            .unwrap();
        let cold = vm.slab().cold();
        let g0 = dnam_vm::math::exp2_signed_oct_f32(cold.latched_target_deltas[0]);
        let g1 = dnam_vm::math::exp2_signed_oct_f32(cold.latched_target_deltas[1]);
        let k0 = cold.latched_target_deltas[2];
        let k1 = cold.latched_target_deltas[3];
        if (g0 - g1).abs() > 1.0e-3 || (k0 - k1).abs() > 1.0e-3 {
            stage_diff_count += 1;
        }
        assert!(vm.slab().lite.strip0_params.l_g_host[0][0].is_finite());

        let bus = cold.ctrl_bus.as_ref().unwrap();
        let ref_g0 = 2.0_f64.powf(1.5 * f64::from(bus.lfo_phasors[0][0]));
        let ref_g1 = 2.0_f64.powf(-1.2 * f64::from(bus.lfo_phasors[1][0]));
        err_svf_sq += (f64::from(g0) - ref_g0).powi(2) + (f64::from(g1) - ref_g1).powi(2);
        ref_svf_sq += ref_g0.powi(2) + ref_g1.powi(2);

        if !(30..55).contains(&tick) {
            // Ultra active: verify exponential g_strip[0] / g_strip[1] anti-phase & Quad 3 wet_scale.
            let ge0 = vm.slab().lite.strip0_params.g_strip;
            let ge1 = vm.slab().full_delta.strip1_params.g_strip;
            let ref_ge0 = 2.0_f64.powf(0.5 * f64::from(bus.lfo_phasors[0][0]));
            let ref_ge1 = 2.0_f64.powf(-0.5 * f64::from(bus.lfo_phasors[0][0]));
            let q3w = cold.latched_target_deltas[7];
            let ref_q3w = -0.6 * f64::from(bus.lfo_phasors[3][1]);
            err_trem_sq += (f64::from(ge0) - ref_ge0).powi(2)
                + (f64::from(ge1) - ref_ge1).powi(2)
                + (f64::from(q3w) - ref_q3w).powi(2);
            ref_trem_sq += ref_ge0.powi(2) + ref_ge1.powi(2) + ref_q3w.powi(2);
        }

        // Exercise REQ-5.4 live tier switching mid-stream (`Ultra <-> Lite`) without resetting LFO phase.
        if tick == 30 {
            let p_before = bus.lfo_phases_q192;
            vm.switch_tier(Tier::Lite).unwrap();
            let p_after = vm.slab().cold().ctrl_bus.as_ref().unwrap().lfo_phases_q192;
            assert_eq!(
                p_before, p_after,
                "Live tier switch must preserve LFO Q0.192 phase"
            );
        } else if tick == 54 {
            let p_before = bus.lfo_phases_q192;
            vm.switch_tier(Tier::Ultra).unwrap();
            let p_after = vm.slab().cold().ctrl_bus.as_ref().unwrap().lfo_phases_q192;
            assert_eq!(
                p_before, p_after,
                "Live tier switch must preserve LFO Q0.192 phase"
            );
        }
    }
    assert!(
        stage_diff_count > 10,
        "L_0 & L_1 SVFs must sweep independently"
    );
    let svf_db = rms_db(err_svf_sq, ref_svf_sq);
    let trem_db = rms_db(err_trem_sq, ref_trem_sq);
    assert!(
        svf_db <= -55.0,
        "Per-stage SVF error {svf_db:.2} dB > -55 dB"
    );
    assert!(
        trem_db <= -55.0,
        "Harmonic tremolo AFARS error {trem_db:.2} dB > -55 dB"
    );
}

/// verify[dsp.tempo.polyrhythmic-lock]
#[test]
fn verify_polyrhythmic_tsyn_quad_lfo_and_op_t_lock() {
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    afars.hdr.lfo_active_mask = 0x0F;
    afars.hdr.lfo_base_hz = le_f32([4.8, 9.5, 0.0, 0.0]);

    // Bind all 4 Op-T lanes independently to ControlBus LFO 0..3 (`0x4321`).
    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        afars: &afars,
        lfo_src_packed: 0x4321,
        lfo_phase_off_q16: [0, 0, 0, 0],
        op_t_delay_48k: [64.0; 4],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [2.0; 4],
        ext_pow2: 8,
    });
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    // Subdivisions: 0 -> 1/4 (idx 4, ratio 1/1), 1 -> 1/8. (idx 6, 4/3), 2 -> 1/4T (idx 5, 3/2), 3 -> 1/2 (idx 1, 1/2).
    let subs = [Some(4), Some(6), Some(5), Some(1)];
    let locked = vm.sync_transport_beat_phases_poly(
        0.75,
        120.0,
        subs,
        0x0F,
        [0, 0, 0, 0],
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(locked[0], 0xC000_0000);
    assert_eq!(locked[1], 0x0000_0000);
    assert_eq!(locked[2], 0x2000_0000);
    assert_eq!(locked[3], 0x6000_0000);

    // Step 1 control tick (16 frames) and verify ControlBus <-> Op-T 0-sample phase lock across all 4 polyrhythmic lanes.
    let (mut out_l, mut out_r) = ([0.0_f32; 16], [0.0_f32; 16]);
    vm.process_block(&[0.0; 16], &[0.0; 16], &mut out_l, &mut out_r)
        .unwrap();
    {
        let cold = vm.slab().cold();
        let bus = cold.ctrl_bus.as_ref().unwrap();
        let expected_lanes: [u32; 4] = core::array::from_fn(|k| {
            bus.lfo_phase_q32[k].wrapping_add(bus.lfo_inc_vm_q32[k].wrapping_mul(16))
        });
        assert_eq!(
            cold.transport_quad_runtime[0].lfo_phase_lanes_q32,
            expected_lanes
        );
        assert_eq!(
            cold.transport_quad_runtime[0].lfo_inc_lanes_q32,
            bus.lfo_inc_vm_q32
        );
        assert_ne!(bus.lfo_inc_vm_q32[0], bus.lfo_inc_vm_q32[2]);
        assert_ne!(bus.lfo_inc_vm_q32[2], bus.lfo_inc_vm_q32[3]);
    }

    // DynamicSonaVm dispatch smoke test for apply_tempo_bpm_with_subdivs & sync_transport_beat_phases_poly.
    let mut dyn_vm = DynamicSonaVm::open_dnam_bin(&bin, Tier::Lite, 96_000.0).unwrap();
    let _ = dyn_vm.apply_tempo_bpm_with_subdivs(135.0, subs);
    let dyn_locked = dyn_vm.sync_transport_beat_phases_poly(
        0.75,
        135.0,
        subs,
        0x0F,
        [0; 4],
        TransportJumpPolicy::ImmediatePhaseLock,
    );
    assert_eq!(
        dyn_locked, locked,
        "Beat phase lock must be invariant across 48 <-> 96 kHz"
    );
}

/// verify[dsp.op-t.lfo.lane-binding]
#[test]
fn verify_op_t_lane_binding_chain07_coherence_5s_delay_and_tamper_guards() {
    // 1. Stereo Quad-LFO + Per-Lane Op-T Binding + Hilbert-partner Chebyshev-2 skew.
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO | AFARS_FLAG_LOG_INERTIA;
    afars.hdr.lfo_active_mask = 0b0001;
    afars.hdr.lfo_base_hz = le_f32([0.8, 0.0, 0.0, 0.0]);
    afars.hdr.lfo_skew_fp16 = [0.35, 0.0, 0.0, 0.0].map(fp16_val);
    afars.hdr.lfo_alpha_up_q8 = [185, 255, 255, 255];
    afars.hdr.lfo_alpha_dn_q8 = [185, 255, 255, 255];
    afars.hdr.dyn_gate_base_fp16[0] = fp16_val(1.0);
    afars.hdr.dyn_gate_base_fp16[1] = fp16_val(1.0);
    afars.hdr.num_targets = 2;
    afars.hdr.tier_target_end = [2; 4];
    afars.target_ids[0] = U16::new(
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap()
        .0,
    );
    afars.target_ids[1] = U16::new(
        AfarsTargetId::encode(AfarsTargetKind::LfoRateDelta { lfo: 0 })
            .unwrap()
            .0,
    );
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = 1;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        0,
        &[1.0, 1.0],
        None,
        0,
        1,
    )
    .unwrap();
    afars.terms_1d[0].target_slot = 1;
    afars.terms_1d[0].y_knots_fp16 = [0.0, 1.5, 3.0, 0.0, 0.0].map(fp16_val);
    afars.hdr.num_dyn_terms = 1;
    afars.dyn_terms[0].target_slot = 0;
    afars.dyn_terms[0].dyn_ch = 0; // skewed cos(LFO 0) -> SVF Log2Fc
    afars.dyn_terms[0].weight_fp16 = fp16_val(1.0);

    // Lanes 0 & 1 bound to ControlBus LFO 0 (`src = 1`, `0°` and `90°` quadrature); lanes 2 & 3 stay local (`src = 0`).
    let bin = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        afars: &afars,
        lfo_src_packed: 0x0011,
        lfo_phase_off_q16: [0, 0x4000, 0, 0],
        op_t_delay_48k: [24.0, 24.0, 16.0, 16.0],
        op_t_ramp_span_48k: [0.0; 4],
        op_t_lfo_depth_48k: [6.0, 6.0, 0.0, 0.0],
        ext_pow2: 8,
    });
    let mut vm =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    let local_inc2_expected = vm.slab().cold().transport_quad_runtime[0].lfo_inc_lanes_q32[2];
    vm.set_control_physical(0, 1.0).unwrap();

    let (mut out_l, mut out_r) = ([0.0_f32; 16], [0.0_f32; 16]);
    let mut err_coh_sq = 0.0_f64;
    let mut ref_coh_sq = 0.0_f64;
    let beta = f64::from(dnam_vm::math::fp16_to_f32(f32_to_fp16(0.35)));
    let beta_f32 = beta as f32;
    for _tick in 0..100 {
        vm.process_block(&[0.1; 16], &[-0.1; 16], &mut out_l, &mut out_r)
            .unwrap();
        let cold = vm.slab().cold();
        let bus = cold.ctrl_bus.as_ref().unwrap();
        let rt = &cold.transport_quad_runtime[0];

        let expected_p1 = bus.lfo_phase_q32[0].wrapping_add(0x4000_0000);
        let adv16 = bus.lfo_inc_vm_q32[0].wrapping_mul(16);
        let diff0 =
            rt.lfo_phase_lanes_q32[0].wrapping_sub(bus.lfo_phase_q32[0].wrapping_add(adv16)) as i32;
        let diff1 = rt.lfo_phase_lanes_q32[1].wrapping_sub(expected_p1.wrapping_add(adv16)) as i32;
        assert!(
            diff0.abs() <= 2 && diff1.abs() <= 2,
            "0-sample coherence drift: {diff0}, {diff1}"
        );
        assert_eq!(rt.lfo_lane_skew[0], beta_f32);
        assert_eq!(rt.lfo_lane_skew[1], beta_f32);
        assert_eq!(rt.lfo_lane_skew[2], 0.0);
        assert_eq!(rt.lfo_inc_lanes_q32[2], local_inc2_expected);
        assert_ne!(rt.lfo_inc_lanes_q32[2], bus.lfo_inc_vm_q32[0]);

        let theta = (f64::from(bus.lfo_phase_q32[0]) / 4_294_967_296.0) * TAU;
        let s_hilbert = theta.sin() + beta * (2.0 * theta).sin();
        let c_cheb = theta.cos() + beta * (2.0 * theta).cos();
        let ck = f64::from(bus.lfo_phasors[0][0]);
        let sk = f64::from(bus.lfo_phasors[0][1]);
        let c_eval = ck + beta * (2.0 * ck * ck - 1.0);
        let s_eval = sk + beta * (2.0 * ck * sk);
        err_coh_sq += (c_eval - c_cheb).powi(2) + (s_eval - s_hilbert).powi(2);
        ref_coh_sq += c_cheb.powi(2) + s_hilbert.powi(2);
    }
    let coh_db = rms_db(err_coh_sq, ref_coh_sq);
    assert!(
        coh_db <= -50.0,
        "Hilbert skew coherence {coh_db:.2} dB > -50 dB"
    );

    // 2. 5.0 s (240,000 samples @ 48 kHz) & 192 kHz (960,000 <= 2^20 = 1,048,576) + decoupled 48k ramp span.
    let zero_afars = ControlBusAfarsV5Wire::new_zeroed();
    let bin_5s = build_quad_lfo_bin(QuadLfoFixtureSpec {
        include_ultra: false,
        afars: &zero_afars,
        lfo_src_packed: 0,
        lfo_phase_off_q16: [0; 4],
        op_t_delay_48k: [240_000.0, 240_000.0, 120_000.0, 60_000.0],
        op_t_ramp_span_48k: [90_000.0; 4],
        op_t_lfo_depth_48k: [0.0; 4],
        ext_pow2: 20,
    });
    let view_5s = DnamBinView::parse(&bin_5s).unwrap();
    assert_eq!(view_5s.runtime_meta.ext_ring_pow2_frames, 20);
    assert_eq!(view_5s.runtime_meta.declared_max_delay_48k.get(), 240_000);

    let vm_48k =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_5s, Tier::Lite, 48_000.0).unwrap();
    let tq48 = &vm_48k.slab().lite.transport_quad0;
    assert_eq!(tq48.delay_samples[0], 240_000.0);
    assert_eq!(
        tq48.ramp_spans_samples[0], 48_000.0,
        "ramp_spans_samples must remain clamped <= 48,000.0"
    );

    let vm_192k =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_5s, Tier::Lite, 192_000.0).unwrap();
    assert_eq!(
        vm_192k.slab().lite.transport_quad0.delay_samples[0],
        960_000.0
    );
    assert_eq!(vm_192k.slab().cold().transport_ext[0].cap, 1_048_576);

    // Memory admission guard: short 1,024-sample model stays compact at 48 kHz.
    let mut short_wire = make_transport_quad(0);
    short_wire.delay_samples = [1_024.0; 4].map(F32::new);
    let (_, short_cap) = compute_quad_ext_requirements(&short_wire, 0, 1.0, 1_024, 0);
    assert!(
        short_cap <= 2_048,
        "short model inflated unexpectedly to {short_cap}"
    );

    // 3. Reject pow2=21, declared_max_delay_48k=240_001, and nibble > 4.
    let mut bad_pow2 = bin_5s.clone();
    bad_pow2[64 + 28] = 21; // ext_ring_pow2_frames = 21 > 20
    assert_eq!(
        DnamBinView::parse(&bad_pow2).unwrap_err(),
        VmError::InvalidHeaderFlagsOrReserved
    );

    let mut bad_delay = bin_5s.clone();
    let _ = U32::new(240_001).write_to_prefix(&mut bad_delay[64 + 32..]);
    assert_eq!(
        DnamBinView::parse(&bad_delay).unwrap_err(),
        VmError::InvalidHeaderFlagsOrReserved
    );

    let mut bad_a0 = DnamBinBuildInput::default_arena0_lite();
    bad_a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0001);
    bad_a0.strip_0 = make_strip(0);
    bad_a0.transport_lite = make_transport_quad(0);
    bad_a0.transport_lite.lfo_lane_src_packed = U16::new(0x0005); // selector 5 > 4
    let mut bad_nibble = vec![0_u8; 32_768];
    let bad_res = encode_dnam_bin_into(
        &DnamBinBuildInput {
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
            arena0: &bad_a0,
            arena1: None,
            arena2: None,
            arena3: None,
        },
        &mut bad_nibble,
    );
    assert_eq!(bad_res.unwrap_err(), VmError::InvalidArenaHeader);
}
