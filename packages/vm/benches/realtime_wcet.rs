//! Non-Criterion Real-Time WCET, Tail-Latency Jitter (`P50`/`P99`/`P99.9`/`Max`),
//! `ns/sample`, `x Real-Time @ 48 kHz`, and `% Single-Core CPU` benchmark (`benches/realtime_wcet.rs`).
//!
//! Run with:
//!   `cargo bench -p dnam-vm --bench realtime_wcet`

#![forbid(unsafe_code)]

use std::hint::black_box;
use std::time::Instant;

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AFARS_FLAG_QUAD_LFO, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
    DNBN_FLAG_STEREO_OUT, PIPE_CANONICAL_V5_SONA, SONA_META_AFARS_CONTROL_BUS, SONA_META_OS2X,
    SONA_META_TRANSPORT_LFO, SONA_META_TRANSPORT_TAP_GAINS, SonaV5AtomicStripWire, StripLParam,
    TRANSPORT_FLAG_EXT_F32, TransportReflectionBank16Wire,
};
use dnam_vm::math::{TANK_DC_BLOCKER_48K_F32, f32_to_fp16};
use dnam_vm::{
    Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlClampDescriptor,
    DefaultMathBackend, DnamBinBuildInput, DnamBinView, DynamicSonaVm, FtzDazGuard,
    SONA_FULL_HOT_DELTA_BYTES, SONA_LITE_HOT_BYTES, SONA_PRO_HOT_DELTA_BYTES,
    SONA_ULTRA_HOT_DELTA_BYTES, SonaHotSlab, Tier, TransportQuadWire, audit_afars_bibo_f32,
    encode_dnam_bin,
};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

fn le_f32<const N: usize>(vals: [f32; N]) -> [F32; N] {
    core::array::from_fn(|i| F32::new(vals[i]))
}

fn fp16_arr<const N: usize>(vals: [f32; N]) -> [U16; N] {
    core::array::from_fn(|i| U16::new(f32_to_fp16(vals[i])))
}

fn fp16_val(v: f32) -> U16 {
    U16::new(f32_to_fp16(v))
}

fn make_strip(idx: usize) -> SonaV5AtomicStripWire {
    let mut s = SonaV5AtomicStripWire::identity();
    let scale = 0.25 * (idx as f32);
    s.w_in_mid_fp16 = fp16_arr([0.22, -0.18, 0.24, -0.16]);
    s.w_in_side_fp16 = fp16_arr([0.06, -0.05, 0.05, -0.04]);
    if idx > 0 {
        s.w_hwy_mid_fp16 = fp16_arr([0.15, -0.10, 0.12, -0.08]);
        s.w_hwy_side_fp16 = fp16_arr([0.05, 0.04, -0.04, 0.03]);
    }
    s.stages_l[0].log2_fc_hz = le_f32([8.0 + scale, 9.0 + scale, 10.0 + scale, 11.0 + scale]);
    s.stages_l[0].k_fp16 = fp16_arr([0.70, 0.75, 0.80, 0.85]);
    s.stages_l[0].c_lp_fp16 = fp16_arr([0.35, 0.30, 0.25, 0.20]);
    s.stages_l[0].c_bp_fp16 = fp16_arr([0.20, 0.25, 0.20, 0.15]);
    s.stages_l[0].c_u_fp16 = fp16_arr([0.20, 0.18, 0.20, 0.22]);
    s.stages_d[0].tau_rel_inv_hz = le_f32([50.0, 60.0, 70.0, 80.0]);
    s.stages_d[0].tau_atk_inv_hz = le_f32([500.0, 600.0, 700.0, 800.0]);
    s.stages_d[0].stereo_link_fp16 = fp16_arr([0.15; 4]);
    s.stages_s[0].drive_fp16 = fp16_arr([0.30, 0.34, 0.28, 0.32]);
    s.stages_s[0].wf_mix_fp16 = fp16_arr([0.04; 4]);
    s.stages_s[0].lin_mix_fp16 = [U16::new(0); 4];
    s.stages_s[0].rect_sign_mask = U16::new(0b0101);
    s.stages_l[4].log2_fc_hz = le_f32([9.5, 10.2, 11.0, 11.8]);
    s.stages_l[4].k_fp16 = fp16_arr([0.35, 0.40, 0.45, 0.50]);
    s.stages_l[4].c_bp_fp16 = fp16_arr([0.30; 4]);
    s.stages_l[4].c_u_fp16 = fp16_arr([0.70; 4]);
    s.stages_l[5].log2_fc_hz = le_f32([10.0, 10.8, 11.5, 12.2]);
    s.stages_l[5].k_fp16 = fp16_arr([0.30, 0.35, 0.40, 0.45]);
    s.stages_l[5].c_lp_fp16 = fp16_arr([0.35; 4]);
    s.stages_l[5].c_u_fp16 = fp16_arr([0.65; 4]);
    for l in 0..4 {
        s.w_ro_lr_f32[0][l] = F32::new(0.04);
        s.w_ro_lr_f32[1][l] = F32::new(0.035);
        s.w_ro_lr_f32[0][16 + l] = F32::new(0.04);
        s.w_ro_lr_f32[1][16 + l] = F32::new(0.035);
        s.w_ro_lr_f32[0][24 + l] = F32::new(0.02);
        s.w_ro_lr_f32[1][24 + l] = F32::new(0.02);
    }
    s
}

fn make_refl_bank(bank_idx: usize) -> TransportReflectionBank16Wire {
    let mut b = TransportReflectionBank16Wire::new_zeroed();
    let base = 2.0 + 18.0 * (bank_idx as f32);
    for i in 0..16 {
        let sign = if (i & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        b.delay_samples_48k[i] = F32::new(base + (i as f32) * 1.25);
        b.damp_log2_fc_hz[i] = F32::new(11.5);
        b.gain_l_f32[i] = F32::new(0.025 * sign);
        b.gain_r_f32[i] = F32::new(-0.022 * sign);
    }
    b
}

fn make_quad(q: usize) -> TransportQuadWire {
    let base = 17.0 + 24.0 * (q as f32);
    TransportQuadWire {
        delay_samples: le_f32([base, base + 6.0, base + 12.0, base + 18.0]),
        ramp_spans_samples: le_f32([4.0, 5.0, 6.0, 7.0]),
        g_loop: F32::new(0.42),
        r_dc: F32::new(TANK_DC_BLOCKER_48K_F32),
        damp_pole: F32::new(0.25),
        lfo_rate_hz: F32::new(1.5 + 0.3 * (q as f32)),
        ramp_rate_hz: F32::new(0.8),
        reserved_52_56: F32::new(0.0),
        lfo_depths_fp16: fp16_arr([0.4; 4]),
        lfo_phase_off_q16: [
            U16::new(0),
            U16::new(0x4000),
            U16::new(0x8000),
            U16::new(0xC000),
        ],
        ramp_phase_off_q16: [
            U16::new(0x1000),
            U16::new(0x5000),
            U16::new(0x9000),
            U16::new(0xD000),
        ],
        input_gains_fp16: fp16_arr([0.35; 4]),
        wet_tap_l_fp16: fp16_arr([0.12, -0.10, 0.11, -0.09]),
        wet_tap_r_fp16: fp16_arr([-0.09, 0.11, -0.08, 0.12]),
        allpass_g_fp16: if q == 0 {
            fp16_arr([0.30, -0.25, 0.20, -0.15])
        } else {
            fp16_arr([0.0; 4])
        },
        fb_psi_fp16: fp16_val(0.22),
        sigma_knee_fp16: fp16_val(0.85),
        freeze_mix_fp16: fp16_val(0.10),
        window_depth_fp16: fp16_val(0.45),
        scat_psi_fp16: fp16_val(0.35 - 0.08 * (q as f32)),
        allpass_delays: if q == 0 { [11, 17, 23, 31] } else { [0; 4] },
        flags: if q == 0 { 0 } else { TRANSPORT_FLAG_EXT_F32 },
        reserved: 0,
        ..TransportQuadWire::new_zeroed()
    }
}

fn build_bench_ultra_fixture(_active_front_svf: bool) -> Vec<u8> {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta = SONA_META_OS2X
        | SONA_META_AFARS_CONTROL_BUS
        | SONA_META_TRANSPORT_TAP_GAINS
        | SONA_META_TRANSPORT_LFO;
    a0.meta_and_pooled_pq.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta);
    a0.meta_and_pooled_pq.crossbar_op_gains_fp16 = fp16_arr([0.12, 0.08]);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
    a0.meta_and_pooled_pq.cell_desc.oversample_factor = U16::new(2);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta);
    a0.meta_and_pooled_pq.carrier_basis_w_fp16 = [fp16_arr([0.1; 4]); 3];
    a0.meta_and_pooled_pq.quantizer.gamma_bc = F32::new(0.05);
    a0.meta_and_pooled_pq.quantizer.zoh_rate_hz = F32::new(46_080.0);
    a0.meta_and_pooled_pq.quantizer.beta_q_fp16 = fp16_val(0.08);
    a0.meta_and_pooled_pq.phasor_freq_hz = le_f32([1.5, 3.0, 5.0, 7.0]);
    a0.meta_and_pooled_pq.g_di_lr = le_f32([0.5, 0.5]);
    a0.strip_0 = make_strip(0);
    a0.reflections_lite = make_refl_bank(0);
    a0.transport_lite = make_quad(0);

    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    afars.hdr.lfo_active_mask = 0b0011;
    afars.hdr.lfo_base_hz = le_f32([1.5, 3.0, 0.0, 0.0]);
    afars.hdr.dyn_gate_base_fp16[0] = fp16_val(0.25);
    afars.hdr.dyn_gate_base_fp16[2] = fp16_val(0.25);
    afars.hdr.num_targets = 1;
    afars.hdr.tier_target_end = [1; 4];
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
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = 1;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        1,
    )
    .unwrap();
    afars.terms_1d[0].target_slot = 0;
    afars.terms_1d[0].y_knots_fp16 = fp16_arr([-0.015, 0.0, 0.015, 0.0, 0.0]);
    afars.hdr.num_dyn_terms = 1;
    afars.dyn_terms[0].target_slot = 0;
    afars.dyn_terms[0].dyn_ch = 0;
    afars.dyn_terms[0].weight_fp16 = fp16_val(0.015);
    a0.control_bus = afars;

    let mut a1 = Arena1FullDeltaWire::new_zeroed();
    a1.strip_1 = make_strip(1);
    a1.reflections_full = make_refl_bank(1);
    a1.transport_full = make_quad(1);

    let mut a2 = Arena2ProDeltaWire::new_zeroed();
    a2.strips_pro = [make_strip(2), make_strip(3)];
    a2.reflections_pro = make_refl_bank(2);
    a2.transport_pro = make_quad(2);

    let mut a3 = Arena3UltraDeltaWire::new_zeroed();
    a3.strips_ultra = [make_strip(4), make_strip(5), make_strip(6), make_strip(7)];
    a3.reflections_ultra = make_refl_bank(3);
    a3.transport_ultra = make_quad(3);

    let c0 = ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]).to_wire();
    let c1 = ControlClampDescriptor::range(0.0, 1.0, 0.5, 2, [0.0; 3]).to_wire();

    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 10,
        ext_ring_lines: 4,
        ext_ring_format: 1,
        declared_max_delay_48k: 200,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 1_000.0,
        switch_xfade_samples: 64,
        content_hash_prefix: [1, 2, 3, 4, 5, 6, 7, 8],
        controls: &[c0, c1],
        tsyn: &[],
        arena0: &a0,
        arena1: Some(&a1),
        arena2: Some(&a2),
        arena3: Some(&a3),
    })
    .expect("encode bench fixture")
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((p / 100.0) * (sorted.len() as f64 - 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn measure_afars_bibo_ns() -> f64 {
    // Representative rich AFARS payload (8 curves, 32 targets, 2 cliques, 16 dyn terms, 2 switches).
    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE | AFARS_FLAG_QUAD_LFO;
    afars.hdr.lfo_active_mask = 0x0F;
    afars.hdr.switch_ctrl_mask = U16::new(0b11 << 8);
    for c in 0..12 {
        afars.hdr.dyn_gate_base_fp16[c] = fp16_val(0.25);
    }
    afars.hdr.num_targets = 32;
    afars.hdr.tier_target_end = [8, 16, 24, 32];
    for slot in 0..32_usize {
        let strip = (slot / 4) as u8;
        let lane = (slot % 4) as u8;
        afars.target_ids[slot] = U16::new(
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip,
                stage: 0,
                lane,
                param: StripLParam::Log2Fc,
            })
            .unwrap()
            .0,
        );
    }
    afars.hdr.num_curves_1d = 8;
    afars.hdr.num_terms_1d = 32;
    for c in 0..8_u8 {
        afars.curves_1d[usize::from(c)] = ControlBusAfarsV5Wire::build_curve_1d_header(
            c,
            &[-1.0, -0.5, 0.0, 0.5, 1.0],
            2,
            &[1.1, 0.9, 1.1, 0.9],
            None,
            c * 4,
            4,
        )
        .unwrap();
        for k in 0..4_u8 {
            let ti = usize::from(c * 4 + k);
            afars.terms_1d[ti].curve_idx = c;
            afars.terms_1d[ti].target_slot = ti as u8;
            afars.terms_1d[ti].y_knots_fp16 = fp16_arr([-0.4, -0.2, 0.0, 0.2, 0.4]);
        }
    }
    afars.hdr.num_cliques = 2;
    afars.hdr.num_clique_terms = 4;
    for cl in 0..2_u8 {
        afars.cliques[usize::from(cl)] = ControlBusAfarsV5Wire::build_clique_header(
            &[cl * 2, cl * 2 + 1],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            cl * 2,
            2,
        )
        .unwrap();
        for k in 0..2_u8 {
            let ti = usize::from(cl * 2 + k);
            afars.clique_terms[ti].target_slot = ti as u8;
            afars.clique_terms[ti].clique_idx = cl;
            afars.clique_terms[ti].coeffs_fp16 = fp16_arr([0.05; 8]);
        }
    }
    afars.hdr.num_dyn_terms = 16;
    for d in 0..16_usize {
        afars.dyn_terms[d].target_slot = d as u8;
        afars.dyn_terms[d].dyn_ch = (d % 12) as u8;
        afars.dyn_terms[d].weight_fp16 = fp16_val(0.08);
    }
    let descs = [
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::range(0.0, 1.0, 0.5, 3, [0.0; 3]),
        ControlClampDescriptor::switch(2, 0b11, 0),
        ControlClampDescriptor::switch(2, 0b11, 0),
    ];

    for _ in 0..500 {
        let rep = audit_afars_bibo_f32(black_box(&afars), black_box(&descs), Tier::Ultra, 16.0);
        assert!(rep.is_bibo_safe);
        black_box(rep.is_bibo_safe);
    }
    let iters = 2_000_usize;
    let mut samples_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let rep = audit_afars_bibo_f32(black_box(&afars), black_box(&descs), Tier::Ultra, 16.0);
        black_box(rep.is_bibo_safe);
        samples_ns.push(t0.elapsed().as_nanos() as f64);
    }
    samples_ns.sort_by(f64::total_cmp);
    percentile(&samples_ns, 50.0)
}

fn measure_bind_prevalidated_ns(ultra_bytes: &[u8]) -> f64 {
    let iters = 10_000_usize;
    let mut samples_ns = Vec::with_capacity(iters);
    for _ in 0..1_000 {
        let v = DnamBinView::bind_prevalidated(black_box(ultra_bytes)).unwrap();
        black_box(v.retained_tier);
    }
    for _ in 0..iters {
        let t0 = Instant::now();
        let v = DnamBinView::bind_prevalidated(black_box(ultra_bytes)).unwrap();
        black_box(v.retained_tier);
        samples_ns.push(t0.elapsed().as_nanos() as f64);
    }
    samples_ns.sort_by(f64::total_cmp);
    percentile(&samples_ns, 50.0)
}

fn bench_vm_block(ultra_bytes: &[u8], tier: Tier, block_frames: usize, label: &str) -> f64 {
    let mut vm = DynamicSonaVm::open_dnam_bin(ultra_bytes, tier, 48_000.0).expect("open VM");
    vm.set_controls_batch(&[(0, 0.85), (1, 0.20)])
        .expect("set_controls_batch");
    let in_l: Vec<f32> = (0..block_frames)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.25 * (2.0 * core::f32::consts::PI * 220.0 * t).sin()
                + 0.10 * (2.0 * core::f32::consts::PI * 1_100.0 * t).cos()
        })
        .collect();
    let in_r: Vec<f32> = (0..block_frames)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            -0.22 * (2.0 * core::f32::consts::PI * 330.0 * t).sin()
                + 0.12 * (2.0 * core::f32::consts::PI * 880.0 * t).cos()
        })
        .collect();
    let mut out_l = vec![0.0_f32; block_frames];
    let mut out_r = vec![0.0_f32; block_frames];

    for _ in 0..64 {
        vm.process_block(black_box(&in_l), black_box(&in_r), &mut out_l, &mut out_r)
            .unwrap();
    }
    assert!(
        out_l.iter().chain(out_r.iter()).all(|s| s.is_finite()),
        "WCET benchmark produced non-finite output on {label}"
    );
    let energy: f64 = out_l
        .iter()
        .chain(out_r.iter())
        .map(|&s| f64::from(s) * f64::from(s))
        .sum();
    assert!(
        energy > 1.0e-6,
        "WCET benchmark produced unexpectedly silent output on {label}: energy={energy}"
    );

    let num_blocks = 2_000_usize;
    let mut latencies_ns = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        let t0 = Instant::now();
        vm.process_block(black_box(&in_l), black_box(&in_r), &mut out_l, &mut out_r)
            .unwrap();
        latencies_ns.push(t0.elapsed().as_nanos() as f64);
        black_box((out_l[0], out_r[0]));
    }
    latencies_ns.sort_by(f64::total_cmp);

    let p50_ns = percentile(&latencies_ns, 50.0);
    let p99_ns = percentile(&latencies_ns, 99.0);
    let p999_ns = percentile(&latencies_ns, 99.9);
    let max_ns = *latencies_ns.last().unwrap_or(&0.0);
    let ns_per_sample = p50_ns / (block_frames as f64);
    let budget_ns = (block_frames as f64) * 1_000_000_000.0 / 48_000.0;
    let x_rt = budget_ns / p50_ns;
    let cpu_pct = 100.0 / x_rt;

    println!(
        "| {label:<18} | {block_frames:>5} | {:>7.2} | {:>7.2} | \
         {:>7.2} | {:>7.2} | {:>9.1} | {:>9.2}x | {:>7.3}% |",
        p50_ns / 1_000.0,
        p99_ns / 1_000.0,
        p999_ns / 1_000.0,
        max_ns / 1_000.0,
        ns_per_sample,
        x_rt,
        cpu_pct,
    );
    x_rt
}

fn main() {
    let _ftz = FtzDazGuard::new();
    const EXPECTED_LITE_HOT: usize = SONA_LITE_HOT_BYTES;
    const EXPECTED_FULL_HOT: usize = EXPECTED_LITE_HOT + SONA_FULL_HOT_DELTA_BYTES;
    const EXPECTED_PRO_HOT: usize = EXPECTED_FULL_HOT + SONA_PRO_HOT_DELTA_BYTES;
    const EXPECTED_ULTRA_HOT: usize = EXPECTED_PRO_HOT + SONA_ULTRA_HOT_DELTA_BYTES;
    assert_eq!(
        [
            EXPECTED_LITE_HOT,
            EXPECTED_FULL_HOT,
            EXPECTED_PRO_HOT,
            EXPECTED_ULTRA_HOT,
        ],
        [4_032, 6_528, 11_520, 20_480]
    );
    assert_eq!(
        [
            SonaHotSlab::<DefaultMathBackend>::active_hot_bytes(Tier::Lite),
            SonaHotSlab::<DefaultMathBackend>::active_hot_bytes(Tier::Full),
            SonaHotSlab::<DefaultMathBackend>::active_hot_bytes(Tier::Pro),
            SonaHotSlab::<DefaultMathBackend>::active_hot_bytes(Tier::Ultra),
        ],
        [
            EXPECTED_LITE_HOT,
            EXPECTED_FULL_HOT,
            EXPECTED_PRO_HOT,
            EXPECTED_ULTRA_HOT,
        ]
    );

    let ultra_bytes = build_bench_ultra_fixture(true);
    let bypass_bytes = build_bench_ultra_fixture(false);
    let bind_p50_ns = measure_bind_prevalidated_ns(&ultra_bytes);
    println!("DnamBinView::bind_prevalidated median latency: {bind_p50_ns:.2} ns");
    if cfg!(not(debug_assertions)) {
        assert!(
            bind_p50_ns < 50.0,
            "bind_prevalidated median {bind_p50_ns:.2} ns exceeded 50 ns budget"
        );
    }
    let bibo_p50_ns = measure_afars_bibo_ns();
    println!("audit_afars_bibo_f32 median latency: {bibo_p50_ns:.2} ns");
    if cfg!(not(debug_assertions)) {
        assert!(
            bibo_p50_ns < 1_500.0,
            "audit_afars_bibo_f32 median {bibo_p50_ns:.2} ns exceeded 1,500 ns budget"
        );
    }

    println!(
        "=========================================================================================="
    );
    println!(
        " dnam-vm Real-Time WCET @ 48 kHz (Hot Bytes: Lite={EXPECTED_LITE_HOT}, Full={EXPECTED_FULL_HOT}, Pro={EXPECTED_PRO_HOT}, Ultra={EXPECTED_ULTRA_HOT})"
    );
    println!(
        "=========================================================================================="
    );
    println!(
        "| {:<18} | {:>5} | {:>7} | {:>7} | {:>7} | {:>7} | {:>9} | {:>10} | {:>8} |",
        "Tier (OS Mode)",
        "Block",
        "P50(us)",
        "P99(us)",
        "P99.9",
        "Max(us)",
        "ns/sample",
        "x RealTime",
        "CPU Load"
    );
    println!(
        "|--------------------|-------|---------|---------|---------|---------|-----------|------------|----------|"
    );

    let tiers = [
        (Tier::Lite, "Lite  (2x, C=16)", 14.0_f64),
        (Tier::Full, "Full  (2x, C=24)", 8.0_f64),
        (Tier::Pro, "Pro   (2x, C=32)", 4.0_f64),
        (Tier::Ultra, "Ultra (2x, C=40)", 2.0_f64),
    ];
    for &(tier, label, min_rt_128) in &tiers {
        let _ = bench_vm_block(&ultra_bytes, tier, 16, label);
        let _ = bench_vm_block(&ultra_bytes, tier, 64, label);
        let rt_128 = bench_vm_block(&ultra_bytes, tier, 128, label);
        if cfg!(not(debug_assertions)) {
            assert!(
                rt_128 >= min_rt_128,
                "{label} 128-frame throughput {rt_128:.2}x below required {min_rt_128:.1}x real-time"
            );
        }
    }
    let _ = bench_vm_block(&bypass_bytes, Tier::Lite, 128, "Lite (FrontBypass)");
    println!(
        "=========================================================================================="
    );
}
