//! Regression tests for `set_render_mode` / `set_offline_bounce` settled `L_0..L_5` cutoff
//! modulation retention and tier-causal `quad_vt_causal_mask` edge cases (zero-reader cumulative
//! `y_strips` feeding + backward transitive `M_series` / `alpha_sum_fb` propagation; `ADR-0030`,
//! `ref[arch.bounce.oversampling]`, `ref[dsp.crossbar.top-of-frame]`,
//! `ref[dsp.op-t.routing.per-quad-and-series]`).

use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use dnam_vm::bin::{
    AFARS_FLAG_ACTIVE, AfarsTargetId, AfarsTargetKind, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, ControlBusAfarsV5Wire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput,
    SONA_META_AFARS_CONTROL_BUS, SONA_META_OS2X, SONA_META_TRANSPORT_TAP_GAINS,
    SonaV5AtomicStripWire, StripLParam, TransportQuadWire, encode_dnam_bin, strip_dnam_bin_to_tier,
};
use dnam_vm::graph::oversample::RenderMode;
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use dnam_vm::{ControlClampDescriptor, DefaultMathBackend, DynamicSonaVm, SonaVm, Tier};

use super::super::helpers::{fp16_arr, fp16_val, le_f32, make_strip, make_transport_quad};

/// verify[arch.bounce.oversampling]
#[test]
fn test_set_render_mode_and_offline_bounce_preserve_settled_l_cutoff_modulation() {
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    let meta_flags = SONA_META_OS2X | SONA_META_AFARS_CONTROL_BUS;
    a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
    a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0001);

    let mut strip0 = SonaV5AtomicStripWire::identity();
    strip0.w_in_mid_fp16 = [fp16_val(1.0); 4];
    for st in 0..6 {
        // Pure 2-pole lowpass at base cutoff 600 Hz (~9.23 log2_fc_hz), modulated upward +3 octaves
        // to ~4.8 kHz via unaliased AFARS StripL::Log2Fc targets across all 6 stages x 4 lanes.
        strip0.stages_l[st].log2_fc_hz = [F32::new(9.228_819); 4];
        strip0.stages_l[st].k_fp16 = [fp16_val(0.5); 4];
        strip0.stages_l[st].c_lp_fp16 = [fp16_val(1.0); 4];
        strip0.stages_l[st].c_bp_fp16 = [U16::new(0); 4];
        strip0.stages_l[st].c_u_fp16 = [U16::new(0); 4];
    }
    // Read out L_5 lowpass lanes (features 16..20).
    for l in 0..4 {
        strip0.w_ro_lr_f32[0][16 + l] = F32::new(0.5);
        strip0.w_ro_lr_f32[1][16 + l] = F32::new(0.5);
    }
    a0.strip_0 = strip0;

    let mut afars = ControlBusAfarsV5Wire::active_empty();
    afars.hdr.flags = AFARS_FLAG_ACTIVE;
    afars.hdr.num_targets = 24;
    afars.hdr.tier_target_end = [24; 4];
    afars.hdr.num_curves_1d = 1;
    afars.hdr.num_terms_1d = 24;
    afars.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
        0,
        &[-1.0, 0.0, 1.0],
        1,
        &[1.0, 1.0],
        None,
        0,
        24,
    )
    .unwrap();
    let mut slot = 0_usize;
    for st in 0..6_u8 {
        for lane in 0..4_u8 {
            afars.target_ids[slot] = U16::new(
                AfarsTargetId::encode(AfarsTargetKind::StripL {
                    strip: 0,
                    stage: st,
                    lane,
                    param: StripLParam::Log2Fc,
                })
                .unwrap()
                .0,
            );
            afars.terms_1d[slot].target_slot = slot as u8;
            afars.terms_1d[slot].y_knots_fp16 = fp16_arr([-3.0, 0.0, 3.0, 0.0, 0.0]);
            slot += 1;
        }
    }
    a0.control_bus = afars;

    let ctrl = ControlClampDescriptor::range(-1.0, 1.0, 0.0, 1, [0.0; 3]).to_wire();
    let bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: 48_000,
        header_flags: DNBN_FLAG_STEREO_OUT,
        ext_ring_pow2_frames: 7,
        ext_ring_lines: 4,
        ext_ring_format: 0,
        declared_max_delay_48k: 64,
        dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
        tail_time_ms: 0.0,
        switch_xfade_samples: 0,
        content_hash_prefix: [9; 8],
        controls: &[ctrl],
        tsyn: &[],
        arena0: &a0,
        arena1: None,
        arena2: None,
        arena3: None,
    })
    .unwrap();

    let zeros = [0.0_f32; 256];
    let mut sink_l = [0.0_f32; 256];
    let mut sink_r = [0.0_f32; 256];
    let sig_l: [f32; 256] = core::array::from_fn(|n| {
        let t = n as f32;
        0.30 * (t * 0.65).sin() + 0.25 * (t * 1.18).cos()
    });
    let sig_r: [f32; 256] = core::array::from_fn(|n| {
        let t = n as f32;
        -0.28 * (t * 0.59).cos() + 0.22 * (t * 1.24).sin()
    });

    // VM A: Move control off DefaultOrigin in Live, let control ramp settle on silence, THEN switch to Master.
    let mut vm_live_then_master =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    vm_live_then_master.set_control_physical(0, 0.85).unwrap();
    vm_live_then_master
        .process_block(&zeros, &zeros, &mut sink_l, &mut sink_r)
        .unwrap();
    vm_live_then_master
        .set_render_mode(RenderMode::Master)
        .unwrap();

    // DynamicSonaVm path via set_offline_bounce(true) after settling in Live.
    let mut dyn_live_then_master =
        DynamicSonaVm::open_dnam_bin(&bin, Tier::Lite, 48_000.0).unwrap();
    dyn_live_then_master.set_control_physical(0, 0.85).unwrap();
    dyn_live_then_master
        .process_block(&zeros, &zeros, &mut sink_l, &mut sink_r)
        .unwrap();
    dyn_live_then_master.set_offline_bounce(true).unwrap();

    // VM B (oracle): Switch to Master first, THEN move control off DefaultOrigin and settle on silence.
    let mut vm_master_direct =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    vm_master_direct
        .set_render_mode(RenderMode::Master)
        .unwrap();
    vm_master_direct.set_control_physical(0, 0.85).unwrap();
    vm_master_direct
        .process_block(&zeros, &zeros, &mut sink_l, &mut sink_r)
        .unwrap();

    // Unmodulated DefaultOrigin Master VM (must differ substantially from modulated Master VMs).
    let mut vm_unmodulated =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, Tier::Lite, 48_000.0).unwrap();
    vm_unmodulated.set_render_mode(RenderMode::Master).unwrap();

    assert_eq!(
        vm_live_then_master.modal_poles_q8(),
        vm_master_direct.modal_poles_q8()
    );
    assert_ne!(
        vm_live_then_master.modal_poles_q8(),
        vm_unmodulated.modal_poles_q8()
    );

    let (mut al, mut ar) = ([0.0_f32; 256], [0.0_f32; 256]);
    let (mut dl, mut dr) = ([0.0_f32; 256], [0.0_f32; 256]);
    let (mut bl, mut br) = ([0.0_f32; 256], [0.0_f32; 256]);
    let (mut ul, mut ur) = ([0.0_f32; 256], [0.0_f32; 256]);
    vm_live_then_master
        .process_block(&sig_l, &sig_r, &mut al, &mut ar)
        .unwrap();
    dyn_live_then_master
        .process_block(&sig_l, &sig_r, &mut dl, &mut dr)
        .unwrap();
    vm_master_direct
        .process_block(&sig_l, &sig_r, &mut bl, &mut br)
        .unwrap();
    vm_unmodulated
        .process_block(&sig_l, &sig_r, &mut ul, &mut ur)
        .unwrap();

    let mut mod_vs_unmod_peak = 0.0_f32;
    for i in 0..256 {
        assert_eq!(
            al[i].to_bits(),
            bl[i].to_bits(),
            "SonaVm set_render_mode dropped settled L modulation L@{i}"
        );
        assert_eq!(
            ar[i].to_bits(),
            br[i].to_bits(),
            "SonaVm set_render_mode dropped settled L modulation R@{i}"
        );
        assert_eq!(
            dl[i].to_bits(),
            bl[i].to_bits(),
            "DynamicSonaVm set_offline_bounce dropped settled L modulation L@{i}"
        );
        assert_eq!(
            dr[i].to_bits(),
            br[i].to_bits(),
            "DynamicSonaVm set_offline_bounce dropped settled L modulation R@{i}"
        );
        mod_vs_unmod_peak = mod_vs_unmod_peak.max((al[i] - ul[i]).abs());
    }
    assert!(
        mod_vs_unmod_peak > 1.0e-2,
        "expected strong cutoff modulation delta vs DefaultOrigin, got {mod_vs_unmod_peak}"
    );
}

/// verify[dsp.crossbar.top-of-frame]
/// verify[dsp.op-t.routing.per-quad-and-series]
#[test]
fn test_zero_reader_opt_to_lr_quad_receives_cumulative_y_strips_and_clears_cb_mask() {
    let build_full_zero_reader = |nonzero_opt_to_lr: bool| -> Vec<u8> {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta_flags = SONA_META_OS2X | SONA_META_TRANSPORT_TAP_GAINS;
        a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
        a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0003);
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.0); 2];
        a0.meta_and_pooled_pq.crossbar_op_gains_fp16 = [fp16_val(0.0), fp16_val(1.0)];
        // Zero direct u_in send: Quad 0 is driven strictly by its strip-sum feed!
        a0.meta_and_pooled_pq.temporal_route.quad_uin_send_fp16 = fp16_val(0.0);
        if nonzero_opt_to_lr {
            a0.meta_and_pooled_pq.temporal_route.opt_to_lr_fp16[0] =
                [fp16_val(0.85), fp16_val(-0.65)];
        }

        // Strip 0 (Lite) is completely silent (`y_strips_<=0 == 0`), w_vt == 0.
        a0.strip_0 = SonaV5AtomicStripWire::identity();

        let mut q0 = make_transport_quad(0);
        q0.delay_samples = le_f32([44.0, 48.0, 52.0, 56.0]);
        q0.input_gains_fp16 = fp16_arr([0.8, -0.6, 0.5, -0.4]);
        q0.wet_tap_l_fp16 = fp16_arr([0.9, 0.7, -0.5, 0.4]);
        q0.wet_tap_r_fp16 = fp16_arr([0.7, -0.8, 0.6, -0.3]);
        a0.transport_lite = q0;

        // Strip 1 (Full) is active and unity-loud, with w_vt == 0 (zero v_T readers anywhere!).
        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        let mut s1 = SonaV5AtomicStripWire::identity();
        s1.w_in_mid_fp16 = [fp16_val(1.0); 4];
        s1.w_ro_lr_f32[0][0] = F32::new(1.0);
        s1.w_ro_lr_f32[1][0] = F32::new(1.0);
        a1.strip_1 = s1;
        let mut q1 = TransportQuadWire::new_zeroed();
        q1.delay_samples = le_f32([48.0, 52.0, 56.0, 60.0]);
        q1.r_dc = F32::new(TANK_DC_BLOCKER_48K_F32);
        q1.sigma_knee_fp16 = fp16_val(1.0);
        a1.transport_full = q1;

        encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 9,
            ext_ring_lines: 4,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [10; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: Some(&a1),
            arena2: None,
            arena3: None,
        })
        .unwrap()
    };

    let bin_with_unused_opt = build_full_zero_reader(true);
    let bin_without_opt = build_full_zero_reader(false);

    let mut vm_unused_opt = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        &bin_with_unused_opt,
        Tier::Full,
        48_000.0,
    )
    .unwrap();
    let mut vm_no_opt =
        SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin_without_opt, Tier::Full, 48_000.0)
            .unwrap();

    // Zero active strip-return readers -> both masks must remain 0 and Quad 0 cb_tap_mask == 0.
    assert_eq!(vm_unused_opt.slab_mut().lite.vt_tier_active_mask, 0);
    assert_eq!(vm_unused_opt.slab_mut().lite.quad_vt_causal_mask, 0);

    // Excite for 64 frames, then silence for 96 frames so delayed Quad 0 tail (lag 44..56) is isolated!
    let mut inp = [0.0_f32; 160];
    for (i, dst) in inp.iter_mut().enumerate().take(64) {
        *dst = 0.45 * ((i as f32) * 0.27).sin();
    }
    let (mut al, mut ar) = ([0.0_f32; 160], [0.0_f32; 160]);
    let (mut bl, mut br) = ([0.0_f32; 160], [0.0_f32; 160]);
    vm_unused_opt
        .process_block(&inp, &inp, &mut al, &mut ar)
        .unwrap();
    vm_no_opt
        .process_block(&inp, &inp, &mut bl, &mut br)
        .unwrap();

    let mut tail_peak = 0.0_f32;
    for i in 0..160 {
        assert_eq!(al[i].to_bits(), bl[i].to_bits(), "0-ULP zero-reader L@{i}");
        assert_eq!(ar[i].to_bits(), br[i].to_bits(), "0-ULP zero-reader R@{i}");
        if i >= 100 {
            tail_peak = tail_peak.max(al[i].abs());
        }
    }
    assert!(
        tail_peak > 1.0e-3,
        "Quad 0 must receive cumulative y_strips_<=1 from Strip 1 when zero v_T readers exist (tail_peak={tail_peak})"
    );
}

/// verify[dsp.crossbar.top-of-frame]
/// verify[dsp.op-t.routing.per-quad-and-series]
#[test]
fn test_transitive_m_series_and_alpha_sum_fb_quad_vt_causal_mask_invariance() {
    for use_alpha_sum_fb in [false, true] {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta_flags = SONA_META_OS2X | SONA_META_TRANSPORT_TAP_GAINS;
        a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta_flags);
        a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta_flags);
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        a0.meta_and_pooled_pq.crossbar_op_gains_fp16 = [fp16_val(0.0), fp16_val(1.25)];
        a0.meta_and_pooled_pq.temporal_route.quad_uin_send_fp16 = fp16_val(0.25);

        // Quad 0 has opt_to_lr == 0 (no direct v_T export!), while Quad 1 exports v_T -> Strip 1.
        a0.meta_and_pooled_pq.temporal_route.opt_to_lr_fp16[4] = [fp16_val(0.90), fp16_val(-0.75)];
        a0.meta_and_pooled_pq.temporal_route.opt_to_lr_fp16[5] = [fp16_val(-0.60), fp16_val(0.80)];

        let mut s0 = make_strip(0);
        s0.w_vt_mid_fp16 = [U16::new(0); 4];
        s0.w_vt_side_fp16 = [U16::new(0); 4];
        a0.strip_0 = s0;

        let mut q0 = make_transport_quad(0);
        q0.delay_samples = le_f32([12.0, 16.0, 20.0, 24.0]);
        q0.input_gains_fp16 = fp16_arr([0.85, -0.70, 0.60, -0.50]);
        q0.wet_tap_l_fp16 = fp16_arr([0.90, -0.65, 0.55, -0.45]);
        q0.wet_tap_r_fp16 = fp16_arr([0.75, 0.60, -0.70, 0.50]);
        a0.transport_lite = q0;

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        let mut s1 = make_strip(1);
        // Strip 1 (t = 1) actively reads v_T from Quad 1!
        s1.w_vt_mid_fp16 = fp16_arr([0.85, -0.75, 0.65, -0.55]);
        s1.w_vt_side_fp16 = fp16_arr([0.45, 0.35, -0.40, 0.30]);
        a1.strip_1 = s1;

        let mut q1 = make_transport_quad(1);
        q1.delay_samples = le_f32([44.0, 48.0, 52.0, 56.0]);
        q1.m_tap_fp16 = [fp16_val(1.0); 4];
        q1.m_fb_alpha_fp16 = fp16_val(1.0);
        if use_alpha_sum_fb {
            // Quad 1 depends on Quad 0 via prefix_sum[1] through alpha_sum_fb!
            q1.m_series_fp16 = [U16::new(0); 6];
            q1.alpha_sum_fb_fp16 = fp16_val(0.45);
        } else {
            // Quad 1 depends on Quad 0 via M_series[1][0] (m_series_fp16[0])!
            let mut ms = [U16::new(0); 6];
            ms[0] = fp16_val(0.65);
            q1.m_series_fp16 = ms;
            q1.alpha_sum_fb_fp16 = U16::new(0);
        }
        a1.transport_full = q1;

        // Upper tiers (Pro Strips 2..3 + Quad 2, Ultra Strips 4..7 + Quad 3) are loud and active,
        // with zero v_T readers (w_vt == 0).
        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        a2.strips_pro = [make_strip(2), make_strip(3)];
        let mut q2 = make_transport_quad(2);
        q2.delay_samples = le_f32([20.0, 24.0, 28.0, 32.0]);
        a2.transport_pro = q2;

        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        a3.strips_ultra = [make_strip(4), make_strip(5), make_strip(6), make_strip(7)];
        let mut q3 = make_transport_quad(3);
        q3.delay_samples = le_f32([24.0, 28.0, 32.0, 36.0]);
        a3.transport_ultra = q3;

        let ultra_bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 9,
            ext_ring_lines: 4,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 0.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [11; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: Some(&a1),
            arena2: Some(&a2),
            arena3: Some(&a3),
        })
        .unwrap();

        let full_bin = strip_dnam_bin_to_tier(&ultra_bin, Tier::Full).unwrap();
        let mut vm_full =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(full_bin, Tier::Full, 48_000.0)
                .unwrap();
        let mut vm_ultra =
            SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&ultra_bin, Tier::Ultra, 48_000.0)
                .unwrap();

        // Both Quad 0 (transitively!) and Quad 1 (directly) must be marked tier-causal (0b0011),
        // while Quads 2..3 remain post-strip (0).
        assert_eq!(
            vm_ultra.slab_mut().lite.quad_vt_causal_mask,
            0b0011,
            "use_alpha_sum_fb={use_alpha_sum_fb}: Quad 0 must inherit causal mask from Quad 1"
        );
        assert_eq!(vm_ultra.slab_mut().lite.vt_tier_active_mask, 0b0010);

        let in_l: [f32; 256] = core::array::from_fn(|i| 0.40 * ((i as f32) * 0.23).sin());
        let in_r: [f32; 256] = core::array::from_fn(|i| -0.35 * ((i as f32) * 0.19).cos());
        let (mut fl, mut fr) = ([0.0_f32; 256], [0.0_f32; 256]);
        let (mut ul, mut ur) = ([0.0_f32; 256], [0.0_f32; 256]);
        vm_full
            .process_block(&in_l, &in_r, &mut fl, &mut fr)
            .unwrap();
        vm_ultra
            .process_block(&in_l, &in_r, &mut ul, &mut ur)
            .unwrap();

        // Cached lower-tier Strips 0..1 and Quads 0..1 in Ultra must match Full to 0 ULP despite
        // loud active Pro/Ultra Strips 2..7 and Quads 2..3!
        assert_eq!(
            vm_ultra.slab_mut().strip_state(0),
            vm_full.slab_mut().strip_state(0),
            "use_alpha_sum_fb={use_alpha_sum_fb}: Strip 0 state diverged"
        );
        assert_eq!(
            vm_ultra.slab_mut().strip_state(1),
            vm_full.slab_mut().strip_state(1),
            "use_alpha_sum_fb={use_alpha_sum_fb}: Strip 1 state diverged (upper-tier leakage into Quad 0 -> Quad 1 -> v_T[1]!)"
        );
        assert_eq!(
            vm_ultra.slab_mut().lite.transport_quad0,
            vm_full.slab_mut().lite.transport_quad0,
            "use_alpha_sum_fb={use_alpha_sum_fb}: Quad 0 hot state diverged"
        );
        assert_eq!(
            vm_ultra.slab_mut().lite.transport0_ring,
            vm_full.slab_mut().lite.transport0_ring,
            "use_alpha_sum_fb={use_alpha_sum_fb}: Quad 0 inline ring diverged"
        );
        assert_eq!(
            vm_ultra.slab_mut().full_delta.transport_quad1,
            vm_full.slab_mut().full_delta.transport_quad1,
            "use_alpha_sum_fb={use_alpha_sum_fb}: Quad 1 hot state diverged"
        );
    }
}
