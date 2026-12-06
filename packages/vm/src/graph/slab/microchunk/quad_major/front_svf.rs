//! `Block-0 Matched Front SVF Pre-Bank` (`FrontSvfPreBank`) hoisting and step helpers with
//! `1:1` Block-0 `lane_g_scale` lockstep and `Master` `delta_D_up = 16` parity (`#![no_std]`,
//! `#![forbid(unsafe_code)]`, `ref[dsp.op-n.core.matryoshka-blocks]`).

#![forbid(unsafe_code)]

use dnam_kernels::{FrontSvfPreBankHoisted, StereoVec8, step_front_svf_pre_bank_hoisted_stereo8};

use crate::graph::GraphBackend;
use crate::graph::oversample::RenderMode;
use crate::math::SimdVec4;

use super::super::super::layout::SonaHotSlab;

#[inline(always)]
pub(crate) fn front_svf_g_scale<B: GraphBackend>(slab: &SonaHotSlab<'_, B>, q: usize) -> B::Vec4 {
    let cold = slab.cold();
    let l0 = q * 4;
    let use_delayed = matches!(cold.render_mode, RenderMode::Master) && cold.zoh.m_core == 4;
    let lane_g = if use_delayed {
        &cold.master_os.active_master_core_ctrl.lane_g_scale
    } else {
        &cold.lane_g_scale
    };
    B::Vec4::load(&[lane_g[l0], lane_g[l0 + 1], lane_g[l0 + 2], lane_g[l0 + 3]])
}

pub(crate) struct HoistedFrontSvfSlot<S: StereoVec8> {
    pub(crate) front_idx: usize,
    pub(crate) hoisted: FrontSvfPreBankHoisted<S>,
    pub(crate) state: [S; 2],
}

/// Decodes and hoists [`FrontSvfPreBankHoisted`] for quad `q` (`{0, 4, 8}`) if active, returning
/// `None` immediately via hot-flag short-circuit when `FLAG_FRONT_SVF_ACTIVE == 0`.
#[inline(always)]
pub(crate) fn decode_front_svf_hoisted<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    q: usize,
) -> Option<HoistedFrontSvfSlot<B::Stereo8>> {
    if !slab.front_svf_active() {
        return None;
    }
    let front_idx = SonaHotSlab::<B>::front_slot_for_quad(q)?;
    if !slab.front_svf_is_active(front_idx) {
        return None;
    }
    let g_scale = front_svf_g_scale(slab, q);
    let hoisted = slab
        .front_svf_hot(front_idx)
        .to_hoisted_stereo8::<B>(g_scale);
    let state = *slab.front_svf_state_mut(front_idx);
    Some(HoistedFrontSvfSlot {
        front_idx,
        hoisted,
        state,
    })
}

/// Scalar-frame `0-ULP` reference step for `FrontSvfPreBank` on quad `q` (`{0, 4, 8}`),
/// executed immediately after crossbar coupling and prior to `CoreQuad` / `lin_mix` bypass.
#[inline(always)]
pub(crate) fn step_front_svf_ref<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    q: usize,
    u_q: B::Stereo8,
) -> B::Stereo8 {
    let Some(HoistedFrontSvfSlot {
        front_idx,
        hoisted,
        state: [mut s1, mut s2],
    }) = decode_front_svf_hoisted(slab, q)
    else {
        return u_q;
    };
    let y = step_front_svf_pre_bank_hoisted_stereo8::<B::Stereo8>(u_q, &mut s1, &mut s2, &hoisted);
    *slab.front_svf_state_mut(front_idx) = [s1, s2];
    y
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::{F32, U16, U32};

    use crate::bin::{
        DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView, FrontSvfWire,
        SONA_META_GRA_CONTROL_BUS, SONA_META_OS2X, encode_dnam_bin_into,
    };
    use crate::control::ControlClampDescriptor;
    use crate::graph::oversample::RenderMode;
    use crate::graph::slab::ctrl_latch::hoist_core_quads_and_readouts;
    use crate::graph::slab::hydrate::{
        hydrate_slab_owned, reset_to_dc_equilibrium, set_render_mode,
    };
    use crate::graph::slab::layout::FLAG_FRONT_SVF_ACTIVE;
    use crate::graph::slab::microchunk::{process_block_sona, step_frame_sona};
    use crate::math::{
        DefaultMathBackend, TANK_DC_BLOCKER_48K_F32, exp2_signed_oct_f32, f32_to_fp16,
    };
    use crate::types::Tier;
    use crate::{Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, CoreQuadWire};

    fn make_active_core_quad(lin_mix_one: bool) -> CoreQuadWire {
        let mut q = CoreQuadWire::new_zeroed();
        q.svf_g = [0.18, 0.28, 0.42, 0.65].map(F32::new);
        q.svf_k_fp16 = [U16::new(f32_to_fp16(0.7)); 4];
        q.c_lp_fp16 = [U16::new(f32_to_fp16(0.45)); 4];
        q.c_bp_fp16 = [U16::new(f32_to_fp16(0.20)); 4];
        q.c_u_fp16 = [U16::new(f32_to_fp16(0.35)); 4];
        q.g0_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        q.g_inf_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        q.in_mid_weight_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        q.in_side_weight_fp16 = [U16::new(f32_to_fp16(0.2)); 4];
        q.out_gain_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        if lin_mix_one {
            q.lin_mix_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        } else {
            q.adaa_drive_fp16 = [U16::new(f32_to_fp16(1.2)); 4];
            q.lru_alpha_rel = [F32::new(0.88); 4];
            q.lru_alpha_atk = [F32::new(0.25); 4];
            q.lru_kappa_fp16 = [U16::new(f32_to_fp16(0.3)); 4];
            q.lru_bias_drive_fp16 = [U16::new(f32_to_fp16(0.2)); 4];
        }
        q
    }

    fn make_front_wire(g: f32, k: f32, c_lp: f32, c_bp: f32, c_u: f32) -> FrontSvfWire {
        FrontSvfWire {
            front_svf_g: [g, g * 1.15, g * 1.3, g * 1.5].map(F32::new),
            front_svf_k_fp16: [U16::new(f32_to_fp16(k)); 4],
            front_c_lp_fp16: [U16::new(f32_to_fp16(c_lp)); 4],
            front_c_bp_fp16: [U16::new(f32_to_fp16(c_bp)); 4],
            front_c_u_fp16: [U16::new(f32_to_fp16(c_u)); 4],
        }
    }

    fn build_ultra_front_bin(
        fronts: [FrontSvfWire; 3],
        lin_mix_one: bool,
        with_svf_ctrl: bool,
    ) -> alloc::vec::Vec<u8> {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta = SONA_META_OS2X
            | if with_svf_ctrl {
                SONA_META_GRA_CONTROL_BUS
            } else {
                0
            };
        a0.crossbar.sona_meta_flags = U32::new(meta);
        a0.crossbar.cell_desc.cell_flags = U32::new(meta);
        a0.crossbar.cell_desc.tier_flags = U16::new(0x000F);
        a0.crossbar.cell_desc.oversample_factor = U16::new(2);
        a0.front_svf_lite = fronts[0];
        for q in 0..4 {
            a0.core_quads[q] = make_active_core_quad(lin_mix_one);
        }
        let fill_w_ro = |words: &mut [U16], lanes: usize| {
            for r in words[..lanes * 12].as_chunks_mut::<12>().0 {
                r[0] = U16::new(f32_to_fp16(0.18));
                r[1] = U16::new(f32_to_fp16(0.18));
                r[6] = U16::new(f32_to_fp16(0.22));
                r[7] = U16::new(f32_to_fp16(0.22));
            }
        };
        fill_w_ro(&mut a0.linear_readout_lite.w_ro_fp16, 16);
        a0.linear_readout_lite.direct_s2_u_gain = [F32::new(0.2); 2];
        a0.conv_fir_lite.fir_l[0] = F32::new(0.8);
        a0.conv_fir_lite.fir_r[0] = F32::new(0.8);
        a0.control_bus_lite.tank_dry_mix_fp16 = U16::new(f32_to_fp16(1.0));
        if with_svf_ctrl {
            a0.control_bus_lite.cp1_dir.cp1_dir_count = U16::new(1);
            a0.control_bus_lite.cp1_dir.entries[0] = [0, 0x01, 0xFF];
            let mut gra = crate::control::gra::GraBaseWeights::zeros(
                crate::control::gra::GraTierProfile::Lite,
            );
            gra.active = true;
            gra.xi_dim = 1;
            gra.w_in[0][0] = 1.0;
            gra.w_num[1][0] = 1.0;
            gra.v_proto[1][0] = 1.25;
            gra.enforce_anchor_invariant();
            let _ = crate::control::bus::load::wire_gra::encode_inline_gra0_lite(
                &gra,
                16,
                false,
                &mut a0.control_bus_lite,
            )
            .unwrap();
            a0.linear_readout_lite.stage_latent_mods_fp16[8..16].fill(U16::new(f32_to_fp16(0.25)));
        }

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        a1.front_svf_full = fronts[1];
        a1.core_quads = [
            make_active_core_quad(lin_mix_one),
            make_active_core_quad(lin_mix_one),
        ];
        fill_w_ro(&mut a1.linear_readout_full.w_ro_and_mods_fp16, 24);

        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        a2.core_quads = [
            make_active_core_quad(lin_mix_one),
            make_active_core_quad(lin_mix_one),
        ];
        fill_w_ro(&mut a2.linear_readout_pro.w_ro_and_mods_fp16, 32);

        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        a3.front_svf_ultra = fronts[2];
        a3.core_quads = [
            make_active_core_quad(lin_mix_one),
            make_active_core_quad(lin_mix_one),
        ];
        fill_w_ro(&mut a3.linear_readout_ultra.w_ro_and_mods_fp16, 40);

        let ctrl = ControlClampDescriptor::range(0.0, 1.0, 0.8, 1, [0.0; 3]).to_wire();
        let controls = if with_svf_ctrl {
            core::slice::from_ref(&ctrl)
        } else {
            &[][..]
        };
        let mut out = alloc::vec![0_u8; 65_536];
        let n = encode_dnam_bin_into(
            &DnamBinBuildInput {
                reference_sample_rate_hz: 48_000,
                header_flags: DNBN_FLAG_STEREO_OUT,
                ext_ring_pow2_frames: 0,
                ext_ring_lines: 0,
                ext_ring_format: 0,
                declared_max_delay_48k: 128,
                dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
                tail_time_ms: 0.0,
                ro_pole_48k: 0.99,
                switch_xfade_samples: 0,
                content_hash_prefix: [0; 8],
                controls,
                cp1_overflow: &[],
                tsyn: &[],
                cext: None,
                arena0: &a0,
                arena1: Some(&a1),
                arena2: Some(&a2),
                arena3: Some(&a3),
            },
            &mut out,
        )
        .unwrap();
        out.truncate(n);
        out
    }

    fn run_parity(
        bin: &[u8],
        tier: Tier,
        fs: f32,
        is_master: bool,
    ) -> (alloc::vec::Vec<f32>, alloc::vec::Vec<f32>) {
        let view = DnamBinView::parse(bin).unwrap();
        let mut slab_a =
            hydrate_slab_owned::<DefaultMathBackend>(&view, tier, fs, is_master).unwrap();
        let mut slab_b =
            hydrate_slab_owned::<DefaultMathBackend>(&view, tier, fs, is_master).unwrap();
        let mut in_l = [0.0_f32; 96];
        let mut in_r = [0.0_f32; 96];
        for i in 0..96 {
            in_l[i] = 0.3 * ((i as f32) * 0.21).sin();
            in_r[i] = -0.25 * ((i as f32) * 0.37).cos();
        }
        let (mut out_bl, mut out_br) = ([0.0_f32; 96], [0.0_f32; 96]);
        process_block_sona(&mut slab_a, &in_l, &in_r, &mut out_bl, &mut out_br).unwrap();
        for i in 0..96 {
            let (sl, sr) = step_frame_sona(&mut slab_b, in_l[i], in_r[i]).unwrap();
            assert_eq!(
                out_bl[i].to_bits(),
                sl.to_bits(),
                "{tier:?}@{fs}/m={is_master} frame {i} L"
            );
            assert_eq!(
                out_br[i].to_bits(),
                sr.to_bits(),
                "{tier:?}@{fs}/m={is_master} frame {i} R"
            );
        }
        (out_bl.to_vec(), out_br.to_vec())
    }

    #[test]
    fn test_front_svf_bypass_zeroed_non_muting_and_active_lin_bypass_0ulp() {
        let bin_def = build_ultra_front_bin(
            [DnamBinBuildInput::default_arena0_lite().front_svf_lite; 3],
            false,
            false,
        );
        let bin_zero = build_ultra_front_bin([FrontSvfWire::new_zeroed(); 3], false, false);
        let view_def = DnamBinView::parse(&bin_def).unwrap();
        let view_zero = DnamBinView::parse(&bin_zero).unwrap();
        let oa = hydrate_slab_owned::<DefaultMathBackend>(&view_def, Tier::Ultra, 48_000.0, false)
            .unwrap();
        let ob = hydrate_slab_owned::<DefaultMathBackend>(&view_zero, Tier::Ultra, 48_000.0, false)
            .unwrap();
        assert_eq!(oa.lite.flags & FLAG_FRONT_SVF_ACTIVE, 0);
        assert_eq!(ob.lite.flags & FLAG_FRONT_SVF_ACTIVE, 0);
        let (l_def, r_def) = run_parity(&bin_def, Tier::Ultra, 48_000.0, false);
        let (l_zero, r_zero) = run_parity(&bin_zero, Tier::Ultra, 48_000.0, false);
        assert!(l_def.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) > 1.0e-3);
        for i in 0..96 {
            assert_eq!(l_def[i].to_bits(), l_zero[i].to_bits());
            assert_eq!(r_def[i].to_bits(), r_zero[i].to_bits());
        }

        let active = [
            make_front_wire(0.14, 0.6, 0.5, 0.25, 0.25),
            make_front_wire(0.28, 0.8, -0.3, 0.4, 0.6),
            make_front_wire(0.45, 1.1, 0.2, -0.35, 0.7),
        ];
        let bin_lin_bypass = build_ultra_front_bin(active, true, false);
        for &tier in &[Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            for &is_master in &[false, true] {
                let (ll, rr) = run_parity(&bin_lin_bypass, tier, 48_000.0, is_master);
                assert!(
                    ll.iter()
                        .chain(rr.iter())
                        .map(|v| v.abs())
                        .fold(0.0_f32, f32::max)
                        > 1.0e-3
                );
            }
        }
    }

    #[test]
    fn test_front_svf_cutoff_lockstep_and_master_delay() {
        let active = [
            make_front_wire(0.18, 0.65, 0.45, 0.2, 0.35),
            make_front_wire(0.32, 0.8, 0.25, 0.3, 0.45),
            make_front_wire(0.50, 0.9, 0.15, -0.2, 0.6),
        ];
        let bin = build_ultra_front_bin(active, false, true);
        let view = DnamBinView::parse(&bin).unwrap();
        let mut slab_a =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Ultra, 48_000.0, true).unwrap();
        let mut slab_b =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Ultra, 48_000.0, true).unwrap();

        assert!(slab_a.front_svf_active());
        assert_eq!(slab_a.cold().front_svf_active_mask, 0b111);
        for q in [0_usize, 4, 8] {
            let live_g = slab_a.cold().lane_g_scale[q * 4];
            let mast_g = front_svf_g_scale::<DefaultMathBackend>(&slab_a, q).to_array()[0];
            assert_eq!(live_g.to_bits(), mast_g.to_bits());
        }

        // Shift stage_targets[0] on slab_b in Master mode: frames 0..15 stay 0-ULP identical to slab_a,
        // and frame 16+ diverges once delta_D_up = 16 pops the new lane_g_scale.
        reset_to_dc_equilibrium(&mut slab_a);
        reset_to_dc_equilibrium(&mut slab_b);
        slab_a.cold_mut().ctrl_bus = None;
        slab_b.cold_mut().ctrl_bus = None;
        slab_b.cold_mut().latched_stage_params[0] = -1.5;
        hoist_core_quads_and_readouts(&mut slab_b);
        assert!(
            (slab_b.cold().lane_g_scale[0] - exp2_signed_oct_f32(-1.5)).abs() < 1.0e-6,
            "svf_gk_dirty must update lane_g_scale"
        );
        assert_eq!(
            slab_b.cold().lane_g_scale[0].to_bits(),
            slab_b.cold().lane_g_scale[16].to_bits()
        );
        assert_eq!(
            slab_b.cold().lane_g_scale[0].to_bits(),
            slab_b.cold().lane_g_scale[32].to_bits()
        );

        for f in 0..16 {
            let x = 0.25 * ((f as f32) * 0.19).sin() + 0.15;
            let (al, ar) = step_frame_sona(&mut slab_a, x, -x * 0.7).unwrap();
            let (bl, br) = step_frame_sona(&mut slab_b, x, -x * 0.7).unwrap();
            assert_eq!(
                al.to_bits(),
                bl.to_bits(),
                "Master frame {f} L diverged early"
            );
            assert_eq!(
                ar.to_bits(),
                br.to_bits(),
                "Master frame {f} R diverged early"
            );
        }
        let mut max_delayed_diff = 0.0_f32;
        for f in 16..72 {
            let x = 0.25 * ((f as f32) * 0.19).sin() + 0.15;
            let (al, _) = step_frame_sona(&mut slab_a, x, -x * 0.7).unwrap();
            let (bl, _) = step_frame_sona(&mut slab_b, x, -x * 0.7).unwrap();
            max_delayed_diff = max_delayed_diff.max((al - bl).abs());
        }
        assert!(
            max_delayed_diff > 1.0e-4,
            "Master frames 16..72 must reflect delayed lane_g_scale: diff={max_delayed_diff}"
        );

        set_render_mode(&mut slab_a, RenderMode::Live).unwrap();
        assert_eq!(slab_a.cold().render_mode, RenderMode::Live);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(16))]
        #[test]
        fn prop_front_svf_pre_bank_chunk_vs_step_0ulp(
            g in 0.02_f32..3.0,
            k in 0.05_f32..3.0,
            c_lp in -3.0_f32..3.0,
            c_bp in -3.0_f32..3.0,
            c_u in 0.2_f32..3.0,
            tier_idx in 0_usize..4,
            is_master in any::<bool>(),
        ) {
            let tier = [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra][tier_idx];
            let fw = make_front_wire(g, k, c_lp, c_bp, c_u);
            let bin = build_ultra_front_bin([fw; 3], false, false);
            let (l, r) = run_parity(&bin, tier, 48_000.0, is_master);
            prop_assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
        }
    }
}
