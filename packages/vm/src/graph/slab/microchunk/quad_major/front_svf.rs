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
        ARENA3_ULTRA_CUMULATIVE_BYTES, ControlBusV5Wire, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput,
        DnamBinView, SONA_META_GRA_CONTROL_BUS, SONA_META_OS2X, SonaV5AtomicStripWire,
        encode_dnam_bin_into,
    };
    use crate::control::ControlClampDescriptor;
    use crate::graph::oversample::RenderMode;
    use crate::graph::slab::ctrl_latch::hoist_core_quads_and_readouts;
    use crate::graph::slab::hydrate::{
        hydrate_slab_owned, reset_to_dc_equilibrium, set_render_mode,
    };
    use crate::graph::slab::layout::{FLAG_FRONT_SVF_ACTIVE, FrontSvfHot};
    use crate::graph::slab::microchunk::{process_block_sona, step_frame_sona};
    use crate::math::{
        DefaultMathBackend, TANK_DC_BLOCKER_48K_F32, exp2_signed_oct_f32, f32_to_fp16,
    };
    use crate::types::Tier;
    use crate::{Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire};

    fn make_active_strip(lin_mix_one: bool) -> SonaV5AtomicStripWire {
        let mut s = SonaV5AtomicStripWire::identity();
        s.w_in_mid_fp16 = [U16::new(f32_to_fp16(0.5)); 4];
        s.w_in_side_fp16 = [U16::new(f32_to_fp16(0.2)); 4];
        s.stages_l[0].k_fp16 = [U16::new(f32_to_fp16(0.7)); 4];
        s.stages_l[0].c_lp_fp16 = [U16::new(f32_to_fp16(0.45)); 4];
        s.stages_l[0].c_bp_fp16 = [U16::new(f32_to_fp16(0.20)); 4];
        s.stages_l[0].c_u_fp16 = [U16::new(f32_to_fp16(0.35)); 4];
        if lin_mix_one {
            s.stages_s[0].lin_mix_fp16 = [U16::new(f32_to_fp16(1.0)); 4];
        } else {
            s.stages_s[0].drive_fp16 = [U16::new(f32_to_fp16(1.2)); 4];
        }
        for l in 0..4 {
            s.w_ro_lr_f32[0][l] = F32::new(0.18);
            s.w_ro_lr_f32[1][l] = F32::new(0.18);
            s.w_ro_lr_f32[0][16 + l] = F32::new(0.22);
            s.w_ro_lr_f32[1][16 + l] = F32::new(0.22);
        }
        s
    }

    fn make_front_hot(g: f32, k: f32, c_lp: f32, c_bp: f32, c_u: f32) -> FrontSvfHot {
        FrontSvfHot {
            svf_g: [g, g * 1.15, g * 1.3, g * 1.5],
            svf_k_fp16: [f32_to_fp16(k); 4],
            c_lp_fp16: [f32_to_fp16(c_lp); 4],
            c_bp_fp16: [f32_to_fp16(c_bp); 4],
            c_u_fp16: [f32_to_fp16(c_u); 4],
        }
    }

    fn apply_front_hot(
        slab: &mut SonaHotSlab<'_, DefaultMathBackend>,
        fronts: Option<[FrontSvfHot; 3]>,
    ) {
        if let Some(fs) = fronts {
            slab.cold_mut().base_front_svf = fs;
            slab.cold_mut().base_front_svf_active_mask = 0b111;
            let tier_mask =
                (1_u8 << dnam_kernels::SONA_V4_FRONT_SVF_QUADS[slab.lite.tier.index()]) - 1;
            slab.cold_mut().front_svf_active_mask = 0b111 & tier_mask;
            for (idx, &fh) in fs.iter().enumerate() {
                *slab.front_svf_hot_mut(idx) = fh;
            }
            slab.set_flag(
                FLAG_FRONT_SVF_ACTIVE,
                slab.cold().front_svf_active_mask != 0,
            );
        }
    }

    fn build_ultra_front_bin(lin_mix_one: bool, with_svf_ctrl: bool) -> alloc::vec::Vec<u8> {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        let meta = SONA_META_OS2X
            | if with_svf_ctrl {
                SONA_META_GRA_CONTROL_BUS
            } else {
                0
            };
        a0.meta_and_pooled_pq.sona_meta_flags = U32::new(meta);
        a0.meta_and_pooled_pq.cell_desc.cell_flags = U32::new(meta);
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        a0.meta_and_pooled_pq.cell_desc.oversample_factor = U16::new(2);
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.2); 2];
        let strip = make_active_strip(lin_mix_one);
        a0.strip_0 = strip;
        a0.t_dense_lite.fir_l[0] = F32::new(0.8);
        a0.t_dense_lite.fir_r[0] = F32::new(0.8);
        if with_svf_ctrl {
            let mut gra = crate::control::gra::GraBaseWeights::zeros(
                crate::control::gra::GraTierProfile::Lite,
            );
            gra.active = true;
            gra.xi_dim = 1;
            gra.w_in[0][0] = 1.0;
            gra.w_num[1][0] = 1.0;
            gra.v_proto[1][0] = 1.25;
            gra.enforce_anchor_invariant();
            a0.control_bus =
                ControlBusV5Wire::from_gra_weights(&gra, [0.0; 4], [0.0; 4], 1.0).unwrap();
        }

        let mut a1 = Arena1FullDeltaWire::new_zeroed();
        a1.strip_1 = strip;
        let mut a2 = Arena2ProDeltaWire::new_zeroed();
        a2.strips_pro = [strip, strip];
        let mut a3 = Arena3UltraDeltaWire::new_zeroed();
        a3.strips_ultra = [strip; 4];

        let ctrl = ControlClampDescriptor::range(0.0, 1.0, 0.8, 1, [0.0; 3]).to_wire();
        let controls = if with_svf_ctrl {
            core::slice::from_ref(&ctrl)
        } else {
            &[][..]
        };
        let mut out = alloc::vec![0_u8; 128 + ARENA3_ULTRA_CUMULATIVE_BYTES + 512];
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
                switch_xfade_samples: 0,
                content_hash_prefix: [0; 8],
                controls,
                tsyn: &[],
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
        fronts: Option<[FrontSvfHot; 3]>,
        tier: Tier,
        fs: f32,
        is_master: bool,
    ) -> (alloc::vec::Vec<f32>, alloc::vec::Vec<f32>) {
        let view = DnamBinView::parse(bin).unwrap();
        let mut slab_a =
            hydrate_slab_owned::<DefaultMathBackend>(&view, tier, fs, is_master).unwrap();
        let mut slab_b =
            hydrate_slab_owned::<DefaultMathBackend>(&view, tier, fs, is_master).unwrap();
        apply_front_hot(&mut slab_a, fronts);
        apply_front_hot(&mut slab_b, fronts);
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
        let bin_def = build_ultra_front_bin(false, false);
        let view_def = DnamBinView::parse(&bin_def).unwrap();
        let oa = hydrate_slab_owned::<DefaultMathBackend>(&view_def, Tier::Ultra, 48_000.0, false)
            .unwrap();
        assert_eq!(oa.lite.flags & FLAG_FRONT_SVF_ACTIVE, 0);
        let (l_def, _r_def) = run_parity(&bin_def, None, Tier::Ultra, 48_000.0, false);
        assert!(l_def.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) > 1.0e-3);

        let active = [
            make_front_hot(0.14, 0.6, 0.5, 0.25, 0.25),
            make_front_hot(0.28, 0.8, -0.3, 0.4, 0.6),
            make_front_hot(0.45, 1.1, 0.2, -0.35, 0.7),
        ];
        let bin_lin_bypass = build_ultra_front_bin(true, false);
        for &tier in &[Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            for &is_master in &[false, true] {
                let (ll, rr) = run_parity(&bin_lin_bypass, Some(active), tier, 48_000.0, is_master);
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
            make_front_hot(0.18, 0.65, 0.45, 0.2, 0.35),
            make_front_hot(0.32, 0.8, 0.25, 0.3, 0.45),
            make_front_hot(0.50, 0.9, 0.15, -0.2, 0.6),
        ];
        let bin = build_ultra_front_bin(false, true);
        let view = DnamBinView::parse(&bin).unwrap();
        let mut slab_a =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Ultra, 48_000.0, true).unwrap();
        let mut slab_b =
            hydrate_slab_owned::<DefaultMathBackend>(&view, Tier::Ultra, 48_000.0, true).unwrap();
        apply_front_hot(&mut slab_a, Some(active));
        apply_front_hot(&mut slab_b, Some(active));

        assert!(slab_a.front_svf_active());
        assert_eq!(slab_a.cold().front_svf_active_mask, 0b111);
        for q in [0_usize, 4, 8] {
            let live_g = slab_a.cold().lane_g_scale[q * 4];
            let mast_g = front_svf_g_scale::<DefaultMathBackend>(&slab_a, q).to_array()[0];
            assert_eq!(live_g.to_bits(), mast_g.to_bits());
        }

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
            let fh = make_front_hot(g, k, c_lp, c_bp, c_u);
            let bin = build_ultra_front_bin(false, false);
            let (l, r) = run_parity(&bin, Some([fh; 3]), tier, 48_000.0, is_master);
            prop_assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
        }
    }
}
