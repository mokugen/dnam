//! Zero-copy `SONA v5.0` arena decoding (`T_dense` early FIR, `L_modal`, `T_sparse_ER`, dry
//! `G_di`, and strip readouts; zero `PrefixOverride`, `#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_kernels::algebraic_unit_rotor_f32;

use crate::bin::{CONVOLVER_KAUTZ_BLOCKS_PER_TIER, DnamBinView, SonaV5AtomicStripWire};
use crate::graph::GraphBackend;
use crate::graph::v5_compat::{
    v5_l_modal_to_compat_kautz, v5_sparse_er_to_compat_er, v5_strip_to_compat_core_quad,
};
use crate::math::{
    FP16_FINITE_MAX_F32, clamp_finite_f32, f32_to_fp16, fp16_to_f32, sanitize_finite_f32,
};
use crate::types::{Tier, VmError};

use super::super::layout::{SonaHotSlab, TierCrossbarSnapshot};

const LITE_FIR_TAPS: usize = Tier::Lite.early_fir_taps();
const FULL_FIR_TAPS: usize = Tier::Full.early_fir_taps();
const PRO_FIR_TAPS: usize = Tier::Pro.early_fir_taps();
const ULTRA_FIR_TAPS: usize = Tier::Ultra.early_fir_taps();
const FULL_DELTA_FIR_TAPS: usize = FULL_FIR_TAPS - LITE_FIR_TAPS;
const PRO_DELTA_FIR_TAPS: usize = PRO_FIR_TAPS - FULL_FIR_TAPS;
const ULTRA_DELTA_FIR_TAPS: usize = ULTRA_FIR_TAPS - PRO_FIR_TAPS;

const _: () = assert!(LITE_FIR_TAPS == 32 && FULL_DELTA_FIR_TAPS == 16);
const _: () = assert!(PRO_DELTA_FIR_TAPS == 48 && ULTRA_DELTA_FIR_TAPS == 32);

#[inline(always)]
pub(super) fn clamp_finite_fp16(bits: u16, lo: f32, hi: f32, fallback: f32) -> u16 {
    f32_to_fp16(clamp_finite_f32(fp16_to_f32(bits), lo, hi, fallback))
}

/// Decodes append-only prefix-immutable `SONA v5.0` arenas (`T_dense`, `L_modal`, `T_sparse_ER`,
/// `meta_and_pooled_pq`, and strip readouts) into `slab.cold_mut()` with zero `PrefixOverride`.
pub(super) fn decode_readout_and_overrides<B: GraphBackend>(
    view: &DnamBinView<'_>,
    slab: &mut SonaHotSlab<'_, B>,
) -> Result<(), VmError> {
    let mut base_fir_l = [0.0_f32; ULTRA_FIR_TAPS];
    let mut base_fir_r = [0.0_f32; ULTRA_FIR_TAPS];
    let cold = slab.cold_mut();

    for (i, tap) in view.arena0.t_dense_lite.fir_l.iter().enumerate() {
        base_fir_l[i] = clamp_finite_f32(tap.get(), -16.0, 16.0, 0.0);
        base_fir_r[i] = clamp_finite_f32(view.arena0.t_dense_lite.fir_r[i].get(), -16.0, 16.0, 0.0);
    }
    cold.wire_kautz[0] = v5_l_modal_to_compat_kautz(&view.arena0.l_modal_lite[0]);
    cold.wire_kautz[1] = v5_l_modal_to_compat_kautz(&view.arena0.l_modal_lite[1]);
    cold.wire_er_lite = v5_sparse_er_to_compat_er(&view.arena0.t_sparse_er_lite);

    if let Some(a1) = view.arena1 {
        for i in 0..FULL_DELTA_FIR_TAPS {
            base_fir_l[LITE_FIR_TAPS + i] =
                clamp_finite_f32(a1.t_dense_full.fir_l[i].get(), -16.0, 16.0, 0.0);
            base_fir_r[LITE_FIR_TAPS + i] =
                clamp_finite_f32(a1.t_dense_full.fir_r[i].get(), -16.0, 16.0, 0.0);
        }
        cold.wire_kautz[2] = v5_l_modal_to_compat_kautz(&a1.l_modal_full[0]);
        cold.wire_kautz[3] = v5_l_modal_to_compat_kautz(&a1.l_modal_full[1]);
        cold.wire_er_full = v5_sparse_er_to_compat_er(&a1.t_sparse_er_full);
    }
    if let Some(a2) = view.arena2 {
        for i in 0..PRO_DELTA_FIR_TAPS {
            base_fir_l[FULL_FIR_TAPS + i] =
                clamp_finite_f32(a2.t_dense_pro.fir_l[i].get(), -16.0, 16.0, 0.0);
            base_fir_r[FULL_FIR_TAPS + i] =
                clamp_finite_f32(a2.t_dense_pro.fir_r[i].get(), -16.0, 16.0, 0.0);
        }
        cold.wire_kautz[4] = v5_l_modal_to_compat_kautz(&a2.l_modal_pro[0]);
        cold.wire_kautz[5] = v5_l_modal_to_compat_kautz(&a2.l_modal_pro[1]);
    }
    if let Some(a3) = view.arena3 {
        for i in 0..ULTRA_DELTA_FIR_TAPS {
            base_fir_l[PRO_FIR_TAPS + i] =
                clamp_finite_f32(a3.t_dense_ultra.fir_l[i].get(), -16.0, 16.0, 0.0);
            base_fir_r[PRO_FIR_TAPS + i] =
                clamp_finite_f32(a3.t_dense_ultra.fir_r[i].get(), -16.0, 16.0, 0.0);
        }
        cold.wire_kautz[6] = v5_l_modal_to_compat_kautz(&a3.l_modal_ultra[0]);
        cold.wire_kautz[7] = v5_l_modal_to_compat_kautz(&a3.l_modal_ultra[1]);
    }

    let tap_counts = [LITE_FIR_TAPS, FULL_FIR_TAPS, PRO_FIR_TAPS, ULTRA_FIR_TAPS];
    let mut cum_banks = 0_usize;
    for (t, &tc) in tap_counts
        .iter()
        .enumerate()
        .take(view.retained_tier.index() + 1)
    {
        cum_banks += CONVOLVER_KAUTZ_BLOCKS_PER_TIER[t];
        cold.tier_fir_l[t][..tc].copy_from_slice(&base_fir_l[..tc]);
        cold.tier_fir_r[t][..tc].copy_from_slice(&base_fir_r[..tc]);
        for b in 0..cum_banks {
            let blk = &cold.wire_kautz[b];
            for lane in 0..4 {
                let m = b * 4 + lane;
                cold.tier_kautz_b_gamma[t][m] =
                    sanitize_finite_f32(blk.b_gamma[lane].get()).max(0.0);
                cold.tier_kautz_c_l[t][m] = (
                    sanitize_finite_f32(blk.c_re_l[lane].get()),
                    sanitize_finite_f32(blk.c_im_l[lane].get()),
                );
                cold.tier_kautz_c_r[t][m] = (
                    sanitize_finite_f32(blk.c_re_r[lane].get()),
                    sanitize_finite_f32(blk.c_im_r[lane].get()),
                );
            }
        }
    }

    // Build prefix-monotonic per-tier crossbar snapshots from Arena 0 meta + active strips.
    let meta = &view.arena0.meta_and_pooled_pq;
    let mut base_snap = TierCrossbarSnapshot::default();
    let g_di_l = clamp_finite_f32(
        meta.g_di_lr[0].get(),
        -FP16_FINITE_MAX_F32,
        FP16_FINITE_MAX_F32,
        0.0,
    );
    let g_di_r = clamp_finite_f32(
        meta.g_di_lr[1].get(),
        -FP16_FINITE_MAX_F32,
        FP16_FINITE_MAX_F32,
        0.0,
    );
    // Map direct dry bypass G_di into direct_s2_u_gain [L, R] (indices 4..6 of ro_gains_fp16).
    base_snap.ro_gains_fp16[4] = f32_to_fp16(g_di_l);
    base_snap.ro_gains_fp16[5] = f32_to_fp16(g_di_r);
    for idx in 0..16 {
        base_snap.opt_to_lr[idx] = [
            clamp_finite_fp16(
                meta.temporal_route.opt_to_lr_fp16[idx][0].get(),
                -4.0,
                4.0,
                0.0,
            ),
            clamp_finite_fp16(
                meta.temporal_route.opt_to_lr_fp16[idx][1].get(),
                -4.0,
                4.0,
                0.0,
            ),
        ];
    }
    for l in 0..4 {
        let th = clamp_finite_f32(
            fp16_to_f32(meta.phasor_stereo_phase_fp16[l].get()),
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        );
        let (c, s) = algebraic_unit_rotor_f32(th);
        base_snap.phasor_st_cos[l] = f32_to_fp16(c);
        base_snap.phasor_st_sin[l] = f32_to_fp16(s);
    }

    let mut strips: [Option<&SonaV5AtomicStripWire>; 8] = [None; 8];
    strips[0] = Some(&view.arena0.strip_0);
    if let Some(a1) = view.arena1 {
        strips[1] = Some(&a1.strip_1);
    }
    if let Some(a2) = view.arena2 {
        strips[2] = Some(&a2.strips_pro[0]);
        strips[3] = Some(&a2.strips_pro[1]);
    }
    if let Some(a3) = view.arena3 {
        for i in 0..4 {
            strips[4 + i] = Some(&a3.strips_ultra[i]);
        }
    }

    let tier_strip_counts = [1_usize, 2, 4, 8];
    for (t, &s_count) in tier_strip_counts
        .iter()
        .enumerate()
        .take(view.retained_tier.index() + 1)
    {
        let mut snap = base_snap;
        for (q_idx, maybe_strip) in strips.iter().enumerate().take(s_count) {
            if let Some(strip) = maybe_strip {
                let (_, _, ro, _) = v5_strip_to_compat_core_quad(strip);
                snap.readouts[q_idx] = ro;
            }
        }
        cold.tier_crossbars[t] = snap;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::{
        ARENA0_LITE_BYTES, DNBN_FLAG_STEREO_OUT, DnamBinBuildInput, DnamBinView,
        encode_dnam_bin_into,
    };
    use crate::control::ControlBusBacking;
    use crate::graph::slab::hydrate::hydrate_slab_from_dnam_bin;
    use crate::graph::slab::layout::{SonaColdTail, SonaSlabBacking};
    use crate::math::DefaultMathBackend;
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::F32;

    #[test]
    fn test_v5_wire_decode_hydrates_prefix_immutable_arenas() {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.75), F32::new(0.5)];
        a0.t_dense_lite.fir_l[0] = F32::new(1.0);
        a0.t_dense_lite.fir_r[0] = F32::new(0.5);
        a0.strip_0.w_ro_lr_f32[0][0] = F32::new(0.25);
        a0.strip_0.w_ro_lr_f32[1][0] = F32::new(-0.25);

        let input = DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 0,
            dc_blocker_pole_5hz: 0.999_345_5,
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
        let mut buf = [0_u8; 128 + ARENA0_LITE_BYTES + 64];
        let written = encode_dnam_bin_into(&input, &mut buf).unwrap();
        let view = DnamBinView::parse(&buf[..written]).unwrap();

        let mut cold_tail = [SonaColdTail::<DefaultMathBackend>::empty()];
        let mut d_buf = [];
        let mut r_buf = [];
        let mut c_buf = [];
        let mut n_buf = [];
        let mut s_buf = [];
        let ctrl = ControlBusBacking::from_slices(
            &mut d_buf,
            &mut r_buf,
            &mut c_buf,
            &mut n_buf,
            &mut s_buf,
            &[],
        )
        .unwrap();
        let backing = SonaSlabBacking {
            cold_tail: &mut cold_tail,
            control_bus: ctrl,
            convolver_fir_ext: &mut [],
            transport_ext_fp16: [&mut [], &mut [], &mut [], &mut []],
            transport_ext_f32: [&mut [], &mut [], &mut [], &mut []],
            transport_schroeder: [&mut [], &mut [], &mut [], &mut []],
        };
        let slab = hydrate_slab_from_dnam_bin(&view, Tier::Lite, 48_000.0, false, backing).unwrap();
        assert_eq!(slab.cold().tier_fir_l[0][0], 1.0);
        assert_eq!(slab.cold().tier_fir_r[0][0], 0.5);
        assert_eq!(fp16_to_f32(slab.lite.ro_gains_fp16[4]), 0.75);
        assert_eq!(fp16_to_f32(slab.lite.ro_gains_fp16[5]), 0.5);
        let _ = view.arena0.as_bytes();
    }
}
