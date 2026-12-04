//! Wire packing helpers for `CoreQuadWire`, `SonaInterBlockTilePairWire`, `KautzSoaBlockWire`,
//! `TransportQuadWire` (`scat_psi_fp16`), and `SonaCrossbarBlockWire` (`ref[container.dnam.vm-binary]`).

use dnam_kernels::{
    FP16_FINITE_MAX_F32, MAX_PARALRU_DUHEM_GAMMA_F32, MAX_PARALRU_R_F32, MAX_SVF_K_NL, MIN_TPT_G,
    TANK_MAX_G_LIN_F32, f32_to_fp16, fp16_to_f32,
};
use dnam_vm::bin::{
    CoreQuadWire, ErSparseBank8Wire, FrontSvfWire, KautzSoaBlockWire, SonaCrossbarBlockWire,
    SonaInterBlockTilePairWire, TRANSPORT_FLAG_EXT_F32, TransportQuadWire,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16};

use super::super::super::model::{
    CoreQuadF64, ErSparseBank8F64, FrontSvfF64, InterBlockTileF64, KautzPairF64, SonaModelF64,
    TierReadoutPrefixF64, TransportQuadF64,
};

#[inline]
pub(crate) fn sanitize_clamp_f32(v: f64, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        (v as f32).clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
pub(super) fn fp16_clamped(v: f64, lo: f32, hi: f32, fallback: f32) -> U16 {
    let clamped = sanitize_clamp_f32(v, lo, hi, fallback);
    U16::new(f32_to_fp16(if clamped == 0.0 { 0.0 } else { clamped }))
}

/// Packs one [`CoreQuadF64`] into `SONA v4.0` [`CoreQuadWire`], folding 5-tap tone weights into
/// `(c_lp, c_bp, c_kbp, c_u)`, keeping `svf_k_nl_fp16`/`c_kbp_fp16` on Block 0 quads
/// (`is_block0 == true`), forcing `0` on Blocks `1..=3`, and emitting explicit `rect_sign_mask`.
pub(super) fn pack_core_quad_wire(q: &CoreQuadF64, is_block0: bool) -> CoreQuadWire {
    let mut w = CoreQuadWire::new_zeroed();
    let mut rect_mask = 0_u16;
    for l in 0..4 {
        let k = sanitize_clamp_f32(q.svf_k[l], 0.0, 8.0, core::f32::consts::FRAC_1_SQRT_2);
        let lp = sanitize_clamp_f32(q.tone_lp[l], -16.0, 16.0, 0.0);
        let bp = sanitize_clamp_f32(q.tone_bp[l], -16.0, 16.0, 0.0);
        let hp = sanitize_clamp_f32(q.tone_hp[l], -16.0, 16.0, 0.0);
        let ap = sanitize_clamp_f32(q.tone_ap[l], -16.0, 16.0, 0.0);
        let dir = sanitize_clamp_f32(q.tone_dir[l], -16.0, 16.0, 0.0);
        let c_lp = f64::from(lp - hp);
        let c_kbp = f64::from(-(hp + 2.0 * ap));
        let c_bp = if is_block0 {
            f64::from(bp)
        } else {
            f64::from(bp) + c_kbp * f64::from(k)
        };
        let c_u = f64::from(hp + ap + dir);

        w.svf_g[l] = F32::new(sanitize_clamp_f32(q.svf_g[l], MIN_TPT_G, 64.0, 0.125));
        w.lru_alpha_rel[l] = F32::new(sanitize_clamp_f32(
            q.lru_alpha_rel[l],
            0.0,
            MAX_PARALRU_R_F32,
            0.995,
        ));
        w.lru_alpha_atk[l] = F32::new(sanitize_clamp_f32(q.lru_alpha_atk[l], 0.0, 1.0, 0.25));
        w.svf_k_fp16[l] = fp16_clamped(f64::from(k), 0.0, 8.0, core::f32::consts::FRAC_1_SQRT_2);
        w.lru_kappa_fp16[l] = fp16_clamped(q.lru_kappa[l], 0.0, 1.0, 0.0);
        w.adaa_drive_fp16[l] = fp16_clamped(q.adaa_drive[l], -32.0, 32.0, 0.0);
        w.lru_bias_drive_fp16[l] = fp16_clamped(q.lru_bias_drive[l], -16.0, 16.0, 0.0);
        w.c_lp_fp16[l] = fp16_clamped(c_lp, -16.0, 16.0, 0.0);
        w.c_bp_fp16[l] = fp16_clamped(c_bp, -16.0, 16.0, 0.0);
        w.c_kbp_fp16[l] = if is_block0 {
            fp16_clamped(c_kbp, -16.0, 16.0, 0.0)
        } else {
            U16::new(0)
        };
        w.c_u_fp16[l] = fp16_clamped(c_u, -16.0, 16.0, 0.0);
        w.g0_fp16[l] = fp16_clamped(q.g0[l], 0.0, 2.5, 1.0);
        w.g_inf_fp16[l] = fp16_clamped(q.g_inf[l], 0.0, 2.5, 1.0);
        w.wavefolder_mix_fp16[l] =
            U16::new(fp16_clamped(q.wavefolder_mix[l], 0.0, 1.0, 0.0).get() & 0x7FFF);
        if q.rect_sign[l].is_finite() && q.rect_sign[l] < 0.0 {
            rect_mask |= 1_u16 << l;
        }
        w.svf_k_nl_fp16[l] = if is_block0 {
            fp16_clamped(q.svf_k_nl[l], 0.0, MAX_SVF_K_NL, 0.0)
        } else {
            U16::new(0)
        };
        w.d_pre_fp16[l] = fp16_clamped(q.d_pre[l], 0.0, FP16_FINITE_MAX_F32, 0.0);
        w.lin_mix_fp16[l] = fp16_clamped(q.lin_mix[l], 0.0, 1.0, 0.0);
        w.se_w_sq_fp16[l] = fp16_clamped(q.se_w_sq[l], 0.0, FP16_FINITE_MAX_F32, 0.0);
        w.se_d_bus_fp16[l] = fp16_clamped(q.se_d_bus[l], 0.0, FP16_FINITE_MAX_F32, 0.0);
        w.out_gain_fp16[l] = fp16_clamped(q.out_gain[l], -4.0, 4.0, 1.0);
        w.in_mid_weight_fp16[l] = fp16_clamped(q.in_mid_weight[l], -16.0, 16.0, 1.0);
        w.in_side_weight_fp16[l] = fp16_clamped(q.in_side_weight[l], -16.0, 16.0, 1.0);
        w.lru_stereo_link_fp16[l] = fp16_clamped(q.lru_stereo_link[l], 0.0, 1.0, 0.0);
        w.lru_duhem_gamma_fp16[l] =
            fp16_clamped(q.lru_duhem_gamma[l], 0.0, MAX_PARALRU_DUHEM_GAMMA_F32, 0.0);
        w.lru_signed_mix_fp16[l] = fp16_clamped(q.lru_signed_mix[l], 0.0, 1.0, 0.0);
        w.glu_mix_fp16[l] = fp16_clamped(q.glu_mix[l], -4.0, 4.0, 0.0);
    }
    w.rect_sign_mask = U16::new(rect_mask);
    w
}

/// Packs one Block-0 [`FrontSvfF64`] pre-bank into [`FrontSvfWire`].
pub(super) fn pack_front_svf_wire(f: &FrontSvfF64) -> FrontSvfWire {
    let mut w = FrontSvfWire::new_zeroed();
    for l in 0..4 {
        w.front_svf_g[l] = F32::new(sanitize_clamp_f32(f.front_svf_g[l], MIN_TPT_G, 64.0, 0.25));
        w.front_svf_k_fp16[l] =
            fp16_clamped(f.front_svf_k[l], 0.0, 8.0, core::f32::consts::FRAC_1_SQRT_2);
        w.front_c_lp_fp16[l] = fp16_clamped(f.front_c_lp[l], -16.0, 16.0, 0.0);
        w.front_c_bp_fp16[l] = fp16_clamped(f.front_c_bp[l], -16.0, 16.0, 0.0);
        w.front_c_u_fp16[l] = fp16_clamped(f.front_c_u[l], -16.0, 16.0, 1.0);
    }
    w
}

/// Packs one 8-tap `2x2` MIMO [`ErSparseBank8F64`] into [`ErSparseBank8Wire`].
pub(super) fn pack_er_sparse_wire(er: &ErSparseBank8F64) -> ErSparseBank8Wire {
    let mut w = ErSparseBank8Wire::new_zeroed();
    for i in 0..8 {
        w.tap_delay_48k[i] = U16::new(er.tap_delay_48k[i].min(1_020));
        w.tap_gain_ll_fp16[i] = fp16_clamped(er.tap_gain_ll[i], -16.0, 16.0, 0.0);
        w.tap_gain_lr_fp16[i] = fp16_clamped(er.tap_gain_lr[i], -16.0, 16.0, 0.0);
        w.tap_gain_rl_fp16[i] = fp16_clamped(er.tap_gain_rl[i], -16.0, 16.0, 0.0);
        w.tap_gain_rr_fp16[i] = fp16_clamped(er.tap_gain_rr[i], -16.0, 16.0, 0.0);
    }
    w
}

/// Packs one inter-block `4×4` tile pair into wire [`SonaInterBlockTilePairWire`].
pub(super) fn pack_tile_wire(t: &InterBlockTileF64) -> SonaInterBlockTilePairWire {
    let mut w = SonaInterBlockTilePairWire::new_zeroed();
    for s in 0..4 {
        for d in 0..4 {
            w.w_odd_4x4[s][d] = F32::new(sanitize_clamp_f32(t.w_odd_4x4[s][d], -8.0, 8.0, 0.0));
            w.w_even_4x4_fp16[s][d] = fp16_clamped(t.w_even_4x4[s][d], -8.0, 8.0, 0.0);
            w.w_lru_4x4_fp16[s][d] = fp16_clamped(t.w_lru_4x4[s][d], -8.0, 8.0, 0.0);
        }
    }
    w
}

/// Packs up to `4` consecutive Kautz conjugate pairs into one [`KautzSoaBlockWire`].
pub(super) fn pack_kautz_block(
    pairs: &[KautzPairF64],
    override_src: Option<&TierReadoutPrefixF64>,
    base_pair_idx: usize,
) -> KautzSoaBlockWire {
    let mut b = KautzSoaBlockWire::new_zeroed();
    for (i, p) in pairs.iter().take(4).enumerate() {
        let r = if !p.r_low.is_finite() || p.r_low <= 0.0 {
            0.0
        } else {
            sanitize_clamp_f32(p.r_low, 0.25, 0.9995, 0.25)
        };
        let pair_idx = base_pair_idx + i;
        let (bg, cl, cil, cr, cir) = if let Some(ov) = override_src {
            (
                ov.kautz_b_gamma[pair_idx],
                ov.kautz_c_re_l[pair_idx],
                ov.kautz_c_im_l[pair_idx],
                ov.kautz_c_re_r[pair_idx],
                ov.kautz_c_im_r[pair_idx],
            )
        } else {
            (p.b_gamma, p.c_re_l, p.c_im_l, p.c_re_r, p.c_im_r)
        };
        b.r_low[i] = F32::new(r);
        b.onset_delay_samp[i] = U16::new(p.onset_delay_samp.min(1_023));
        b.c_cross_fp16[i] = fp16_clamped(p.c_cross, -8.0, 8.0, 0.0);
        b.theta[i] = F32::new(sanitize_clamp_f32(
            p.theta,
            0.0,
            core::f32::consts::PI - 1.0e-4,
            0.0,
        ));
        b.b_gamma[i] = F32::new(sanitize_clamp_f32(bg, 0.0, 8.0, 0.0));
        b.c_re_l[i] = F32::new(sanitize_clamp_f32(cl, -8.0, 8.0, 0.0));
        b.c_im_l[i] = F32::new(sanitize_clamp_f32(cil, -8.0, 8.0, 0.0));
        b.c_re_r[i] = F32::new(sanitize_clamp_f32(cr, -8.0, 8.0, 0.0));
        b.c_im_r[i] = F32::new(sanitize_clamp_f32(cir, -8.0, 8.0, 0.0));
    }
    b
}

/// Packs one [`TransportQuadF64`] into [`TransportQuadWire`] while guaranteeing
/// `d - |lfo_depth| - 0.5 * |ramp_span| >= lane_floors[lane]` after `f32`/`fp16` quantization.
pub(super) fn pack_transport_quad_wire_with_floors(
    t: &TransportQuadF64,
    lane_floors: [f64; 4],
) -> TransportQuadWire {
    let mut t_canon = *t;
    t_canon.canonicalize_lfo_rate_and_ratios();
    let t = &t_canon;
    let mut w = TransportQuadWire::new_zeroed();
    let mut need_ext_f32 = t.ext_f32;
    for i in 0..4 {
        let floor = lane_floors[i].clamp(5.0, 240_000.0);
        let d_raw = sanitize_clamp_f32(t.delay_samples[i], floor as f32, 240_000.0, 16.0);
        let s_raw = sanitize_clamp_f32(t.ramp_spans_samples[i], 0.0, 48_000.0, 0.0);
        let lfo_bits_raw = fp16_clamped(t.lfo_depths[i], 0.0, 512.0, 0.0).get();
        let (d, s_span, lfo_bits) =
            crate::control::stability::enforce_post_quant_transport_delay_floor(
                d_raw,
                s_raw,
                lfo_bits_raw,
                floor,
            );
        if d > 120.0 {
            need_ext_f32 = true;
        }
        w.delay_samples[i] = F32::new(d);
        w.ramp_spans_samples[i] = F32::new(s_span);
        w.lfo_depths_fp16[i] = U16::new(lfo_bits);
        w.input_gains_fp16[i] = fp16_clamped(t.input_gains[i], -2.0, 2.0, 0.0);
        w.wet_tap_l_fp16[i] = fp16_clamped(t.wet_tap_l[i], -2.0, 2.0, 0.0);
        w.wet_tap_r_fp16[i] = fp16_clamped(t.wet_tap_r[i], -2.0, 2.0, 0.0);
        w.allpass_g_fp16[i] = fp16_clamped(t.allpass_g[i], -0.75, 0.75, 0.0);
    }
    w.allpass_delays = t.allpass_delays;
    w.g_loop = F32::new(sanitize_clamp_f32(
        t.g_loop,
        -TANK_MAX_G_LIN_F32,
        TANK_MAX_G_LIN_F32,
        0.0,
    ));
    w.r_dc = F32::new(sanitize_clamp_f32(
        t.r_dc,
        0.95,
        MAX_PARALRU_R_F32,
        TANK_DC_BLOCKER_48K_F32,
    ));
    w.damp_pole = F32::new(sanitize_clamp_f32(t.damp_pole, 0.0, 0.9995, 0.0));
    w.lfo_rate_hz = F32::new(sanitize_clamp_f32(t.lfo_rate_hz, 0.0, 16.0, 0.0));
    w.lfo_phase_off_q16 = t.lfo_phase_off_q16.map(U16::new);
    w.ramp_phase_off_q16 = t.ramp_phase_off_q16.map(U16::new);
    w.ramp_rate_hz = F32::new(sanitize_clamp_f32(t.ramp_rate_hz, -64.0, 64.0, 0.0));
    w.fb_psi_fp16 = fp16_clamped(t.fb_psi, -core::f32::consts::PI, core::f32::consts::PI, 0.0);
    w.scat_psi_fp16 = fp16_clamped(
        t.scat_psi,
        -core::f32::consts::PI,
        core::f32::consts::PI,
        0.0,
    );
    w.sigma_knee_fp16 = fp16_clamped(t.sigma_knee, 1.0e-3, 0.984_375, 0.984_375);
    let mut fm_bits = fp16_clamped(t.freeze_mix, 0.0, 0.999, 0.0).get();
    if fp16_to_f32(fm_bits) > 0.999 {
        fm_bits = fm_bits.saturating_sub(1);
    }
    w.freeze_mix_fp16 = U16::new(fm_bits);
    w.window_depth_fp16 = fp16_clamped(t.window_depth, 0.0, 1.0, 0.0);
    w.flags = if need_ext_f32 {
        TRANSPORT_FLAG_EXT_F32
    } else {
        0
    };
    let is_neutral_v4_ext = t.lfo_rate_ratio.iter().all(|&v| (v - 1.0).abs() <= 1.0e-6)
        && t.m_series.iter().all(|&v| v == 0.0)
        && t.m_tap.iter().all(|&v| (v - 1.0).abs() <= 1.0e-6)
        && (t.m_fb_alpha - 1.0).abs() <= 1.0e-6
        && t.m_fb_beta == 0.0
        && t.am_depth == 0.0
        && t.eta_even == 0.0
        && t.alpha_sum_fb == 0.0
        && t.freeze_ortho_mix == 0.0
        && t.lfo_lane_src_packed == 0;
    if !is_neutral_v4_ext {
        for i in 0..4 {
            w.lfo_rate_ratio_fp16[i] = fp16_clamped(t.lfo_rate_ratio[i], 0.0, 16.0, 1.0);
            w.m_tap_fp16[i] = fp16_clamped(t.m_tap[i], 0.0, 1.0, 1.0);
        }
        for i in 0..6 {
            w.m_series_fp16[i] = fp16_clamped(t.m_series[i], -2.0, 2.0, 0.0);
        }
        w.m_fb_alpha_fp16 = fp16_clamped(t.m_fb_alpha, 0.0, 1.0, 1.0);
        w.m_fb_beta_fp16 = fp16_clamped(
            t.m_fb_beta,
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        );
        w.am_depth_fp16 = fp16_clamped(t.am_depth, -1.0, 1.0, 0.0);
        w.eta_even_fp16 = fp16_clamped(t.eta_even, -0.5, 0.5, 0.0);
        w.alpha_sum_fb_fp16 = fp16_clamped(t.alpha_sum_fb, -0.5, 0.5, 0.0);
        w.freeze_ortho_mix_fp16 = fp16_clamped(t.freeze_ortho_mix, 0.0, 1.0, 0.0);
        w.lfo_lane_src_packed = U16::new(t.lfo_lane_src_packed);
    }
    w
}

/// Packs full crossbar routing matrices into [`SonaCrossbarBlockWire`].
pub(super) fn pack_crossbar_block_wire(model: &SonaModelF64) -> SonaCrossbarBlockWire {
    let mut blk = SonaCrossbarBlockWire::new_zeroed();
    for q in 0..10 {
        for l in 0..4 {
            blk.op_p_to_core_fp16[q][l] = fp16_clamped(model.op_p_to_core[q][l], -8.0, 8.0, 0.0);
            blk.phasor_to_core_fp16[q][l] =
                fp16_clamped(model.phasor_to_core[q][l], -8.0, 8.0, 0.0);
        }
    }
    for s in 0..16 {
        blk.opt_to_lr_fp16[s][0] = fp16_clamped(model.opt_to_lr[s][0], -4.0, 4.0, 0.0);
        blk.opt_to_lr_fp16[s][1] = fp16_clamped(model.opt_to_lr[s][1], -4.0, 4.0, 0.0);
    }
    for k in 0..4 {
        blk.phasor_stereo_phase_fp16[k] = fp16_clamped(
            model.phasor_stereo_phase[k],
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        );
    }
    blk
}
