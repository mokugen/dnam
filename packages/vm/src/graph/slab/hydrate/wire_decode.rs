//! Zero-copy wire decoders, `§2.3` non-finite sanitization, and `LinearReadout` / `ModalConvolver`
//! prefix override builders (`#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::f32::consts::FRAC_1_SQRT_2;

mod overrides;
pub(super) use overrides::decode_readout_and_overrides;

use dnam_kernels::{
    MAX_OUT_GAIN, MAX_PARALRU_DUHEM_GAMMA_F32, MAX_PARALRU_R_F32, MAX_SVF_K_NL,
    algebraic_unit_rotor_f32,
};
use zerocopy::byteorder::little_endian::{F32, U16};

use crate::bin::{
    CoreQuadWire, FrontSvfWire, LinearReadoutLiteWire, SonaCrossbarBlockWire,
    SonaInterBlockTilePairWire,
};
use crate::math::{FP16_FINITE_MAX_F32, clamp_finite_f32, f32_to_fp16, fp16_to_f32};
use crate::types::Tier;

use super::super::layout::{
    CoreQuadExtCold, CoreQuadHot, CoreQuadReadoutHot, FrontSvfHot, MAX_CORE_QUADS,
    SonaInterBlockTileHot, TierCrossbarSnapshot,
};

const FP16_ABS_MAX: f32 = FP16_FINITE_MAX_F32;
const READOUT_WEIGHTS_PER_LANE: usize = 12;
const RO_GAINS_SCALAR_COUNT: usize = 8;
const CORE_QUAD_LANES: usize = 4;
const LITE_CORE_QUADS: usize = Tier::Lite.simd_groups();
const LITE_CORE_LANES: usize = Tier::Lite.channels();
const FULL_CORE_LANES: usize = Tier::Full.channels();
const PRO_CORE_LANES: usize = Tier::Pro.channels();
const ULTRA_CORE_LANES: usize = Tier::Ultra.channels();
const LITE_W_RO_ELEMS: usize = LITE_CORE_LANES * READOUT_WEIGHTS_PER_LANE;
const PHASOR_STEREO_COUNT: usize = 4;
const CROSSBAR_OPT_TO_LR_LINES: usize = Tier::Ultra.tank_lines();
const LITE_OPT_TO_LR_LINES: usize = Tier::Lite.tank_lines();
const LITE_OPT_TO_LR_OFFSET: usize = 24;
const STAGE_LATENT_DEFAULTS_LEN: usize = 8;
const STAGE_LATENT_GLOBAL_MODS_LEN: usize = 5 * 8;
const STAGE_LATENT_BLOCK_MOD_LEN: usize = 4 * 4;
const STAGE_LATENT_OP_P_TO_CORE_OFFSET: usize =
    STAGE_LATENT_DEFAULTS_LEN + STAGE_LATENT_GLOBAL_MODS_LEN + 2 * STAGE_LATENT_BLOCK_MOD_LEN;

const _: () = assert!(LITE_CORE_QUADS == 4);
const _: () = assert!(LITE_CORE_LANES == 16);
const _: () = assert!(FULL_CORE_LANES == 24);
const _: () = assert!(PRO_CORE_LANES == 32);
const _: () = assert!(ULTRA_CORE_LANES == 40);
const _: () = assert!(LITE_W_RO_ELEMS == 192);
const _: () = assert!(STAGE_LATENT_OP_P_TO_CORE_OFFSET == 80);
const _: () = assert!(LITE_W_RO_ELEMS + LITE_CORE_QUADS * CORE_QUAD_LANES == 208);

#[inline(always)]
pub(super) fn clamp_finite_fp16(bits: u16, lo: f32, hi: f32, fallback: f32) -> u16 {
    f32_to_fp16(clamp_finite_f32(fp16_to_f32(bits), lo, hi, fallback))
}

#[inline(always)]
pub(super) fn fp16_sanitized(bits: u16) -> u16 {
    f32_to_fp16(clamp_finite_f32(
        fp16_to_f32(bits),
        -FP16_ABS_MAX,
        FP16_ABS_MAX,
        0.0,
    ))
}

/// Decodes one `240 B` [`CoreQuadWire`] into (`176 B` [`CoreQuadHot`], `64 B` [`CoreQuadExtCold`],
/// `4`-bit rectifier sign mask from explicit `rect_sign_mask`).
pub(super) fn decode_core_quad_wire(
    wire: &CoreQuadWire,
    is_block0: bool,
) -> (CoreQuadHot, CoreQuadExtCold, u8) {
    let mut quad = CoreQuadHot::default();
    let mut ext = CoreQuadExtCold::default();
    let rect_bits = (wire.rect_sign_mask.get() & 0x000F) as u8;
    for l in 0..4 {
        quad.svf_g[l] = clamp_finite_f32(wire.svf_g[l].get(), 1.0e-5, 64.0, 0.25);
        quad.lru_alpha_rel[l] =
            clamp_finite_f32(wire.lru_alpha_rel[l].get(), 0.0, MAX_PARALRU_R_F32, 0.0);
        quad.lru_alpha_atk[l] = clamp_finite_f32(wire.lru_alpha_atk[l].get(), 0.0, 1.0, 0.0);
        quad.svf_k_fp16[l] = clamp_finite_fp16(
            wire.svf_k_fp16[l].get(),
            0.0,
            8.0,
            core::f32::consts::FRAC_1_SQRT_2,
        );
        quad.lru_kappa_fp16[l] = clamp_finite_fp16(wire.lru_kappa_fp16[l].get(), 0.0, 1.0, 0.0);
        quad.adaa_drive_fp16[l] =
            clamp_finite_fp16(wire.adaa_drive_fp16[l].get(), -32.0, 32.0, 0.0);
        quad.lru_bias_drive_fp16[l] =
            clamp_finite_fp16(wire.lru_bias_drive_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.c_lp_fp16[l] = clamp_finite_fp16(wire.c_lp_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.c_bp_fp16[l] = clamp_finite_fp16(wire.c_bp_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.c_kbp_fp16[l] = if is_block0 {
            clamp_finite_fp16(wire.c_kbp_fp16[l].get(), -16.0, 16.0, 0.0)
        } else {
            0
        };
        quad.c_u_fp16[l] = clamp_finite_fp16(wire.c_u_fp16[l].get(), -16.0, 16.0, 0.0);
        quad.g0_fp16[l] = clamp_finite_fp16(wire.g0_fp16[l].get(), 0.0, 2.5, 1.0);
        quad.g_inf_fp16[l] = clamp_finite_fp16(wire.g_inf_fp16[l].get(), 0.0, 2.5, 1.0);
        quad.wavefolder_mix_fp16[l] =
            clamp_finite_fp16(wire.wavefolder_mix_fp16[l].get(), 0.0, 1.0, 0.0);
        quad.svf_k_nl_fp16[l] = if is_block0 {
            clamp_finite_fp16(wire.svf_k_nl_fp16[l].get(), 0.0, MAX_SVF_K_NL, 0.0)
        } else {
            0
        };
        quad.d_pre_fp16[l] = clamp_finite_fp16(wire.d_pre_fp16[l].get(), 0.0, FP16_ABS_MAX, 0.0);
        quad.lin_mix_fp16[l] = clamp_finite_fp16(wire.lin_mix_fp16[l].get(), 0.0, 1.0, 0.0);
        quad.se_w_sq_fp16[l] =
            clamp_finite_fp16(wire.se_w_sq_fp16[l].get(), 0.0, FP16_ABS_MAX, 0.0);
        quad.se_d_bus_fp16[l] =
            clamp_finite_fp16(wire.se_d_bus_fp16[l].get(), 0.0, FP16_ABS_MAX, 0.0);

        ext.out_gain_fp16[l] = clamp_finite_fp16(
            wire.out_gain_fp16[l].get(),
            -MAX_OUT_GAIN,
            MAX_OUT_GAIN,
            0.0,
        );
        ext.in_mid_weight_fp16[l] =
            clamp_finite_fp16(wire.in_mid_weight_fp16[l].get(), -16.0, 16.0, 0.0);
        ext.in_side_weight_fp16[l] =
            clamp_finite_fp16(wire.in_side_weight_fp16[l].get(), -16.0, 16.0, 0.0);
        ext.lru_stereo_link_fp16[l] =
            clamp_finite_fp16(wire.lru_stereo_link_fp16[l].get(), 0.0, 1.0, 0.0);
        ext.lru_duhem_gamma_fp16[l] = clamp_finite_fp16(
            wire.lru_duhem_gamma_fp16[l].get(),
            0.0,
            MAX_PARALRU_DUHEM_GAMMA_F32,
            0.0,
        );
        ext.lru_signed_mix_fp16[l] =
            clamp_finite_fp16(wire.lru_signed_mix_fp16[l].get(), 0.0, 1.0, 0.0);
        ext.glu_mix_fp16[l] = clamp_finite_fp16(wire.glu_mix_fp16[l].get(), -4.0, 4.0, 0.0);
    }
    (quad, ext, rect_bits)
}

/// Decodes and clamps a `48 B` [`FrontSvfWire`] into [`FrontSvfHot`] (`§2.3.4`), normalizing
/// zeroed or identity bypass slots (`c_lp == 0 && c_bp == 0 && (c_u == 0 || c_u == 1)`) across all
/// `4` lanes to canonical `c_u = 1.0` (`is_active = false`) so zeroed arenas never mute audio.
pub(super) fn decode_front_svf_wire(wire: &FrontSvfWire) -> (FrontSvfHot, bool) {
    let mut out = FrontSvfHot::default();
    let mut all_bypass = true;
    for l in 0..4 {
        out.svf_g[l] = clamp_finite_f32(wire.front_svf_g[l].get(), 1e-5, 64.0, 0.25);
        out.svf_k_fp16[l] =
            clamp_finite_fp16(wire.front_svf_k_fp16[l].get(), 0.0, 8.0, FRAC_1_SQRT_2);
        let c_lp_fp16 = clamp_finite_fp16(wire.front_c_lp_fp16[l].get(), -16.0, 16.0, 0.0);
        let c_bp_fp16 = clamp_finite_fp16(wire.front_c_bp_fp16[l].get(), -16.0, 16.0, 0.0);
        let c_u_fp16 = clamp_finite_fp16(wire.front_c_u_fp16[l].get(), -16.0, 16.0, 0.0);
        out.c_lp_fp16[l] = c_lp_fp16;
        out.c_bp_fp16[l] = c_bp_fp16;
        out.c_u_fp16[l] = c_u_fp16;

        let c_lp = fp16_to_f32(c_lp_fp16);
        let c_bp = fp16_to_f32(c_bp_fp16);
        let c_u = fp16_to_f32(c_u_fp16);
        if !(c_lp == 0.0 && c_bp == 0.0 && (c_u == 0.0 || c_u == 1.0)) {
            all_bypass = false;
        }
    }
    if all_bypass {
        out.c_lp_fp16 = [0; 4];
        out.c_bp_fp16 = [0; 4];
        out.c_u_fp16 = [f32_to_fp16(1.0); 4];
    }
    (out, !all_bypass)
}

pub(super) fn decode_tile_wire(wire: &SonaInterBlockTilePairWire) -> SonaInterBlockTileHot {
    let mut t = SonaInterBlockTileHot::default();
    for s in 0..4 {
        for d in 0..4 {
            t.w_odd_4x4_fp16[s][d] =
                f32_to_fp16(clamp_finite_f32(wire.w_odd_4x4[s][d].get(), -8.0, 8.0, 0.0));
            t.w_even_4x4_fp16[s][d] =
                clamp_finite_fp16(wire.w_even_4x4_fp16[s][d].get(), -8.0, 8.0, 0.0);
            t.w_lru_4x4_fp16[s][d] =
                clamp_finite_fp16(wire.w_lru_4x4_fp16[s][d].get(), -8.0, 8.0, 0.0);
        }
    }
    t
}

fn unpack_w_ro_into(
    words: &[U16],
    num_lanes: usize,
    dst: &mut [CoreQuadReadoutHot; MAX_CORE_QUADS],
) {
    for l in 0..num_lanes {
        let q = l >> 2;
        let k = l & 3;
        let b = l * READOUT_WEIGHTS_PER_LANE;
        dst[q].pre_conv_odd_l_fp16[k] = fp16_sanitized(words[b].get());
        dst[q].pre_conv_odd_r_fp16[k] = fp16_sanitized(words[b + 1].get());
        dst[q].pre_conv_even_l_fp16[k] = fp16_sanitized(words[b + 2].get());
        dst[q].pre_conv_even_r_fp16[k] = fp16_sanitized(words[b + 3].get());
        dst[q].pre_conv_lru_l_fp16[k] = fp16_sanitized(words[b + 4].get());
        dst[q].pre_conv_lru_r_fp16[k] = fp16_sanitized(words[b + 5].get());
        dst[q].direct_odd_l_fp16[k] = fp16_sanitized(words[b + 6].get());
        dst[q].direct_odd_r_fp16[k] = fp16_sanitized(words[b + 7].get());
        dst[q].direct_even_l_fp16[k] = fp16_sanitized(words[b + 8].get());
        dst[q].direct_even_r_fp16[k] = fp16_sanitized(words[b + 9].get());
        dst[q].direct_lru_l_fp16[k] = fp16_sanitized(words[b + 10].get());
        dst[q].direct_lru_r_fp16[k] = fp16_sanitized(words[b + 11].get());
    }
}

fn decode_crossbar_block_snapshot(
    blk: &SonaCrossbarBlockWire,
    w_ro_and_mods: &[U16],
    num_lanes: usize,
) -> TierCrossbarSnapshot {
    let mut snap = TierCrossbarSnapshot::default();
    for q in 0..MAX_CORE_QUADS {
        for l in 0..CORE_QUAD_LANES {
            snap.op_p_to_core[q][l] =
                clamp_finite_fp16(blk.op_p_to_core_fp16[q][l].get(), -8.0, 8.0, 0.0);
            snap.phasor_to_core[q][l] =
                clamp_finite_fp16(blk.phasor_to_core_fp16[q][l].get(), -8.0, 8.0, 0.0);
        }
    }
    for idx in 0..CROSSBAR_OPT_TO_LR_LINES {
        snap.opt_to_lr[idx] = [
            clamp_finite_fp16(blk.opt_to_lr_fp16[idx][0].get(), -4.0, 4.0, 0.0),
            clamp_finite_fp16(blk.opt_to_lr_fp16[idx][1].get(), -4.0, 4.0, 0.0),
        ];
    }
    for l in 0..PHASOR_STEREO_COUNT {
        let th = clamp_finite_f32(
            fp16_to_f32(blk.phasor_stereo_phase_fp16[l].get()),
            -core::f32::consts::PI,
            core::f32::consts::PI,
            0.0,
        );
        let (c, s) = algebraic_unit_rotor_f32(th);
        snap.phasor_st_cos[l] = f32_to_fp16(c);
        snap.phasor_st_sin[l] = f32_to_fp16(s);
    }
    let w_count = num_lanes * READOUT_WEIGHTS_PER_LANE;
    unpack_w_ro_into(&w_ro_and_mods[..w_count], num_lanes, &mut snap.readouts);
    for i in 0..RO_GAINS_SCALAR_COUNT {
        snap.ro_gains_fp16[i] = fp16_sanitized(w_ro_and_mods[w_count + i].get());
    }
    snap
}

fn decode_lite_crossbar_snapshot(
    ro: &LinearReadoutLiteWire,
    rho_tail: &[F32; 32],
) -> TierCrossbarSnapshot {
    let mut snap = TierCrossbarSnapshot::default();
    let f_gains = [
        ro.pre_conv_u_gain[0].get(),
        ro.pre_conv_u_gain[1].get(),
        ro.pre_conv_hp_gain[0].get(),
        ro.pre_conv_hp_gain[1].get(),
        ro.direct_s2_u_gain[0].get(),
        ro.direct_s2_u_gain[1].get(),
        ro.direct_s2_hp_gain[0].get(),
        ro.direct_s2_hp_gain[1].get(),
    ];
    for (i, &g) in f_gains.iter().enumerate() {
        snap.ro_gains_fp16[i] = f32_to_fp16(clamp_finite_f32(g, -FP16_ABS_MAX, FP16_ABS_MAX, 0.0));
    }
    unpack_w_ro_into(
        &ro.w_ro_fp16[..LITE_W_RO_ELEMS],
        LITE_CORE_LANES,
        &mut snap.readouts,
    );
    for q in 0..LITE_CORE_QUADS {
        for l in 0..CORE_QUAD_LANES {
            snap.op_p_to_core[q][l] = clamp_finite_fp16(
                ro.stage_latent_mods_fp16
                    [STAGE_LATENT_OP_P_TO_CORE_OFFSET + q * CORE_QUAD_LANES + l]
                    .get(),
                -8.0,
                8.0,
                0.0,
            );
            snap.phasor_to_core[q][l] = clamp_finite_fp16(
                ro.w_ro_fp16[LITE_W_RO_ELEMS + q * CORE_QUAD_LANES + l].get(),
                -8.0,
                8.0,
                0.0,
            );
        }
    }
    for idx in 0..LITE_OPT_TO_LR_LINES {
        snap.opt_to_lr[idx] = [
            f32_to_fp16(clamp_finite_f32(
                rho_tail[LITE_OPT_TO_LR_OFFSET + idx * 2].get(),
                -4.0,
                4.0,
                0.0,
            )),
            f32_to_fp16(clamp_finite_f32(
                rho_tail[LITE_OPT_TO_LR_OFFSET + idx * 2 + 1].get(),
                -4.0,
                4.0,
                0.0,
            )),
        ];
    }
    snap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wire_decode_clamps_and_tile_saturation() {
        use zerocopy::FromZeros;

        let mut cw = CoreQuadWire::new_zeroed();
        cw.svf_g[0] = F32::new(f32::NAN);
        cw.lru_kappa_fp16[0] = U16::new(f32_to_fp16(12.0));
        cw.adaa_drive_fp16[0] = U16::new(f32_to_fp16(-12.5));
        cw.lru_bias_drive_fp16[0] = U16::new(f32_to_fp16(-25.0));
        cw.se_d_bus_fp16[0] = U16::new(f32_to_fp16(6.0));
        cw.in_mid_weight_fp16[0] = U16::new(f32_to_fp16(20.0));
        cw.in_side_weight_fp16[0] = U16::new(f32_to_fp16(-20.0));
        cw.lru_stereo_link_fp16[0] = U16::new(f32_to_fp16(2.5));
        cw.lru_duhem_gamma_fp16[0] = U16::new(f32_to_fp16(100.0));
        cw.lru_signed_mix_fp16[0] = U16::new(f32_to_fp16(0.5));
        cw.glu_mix_fp16[0] = U16::new(f32_to_fp16(-6.0));
        cw.rect_sign_mask = U16::new(0b1110);
        cw.wavefolder_mix_fp16[1] = U16::new(0x8000);
        cw.wavefolder_mix_fp16[2] = U16::new(f32_to_fp16(0.25));
        cw.wavefolder_mix_fp16[3] = U16::new(0xFC00);
        cw.svf_k_nl_fp16[0] = U16::new(f32_to_fp16(24.0));
        cw.svf_k_nl_fp16[1] = U16::new(f32_to_fp16(-2.0));
        cw.svf_k_nl_fp16[2] = U16::new(f32_to_fp16(f32::NAN));
        cw.c_kbp_fp16[0] = U16::new(f32_to_fp16(1.5));
        let (hq, h_ext, rect_bits) = decode_core_quad_wire(&cw, true);
        assert_eq!(rect_bits, 0b1110);
        assert_eq!(fp16_to_f32(hq.wavefolder_mix_fp16[1]), 0.0);
        assert_eq!(fp16_to_f32(hq.wavefolder_mix_fp16[2]), 0.25);
        assert_eq!(fp16_to_f32(hq.wavefolder_mix_fp16[3]), 0.0);
        assert_eq!(fp16_to_f32(hq.svf_k_nl_fp16[0]), 16.0);
        assert_eq!(hq.svf_k_nl_fp16[1], 0);
        assert_eq!(hq.svf_k_nl_fp16[2], 0);
        assert_eq!(fp16_to_f32(hq.c_kbp_fp16[0]), 1.5);
        let (lin_hq, _lin_ext, _) = decode_core_quad_wire(&cw, false);
        assert_eq!(lin_hq.svf_k_nl_fp16, [0; 4]);
        assert_eq!(lin_hq.c_kbp_fp16[0], 0);
        assert_eq!(hq.svf_g[0], 0.25);
        assert_eq!(fp16_to_f32(hq.lru_kappa_fp16[0]), 1.0);
        assert_eq!(fp16_to_f32(hq.adaa_drive_fp16[0]), -12.5);
        assert_eq!(fp16_to_f32(hq.lru_bias_drive_fp16[0]), -16.0);
        assert_eq!(fp16_to_f32(hq.se_d_bus_fp16[0]), 6.0);
        assert_eq!(fp16_to_f32(h_ext.in_mid_weight_fp16[0]), 16.0);
        assert_eq!(fp16_to_f32(h_ext.in_side_weight_fp16[0]), -16.0);
        assert_eq!(fp16_to_f32(h_ext.lru_stereo_link_fp16[0]), 1.0);
        assert_eq!(fp16_to_f32(h_ext.lru_duhem_gamma_fp16[0]), 64.0);
        assert_eq!(fp16_to_f32(h_ext.lru_signed_mix_fp16[0]), 0.5);
        assert_eq!(fp16_to_f32(h_ext.glu_mix_fp16[0]), -4.0);

        let mut tw = SonaInterBlockTilePairWire::new_zeroed();
        tw.w_odd_4x4[0][0] = F32::new(-12.0);
        tw.w_even_4x4_fp16[0][0] = U16::new(f32_to_fp16(12.0));
        let ht = decode_tile_wire(&tw);
        assert_eq!(fp16_to_f32(ht.w_odd_4x4_fp16[0][0]), -8.0);
        assert_eq!(fp16_to_f32(ht.w_even_4x4_fp16[0][0]), 8.0);
    }

    #[test]
    fn test_decode_front_svf_wire_clamping_and_bypass() {
        use zerocopy::FromZeros;

        let zeroed = FrontSvfWire::new_zeroed();
        let (hot_z, active_z) = decode_front_svf_wire(&zeroed);
        assert!(!active_z, "zeroed FrontSvfWire must normalize to bypass");
        assert_eq!(hot_z.svf_g, [1e-5; 4]);
        assert_eq!(hot_z.svf_k_fp16, [0; 4]);
        assert_eq!(hot_z.c_lp_fp16, [0; 4]);
        assert_eq!(hot_z.c_bp_fp16, [0; 4]);
        assert_eq!(hot_z.c_u_fp16, [f32_to_fp16(1.0); 4]);

        let mut raw = FrontSvfWire::new_zeroed();
        raw.front_svf_g = [
            F32::new(f32::NAN),
            F32::new(-1.0),
            F32::new(100.0),
            F32::new(0.5),
        ];
        raw.front_svf_k_fp16 = [
            U16::new(0x7E00), // NaN -> FRAC_1_SQRT_2
            U16::new(f32_to_fp16(-0.5)),
            U16::new(f32_to_fp16(12.0)),
            U16::new(f32_to_fp16(0.5)),
        ];
        raw.front_c_lp_fp16 = [
            U16::new(f32_to_fp16(20.0)),
            U16::new(0x7E00),
            U16::new(0),
            U16::new(f32_to_fp16(-24.0)),
        ];
        raw.front_c_bp_fp16 = [
            U16::new(f32_to_fp16(-30.0)),
            U16::new(f32_to_fp16(0.25)),
            U16::new(0),
            U16::new(0xFC00),
        ];
        raw.front_c_u_fp16 = [
            U16::new(f32_to_fp16(18.0)),
            U16::new(f32_to_fp16(-18.0)),
            U16::new(0), // lane 2 stays 0.0 when quad is active
            U16::new(0x8000),
        ];
        let (hot_a, active_a) = decode_front_svf_wire(&raw);
        assert!(active_a);
        assert_eq!(hot_a.svf_g, [0.25, 1e-5, 64.0, 0.5]);
        assert_eq!(
            hot_a.svf_k_fp16,
            [
                f32_to_fp16(FRAC_1_SQRT_2),
                0,
                f32_to_fp16(8.0),
                f32_to_fp16(0.5),
            ]
        );
        assert_eq!(
            hot_a.c_lp_fp16,
            [f32_to_fp16(16.0), 0, 0, f32_to_fp16(-16.0)]
        );
        assert_eq!(
            hot_a.c_bp_fp16,
            [f32_to_fp16(-16.0), f32_to_fp16(0.25), 0, 0]
        );
        assert_eq!(
            hot_a.c_u_fp16,
            [f32_to_fp16(16.0), f32_to_fp16(-16.0), 0, 0x8000]
        );
    }
}
