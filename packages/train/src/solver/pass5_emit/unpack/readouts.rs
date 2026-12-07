//! `LinearReadout` and `ModalConvolver` prefix-override wire decoders for
//! [`super::decode_dnam_bin_to_model`] (`ref[container.dnam.tier-prefix]`).

use dnam_kernels::fp16_to_f32;
use dnam_vm::bin::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
    KautzSoaBlockWire,
};
use zerocopy::byteorder::little_endian::U16;

use super::super::super::model::{KautzPairF64, SonaModelF64, TierReadoutPrefixF64};
use super::super::pack::readouts::PrefixOverrideWireDecode;

#[inline]
pub(super) fn fp16_f64(bits: u16) -> f64 {
    f64::from(fp16_to_f32(bits))
}

fn unpack_kautz_block(
    blk: &KautzSoaBlockWire,
    dst: &mut [KautzPairF64],
    pfx: &mut TierReadoutPrefixF64,
    base: usize,
) {
    for (i, kp) in dst.iter_mut().take(4).enumerate() {
        kp.r_low = f64::from(blk.r_low[i].get());
        kp.onset_delay_samp = blk.onset_delay_samp[i].get();
        kp.c_cross = fp16_f64(blk.c_cross_fp16[i].get());
        kp.theta = f64::from(blk.theta[i].get());
        kp.b_gamma = f64::from(blk.b_gamma[i].get());
        kp.c_re_l = f64::from(blk.c_re_l[i].get());
        kp.c_im_l = f64::from(blk.c_im_l[i].get());
        kp.c_re_r = f64::from(blk.c_re_r[i].get());
        kp.c_im_r = f64::from(blk.c_im_r[i].get());
        let idx = base + i;
        pfx.kautz_b_gamma[idx] = kp.b_gamma;
        pfx.kautz_c_re_l[idx] = kp.c_re_l;
        pfx.kautz_c_im_l[idx] = kp.c_im_l;
        pfx.kautz_c_re_r[idx] = kp.c_re_r;
        pfx.kautz_c_im_r[idx] = kp.c_im_r;
    }
}

fn read_w_ro_fp16(src: &[U16], w_ro: &mut [[f64; 12]], lanes: usize) {
    for l in 0..lanes {
        for col in 0..12 {
            w_ro[l][col] = fp16_f64(src[l * 12 + col].get());
        }
    }
}

fn read_scalar_gains_fp16(src: &[U16], pfx: &mut TierReadoutPrefixF64) {
    pfx.pre_conv_u_gain = [fp16_f64(src[0].get()), fp16_f64(src[1].get())];
    pfx.pre_conv_hp_gain = [fp16_f64(src[2].get()), fp16_f64(src[3].get())];
    pfx.direct_s2_u_gain = [fp16_f64(src[4].get()), fp16_f64(src[5].get())];
    pfx.direct_s2_hp_gain = [fp16_f64(src[6].get()), fp16_f64(src[7].get())];
}

pub(super) fn unpack_lite_prefix(
    a0: &Arena0LiteWire,
    kautz: &mut [KautzPairF64],
) -> TierReadoutPrefixF64 {
    let mut pfx = TierReadoutPrefixF64::default();
    let ro = &a0.linear_readout_lite;
    pfx.pre_conv_u_gain = ro.pre_conv_u_gain.map(|v| f64::from(v.get()));
    pfx.pre_conv_hp_gain = ro.pre_conv_hp_gain.map(|v| f64::from(v.get()));
    pfx.direct_s2_u_gain = ro.direct_s2_u_gain.map(|v| f64::from(v.get()));
    pfx.direct_s2_hp_gain = ro.direct_s2_hp_gain.map(|v| f64::from(v.get()));
    read_w_ro_fp16(&ro.w_ro_fp16[..192], &mut pfx.w_ro, 16);
    for i in 0..32 {
        pfx.fir_l[i] = f64::from(a0.conv_fir_lite.fir_l[i].get());
        pfx.fir_r[i] = f64::from(a0.conv_fir_lite.fir_r[i].get());
    }
    unpack_kautz_block(&a0.conv_kautz_lite[0], &mut kautz[0..4], &mut pfx, 0);
    unpack_kautz_block(&a0.conv_kautz_lite[1], &mut kautz[4..8], &mut pfx, 4);
    pfx
}

pub(super) fn unpack_full_prefix(
    a1: &Arena1FullDeltaWire,
    kautz: &mut [KautzPairF64],
    base_pfx: &TierReadoutPrefixF64,
    apply_ov: bool,
) -> TierReadoutPrefixF64 {
    let mut pfx = base_pfx.clone();
    let ro = &a1.linear_readout_full;
    read_w_ro_fp16(&ro.w_ro_and_mods_fp16[..288], &mut pfx.w_ro, 24);
    read_scalar_gains_fp16(&ro.w_ro_and_mods_fp16[288..296], &mut pfx);
    for i in 0..16 {
        pfx.fir_l[32 + i] = f64::from(a1.conv_fir_full.fir_l[i].get());
        pfx.fir_r[32 + i] = f64::from(a1.conv_fir_full.fir_r[i].get());
    }
    unpack_kautz_block(&a1.conv_kautz_full, &mut kautz[8..12], &mut pfx, 8);
    if apply_ov && let Some(ov) = PrefixOverrideWireDecode::full_from_bytes(&ro.prefix_override) {
        for i in 0..16 {
            pfx.fir_l[i] = f64::from(ov.fir_l[i].get());
            pfx.fir_r[i] = f64::from(ov.fir_r[i].get());
            pfx.fir_l[16 + i] = fp16_f64(ro.w_ro_and_mods_fp16[296 + i].get());
            pfx.fir_r[16 + i] = fp16_f64(ro.w_ro_and_mods_fp16[312 + i].get());
        }
        for m in 0..4 {
            pfx.kautz_c_re_l[m] = f64::from(ov.c_re_l[m].get());
            pfx.kautz_c_im_l[m] = f64::from(ov.c_im_l[m].get());
            pfx.kautz_c_re_r[m] = f64::from(ov.c_re_r[m].get());
            pfx.kautz_c_im_r[m] = f64::from(ov.c_im_r[m].get());
        }
        for m in 0..8 {
            pfx.kautz_b_gamma[m] = fp16_f64(ro.w_ro_and_mods_fp16[328 + m].get());
        }
        for idx in 0..4 {
            let off = 336 + idx * 4;
            pfx.kautz_c_re_l[4 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off].get());
            pfx.kautz_c_im_l[4 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 1].get());
            pfx.kautz_c_re_r[4 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 2].get());
            pfx.kautz_c_im_r[4 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 3].get());
        }
    }
    pfx
}

pub(super) fn unpack_pro_prefix(
    a2: &Arena2ProDeltaWire,
    kautz: &mut [KautzPairF64],
    base_pfx: &TierReadoutPrefixF64,
    apply_ov: bool,
) -> TierReadoutPrefixF64 {
    let mut pfx = base_pfx.clone();
    let ro = &a2.linear_readout_pro;
    read_w_ro_fp16(&ro.w_ro_and_mods_fp16[..384], &mut pfx.w_ro, 32);
    read_scalar_gains_fp16(&ro.w_ro_and_mods_fp16[384..392], &mut pfx);
    for i in 0..48 {
        pfx.fir_l[48 + i] = f64::from(a2.conv_fir_pro.fir_l[i].get());
        pfx.fir_r[48 + i] = f64::from(a2.conv_fir_pro.fir_r[i].get());
    }
    for b in 0..3 {
        let base = 12 + b * 4;
        unpack_kautz_block(
            &a2.conv_kautz_pro[b],
            &mut kautz[base..base + 4],
            &mut pfx,
            base,
        );
    }
    if apply_ov && let Some(ov) = PrefixOverrideWireDecode::pro_from_bytes(&ro.prefix_override) {
        for i in 0..32 {
            pfx.fir_l[i] = f64::from(ov.fir_l[i].get());
            pfx.fir_r[i] = f64::from(ov.fir_r[i].get());
        }
        for i in 0..16 {
            pfx.fir_l[32 + i] = fp16_f64(ro.w_ro_and_mods_fp16[392 + i].get());
            pfx.fir_r[32 + i] = fp16_f64(ro.w_ro_and_mods_fp16[408 + i].get());
        }
        for m in 0..8 {
            pfx.kautz_c_re_l[m] = f64::from(ov.c_re_l[m].get());
            pfx.kautz_c_im_l[m] = f64::from(ov.c_im_l[m].get());
            pfx.kautz_c_re_r[m] = f64::from(ov.c_re_r[m].get());
            pfx.kautz_c_im_r[m] = f64::from(ov.c_im_r[m].get());
        }
        for m in 0..12 {
            pfx.kautz_b_gamma[m] = fp16_f64(ro.w_ro_and_mods_fp16[424 + m].get());
        }
        for idx in 0..4 {
            let off = 436 + idx * 4;
            pfx.kautz_c_re_l[8 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off].get());
            pfx.kautz_c_im_l[8 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 1].get());
            pfx.kautz_c_re_r[8 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 2].get());
            pfx.kautz_c_im_r[8 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 3].get());
        }
    }
    pfx
}

pub(super) fn unpack_ultra_prefix(
    a3: &Arena3UltraDeltaWire,
    kautz: &mut [KautzPairF64],
    base_pfx: &TierReadoutPrefixF64,
    apply_ov: bool,
) -> TierReadoutPrefixF64 {
    let mut pfx = base_pfx.clone();
    let ro = &a3.linear_readout_ultra;
    read_w_ro_fp16(&ro.w_ro_and_mods_fp16[..480], &mut pfx.w_ro, 40);
    read_scalar_gains_fp16(&ro.w_ro_and_mods_fp16[480..488], &mut pfx);
    for i in 0..32 {
        pfx.fir_l[96 + i] = f64::from(a3.conv_fir_ultra.fir_l[i].get());
        pfx.fir_r[96 + i] = f64::from(a3.conv_fir_ultra.fir_r[i].get());
    }
    for b in 0..2 {
        let base = 24 + b * 4;
        unpack_kautz_block(
            &a3.conv_kautz_ultra[b],
            &mut kautz[base..base + 4],
            &mut pfx,
            base,
        );
    }
    if apply_ov && let Some(ov) = PrefixOverrideWireDecode::ultra_from_bytes(&ro.prefix_override) {
        for i in 0..48 {
            pfx.fir_l[i] = f64::from(ov.fir_l[i].get());
            pfx.fir_r[i] = f64::from(ov.fir_r[i].get());
            pfx.fir_l[48 + i] = fp16_f64(ro.w_ro_and_mods_fp16[488 + i].get());
            pfx.fir_r[48 + i] = fp16_f64(ro.w_ro_and_mods_fp16[536 + i].get());
        }
        for m in 0..12 {
            pfx.kautz_c_re_l[m] = f64::from(ov.c_re_l[m].get());
            pfx.kautz_c_im_l[m] = f64::from(ov.c_im_l[m].get());
            pfx.kautz_c_re_r[m] = f64::from(ov.c_re_r[m].get());
            pfx.kautz_c_im_r[m] = f64::from(ov.c_im_r[m].get());
        }
        for m in 0..24 {
            pfx.kautz_b_gamma[m] = fp16_f64(ro.w_ro_and_mods_fp16[584 + m].get());
        }
        for idx in 0..12 {
            let off = 608 + idx * 4;
            pfx.kautz_c_re_l[12 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off].get());
            pfx.kautz_c_im_l[12 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 1].get());
            pfx.kautz_c_re_r[12 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 2].get());
            pfx.kautz_c_im_r[12 + idx] = fp16_f64(ro.w_ro_and_mods_fp16[off + 3].get());
        }
    }
    pfx
}

pub(super) fn apply_highest_prefix_to_model(model: &mut SonaModelF64, pfx: &TierReadoutPrefixF64) {
    model.pre_conv_u_gain = pfx.pre_conv_u_gain;
    model.pre_conv_hp_gain = pfx.pre_conv_hp_gain;
    model.direct_s2_u_gain = pfx.direct_s2_u_gain;
    model.direct_s2_hp_gain = pfx.direct_s2_hp_gain;
    model.w_ro = pfx.w_ro;
    model.fir_l = pfx.fir_l;
    model.fir_r = pfx.fir_r;
    for (k, kp) in model.kautz.iter_mut().enumerate() {
        kp.b_gamma = pfx.kautz_b_gamma[k];
        kp.c_re_l = pfx.kautz_c_re_l[k];
        kp.c_im_l = pfx.kautz_c_im_l[k];
        kp.c_re_r = pfx.kautz_c_re_r[k];
        kp.c_im_r = pfx.kautz_c_im_r[k];
    }
}
