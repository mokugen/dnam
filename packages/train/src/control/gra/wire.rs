//! `ControlBus v4 (GRA)` wire bridge converting `f64` [`GraParams`] to `dnam-vm`'s `#![no_std]`
//! [`GraBaseWeights`] / [`GraUltraWeights`] and packing either inline `"GRA0"` payloads inside
//! `gra_lite[768]` or `"GRA\0"` overflow streams (`ref[container.dnam.cp1-profile]`).

use dnam_kernels::f32_to_fp16;
use dnam_vm::bin::{Arena0ControlBusWire, Arena3ControlBusWire};
use dnam_vm::control::bus::load::wire_gra::{
    QUAD_LFO_EXT_WIRE_BYTES, QuadLfoExtWire, encode_inline_gra0_lite,
    encode_overflow_gra_stream_into, encoded_profile_block_len, inline_cp1_byte_spans,
    quantize_log_inertia_q8,
};
use dnam_vm::control::gra::{
    GRA_DYN_WIRE_SLOTS as VM_GRA_DYN_WIRE_SLOTS, GRA_OUT_DELTA_DIM as VM_GRA_OUT_DELTA_DIM,
    GraBaseWeights, GraTierProfile as VmGraProfile, GraUltraWeights, GraWeights as VmGraWeights,
};
use dnam_vm::math::LOG_INERTIA_ALPHA_3K_LUT;
use zerocopy::byteorder::little_endian::{F32, U16};

use crate::error::TrainError;

use super::model::{
    GRA_DYN_WIRE_SLOTS, GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraDynGateWeights, GraParams,
    GraTierProfile, canonicalize_zero_f32,
};

const _: () = assert!(GRA_OUT_DELTA_DIM == VM_GRA_OUT_DELTA_DIM);
const _: () = assert!(GRA_DYN_WIRE_SLOTS == VM_GRA_DYN_WIRE_SLOTS);
const _: () = assert!(core::mem::size_of::<QuadLfoExtWire>() == QUAD_LFO_EXT_WIRE_BYTES);

#[inline]
fn to_vm_profile(profile: GraTierProfile) -> VmGraProfile {
    match profile {
        GraTierProfile::Lite => VmGraProfile::Lite,
        GraTierProfile::Full => VmGraProfile::Full,
        GraTierProfile::Pro => VmGraProfile::Pro,
        GraTierProfile::Ultra => VmGraProfile::Ultra,
    }
}

#[inline]
fn clean_f32(v: f64) -> f32 {
    if v.is_finite() {
        canonicalize_zero_f32(v as f32)
    } else {
        0.0
    }
}

fn fill_vm_gra_weights<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    src: &GraParams,
    out: &mut VmGraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
) {
    let profile = to_vm_profile(src.profile);
    out.clear(profile);
    out.active = true;
    out.xi_dim = src.xi_dim.min(GRA_MAX_XI) as u8;
    out.trust_radius = clean_f32(src.trust_radius);
    out.anchor_margin = clean_f32(src.anchor_margin);
    out.has_rat_direct = src
        .w_rat_direct
        .iter()
        .flatten()
        .any(|&v| v.is_finite() && v != 0.0);

    let (d, h, m, r_pade) = profile.dims();
    let xi_dim = usize::from(out.xi_dim);
    for r in 0..d.min(D_CAP) {
        for c in 0..xi_dim {
            out.w_in[r][c] = clean_f32(src.w_in[r][c]);
        }
        for c in 0..h.min(H_CAP) {
            out.w_o[r][c] = clean_f32(src.w_o[r][c]);
        }
    }
    for r in 0..h.min(H_CAP) {
        for c in 0..d.min(D_CAP) {
            out.w_g[r][c] = clean_f32(src.w_g[r][c]);
            out.w_v[r][c] = clean_f32(src.w_v[r][c]);
        }
    }
    for r in 0..r_pade.min(R_CAP) {
        for c in 0..d.min(D_CAP) {
            out.w_den[r][c] = clean_f32(src.w_den[r][c]);
        }
    }
    for k in 0..m.min(M_CAP) {
        for c in 0..d.min(D_CAP) {
            out.w_num[k][c] = clean_f32(src.w_num[k][c]);
        }
        for row in 0..GRA_OUT_DELTA_DIM {
            out.v_proto[k][row] = clean_f32(src.v_proto[k][row]);
            out.w_rat_direct[row][k] = clean_f32(src.w_rat_direct[row][k]);
        }
    }

    let dg = &src.dyn_gate;
    for l in 0..4 {
        out.dyn_gate.w_lfo_base[l] = clean_f32(dg.w_lfo_base[l]);
        out.dyn_gate.w_lfo_base_ext[l] = clean_f32(dg.w_lfo_base_ext[l]);
        out.dyn_gate.w_env_base[l] = clean_f32(dg.w_env_base[l]);
        out.dyn_gate.env_pade_den[l] = clean_f32(dg.env_pade_den[l]);
        for c in 0..d.min(D_CAP) {
            out.dyn_gate.w_knob_lfo[l][c] = clean_f32(dg.w_knob_lfo[l][c]);
            out.dyn_gate.w_knob_lfo_ext[l][c] = clean_f32(dg.w_knob_lfo_ext[l][c]);
            out.dyn_gate.w_knob_env[l][c] = clean_f32(dg.w_knob_env[l][c]);
        }
    }
    for c in 0..d.min(D_CAP) {
        out.dyn_gate.lfo_rate_knob[c] = clean_f32(dg.lfo_rate_knob[c]);
        for j in 0..3 {
            out.dyn_gate.lfo_rate_knobs_ext[j][c] = clean_f32(dg.lfo_rate_knobs_ext[j][c]);
        }
    }
    out.dyn_gate.alpha_up = clean_f32(dg.alpha_up);
    out.dyn_gate.alpha_dn = clean_f32(dg.alpha_dn);
    for j in 0..4 {
        let up_f = clean_f32(dg.lfo_alpha_up_3k[j]).clamp(LOG_INERTIA_ALPHA_3K_LUT[0], 1.0);
        let dn_f = clean_f32(dg.lfo_alpha_dn_3k[j]).clamp(LOG_INERTIA_ALPHA_3K_LUT[0], 1.0);
        let up_q = quantize_log_inertia_q8(up_f);
        let dn_q = quantize_log_inertia_q8(dn_f);
        out.dyn_gate.lfo_alpha_up_q8[j] = up_q;
        out.dyn_gate.lfo_alpha_dn_q8[j] = dn_q;
        out.dyn_gate.lfo_alpha_up_3k[j] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(up_q)];
        out.dyn_gate.lfo_alpha_dn_3k[j] = LOG_INERTIA_ALPHA_3K_LUT[usize::from(dn_q)];
    }
    out.dyn_gate.lfo_dphi_train_ext = [
        clean_f32(dg.lfo_dphi_train_ext[0]),
        clean_f32(dg.lfo_dphi_train_ext[1]),
    ];
    out.dyn_gate.lfo_skew_ext = [
        clean_f32(dg.lfo_skew_ext[0]).clamp(-1.0, 1.0),
        clean_f32(dg.lfo_skew_ext[1]).clamp(-1.0, 1.0),
    ];
    out.dyn_gate.lfo_active_mask = dg.lfo_active_mask & 0x0F;
    out.dyn_gate.lfo_rate_oct_mask = dg.lfo_rate_oct_mask & 0x0F;
    out.dyn_gate.quad_lfo_active = dg.quad_lfo_active;
    out.dyn_gate.log_inertia_active = dg.log_inertia_active || dg.quad_lfo_active;
    for (dst, &v) in out.dyn_gate.lfo_fm_lt.iter_mut().zip(dg.lfo_fm_lt.iter()) {
        *dst = clean_f32(v);
    }
    for row in 0..GRA_OUT_DELTA_DIM {
        for col in 0..8 {
            out.dyn_gate.dyn_to_out[row][col] = clean_f32(dg.dyn_to_out[row][col]);
        }
        for col in 0..4 {
            out.dyn_gate.dyn_to_out_lfo_ext[row][col] = clean_f32(dg.dyn_to_out_lfo_ext[row][col]);
        }
    }
    out.enforce_anchor_invariant();
    out.dyn_gate.rebuild_active_dyn_rows();
}

/// Packs [`GraDynGateWeights`] Quad-LFO metadata into the `36 B` `zerocopy` [`QuadLfoExtWire`].
#[must_use]
pub fn pack_gra_quad_lfo_ext_wire(src: &GraDynGateWeights) -> QuadLfoExtWire {
    let mut up_q8 = [0_u8; 4];
    let mut dn_q8 = [0_u8; 4];
    for j in 0..4 {
        up_q8[j] = quantize_log_inertia_q8(clean_f32(src.lfo_alpha_up_3k[j]));
        dn_q8[j] = quantize_log_inertia_q8(clean_f32(src.lfo_alpha_dn_3k[j]));
    }
    let mut lfo_fm_lt_fp16 = [U16::new(0); 6];
    for (dst, &val) in lfo_fm_lt_fp16.iter_mut().zip(src.lfo_fm_lt.iter()) {
        *dst = U16::new(f32_to_fp16(clean_f32(val)));
    }
    QuadLfoExtWire {
        lfo_dphi_train_ext: [
            F32::new(clean_f32(src.lfo_dphi_train_ext[0])),
            F32::new(clean_f32(src.lfo_dphi_train_ext[1])),
        ],
        lfo_skew_ext_fp16: [
            U16::new(f32_to_fp16(clean_f32(src.lfo_skew_ext[0]).clamp(-1.0, 1.0))),
            U16::new(f32_to_fp16(clean_f32(src.lfo_skew_ext[1]).clamp(-1.0, 1.0))),
        ],
        lfo_alpha_up_q8: up_q8,
        lfo_alpha_dn_q8: dn_q8,
        lfo_active_mask: src.lfo_active_mask & 0x0F,
        lfo_rate_oct_mask: src.lfo_rate_oct_mask & 0x0F,
        lfo_fm_lt_fp16,
        _pad: [0, 0],
    }
}

/// Converts base (`Lite..Pro`) [`GraParams`] to `dnam-vm`'s [`GraBaseWeights`].
#[must_use]
pub fn gra_params_to_vm_base(src: &GraParams) -> GraBaseWeights {
    let mut out = GraBaseWeights::zeros(VmGraProfile::Lite);
    fill_vm_gra_weights(src, &mut out);
    out
}

/// Converts Ultra [`GraParams`] to `dnam-vm`'s [`GraUltraWeights`].
#[must_use]
pub fn gra_params_to_vm_ultra(src: &GraParams) -> GraUltraWeights {
    let mut out = GraUltraWeights::zeros(VmGraProfile::Ultra);
    fill_vm_gra_weights(src, &mut out);
    out
}

/// Packs optional base + ultra [`GraParams`] into either inline `"GRA0"` (`a0_cb.gra_lite`) when
/// a compact base-only payload fits behind inline `CP1` slices, or appends a `"GRA\0"` overflow
/// stream cleanly onto `overflow_tail`.
pub fn pack_gra_into_wire(
    base: Option<&GraParams>,
    ultra: Option<&GraParams>,
    a0_cb: &mut Arena0ControlBusWire,
    _a3_cb: &mut Arena3ControlBusWire,
    overflow_tail: &mut Vec<u8>,
) -> Result<(), TrainError> {
    if base.is_none() && ultra.is_none() {
        return Ok(());
    }
    let vm_base = base.map(gra_params_to_vm_base);
    let vm_ultra = ultra.map(gra_params_to_vm_ultra);

    if overflow_tail.is_empty()
        && let (Some(b), None) = (&vm_base, &vm_ultra)
        && let Ok((cp1_base_bytes, _)) = inline_cp1_byte_spans(a0_cb)
    {
        let start = (cp1_base_bytes + 1) & !1;
        let needed = encoded_profile_block_len(b, GRA_OUT_DELTA_DIM, false);
        if start + needed <= a0_cb.gra_lite.len()
            && encode_inline_gra0_lite(b, GRA_OUT_DELTA_DIM, false, a0_cb).is_ok()
        {
            return Ok(());
        }
    }

    let base_cap = vm_base
        .as_ref()
        .map_or(0, |b| encoded_profile_block_len(b, GRA_OUT_DELTA_DIM, true));
    let ultra_cap = vm_ultra
        .as_ref()
        .map_or(0, |u| encoded_profile_block_len(u, GRA_OUT_DELTA_DIM, true));
    let mut buf = vec![0_u8; 16 + base_cap + ultra_cap];
    let written = encode_overflow_gra_stream_into(vm_base.as_ref(), vm_ultra.as_ref(), &mut buf)?;
    overflow_tail.extend_from_slice(&buf[..written]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use dnam_vm::control::bus::load::wire_gra::{decode_gra_weights, validate_inline_gra0};
    use zerocopy::FromZeros;

    use super::*;

    #[test]
    fn test_gra_wire_packs_inline_gra0_and_overflow_gra_stream_cleanly() {
        let mut base = GraParams::zeros(GraTierProfile::Lite, 1);
        base.w_in[0][0] = 0.75;
        base.w_num[1][0] = 1.25;
        base.v_proto[1][0] = 0.5;
        base.v_proto[1][31] = 0.25;
        base.v_proto[1][32] = -0.25;
        base.v_proto[1][45] = 0.4;
        base.v_proto[1][51] = -0.6;
        base.enforce_structural_invariants();

        let mut a0 = Arena0ControlBusWire::new_zeroed();
        let mut a3 = Arena3ControlBusWire::new_zeroed();
        let mut ov = Vec::new();
        pack_gra_into_wire(Some(&base), None, &mut a0, &mut a3, &mut ov).unwrap();
        assert!(ov.is_empty());
        validate_inline_gra0(&a0, None).unwrap();

        let mut dec_base = GraBaseWeights::zeros(VmGraProfile::Lite);
        let mut dec_ultra = GraUltraWeights::zeros(VmGraProfile::Ultra);
        let mut has_ultra = false;
        decode_gra_weights(
            &a0,
            None,
            &ov,
            &mut dec_base,
            &mut dec_ultra,
            &mut has_ultra,
        )
        .unwrap();
        assert!(dec_base.active && !has_ultra);
        assert_eq!(dec_base.v_proto[1][0], 0.5);
        assert!((dec_base.v_proto[1][45] - 0.4).abs() < 1.0e-3);

        let mut ultra = GraParams::zeros(GraTierProfile::Ultra, 4);
        ultra.w_in[0][0] = 0.5;
        ultra.w_num[2][0] = 1.1;
        ultra.v_proto[2][18] = 2.0;
        ultra.enforce_structural_invariants();

        let mut a0_stream = Arena0ControlBusWire::new_zeroed();
        let mut ov_stream = Vec::new();
        pack_gra_into_wire(
            Some(&base),
            Some(&ultra),
            &mut a0_stream,
            &mut a3,
            &mut ov_stream,
        )
        .unwrap();
        assert!(ov_stream.starts_with(b"GRA\0"));
        decode_gra_weights(
            &a0_stream,
            Some(&a3),
            &ov_stream,
            &mut dec_base,
            &mut dec_ultra,
            &mut has_ultra,
        )
        .unwrap();
        assert!(dec_base.active && has_ultra);
        assert_eq!(dec_ultra.v_proto[2][18], 2.0);

        // Quad-LFO + 67-row dynamic wiring + LOG_INERTIA_ALPHA_3K_LUT roundtrip.
        let mut quad_p = GraParams::zeros(GraTierProfile::Lite, 4);
        quad_p.w_in[0][0] = 0.5;
        quad_p.dyn_gate.quad_lfo_active = true;
        quad_p.dyn_gate.log_inertia_active = true;
        quad_p.dyn_gate.lfo_active_mask = 0x0F;
        quad_p.dyn_gate.lfo_rate_oct_mask = 0b1010;
        quad_p.dyn_gate.lfo_alpha_up_3k = [
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[64]),
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[128]),
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[192]),
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[255]),
        ];
        quad_p.dyn_gate.lfo_alpha_dn_3k = [
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[32]),
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[96]),
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[160]),
            f64::from(LOG_INERTIA_ALPHA_3K_LUT[224]),
        ];
        quad_p.dyn_gate.lfo_dphi_train_ext = [0.0025, 0.005];
        quad_p.dyn_gate.lfo_skew_ext = [0.25, -0.5];
        quad_p.dyn_gate.lfo_fm_lt = [0.1, -0.2, 0.3, -0.4, 0.5, -0.125];
        quad_p.dyn_gate.dyn_to_out[51][0] = 0.75;
        quad_p.dyn_gate.dyn_to_out_lfo_ext[66][3] = -0.5;
        quad_p.enforce_structural_invariants();

        let mut a0_q = Arena0ControlBusWire::new_zeroed();
        let mut a3_q = Arena3ControlBusWire::new_zeroed();
        let mut ov_q = Vec::new();
        pack_gra_into_wire(Some(&quad_p), None, &mut a0_q, &mut a3_q, &mut ov_q).unwrap();
        let mut dec_q = GraBaseWeights::zeros(VmGraProfile::Lite);
        let mut dec_qu = GraUltraWeights::zeros(VmGraProfile::Ultra);
        let mut has_qu = false;
        decode_gra_weights(&a0_q, None, &ov_q, &mut dec_q, &mut dec_qu, &mut has_qu).unwrap();
        assert!(dec_q.dyn_gate.quad_lfo_active);
        assert_eq!(dec_q.dyn_gate.lfo_alpha_up_q8, [64, 128, 192, 255]);
        assert_eq!(dec_q.dyn_gate.lfo_alpha_dn_q8, [32, 96, 160, 224]);
        assert!((dec_q.dyn_gate.dyn_to_out_lfo_ext[66][3] - (-0.5)).abs() < 1.0e-3);
        let ext_wire = pack_gra_quad_lfo_ext_wire(&quad_p.dyn_gate);
        assert_eq!(ext_wire.lfo_alpha_up_q8, [64, 128, 192, 255]);
    }
}
