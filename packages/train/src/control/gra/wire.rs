//! `ControlBus v4 (GRA)` wire bridge converting `f64` [`GraParams`] to `dnam-vm`'s `#![no_std]`
//! [`GraBaseWeights`] / [`GraUltraWeights`] and packing either inline `"GRA0"` payloads inside
//! `gra_lite[768]` or `"GRA\0"` overflow streams (`ref[container.dnam.cp1-profile]`).

use dnam_vm::bin::{Arena0ControlBusWire, Arena3ControlBusWire};
use dnam_vm::control::bus::load::wire_gra::{
    encode_inline_gra0_lite, encode_overflow_gra_stream_into, encoded_profile_block_len,
    inline_cp1_byte_spans,
};
use dnam_vm::control::gra::{
    GRA_OUT_DELTA_DIM as VM_GRA_OUT_DELTA_DIM, GraBaseWeights, GraTierProfile as VmGraProfile,
    GraUltraWeights, GraWeights as VmGraWeights,
};

use crate::error::TrainError;

use super::model::{
    GRA_MAX_XI, GRA_OUT_DELTA_DIM, GraParams, GraTierProfile, canonicalize_zero_f32,
};

const _: () = assert!(GRA_OUT_DELTA_DIM == VM_GRA_OUT_DELTA_DIM);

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
        out.dyn_gate.w_env_base[l] = clean_f32(dg.w_env_base[l]);
        out.dyn_gate.env_pade_den[l] = clean_f32(dg.env_pade_den[l]);
        for c in 0..d.min(D_CAP) {
            out.dyn_gate.w_knob_lfo[l][c] = clean_f32(dg.w_knob_lfo[l][c]);
            out.dyn_gate.w_knob_env[l][c] = clean_f32(dg.w_knob_env[l][c]);
        }
    }
    for c in 0..d.min(D_CAP) {
        out.dyn_gate.lfo_rate_knob[c] = clean_f32(dg.lfo_rate_knob[c]);
    }
    out.dyn_gate.alpha_up = clean_f32(dg.alpha_up);
    out.dyn_gate.alpha_dn = clean_f32(dg.alpha_dn);
    for row in 0..GRA_OUT_DELTA_DIM {
        for col in 0..8 {
            out.dyn_gate.dyn_to_out[row][col] = clean_f32(dg.dyn_to_out[row][col]);
        }
    }
    out.enforce_anchor_invariant();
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
    }
}
