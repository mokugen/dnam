#![forbid(unsafe_code)]
//! Wire patching, `GRA` / `CP1` table updates, and dynamic state reset on `.dnam-bin`
//! for Stage C (`solver::stage_c_knobs::wire_patch`).

use dnam_engine::schema::DnamError;
use dnam_kernels::{f32_to_fp16, fp16_to_f32};
use dnam_train::MIN_DELAY_CROSSBAR_SAMP;
use dnam_train::control::{Cp1WireBundle, Phase1ClampOutput, enforce_arena0_stability_invariants};
use dnam_vm::Tier;
use dnam_vm::bin::{Cp1InlineDirWire, DnamBinBuildInput, DnamBinView, encode_dnam_bin};
use dnam_vm::control::bus::load::wire_gra::{
    GRA_INLINE_MAGIC, decode_gra_weights, encode_inline_gra0_lite, encode_overflow_gra_stream_into,
    encoded_profile_block_len, extract_overflow_gra_slice, inline_cp1_byte_spans,
};
use dnam_vm::control::cp1::decode_cp1_contributors;
use dnam_vm::control::{
    Cp1ContributorSlot, GRA_OUT_DELTA_DIM, GraBaseWeights, GraTierProfile, GraUltraWeights,
    MAX_EXACT_CONTRIBUTORS,
};
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16};

use super::lfo_inertia::StageCLfoInertiaFit;
use super::map_stage_err;
use crate::proj::verify_dnam_bin_zero_dc;

fn zero_control_bus_fields(
    a0: &mut dnam_vm::bin::Arena0LiteWire,
    a3: Option<&mut dnam_vm::bin::Arena3UltraDeltaWire>,
) {
    a0.control_bus_lite.u_int_base = [[F32::new(0.0); 4]; 4];
    a0.control_bus_lite.w_ctrl = [[F32::new(0.0); 16]; 16];
    a0.control_bus_lite.cp1_dir = Cp1InlineDirWire::new_zeroed();
    a0.control_bus_lite.reserved_gra_scalars.fill(0);
    a0.control_bus_lite.gra_lite.fill(0);
    a0.control_bus_lite.lfo_dphi_train = [F32::new(0.0); 2];
    a0.control_bus_lite.lfo_skew_fp16 = [U16::new(0); 2];
    a0.linear_readout_lite.stage_latent_mods_fp16[8..80].fill(U16::new(0));

    if let Some(a3w) = a3 {
        a3w.control_bus_ultra_delta.w_ctrl_ultra = [[F32::new(0.0); 4]; 16];
        a3w.control_bus_ultra_delta.u_int_ultra = [[F32::new(0.0); 4]; 4];
        a3w.control_bus_ultra_delta.gra_ultra_delta.fill(0);
        a3w.control_bus_ultra_delta.stage_latent_ctrl_ultra_fp16[..160].fill(U16::new(0));
    }
}

/// Clears all dynamic `ControlBus`, `CP1`, `GRA`, `U_int`, and `stage_latent_*` tables on
/// `dnam_bin` ahead of Stage A/B re-pooling when `clear_dynamic_w_ctrl` is enabled.
pub(crate) fn clear_dnam_bin_control_bus_state(dnam_bin: &mut Vec<u8>) -> Result<(), DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut a0 = *view.arena0;
    let a1 = view.arena1.copied();
    let a2 = view.arena2.copied();
    let mut a3 = view.arena3.copied();
    let mut ro_pole = view.runtime_meta.ro_pole_48k.get();

    zero_control_bus_fields(&mut a0, a3.as_mut());
    enforce_arena0_stability_invariants(&mut a0, &mut ro_pole);

    *dnam_bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: view.header.reference_sample_rate_hz.get(),
        header_flags: view.header.flags.get(),
        ext_ring_pow2_frames: view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: view.runtime_meta.ext_ring_lines,
        ext_ring_format: view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: view.runtime_meta.tail_time_ms.get(),
        ro_pole_48k: ro_pole,
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: view.control_descriptors,
        cp1_overflow: &[],
        tsyn: view.tsyn_entries,
        cext: None,
        arena0: &a0,
        arena1: a1.as_ref(),
        arena2: a2.as_ref(),
        arena3: a3.as_ref(),
    })
    .map_err(map_stage_err)?;
    verify_dnam_bin_zero_dc(dnam_bin)?;
    Ok(())
}

pub(super) fn patch_dnam_bin_control_bus(
    dnam_bin: &mut Vec<u8>,
    phase1: Option<&Phase1ClampOutput>,
    bundle_opt: Option<&Cp1WireBundle>,
    clear_dynamic_w_ctrl: bool,
) -> Result<Vec<Cp1ContributorSlot>, DnamError> {
    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut a0 = *view.arena0;
    let a1 = view.arena1.copied();
    let a2 = view.arena2.copied();
    let mut a3 = view.arena3.copied();
    let mut ro_pole = view.runtime_meta.ro_pole_48k.get();

    let prev_lfo_dphi = a0.control_bus_lite.lfo_dphi_train;
    let prev_lfo_skew = a0.control_bus_lite.lfo_skew_fp16;
    if clear_dynamic_w_ctrl {
        zero_control_bus_fields(&mut a0, a3.as_mut());
        a0.control_bus_lite.lfo_dphi_train = prev_lfo_dphi;
        a0.control_bus_lite.lfo_skew_fp16 = prev_lfo_skew;
    }

    if let Some(bundle) = bundle_opt {
        a0.control_bus_lite.trust_radius_mh = bundle.arena0_cb.trust_radius_mh;
        a0.control_bus_lite.cp1_dir = bundle.arena0_cb.cp1_dir;
        a0.control_bus_lite.u_int_base = bundle.arena0_cb.u_int_base;
        a0.control_bus_lite.reserved_gra_scalars = bundle.arena0_cb.reserved_gra_scalars;
        a0.control_bus_lite.gra_lite = bundle.arena0_cb.gra_lite;
        for j in 0..2 {
            if bundle.arena0_cb.lfo_dphi_train[j].get() != 0.0 {
                a0.control_bus_lite.lfo_dphi_train[j] = bundle.arena0_cb.lfo_dphi_train[j];
            }
            if bundle.arena0_cb.lfo_skew_fp16[j].get() != 0 {
                a0.control_bus_lite.lfo_skew_fp16[j] = bundle.arena0_cb.lfo_skew_fp16[j];
            }
        }
        for r in 0..16 {
            for c in 0..8 {
                a0.control_bus_lite.w_ctrl[r][c] = bundle.arena0_cb.w_ctrl[r][c];
            }
        }
        if let Some(ref mut a3w) = a3 {
            a3w.control_bus_ultra_delta.w_ctrl_ultra = bundle.arena3_cb.w_ctrl_ultra;
            let has_non_zero_ultra_uint = bundle
                .arena3_cb
                .u_int_ultra
                .iter()
                .flatten()
                .any(|v| v.get() != 0.0);
            if clear_dynamic_w_ctrl || has_non_zero_ultra_uint {
                a3w.control_bus_ultra_delta.u_int_ultra = bundle.arena3_cb.u_int_ultra;
            }
            a3w.control_bus_ultra_delta.gra_ultra_delta = bundle.arena3_cb.gra_ultra_delta;
        }
    }

    enforce_arena0_stability_invariants(&mut a0, &mut ro_pole);

    let wire_descs: &[dnam_vm::bin::ControlClampDescriptorWire] =
        phase1.map_or(view.control_descriptors, |p| p.wire_descriptors.as_slice());
    let cp1_overflow = if let Some(bundle) = bundle_opt {
        bundle.cp1_overflow.as_slice()
    } else if clear_dynamic_w_ctrl {
        &[][..]
    } else {
        view.cp1_overflow
    };
    let tsyn = bundle_opt
        .filter(|b| !b.tsyn.is_empty())
        .map_or(view.tsyn_entries, |b| b.tsyn.as_slice());

    let reencoded = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: view.header.reference_sample_rate_hz.get(),
        header_flags: view.header.flags.get(),
        ext_ring_pow2_frames: view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: view.runtime_meta.ext_ring_lines,
        ext_ring_format: view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: view.runtime_meta.tail_time_ms.get(),
        ro_pole_48k: ro_pole,
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: wire_descs,
        cp1_overflow,
        tsyn,
        cext: None,
        arena0: &a0,
        arena1: a1.as_ref(),
        arena2: a2.as_ref(),
        arena3: a3.as_ref(),
    })
    .map_err(map_stage_err)?;
    *dnam_bin = reencoded;
    verify_dnam_bin_zero_dc(dnam_bin)?;

    let post = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let n_ctrl = usize::from(post.header.num_controls.get());
    let mut decoded = vec![Cp1ContributorSlot::zero(); MAX_EXACT_CONTRIBUTORS];
    let count = decode_cp1_contributors(
        &post.arena0.control_bus_lite,
        post.arena3.map(|w| &w.control_bus_ultra_delta),
        post.cp1_overflow,
        n_ctrl,
        &mut decoded,
    )
    .map_err(map_stage_err)?;
    decoded.truncate(count);
    Ok(decoded)
}

fn apply_quad_lfo_inertia_to_dyn_gate<const D_CAP: usize>(
    dg: &mut dnam_vm::control::gra::eval::GraDynGateWeights<D_CAP>,
    dphi_ext: [f32; 2],
    skew_ext: [f32; 2],
    active_mask: u8,
    fit: &StageCLfoInertiaFit,
) {
    dg.quad_lfo_active = true;
    dg.log_inertia_active = true;
    dg.lfo_dphi_train_ext = dphi_ext;
    dg.lfo_skew_ext = skew_ext;
    dg.lfo_active_mask = active_mask;
    dg.lfo_alpha_up_q8 = fit.alpha_up_q8;
    dg.lfo_alpha_dn_q8 = fit.alpha_dn_q8;
    dg.lfo_alpha_up_3k = fit.alpha_up_3k;
    dg.lfo_alpha_dn_3k = fit.alpha_dn_3k;
    dg.alpha_up = fit.alpha_up_3k[0];
    dg.alpha_dn = fit.alpha_dn_3k[0];
}

/// Wires extracted/Pass-2 Quad-LFO rates (`lfo_dphi_train`, `lfo_dphi_train_ext`), Chebyshev-2
/// skews (`lfo_skew_fp16`, `lfo_skew_ext`), and Log-`u8` inertia (`lfo_alpha_{up,dn}_q8`) into
/// `arena0.control_bus_lite` and `GRA` `QuadLfoExtWire` without perturbing `StarCenter` `0-ULP` or
/// `0-DC` invariants.
pub(super) fn patch_lfo_skew_and_inertia_into_dnam_bin(
    dnam_bin: &mut Vec<u8>,
    lfo_freqs_hz: &[f32; 4],
    lfo_skew: &[f32; 4],
    inertia_opt: Option<&StageCLfoInertiaFit>,
) -> Result<(), DnamError> {
    const HZ_TO_DPHI_3K: f64 = core::f64::consts::TAU * 16.0 / 48_000.0;

    let view = DnamBinView::parse(dnam_bin).map_err(map_stage_err)?;
    let mut a0 = *view.arena0;
    let a1 = view.arena1.copied();
    let a2 = view.arena2.copied();
    let a3 = view.arena3.copied();
    let mut ro_pole = view.runtime_meta.ro_pole_48k.get();

    let has_gra = extract_overflow_gra_slice(view.cp1_overflow).is_some()
        || a0.control_bus_lite.reserved_gra_scalars[..4] == GRA_INLINE_MAGIC;
    let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
    let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
    let mut has_ultra_gra = false;
    if has_gra {
        decode_gra_weights(
            &a0.control_bus_lite,
            a3.as_ref().map(|w| &w.control_bus_ultra_delta),
            view.cp1_overflow,
            &mut gra_base,
            &mut gra_ultra,
            &mut has_ultra_gra,
        )
        .map_err(map_stage_err)?;
    }

    let any_input_lfo = lfo_freqs_hz.iter().any(|&v| v.is_finite() && v > 0.15)
        || lfo_skew.iter().any(|&v| v.is_finite() && v.abs() > 1.0e-4)
        || a0
            .control_bus_lite
            .lfo_dphi_train
            .iter()
            .any(|w| w.get() > 0.0)
        || gra_base.dyn_gate.quad_lfo_active;
    if !any_input_lfo {
        return Ok(());
    }

    let mut dphi4 = [
        a0.control_bus_lite.lfo_dphi_train[0].get(),
        a0.control_bus_lite.lfo_dphi_train[1].get(),
        gra_base.dyn_gate.lfo_dphi_train_ext[0],
        gra_base.dyn_gate.lfo_dphi_train_ext[1],
    ];
    let mut skew4 = [
        fp16_to_f32(a0.control_bus_lite.lfo_skew_fp16[0].get()),
        fp16_to_f32(a0.control_bus_lite.lfo_skew_fp16[1].get()),
        gra_base.dyn_gate.lfo_skew_ext[0],
        gra_base.dyn_gate.lfo_skew_ext[1],
    ];
    for j in 0..4 {
        if lfo_freqs_hz[j].is_finite() && lfo_freqs_hz[j] > 0.15 {
            dphi4[j] =
                ((f64::from(lfo_freqs_hz[j].clamp(0.15, 16.0)) * HZ_TO_DPHI_3K) as f32).max(1.0e-5);
        }
        if lfo_skew[j].is_finite() && lfo_skew[j].abs() > 1.0e-4 {
            skew4[j] = lfo_skew[j].clamp(-0.95, 0.95);
        } else if !skew4[j].is_finite() {
            skew4[j] = 0.0;
        }
    }

    a0.control_bus_lite.lfo_dphi_train = [F32::new(dphi4[0]), F32::new(dphi4[1])];
    a0.control_bus_lite.lfo_skew_fp16 = [
        U16::new(if skew4[0] == 0.0 {
            0
        } else {
            f32_to_fp16(skew4[0])
        }),
        U16::new(if skew4[1] == 0.0 {
            0
        } else {
            f32_to_fp16(skew4[1])
        }),
    ];

    if !gra_base.active {
        gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra_base.active = true;
        gra_base.xi_dim = 1;
    }

    let fit = inertia_opt.copied().unwrap_or_default();
    let active_mask = (0..4).fold(0_u8, |mask, j| {
        if dphi4[j] > 0.0 {
            mask | (1_u8 << j)
        } else {
            mask
        }
    });
    apply_quad_lfo_inertia_to_dyn_gate(
        &mut gra_base.dyn_gate,
        [dphi4[2], dphi4[3]],
        [skew4[2], skew4[3]],
        active_mask,
        &fit,
    );
    if has_ultra_gra && gra_ultra.active {
        apply_quad_lfo_inertia_to_dyn_gate(
            &mut gra_ultra.dyn_gate,
            [dphi4[2], dphi4[3]],
            [skew4[2], skew4[3]],
            active_mask,
            &fit,
        );
    }

    let cp1_prefix_len = extract_overflow_gra_slice(view.cp1_overflow)
        .map_or(view.cp1_overflow.len(), |gra| {
            view.cp1_overflow.len() - gra.len()
        });
    let mut overflow = view.cp1_overflow[..cp1_prefix_len].to_vec();
    let use_inline = extract_overflow_gra_slice(view.cp1_overflow).is_none()
        && !(has_ultra_gra && gra_ultra.active)
        && encode_inline_gra0_lite(
            &gra_base,
            GRA_OUT_DELTA_DIM,
            false,
            &mut a0.control_bus_lite,
        )
        .is_ok();
    if !use_inline {
        a0.control_bus_lite.reserved_gra_scalars.fill(0);
        let (cp1_base_bytes, _) =
            inline_cp1_byte_spans(&a0.control_bus_lite).map_err(map_stage_err)?;
        let gra_start = ((cp1_base_bytes + 1) & !1).min(a0.control_bus_lite.gra_lite.len());
        a0.control_bus_lite.gra_lite[gra_start..].fill(0);
        let base_opt = Some(&gra_base);
        let ultra_opt = (has_ultra_gra && gra_ultra.active).then_some(&gra_ultra);
        let cap = 16
            + base_opt.map_or(0, |b| encoded_profile_block_len(b, GRA_OUT_DELTA_DIM, true))
            + ultra_opt.map_or(0, |u| encoded_profile_block_len(u, GRA_OUT_DELTA_DIM, true));
        let mut buf = vec![0_u8; cap];
        let n = encode_overflow_gra_stream_into(base_opt, ultra_opt, &mut buf)
            .map_err(map_stage_err)?;
        overflow.extend_from_slice(&buf[..n]);
    }

    enforce_arena0_stability_invariants(&mut a0, &mut ro_pole);
    *dnam_bin = encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: view.header.reference_sample_rate_hz.get(),
        header_flags: view.header.flags.get(),
        ext_ring_pow2_frames: view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: view.runtime_meta.ext_ring_lines,
        ext_ring_format: view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: view.runtime_meta.tail_time_ms.get(),
        ro_pole_48k: ro_pole,
        switch_xfade_samples: view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: view.runtime_meta.content_hash_prefix,
        controls: view.control_descriptors,
        cp1_overflow: &overflow,
        tsyn: view.tsyn_entries,
        cext: None,
        arena0: &a0,
        arena1: a1.as_ref(),
        arena2: a2.as_ref(),
        arena3: a3.as_ref(),
    })
    .map_err(map_stage_err)?;
    verify_dnam_bin_zero_dc(dnam_bin)?;
    Ok(())
}

pub(super) fn extract_view_delay_and_g_loop(view: &DnamBinView<'_>, tier: Tier) -> (f64, f64) {
    let mut quads = vec![&view.arena0.transport_lite];
    if tier >= Tier::Full
        && let Some(a1) = view.arena1
    {
        quads.push(&a1.transport_full);
    }
    if tier >= Tier::Pro
        && let Some(a2) = view.arena2
    {
        quads.push(&a2.transport_pro[0]);
    }
    if tier >= Tier::Ultra
        && let Some(a3) = view.arena3
    {
        quads.push(&a3.transport_ultra[0]);
    }
    let min_tau = quads
        .iter()
        .flat_map(|q| q.delay_samples.iter().map(|d| f64::from(d.get())))
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let max_g = quads
        .iter()
        .map(|q| f64::from(q.g_loop.get()))
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max)
        .clamp(0.0, 0.9990);
    (
        if min_tau.is_finite() {
            min_tau.clamp(MIN_DELAY_CROSSBAR_SAMP, 240_000.0)
        } else {
            16.0
        },
        max_g,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::vault::initialize_backbone_dnam_bin_if_needed;
    use dnam_vm::control::bus::load::wire_gra::encode_inline_gra0_lite;
    use dnam_vm::{GRA_OUT_DELTA_DIM, GraBaseWeights, GraTierProfile};

    #[test]
    fn test_clear_dnam_bin_control_bus_state_zeroes_dynamics_and_gra() {
        let mut dbin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let v = DnamBinView::parse(&dbin).unwrap();
        let mut a0 = *v.arena0;
        let mut a3 = *v.arena3.unwrap();
        a0.control_bus_lite.w_ctrl[0][0] = F32::new(1.5);
        a0.control_bus_lite.lfo_dphi_train[0] = F32::new(0.02);
        a0.linear_readout_lite.stage_latent_mods_fp16[0] = U16::new(0x3C00); // default_knobs kept
        a0.linear_readout_lite.stage_latent_mods_fp16[12] = U16::new(0x3C00); // cleared
        a3.control_bus_ultra_delta.w_ctrl_ultra[2][1] = F32::new(-0.5);
        let mut gra = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra.active = true;
        gra.xi_dim = 1;
        gra.v_proto[1][4] = 0.75;
        encode_inline_gra0_lite(&gra, GRA_OUT_DELTA_DIM, false, &mut a0.control_bus_lite)
            .expect("inline GRA0 encodes");

        dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: v.header.reference_sample_rate_hz.get(),
            header_flags: v.header.flags.get(),
            ext_ring_pow2_frames: v.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: v.runtime_meta.ext_ring_lines,
            ext_ring_format: v.runtime_meta.ext_ring_format,
            declared_max_delay_48k: v.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: v.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: v.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: v.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: v.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: v.runtime_meta.content_hash_prefix,
            controls: v.control_descriptors,
            cp1_overflow: &[],
            tsyn: v.tsyn_entries,
            cext: None,
            arena0: &a0,
            arena1: v.arena1,
            arena2: v.arena2,
            arena3: Some(&a3),
        })
        .unwrap();

        clear_dnam_bin_control_bus_state(&mut dbin).expect("clear state succeeds");
        let after = DnamBinView::parse(&dbin).unwrap();
        assert_eq!(after.arena0.control_bus_lite.w_ctrl[0][0].get(), 0.0);
        assert_eq!(after.arena0.control_bus_lite.lfo_dphi_train[0].get(), 0.0);
        assert_eq!(
            after.arena0.linear_readout_lite.stage_latent_mods_fp16[0].get(),
            0x3C00
        );
        assert_eq!(
            after.arena0.linear_readout_lite.stage_latent_mods_fp16[12].get(),
            0
        );
        assert_eq!(
            after.arena3.unwrap().control_bus_ultra_delta.w_ctrl_ultra[2][1].get(),
            0.0
        );
        assert_eq!(
            after.arena0.control_bus_lite.reserved_gra_scalars,
            [0_u8; 16]
        );
        assert!(
            after
                .arena0
                .control_bus_lite
                .gra_lite
                .iter()
                .all(|&b| b == 0)
        );
        assert!(after.cp1_overflow.is_empty());
        assert!(after.cext.is_none());
    }

    #[test]
    fn test_patch_preserves_lfo_fields_and_roundtrips_quad_lfo_ext_inertia() {
        let mut dbin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let fit = StageCLfoInertiaFit::default();
        patch_lfo_skew_and_inertia_into_dnam_bin(
            &mut dbin,
            &[0.4, 1.3, 3.7, 6.4],
            &[0.35, -0.5, 0.25, -0.4],
            Some(&fit),
        )
        .expect("patch_lfo_skew_and_inertia_into_dnam_bin succeeds");

        // Re-running patch_dnam_bin_control_bus with clear_dynamic_w_ctrl=true preserves LFO rates/skew.
        patch_dnam_bin_control_bus(&mut dbin, None, None, true).expect("patch preserves LFOs");
        let after_patch = DnamBinView::parse(&dbin).unwrap();
        assert!(after_patch.arena0.control_bus_lite.lfo_dphi_train[0].get() > 0.0);
        assert!(after_patch.arena0.control_bus_lite.lfo_dphi_train[1].get() > 0.0);
        assert_ne!(
            after_patch.arena0.control_bus_lite.lfo_skew_fp16[0].get(),
            0
        );
        assert_ne!(
            after_patch.arena0.control_bus_lite.lfo_skew_fp16[1].get(),
            0
        );

        // Re-patching GRA ext & inertia keeps all 4 LFOs, skews, and inertia LUT values intact.
        patch_lfo_skew_and_inertia_into_dnam_bin(
            &mut dbin,
            &[0.4, 1.3, 3.7, 6.4],
            &[0.35, -0.5, 0.25, -0.4],
            Some(&fit),
        )
        .expect("second patch succeeds");
        let view = DnamBinView::parse(&dbin).unwrap();
        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        decode_gra_weights(
            &view.arena0.control_bus_lite,
            view.arena3.map(|a| &a.control_bus_ultra_delta),
            view.cp1_overflow,
            &mut gra_base,
            &mut gra_ultra,
            &mut has_ultra,
        )
        .expect("GRA with QuadLfoExtWire decodes");
        assert!(gra_base.dyn_gate.quad_lfo_active);
        assert!(gra_base.dyn_gate.lfo_dphi_train_ext[0] > 0.0);
        assert!(gra_base.dyn_gate.lfo_dphi_train_ext[1] > 0.0);
        assert!((gra_base.dyn_gate.lfo_skew_ext[0] - 0.25).abs() < 1.0e-2);
        assert!(gra_base.dyn_gate.lfo_alpha_up_3k.iter().all(|&a| a > 0.0));
        assert!(gra_base.dyn_gate.lfo_alpha_dn_3k.iter().all(|&a| a > 0.0));
    }

    #[test]
    fn test_wire_patch_noop_overflow_ultra_gra_and_extract_view_delay_g_loop() {
        let mut dbin = initialize_backbone_dnam_bin_if_needed(None).unwrap();
        let orig = dbin.clone();
        // Zero LFO / zero skew with no existing LFOs returns early without mutating wire bytes.
        patch_lfo_skew_and_inertia_into_dnam_bin(&mut dbin, &[0.0; 4], &[0.0; 4], None).unwrap();
        assert_eq!(dbin, orig);

        // Overflow GRA path when `gra_ultra` is active alongside `gra_base`.
        let v = DnamBinView::parse(&dbin).unwrap();
        let mut a0 = *v.arena0;
        let a3 = *v.arena3.unwrap();
        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        gra_base.active = true;
        gra_base.xi_dim = 1;
        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        gra_ultra.active = true;
        gra_ultra.xi_dim = 1;
        let mut ovf = vec![
            0_u8;
            16 + encoded_profile_block_len(&gra_base, GRA_OUT_DELTA_DIM, true)
                + encoded_profile_block_len(&gra_ultra, GRA_OUT_DELTA_DIM, true)
        ];
        let n_ovf =
            encode_overflow_gra_stream_into(Some(&gra_base), Some(&gra_ultra), &mut ovf).unwrap();
        ovf.truncate(n_ovf);
        a0.transport_lite.delay_samples = [F32::new(64.0); 4];
        a0.transport_lite.g_loop = F32::new(0.5);
        dbin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: v.header.reference_sample_rate_hz.get(),
            header_flags: v.header.flags.get(),
            ext_ring_pow2_frames: v.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: v.runtime_meta.ext_ring_lines,
            ext_ring_format: v.runtime_meta.ext_ring_format,
            declared_max_delay_48k: v.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: v.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: v.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: v.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: v.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: v.runtime_meta.content_hash_prefix,
            controls: v.control_descriptors,
            cp1_overflow: &ovf,
            tsyn: v.tsyn_entries,
            cext: None,
            arena0: &a0,
            arena1: v.arena1,
            arena2: v.arena2,
            arena3: Some(&a3),
        })
        .unwrap();

        let fit = StageCLfoInertiaFit::default();
        patch_lfo_skew_and_inertia_into_dnam_bin(
            &mut dbin,
            &[1.2, 0.0, 3.4, 0.0],
            &[0.3, 0.0, -0.2, 0.0],
            Some(&fit),
        )
        .unwrap();

        let pv = DnamBinView::parse(&dbin).unwrap();
        assert!(extract_overflow_gra_slice(pv.cp1_overflow).is_some());
        let (tau_u, g_u) = extract_view_delay_and_g_loop(&pv, Tier::Ultra);
        assert!(tau_u >= MIN_DELAY_CROSSBAR_SAMP && g_u >= 0.45);
    }
}
