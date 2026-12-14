//! Exact `.dnam-bin` v5.0 binary round-trip (`SonaV5ModelF64 <-> Arena0..3 <-> DnamBinView`)
//! using declarative `zerocopy 0.8` wire structs (`ADR-0030`, `ref[container.dnam.tier-prefix]`,
//! `ref[sdk.rust.zerocopy-wire-structs]`).

use dnam_vm::Tier;
use dnam_vm::bin::{
    Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire,
    DNBN_FLAG_AUTO_UNITY, DNBN_FLAG_SINGLE_INPUT, DNBN_FLAG_STEREO_OUT, DNBN_FLAG_WET_POLARITY_INV,
    DnamBinBuildInput, DnamBinView, PIPE_CANONICAL_V5_SONA, SonaV5MetaAndPooledPQWire,
    encode_dnam_bin,
};
use zerocopy::byteorder::little_endian::{F32, U16, U32};

use crate::error::TrainError;

use super::SonaV5ModelF64;
use super::pooled::{
    PooledBusPF64, PooledQuantizerF64, TransportQuadF64, TransportReflectionTapF64,
    UnifiedTemporalRouteF64,
};
use super::strip::{SonaV5StripF64, decode_fp16, encode_fp16};

/// Heap-boxed `SONA v5.0` wire arenas ready for [`encode_dnam_bin`]
/// (`[15_552, 18_624, 24_320, 35_264] B` cumulative across `Lite..Ultra`).
#[derive(Clone, Debug)]
pub struct SonaV5WireArenas {
    /// Self-contained `Lite` Arena 0 (`15,552 B`).
    pub arena0: Box<Arena0LiteWire>,
    /// Additive `Full` Arena 1 delta (`3,072 B`).
    pub arena1: Box<Arena1FullDeltaWire>,
    /// Additive `Pro` Arena 2 delta (`5,696 B`).
    pub arena2: Box<Arena2ProDeltaWire>,
    /// Additive `Ultra` Arena 3 delta (`10,944 B`).
    pub arena3: Box<Arena3UltraDeltaWire>,
}

fn tier_flags_for_max_tier(max_tier: Tier) -> u16 {
    match max_tier {
        Tier::Lite => 0x0001,
        Tier::Full => 0x0003,
        Tier::Pro => 0x0007,
        Tier::Ultra => 0x000F,
    }
}

fn pack_meta_and_pooled_pq(model: &SonaV5ModelF64, max_tier: Tier) -> SonaV5MetaAndPooledPQWire {
    let mut meta = SonaV5MetaAndPooledPQWire::default_v5();
    meta.cell_desc.tier_flags = U16::new(tier_flags_for_max_tier(max_tier));
    meta.cell_desc.oversample_factor = U16::new(model.oversample_factor.clamp(1, 4));
    meta.cell_desc.cell_flags = U32::new(model.sona_meta_flags);
    meta.pipeline_flags = U32::new(PIPE_CANONICAL_V5_SONA);
    meta.sona_meta_flags = U32::new(model.sona_meta_flags);
    meta.tier_gain_trim = model.tier_gain_trim.map(|v| F32::new(v as f32));
    meta.g_di_lr = model.g_di_lr.map(|v| F32::new(v as f32));

    let mut p = model.pooled_p;
    p.clamp_stability_bounds();
    meta.op_p_fc_trk_log2_hz = F32::new(p.op_p_fc_trk_log2_hz as f32);
    meta.op_p_alpha_oct_fp16 = encode_fp16(p.op_p_alpha_oct);
    meta.op_p_beta_oc2_fp16 = encode_fp16(p.op_p_beta_oc2);
    meta.op_p_stereo_mix_fp16 = encode_fp16(p.op_p_stereo_mix);
    meta.op_p_sub_band_mix_fp16 = encode_fp16(p.op_p_sub_band_mix);
    meta.phasor_freq_hz = p.phasor_freq_hz.map(|v| F32::new(v as f32));
    meta.phasor_init_phase_q32 = p.phasor_init_phase_q32.map(U32::new);
    meta.phasor_stereo_phase_fp16 = p.phasor_stereo_phase.map(encode_fp16);
    meta.carrier_basis_w_fp16 = p.carrier_basis_w.map(|r| r.map(encode_fp16));
    meta.crossbar_op_gains_fp16 = p.crossbar_op_gains.map(encode_fp16);
    meta.anti_zipper_ramp_scale = F32::new(model.anti_zipper_ramp_scale.clamp(1.0e-4, 1.0) as f32);

    meta.quantizer = model.pooled_q.to_wire();
    meta.temporal_route = model.temporal_route.to_wire();
    meta
}

fn unpack_meta_and_pooled_pq(meta: &SonaV5MetaAndPooledPQWire, dst: &mut SonaV5ModelF64) {
    dst.oversample_factor = meta.cell_desc.oversample_factor.get().clamp(1, 4);
    dst.sona_meta_flags = meta.sona_meta_flags.get();
    dst.tier_gain_trim = meta.tier_gain_trim.map(|v| f64::from(v.get()));
    dst.g_di_lr = meta.g_di_lr.map(|v| f64::from(v.get()));
    dst.anti_zipper_ramp_scale = f64::from(meta.anti_zipper_ramp_scale.get());
    dst.pooled_p = PooledBusPF64 {
        op_p_fc_trk_log2_hz: f64::from(meta.op_p_fc_trk_log2_hz.get()),
        op_p_alpha_oct: decode_fp16(meta.op_p_alpha_oct_fp16),
        op_p_beta_oc2: decode_fp16(meta.op_p_beta_oc2_fp16),
        op_p_stereo_mix: decode_fp16(meta.op_p_stereo_mix_fp16),
        op_p_sub_band_mix: decode_fp16(meta.op_p_sub_band_mix_fp16),
        phasor_freq_hz: meta.phasor_freq_hz.map(|v| f64::from(v.get())),
        phasor_init_phase_q32: meta.phasor_init_phase_q32.map(U32::get),
        phasor_stereo_phase: meta.phasor_stereo_phase_fp16.map(decode_fp16),
        carrier_basis_w: meta.carrier_basis_w_fp16.map(|r| r.map(decode_fp16)),
        crossbar_op_gains: meta.crossbar_op_gains_fp16.map(decode_fp16),
    };
    dst.pooled_q = PooledQuantizerF64::from_wire(&meta.quantizer);
    dst.temporal_route = UnifiedTemporalRouteF64::from_wire(&meta.temporal_route);
}

/// Packs a [`SonaV5ModelF64`] into boxed `SONA v5.0` wire arenas (`Arena 0..3`).
#[must_use]
pub fn encode_v5_model_to_arenas(model: &SonaV5ModelF64, max_tier: Tier) -> SonaV5WireArenas {
    let mut m = model.clone();
    m.clamp_stability_bounds();
    let coupled = m.is_temporal_crossbar_coupled();

    let mut a0 = Box::new(Arena0LiteWire::default_v5());
    a0.meta_and_pooled_pq = pack_meta_and_pooled_pq(&m, max_tier);
    a0.strip_0 = m.strips[0].to_wire();
    a0.reflections_lite =
        TransportReflectionTapF64::pack_bank16_wire(&core::array::from_fn(|i| m.t_reflections[i]));
    a0.transport_lite = m.transport_quads[0].to_wire(coupled);
    a0.control_bus = *m.control_bus;

    let mut a1 = Box::new(Arena1FullDeltaWire::default_v5());
    a1.strip_1 = m.strips[1].to_wire();
    a1.reflections_full = TransportReflectionTapF64::pack_bank16_wire(&core::array::from_fn(|i| {
        m.t_reflections[16 + i]
    }));
    a1.transport_full = m.transport_quads[1].to_wire(coupled);

    let mut a2 = Box::new(Arena2ProDeltaWire::default_v5());
    a2.strips_pro = [m.strips[2].to_wire(), m.strips[3].to_wire()];
    a2.reflections_pro = TransportReflectionTapF64::pack_bank16_wire(&core::array::from_fn(|i| {
        m.t_reflections[32 + i]
    }));
    a2.transport_pro = m.transport_quads[2].to_wire(coupled);

    let mut a3 = Box::new(Arena3UltraDeltaWire::default_v5());
    a3.strips_ultra = [
        m.strips[4].to_wire(),
        m.strips[5].to_wire(),
        m.strips[6].to_wire(),
        m.strips[7].to_wire(),
    ];
    a3.reflections_ultra =
        TransportReflectionTapF64::pack_bank16_wire(&core::array::from_fn(|i| {
            m.t_reflections[48 + i]
        }));
    a3.transport_ultra = m.transport_quads[3].to_wire(coupled);

    SonaV5WireArenas {
        arena0: a0,
        arena1: a1,
        arena2: a2,
        arena3: a3,
    }
}

/// Encodes a [`SonaV5ModelF64`] into a validated `.dnam-bin` v5.0 byte image up to `max_tier`.
pub fn encode_v5_model_to_dnam_bin(
    model: &SonaV5ModelF64,
    max_tier: Tier,
) -> Result<Vec<u8>, TrainError> {
    let arenas = encode_v5_model_to_arenas(model, max_tier);
    let any_ext_f32 = model
        .transport_quads
        .iter()
        .take(SonaV5ModelF64::tier_transport_quad_count(max_tier))
        .any(|q| q.ext_f32);
    let max_delay_48k = model
        .declared_max_delay_48k
        .max(
            model
                .transport_quads
                .iter()
                .flat_map(|q| q.delay_samples.iter().copied())
                .fold(128.0_f64, f64::max)
                .ceil() as u32,
        )
        .max(
            model
                .t_reflections
                .iter()
                .map(|t| t.delay_samples_48k)
                .fold(0.0_f64, f64::max)
                .ceil() as u32,
        );
    let ext_pow2 = if any_ext_f32 {
        (max_delay_48k
            .saturating_add(16)
            .next_power_of_two()
            .trailing_zeros() as u8)
            .max(7)
    } else {
        0
    };
    let ext_lines = if any_ext_f32 {
        (SonaV5ModelF64::tier_transport_quad_count(max_tier) * 4) as u8
    } else {
        0
    };

    let allowed_hdr_flags = DNBN_FLAG_SINGLE_INPUT
        | DNBN_FLAG_WET_POLARITY_INV
        | DNBN_FLAG_AUTO_UNITY
        | DNBN_FLAG_STEREO_OUT;
    let build_in = DnamBinBuildInput {
        reference_sample_rate_hz: model.sample_rate_hz.round().clamp(44_100.0, 192_000.0) as u32,
        header_flags: model.header_flags & allowed_hdr_flags,
        ext_ring_pow2_frames: ext_pow2,
        ext_ring_lines: ext_lines,
        ext_ring_format: u8::from(any_ext_f32),
        declared_max_delay_48k: max_delay_48k,
        dc_blocker_pole_5hz: model.dc_blocker_pole_5hz as f32,
        tail_time_ms: model.tail_time_ms as f32,
        switch_xfade_samples: model.switch_xfade_samples,
        content_hash_prefix: model.content_hash_prefix,
        controls: &model.controls,
        tsyn: &model.tsyn,
        arena0: &arenas.arena0,
        arena1: if max_tier >= Tier::Full {
            Some(&arenas.arena1)
        } else {
            None
        },
        arena2: if max_tier >= Tier::Pro {
            Some(&arenas.arena2)
        } else {
            None
        },
        arena3: if max_tier >= Tier::Ultra {
            Some(&arenas.arena3)
        } else {
            None
        },
    };
    Ok(encode_dnam_bin(&build_in)?)
}

/// Decodes a validated `.dnam-bin` v5.0 byte image into a stack-safe [`SonaV5ModelF64`].
pub fn decode_dnam_bin_to_v5_model(bytes: &[u8]) -> Result<SonaV5ModelF64, TrainError> {
    let view = DnamBinView::parse(bytes)?;
    let sr = f64::from(view.header.reference_sample_rate_hz.get());
    let mut model = SonaV5ModelF64::new(sr);
    let allowed_hdr_flags = DNBN_FLAG_SINGLE_INPUT
        | DNBN_FLAG_WET_POLARITY_INV
        | DNBN_FLAG_AUTO_UNITY
        | DNBN_FLAG_STEREO_OUT;
    model.header_flags = view.header.flags.get() & allowed_hdr_flags;
    model.dc_blocker_pole_5hz = f64::from(view.runtime_meta.dc_blocker_pole_5hz.get());
    model.tail_time_ms = f64::from(view.runtime_meta.tail_time_ms.get());
    model.switch_xfade_samples = view.runtime_meta.switch_xfade_samples.get();
    model.declared_max_delay_48k = view.runtime_meta.declared_max_delay_48k.get();
    model.content_hash_prefix = view.runtime_meta.content_hash_prefix;
    model.controls = view.control_descriptors.to_vec();
    model.tsyn = view.tsyn_entries.to_vec();

    // Arena 0 (Lite)
    unpack_meta_and_pooled_pq(&view.arena0.meta_and_pooled_pq, &mut model);
    model.strips[0] = SonaV5StripF64::from_wire(&view.arena0.strip_0);
    let r0 = TransportReflectionTapF64::unpack_bank16_wire(&view.arena0.reflections_lite);
    model.t_reflections[0..16].copy_from_slice(&r0);
    model.transport_quads[0] = TransportQuadF64::from_wire(&view.arena0.transport_lite);
    *model.control_bus = view.arena0.control_bus;

    // Arena 1 (Full)
    if let Some(a1) = view.arena1 {
        model.strips[1] = SonaV5StripF64::from_wire(&a1.strip_1);
        let r1 = TransportReflectionTapF64::unpack_bank16_wire(&a1.reflections_full);
        model.t_reflections[16..32].copy_from_slice(&r1);
        model.transport_quads[1] = TransportQuadF64::from_wire(&a1.transport_full);
    }

    // Arena 2 (Pro)
    if let Some(a2) = view.arena2 {
        model.strips[2] = SonaV5StripF64::from_wire(&a2.strips_pro[0]);
        model.strips[3] = SonaV5StripF64::from_wire(&a2.strips_pro[1]);
        let r2 = TransportReflectionTapF64::unpack_bank16_wire(&a2.reflections_pro);
        model.t_reflections[32..48].copy_from_slice(&r2);
        model.transport_quads[2] = TransportQuadF64::from_wire(&a2.transport_pro);
    }

    // Arena 3 (Ultra)
    if let Some(a3) = view.arena3 {
        for i in 0..4 {
            model.strips[4 + i] = SonaV5StripF64::from_wire(&a3.strips_ultra[i]);
        }
        let r3 = TransportReflectionTapF64::unpack_bank16_wire(&a3.reflections_ultra);
        model.t_reflections[48..64].copy_from_slice(&r3);
        model.transport_quads[3] = TransportQuadF64::from_wire(&a3.transport_ultra);
    }

    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_vm::SonaVm;
    use dnam_vm::math::DefaultMathBackend;

    #[test]
    fn test_sona_v5_model_dnam_bin_roundtrip_all_tiers_and_vm_hydration() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.g_di_lr = [0.25, -0.25];
        model.tier_gain_trim = [1.0, 1.05, 0.98, 1.02];
        for s in 0..8 {
            model.strips[s].w_in_mid = [0.5, -0.25, 0.125, 0.25];
            if s > 0 {
                model.strips[s].w_hwy_mid = [0.25, 0.125, -0.125, 0.0625];
            }
            model.strips[s].w_vt_mid = [0.125, -0.0625, 0.0, 0.0];
            model.strips[s].stages_l[0].log2_fc_hz = [7.5, 9.25, 11.0, 12.75];
            model.strips[s].stages_l[5].log2_fc_hz = [8.5, 10.0, 11.5, 13.0];
            model.strips[s].stages_d[0].tau_rel_inv_hz = [30.0, 60.0, 90.0, 120.0];
            model.strips[s].stages_s[0].drive = [1.5, 2.5, 0.5, 0.0];
            model.strips[s].stages_s[0].lin_mix = [0.0, 0.25, 0.5, 1.0];
            model.strips[s].w_ro_lr[0][0] = 0.2 / ((s + 1) as f64);
            model.strips[s].w_ro_lr[1][27] = 0.15 / ((s + 1) as f64);
        }
        for e in 0..64 {
            model.t_reflections[e] = TransportReflectionTapF64 {
                delay_samples_48k: 16.0 + 5.5 * (e as f64),
                gain_l: 0.02,
                gain_r: -0.02,
                damp_log2_fc_hz: 11.5,
            };
        }
        model.temporal_route.opt_to_lr[0] = [0.25, 0.25];
        model.temporal_route.sense_in_l = [0.5, 0.0, 0.0, 0.0];
        model.temporal_route.sense_in_r = [0.5, 0.0, 0.0, 0.0];
        model.temporal_route.sense_vca_params = [0.125, 0.25, -4.0, 0.5, 0.0, 20.0];
        model.temporal_route.quad_uin_send = 0.25;
        model.pooled_p.phasor_freq_hz = [1.5, 3.0, 0.0, 0.0];
        model.pooled_p.crossbar_op_gains = [0.5, 0.5];
        model.pooled_q = PooledQuantizerF64 {
            gamma_bc: 0.25,
            zoh_rate_hz: 24_000.0,
            beta_q: 4.0,
            kappa_h: 0.5,
            pre_mix: 0.25,
            post_mix: 0.0,
        };
        for q in 0..4 {
            model.transport_quads[q].delay_samples = [48.0, 64.0, 80.0, 96.0];
            model.transport_quads[q].g_loop = 0.35;
            model.transport_quads[q].input_gains = [0.2, 0.1, -0.1, 0.05];
            model.transport_quads[q].wet_tap_l = [0.3, 0.0, 0.0, 0.0];
            model.transport_quads[q].wet_tap_r = [0.0, 0.3, 0.0, 0.0];
        }

        model.snap_to_v5_wire_precision();

        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            let bin = encode_v5_model_to_dnam_bin(&model, tier).unwrap();
            let decoded = decode_dnam_bin_to_v5_model(&bin).unwrap();
            let reencoded = encode_v5_model_to_dnam_bin(&decoded, tier).unwrap();
            assert_eq!(bin, reencoded, "exact byte round-trip failed for {tier:?}");

            // Confirm SonaVm accepts and renders the encoded v5.0 image cleanly.
            let mut vm =
                SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&bin, tier, 48_000.0).unwrap();
            let inp = [0.25_f32; 64];
            let mut out_l = [0.0_f32; 64];
            let mut out_r = [0.0_f32; 64];
            vm.process_block(&inp, &inp, &mut out_l, &mut out_r)
                .unwrap();
            assert!(out_l.iter().chain(&out_r).all(|v| v.is_finite()));
        }
    }
}
