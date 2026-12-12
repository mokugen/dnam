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
    LModalBiquadF64, PooledBusPF64, PooledQuantizerF64, SparseErTapF64, StageTemporalRouteF64,
    TransportQuadF64,
};
use super::strip::{SonaV5StripF64, decode_fp16, encode_fp16};

/// Heap-boxed `SONA v5.0` wire arenas ready for [`encode_dnam_bin`].
#[derive(Clone, Debug)]
pub struct SonaV5WireArenas {
    /// Self-contained `Lite` Arena 0 (`15,552 B`).
    pub arena0: Box<Arena0LiteWire>,
    /// Additive `Full` Arena 1 delta (`2,944 B`).
    pub arena1: Box<Arena1FullDeltaWire>,
    /// Additive `Pro` Arena 2 delta (`5,440 B`).
    pub arena2: Box<Arena2ProDeltaWire>,
    /// Additive `Ultra` Arena 3 delta (`9,792 B`).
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
    dst.temporal_route = StageTemporalRouteF64::from_wire(&meta.temporal_route);
}

fn pack_l_modal_pair(
    biquads: &[LModalBiquadF64; 32],
    start: usize,
) -> [dnam_vm::bin::LModalSvfQuadWire; 2] {
    [
        LModalBiquadF64::pack_quad_wire(&core::array::from_fn(|k| biquads[start + k])),
        LModalBiquadF64::pack_quad_wire(&core::array::from_fn(|k| biquads[start + 4 + k])),
    ]
}

fn unpack_l_modal_pair(
    quads: &[dnam_vm::bin::LModalSvfQuadWire; 2],
    dst: &mut [LModalBiquadF64; 32],
    start: usize,
) {
    let q0 = LModalBiquadF64::unpack_quad_wire(&quads[0]);
    let q1 = LModalBiquadF64::unpack_quad_wire(&quads[1]);
    dst[start..start + 4].copy_from_slice(&q0);
    dst[start + 4..start + 8].copy_from_slice(&q1);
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
    for i in 0..32 {
        a0.t_dense_lite.fir_l[i] = F32::new(m.t_dense_l[i] as f32);
        a0.t_dense_lite.fir_r[i] = F32::new(m.t_dense_r[i] as f32);
    }
    a0.l_modal_lite = pack_l_modal_pair(&m.l_modal, 0);
    a0.t_sparse_er_lite =
        SparseErTapF64::pack_bank8_wire(&core::array::from_fn(|i| m.t_sparse_er[i]));
    a0.transport_lite = m.transport_quads[0].to_wire(coupled);
    a0.control_bus = *m.control_bus;

    let mut a1 = Box::new(Arena1FullDeltaWire::default_v5());
    a1.strip_1 = m.strips[1].to_wire();
    for i in 0..16 {
        a1.t_dense_full.fir_l[i] = F32::new(m.t_dense_l[32 + i] as f32);
        a1.t_dense_full.fir_r[i] = F32::new(m.t_dense_r[32 + i] as f32);
    }
    a1.l_modal_full = pack_l_modal_pair(&m.l_modal, 8);
    a1.t_sparse_er_full =
        SparseErTapF64::pack_bank8_wire(&core::array::from_fn(|i| m.t_sparse_er[8 + i]));
    a1.transport_full = m.transport_quads[1].to_wire(coupled);

    let mut a2 = Box::new(Arena2ProDeltaWire::default_v5());
    a2.strips_pro = [m.strips[2].to_wire(), m.strips[3].to_wire()];
    for i in 0..48 {
        a2.t_dense_pro.fir_l[i] = F32::new(m.t_dense_l[48 + i] as f32);
        a2.t_dense_pro.fir_r[i] = F32::new(m.t_dense_r[48 + i] as f32);
    }
    a2.l_modal_pro = pack_l_modal_pair(&m.l_modal, 16);
    a2.t_sparse_er_pro =
        SparseErTapF64::pack_bank8_wire(&core::array::from_fn(|i| m.t_sparse_er[16 + i]));
    a2.transport_pro = m.transport_quads[2].to_wire(coupled);

    let mut a3 = Box::new(Arena3UltraDeltaWire::default_v5());
    a3.strips_ultra = [
        m.strips[4].to_wire(),
        m.strips[5].to_wire(),
        m.strips[6].to_wire(),
        m.strips[7].to_wire(),
    ];
    for i in 0..32 {
        a3.t_dense_ultra.fir_l[i] = F32::new(m.t_dense_l[96 + i] as f32);
        a3.t_dense_ultra.fir_r[i] = F32::new(m.t_dense_r[96 + i] as f32);
    }
    a3.l_modal_ultra = pack_l_modal_pair(&m.l_modal, 24);
    a3.t_sparse_er_ultra =
        SparseErTapF64::pack_bank8_wire(&core::array::from_fn(|i| m.t_sparse_er[24 + i]));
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
                .t_sparse_er
                .iter()
                .map(|t| t.delay_samples_48k)
                .fold(0.0_f64, f64::max)
                .ceil() as u32,
        )
        .max(model.temporal_route.node1_tau_fb_48k.ceil() as u32);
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
    for i in 0..32 {
        model.t_dense_l[i] = f64::from(view.arena0.t_dense_lite.fir_l[i].get());
        model.t_dense_r[i] = f64::from(view.arena0.t_dense_lite.fir_r[i].get());
    }
    unpack_l_modal_pair(&view.arena0.l_modal_lite, &mut model.l_modal, 0);
    let er0 = SparseErTapF64::unpack_bank8_wire(&view.arena0.t_sparse_er_lite);
    model.t_sparse_er[0..8].copy_from_slice(&er0);
    model.transport_quads[0] = TransportQuadF64::from_wire(&view.arena0.transport_lite);
    *model.control_bus = view.arena0.control_bus;

    // Arena 1 (Full)
    if let Some(a1) = view.arena1 {
        model.strips[1] = SonaV5StripF64::from_wire(&a1.strip_1);
        for i in 0..16 {
            model.t_dense_l[32 + i] = f64::from(a1.t_dense_full.fir_l[i].get());
            model.t_dense_r[32 + i] = f64::from(a1.t_dense_full.fir_r[i].get());
        }
        unpack_l_modal_pair(&a1.l_modal_full, &mut model.l_modal, 8);
        let er1 = SparseErTapF64::unpack_bank8_wire(&a1.t_sparse_er_full);
        model.t_sparse_er[8..16].copy_from_slice(&er1);
        model.transport_quads[1] = TransportQuadF64::from_wire(&a1.transport_full);
    }

    // Arena 2 (Pro)
    if let Some(a2) = view.arena2 {
        model.strips[2] = SonaV5StripF64::from_wire(&a2.strips_pro[0]);
        model.strips[3] = SonaV5StripF64::from_wire(&a2.strips_pro[1]);
        for i in 0..48 {
            model.t_dense_l[48 + i] = f64::from(a2.t_dense_pro.fir_l[i].get());
            model.t_dense_r[48 + i] = f64::from(a2.t_dense_pro.fir_r[i].get());
        }
        unpack_l_modal_pair(&a2.l_modal_pro, &mut model.l_modal, 16);
        let er2 = SparseErTapF64::unpack_bank8_wire(&a2.t_sparse_er_pro);
        model.t_sparse_er[16..24].copy_from_slice(&er2);
        model.transport_quads[2] = TransportQuadF64::from_wire(&a2.transport_pro);
    }

    // Arena 3 (Ultra)
    if let Some(a3) = view.arena3 {
        for i in 0..4 {
            model.strips[4 + i] = SonaV5StripF64::from_wire(&a3.strips_ultra[i]);
        }
        for i in 0..32 {
            model.t_dense_l[96 + i] = f64::from(a3.t_dense_ultra.fir_l[i].get());
            model.t_dense_r[96 + i] = f64::from(a3.t_dense_ultra.fir_r[i].get());
        }
        unpack_l_modal_pair(&a3.l_modal_ultra, &mut model.l_modal, 24);
        let er3 = SparseErTapF64::unpack_bank8_wire(&a3.t_sparse_er_ultra);
        model.t_sparse_er[24..32].copy_from_slice(&er3);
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
            model.strips[s].stages_l[0].log2_fc_hz = [7.5, 9.25, 11.0, 12.75];
            model.strips[s].stages_d[0].tau_rel_inv_hz = [30.0, 60.0, 90.0, 120.0];
            model.strips[s].stages_s[0].drive = [1.5, 2.5, 0.5, 0.0];
            model.strips[s].stages_s[0].lin_mix = [0.0, 0.25, 0.5, 1.0];
            model.strips[s].w_ro_lr[0][0] = 0.2 / ((s + 1) as f64);
            model.strips[s].w_ro_lr[1][0] = 0.15 / ((s + 1) as f64);
        }
        for i in 0..128 {
            model.t_dense_l[i] = 0.01 * ((i as f64) * 0.13).sin();
            model.t_dense_r[i] = -0.01 * ((i as f64) * 0.17).cos();
        }
        for m in 0..32 {
            model.l_modal[m].log2_fc_hz = 6.5 + 0.25 * (m as f64);
            model.l_modal[m].k = 0.25;
            model.l_modal[m].b_gamma = 0.5;
            model.l_modal[m].w_lp_l = 0.05;
            model.l_modal[m].w_bp_r = -0.04;
        }
        for e in 0..32 {
            model.t_sparse_er[e] = SparseErTapF64 {
                delay_samples_48k: 16.0 + 7.5 * (e as f64),
                gain_l: 0.02,
                gain_r: -0.02,
                damp_log2_fc_hz: 11.5,
            };
        }
        model.temporal_route.node1_tau_fb_48k = 64.0;
        model.temporal_route.node1_fb_gain = 0.25;
        model.temporal_route.node1_send_lr = [0.5, 0.5];
        model.temporal_route.node1_ret_lr = [0.25, 0.25];
        model.pooled_p.phasor_freq_hz = [1.5, 3.0, 0.0, 0.0];
        model.pooled_q = PooledQuantizerF64 {
            gamma_bc: 0.25,
            zoh_rate_hz: 24_000.0,
            beta_q: 4.0,
            kappa_h: 0.5,
            node0_mix: 0.25,
            node2_mix: 0.0,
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
