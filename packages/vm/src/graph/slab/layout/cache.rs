//! Pre-decoded compact static crossbar, readout, tile, and sensory register cache stored in
//! [`super::SonaColdTail`] (`0-ULP`, `#![no_std]`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use dnam_kernels::{
    ER_SPARSE_DELAY_FRAC_BITS, ER_SPARSE_DELAY_FRAC_INV_F32, ER_SPARSE_DELAY_FRAC_MASK,
    ER_SPARSE_MAX_DELAY_Q6, ErSparseBankHot, IEEE754_FP16_EXP_ALL_ONES, IEEE754_FP16_EXP_MASK,
    StereoVec8, UnifiedLogKneeVcaParams,
};

use crate::graph::GraphBackend;
use crate::graph::sensory::SensoryStaticRegs;
use crate::graph::transport::TRANSPORT_MAX_QUADS;
use crate::math::{SimdVec4, fp16_to_f32};
use crate::types::Tier;

use super::super::microchunk::core_step::{
    active_quad_and_tile_counts, decode_core_quad_readout, decode_fp16_tile_cols_scaled,
    decode_g_edge_vec,
};
use super::{
    CoreQuadReadoutRegs, MAX_CORE_QUADS, MAX_SONA_TILES, SONA_CORE_QUAD_BLOCK_AND_LOCAL,
    SONA_INTERBLOCK_TILES, SonaHotSlab,
};

#[inline(always)]
const fn interblock_pair_idx(src_blk: usize, dst_blk: usize) -> usize {
    match (src_blk, dst_blk) {
        (0, 1) => 0,
        (0, 2) => 1,
        (0, 3) => 2,
        (1, 2) => 3,
        (1, 3) => 4,
        _ => 5,
    }
}

/// Decoded `ErSparseBank` tap stored in [`CoreDecodedCache`] (`0-ULP` vs per-frame decoding).
#[derive(Clone, Copy, Debug, Default)]
pub struct ErTapDecoded {
    pub idx_int: usize,
    pub frac: f32,
    pub g_ll: f32,
    pub g_lr: f32,
    pub g_rl: f32,
    pub g_rr: f32,
}

#[inline(always)]
fn fp16_finite_or_zero(bits: u16) -> f32 {
    if ((bits as u32) & IEEE754_FP16_EXP_MASK) == (IEEE754_FP16_EXP_ALL_ONES << 10) {
        0.0
    } else {
        fp16_to_f32(bits)
    }
}

#[inline(always)]
fn collect_active_er_taps<const N: usize>(
    bank: &ErSparseBankHot<N>,
    out: &mut [ErTapDecoded; 16],
    count: &mut usize,
) {
    for tap in &bank.taps {
        if ((tap.gain_ll_fp16 | tap.gain_lr_fp16 | tap.gain_rl_fp16 | tap.gain_rr_fp16) & 0x7FFF)
            == 0
        {
            continue;
        }
        let q6 = tap.delay_q6.min(ER_SPARSE_MAX_DELAY_Q6);
        out[*count] = ErTapDecoded {
            idx_int: (q6 >> ER_SPARSE_DELAY_FRAC_BITS) as usize,
            frac: ((q6 & ER_SPARSE_DELAY_FRAC_MASK) as f32) * ER_SPARSE_DELAY_FRAC_INV_F32,
            g_ll: fp16_finite_or_zero(tap.gain_ll_fp16),
            g_lr: fp16_finite_or_zero(tap.gain_lr_fp16),
            g_rl: fp16_finite_or_zero(tap.gain_rl_fp16),
            g_rr: fp16_finite_or_zero(tap.gain_rr_fp16),
        };
        *count += 1;
    }
}

#[inline(always)]
fn decode_fir_seg_fp16<B: GraphBackend>(seg: &[[u16; 4]; 4]) -> [[f32; 4]; 4] {
    [
        B::fp16x4_to_vec4(&seg[0]).to_array(),
        B::fp16x4_to_vec4(&seg[1]).to_array(),
        B::fp16x4_to_vec4(&seg[2]).to_array(),
        B::fp16x4_to_vec4(&seg[3]).to_array(),
    ]
}

/// Compact pre-decoded static weights, scaled tile columns, and sensory register constants
/// retained in [`super::SonaColdTail`] across callbacks (`~2.4 KB` active in `Lite`).
#[derive(Clone, Debug)]
pub struct CoreDecodedCache<B: GraphBackend> {
    pub valid_static: bool,
    pub sensory_valid: bool,
    pub hoist_initialized: bool,
    pub hoisted_stage_bits: [u32; 32],
    pub hoisted_z_bits: [u32; 8],
    pub hoisted_sense_g_oct_bits: [u32; 4],
    pub hoisted_g_edge_bits: [u32; 6],
    pub hoisted_op_t_q_bits: [u32; 16],
    pub hoisted_slot31_lr_bits: [u32; 2],
    pub sensory_regs: SensoryStaticRegs<B::Vec4>,
    pub readouts: [CoreQuadReadoutRegs<B::Vec4, B::Stereo8>; MAX_CORE_QUADS],
    pub tile_cols_scaled: [[[B::Vec4; 4]; 3]; MAX_SONA_TILES],
    pub tile_g_edge_bits: [u32; 6],
    pub tile_g_edge_fp16: [u16; 6],
    pub crossbar_st_cos: B::Vec4,
    pub crossbar_st_sin: B::Vec4,
    pub crossbar_carrier_w: [B::Vec4; 3],
    pub opt_l: [f32; TRANSPORT_MAX_QUADS * 4],
    pub opt_r: [f32; TRANSPORT_MAX_QUADS * 4],
    pub ro_gains: [f32; 8],
    pub lin_mix_s8: [B::Stereo8; MAX_CORE_QUADS],
    pub fir_wl: [[[f32; 4]; 4]; 8],
    pub fir_wr: [[[f32; 4]; 4]; 8],
    pub er_taps: [ErTapDecoded; 16],
    pub er_lite_count: usize,
    pub er_count: usize,
}

impl<B: GraphBackend> CoreDecodedCache<B> {
    /// Zero-initialized invalid cache for cold slab construction.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            valid_static: false,
            sensory_valid: false,
            hoist_initialized: false,
            hoisted_stage_bits: [0; 32],
            hoisted_z_bits: [0; 8],
            hoisted_sense_g_oct_bits: [0; 4],
            hoisted_g_edge_bits: [0; 6],
            hoisted_op_t_q_bits: [0; 16],
            hoisted_slot31_lr_bits: [0; 2],
            sensory_regs: SensoryStaticRegs::zero(),
            readouts: core::array::from_fn(|_| CoreQuadReadoutRegs::zero()),
            tile_cols_scaled: [[[B::Vec4::zero(); 4]; 3]; MAX_SONA_TILES],
            tile_g_edge_bits: [0; 6],
            tile_g_edge_fp16: [0; 6],
            crossbar_st_cos: B::Vec4::zero(),
            crossbar_st_sin: B::Vec4::zero(),
            crossbar_carrier_w: [B::Vec4::zero(); 3],
            opt_l: [0.0; TRANSPORT_MAX_QUADS * 4],
            opt_r: [0.0; TRANSPORT_MAX_QUADS * 4],
            ro_gains: [0.0; 8],
            lin_mix_s8: [B::Stereo8::zero(); MAX_CORE_QUADS],
            fir_wl: [[[0.0; 4]; 4]; 8],
            fir_wr: [[[0.0; 4]; 4]; 8],
            er_taps: [ErTapDecoded::default(); 16],
            er_lite_count: 0,
            er_count: 0,
        }
    }

    /// Marks cached static and sensory registers stale for lazy refresh.
    #[inline(always)]
    pub fn invalidate(&mut self) {
        self.valid_static = false;
        self.sensory_valid = false;
        self.hoist_initialized = false;
    }
}

/// Decodes and caches [`SensoryStaticRegs`] from `slab.sensory_params` and hot VCA fields (`0-ULP`).
#[cold]
#[inline(never)]
pub fn refresh_sensory_regs_cache<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    let vca = UnifiedLogKneeVcaParams {
        theta_lin: slab.lite.sensory_vca_theta_lin,
        c_knee: slab.lite.sensory_vca_c_knee,
        l_scale: fp16_to_f32(slab.lite.sensory_vca_l_scale_fp16),
        slope: fp16_to_f32(slab.lite.sensory_vca_s_slope_fp16),
        b_makeup: fp16_to_f32(slab.lite.sensory_vca_b_makeup_eff_fp16),
    };
    let peak_rms = fp16_to_f32(slab.lite.sensory_peak_rms_mix_fp16);
    let regs = SensoryStaticRegs::<B::Vec4>::from_params::<B>(&slab.sensory_params, vca, peak_rms);
    let cache = &mut slab.cold_mut().core_cache;
    cache.sensory_regs = regs;
    cache.sensory_valid = true;
}

/// Decodes and caches all static tier-active readout, crossbar, optical tap, output gain, and
/// edge-scaled tile registers (`0-ULP` equivalent to uncached per-chunk decoding).
#[cold]
#[inline(never)]
pub fn refresh_core_static_cache<B: GraphBackend>(slab: &mut SonaHotSlab<'_, B>) {
    let (num_quads, num_tiles) = active_quad_and_tile_counts(slab.lite.tier);
    let g_edge = decode_g_edge_vec(slab);

    let crossbar_st_cos = B::fp16x4_to_vec4(&slab.lite.phasor_st_cos_fp16);
    let crossbar_st_sin = B::fp16x4_to_vec4(&slab.lite.phasor_st_sin_fp16);
    let crossbar_carrier_w = [
        B::fp16x4_to_vec4(&slab.lite.carrier_basis_w_fp16[0]),
        B::fp16x4_to_vec4(&slab.lite.carrier_basis_w_fp16[1]),
        B::fp16x4_to_vec4(&slab.lite.carrier_basis_w_fp16[2]),
    ];

    let mut readouts: [CoreQuadReadoutRegs<B::Vec4, B::Stereo8>; MAX_CORE_QUADS] =
        core::array::from_fn(|_| CoreQuadReadoutRegs::zero());
    let mut lin_mix_s8 = [B::Stereo8::zero(); MAX_CORE_QUADS];
    for q in 0..num_quads {
        readouts[q] = decode_core_quad_readout(slab, q);
        let lv = slab.core_quad_hot(q).lin_mix_vec4::<B>();
        lin_mix_s8[q] = B::Stereo8::from_lr(lv, lv);
    }

    let mut tile_cols_scaled = [[[B::Vec4::zero(); 4]; 3]; MAX_SONA_TILES];
    for t_idx in 0..num_tiles {
        let sq = SONA_INTERBLOCK_TILES[t_idx].0;
        let dq = SONA_INTERBLOCK_TILES[t_idx].1;
        let g = g_edge[interblock_pair_idx(
            SONA_CORE_QUAD_BLOCK_AND_LOCAL[sq].0,
            SONA_CORE_QUAD_BLOCK_AND_LOCAL[dq].0,
        )];
        let tile = slab.tile_hot(t_idx);
        tile_cols_scaled[t_idx][0] = decode_fp16_tile_cols_scaled::<B>(&tile.w_odd_4x4_fp16, g);
        tile_cols_scaled[t_idx][1] = decode_fp16_tile_cols_scaled::<B>(&tile.w_even_4x4_fp16, g);
        tile_cols_scaled[t_idx][2] = decode_fp16_tile_cols_scaled::<B>(&tile.w_lru_4x4_fp16, g);
    }

    let opt_lines = slab.cold().active_transport_quads.min(TRANSPORT_MAX_QUADS) * 4;
    let mut opt_l = [0.0_f32; TRANSPORT_MAX_QUADS * 4];
    let mut opt_r = [0.0_f32; TRANSPORT_MAX_QUADS * 4];
    for idx in 0..opt_lines {
        let [wl, wr] = slab.opt_to_lr_fp16(idx);
        opt_l[idx] = fp16_to_f32(wl);
        opt_r[idx] = fp16_to_f32(wr);
    }

    let rg = &slab.lite.ro_gains_fp16;
    let ro_gains = [
        fp16_to_f32(rg[0]),
        fp16_to_f32(rg[1]),
        fp16_to_f32(rg[2]),
        fp16_to_f32(rg[3]),
        fp16_to_f32(rg[4]),
        fp16_to_f32(rg[5]),
        fp16_to_f32(rg[6]),
        fp16_to_f32(rg[7]),
    ];
    let tile_g_edge_bits = [
        g_edge[0].to_bits(),
        g_edge[1].to_bits(),
        g_edge[2].to_bits(),
        g_edge[3].to_bits(),
        g_edge[4].to_bits(),
        g_edge[5].to_bits(),
    ];
    let tile_g_edge_fp16 = slab.lite.g_edge_eff_fp16;

    let tier = slab.lite.tier;
    let mut fir_wl = [[[0.0_f32; 4]; 4]; 8];
    let mut fir_wr = [[[0.0_f32; 4]; 4]; 8];
    for i in 0..2 {
        fir_wl[i] = decode_fir_seg_fp16::<B>(&slab.lite.fir_weights_l[i]);
        fir_wr[i] = decode_fir_seg_fp16::<B>(&slab.lite.fir_weights_r[i]);
    }
    if tier >= Tier::Full {
        fir_wl[2] = decode_fir_seg_fp16::<B>(&slab.full_delta.fir_weights_l_full[0]);
        fir_wr[2] = decode_fir_seg_fp16::<B>(&slab.full_delta.fir_weights_r_full[0]);
    }
    if tier >= Tier::Pro {
        for i in 0..3 {
            fir_wl[3 + i] = decode_fir_seg_fp16::<B>(&slab.pro_delta.fir_weights_l_pro[i]);
            fir_wr[3 + i] = decode_fir_seg_fp16::<B>(&slab.pro_delta.fir_weights_r_pro[i]);
        }
    }
    if tier == Tier::Ultra {
        for i in 0..2 {
            fir_wl[6 + i] = decode_fir_seg_fp16::<B>(&slab.ultra_delta.fir_weights_l_ultra[i]);
            fir_wr[6 + i] = decode_fir_seg_fp16::<B>(&slab.ultra_delta.fir_weights_r_ultra[i]);
        }
    }
    let mut er_taps = [ErTapDecoded::default(); 16];
    let mut er_count = 0_usize;
    let cold = slab.cold();
    collect_active_er_taps(&cold.er_sparse_lite, &mut er_taps, &mut er_count);
    let er_lite_count = er_count;
    if tier >= Tier::Full {
        collect_active_er_taps(&cold.er_sparse_full, &mut er_taps, &mut er_count);
    }

    let cache = &mut slab.cold_mut().core_cache;
    cache.readouts[..num_quads].copy_from_slice(&readouts[..num_quads]);
    cache.lin_mix_s8[..num_quads].copy_from_slice(&lin_mix_s8[..num_quads]);
    cache.tile_cols_scaled[..num_tiles].copy_from_slice(&tile_cols_scaled[..num_tiles]);
    cache.tile_g_edge_bits = tile_g_edge_bits;
    cache.tile_g_edge_fp16 = tile_g_edge_fp16;
    cache.crossbar_st_cos = crossbar_st_cos;
    cache.crossbar_st_sin = crossbar_st_sin;
    cache.crossbar_carrier_w = crossbar_carrier_w;
    cache.opt_l = opt_l;
    cache.opt_r = opt_r;
    cache.ro_gains = ro_gains;
    cache.fir_wl = fir_wl;
    cache.fir_wr = fir_wr;
    cache.er_taps = er_taps;
    cache.er_lite_count = er_lite_count;
    cache.er_count = er_count;
    cache.valid_static = true;
}

/// Re-scales only active tile columns whose edge gate `g_edge_bits` changed since last sync (`0-ULP`).
#[cold]
#[inline(never)]
pub fn sync_tile_cols_cache<B: GraphBackend>(
    slab: &mut SonaHotSlab<'_, B>,
    num_tiles: usize,
    g_edge: &[f32; 6],
) {
    let new_bits = [
        g_edge[0].to_bits(),
        g_edge[1].to_bits(),
        g_edge[2].to_bits(),
        g_edge[3].to_bits(),
        g_edge[4].to_bits(),
        g_edge[5].to_bits(),
    ];
    let old_bits = slab.cold().core_cache.tile_g_edge_bits;
    for t_idx in 0..num_tiles {
        let sq = SONA_INTERBLOCK_TILES[t_idx].0;
        let dq = SONA_INTERBLOCK_TILES[t_idx].1;
        let edge_idx = interblock_pair_idx(
            SONA_CORE_QUAD_BLOCK_AND_LOCAL[sq].0,
            SONA_CORE_QUAD_BLOCK_AND_LOCAL[dq].0,
        );
        if new_bits[edge_idx] == old_bits[edge_idx] {
            continue;
        }
        let g = g_edge[edge_idx];
        let tile = slab.tile_hot(t_idx);
        let c0 = decode_fp16_tile_cols_scaled::<B>(&tile.w_odd_4x4_fp16, g);
        let c1 = decode_fp16_tile_cols_scaled::<B>(&tile.w_even_4x4_fp16, g);
        let c2 = decode_fp16_tile_cols_scaled::<B>(&tile.w_lru_4x4_fp16, g);
        slab.cold_mut().core_cache.tile_cols_scaled[t_idx] = [c0, c1, c2];
    }
    let fp16_edges = slab.lite.g_edge_eff_fp16;
    let cache = &mut slab.cold_mut().core_cache;
    cache.tile_g_edge_bits = new_bits;
    cache.tile_g_edge_fp16 = fp16_edges;
}
