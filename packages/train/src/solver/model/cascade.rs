//! Causal `SONA_V4_ULTRA_QUAD_TRAVERSAL_ORDER` stereo core cascade with `InterBlockTile`
//! coupling, ZOH rate rescaling, and `2×` `HbFir15` oversampling/decimation matching `dnam-vm`
//! (`ref[dsp.op-n.core.matryoshka-blocks]`, `ref[dsp.zoh.core-paralru]`).

use dnam_kernels::{
    HB15_DN_ODD_TAPS_OUTER, HB15_HIST_LEN, HB15_ODD_DELAY_LEN, HB15_ODD_TAPS_OUTER, SOFT_RECT_EPS,
    SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, SONA_V4_FRONT_SVF_QUADS, SONA_V4_FRONT_SVF_SLOTS,
    SONA_V4_INTERBLOCK_TILES, SONA_V4_TILE_COUNTS, TINY_CROSSING_EPS,
};

use crate::error::TrainError;
use crate::gpu::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, FusedScanUniforms,
    QUAD_PARAMS_VEC4_STRIDE, TILE_DESC_VEC4_STRIDE, TILE_FRAMES,
};
use crate::runner::types::{FusedCoreScanInput, WaveCoreCascadeInput, pack_tile_descriptor};
use crate::runner::{TrainRunner, pack_core_quad_params};

use super::SonaModelF64;

/// Output returned by [`run_causal_core_cascade_stereo`].
#[derive(Clone, Debug)]
pub(crate) struct CausalCascadeOutput {
    pub core_inputs: Vec<[f32; 4]>,
    pub tile_checkpoints: Vec<[f32; 4]>,
    pub feature_outputs: Vec<[f32; 4]>,
    pub front_svf_inputs: Vec<[f32; 4]>,
    pub front_svf_checkpoints: Vec<[f32; 4]>,
    pub front_svf_outputs: Vec<[f32; 4]>,
}

/// Returns active `FrontSvfPreBank` count (`1 / 2 / 2 / 3`) for `q_count` `CoreQuad`s.
#[inline]
#[must_use]
pub(crate) const fn front_svf_count_for_quads(q_count: usize) -> usize {
    match q_count {
        0..=4 => SONA_V4_FRONT_SVF_QUADS[0],
        5..=6 => SONA_V4_FRONT_SVF_QUADS[1],
        7..=8 => SONA_V4_FRONT_SVF_QUADS[2],
        _ => SONA_V4_FRONT_SVF_QUADS[3],
    }
}

/// Packs `num_front` (`1..=3`) [`super::FrontSvfF64`] pre-banks into `num_front * 28` `Vec4` params.
#[must_use]
pub(crate) fn pack_front_svf_params(
    model: &SonaModelF64,
    num_front: usize,
    rho_core: f64,
) -> Vec<[f32; 4]> {
    let nf = num_front.min(3);
    let mut out = Vec::with_capacity(nf * QUAD_PARAMS_VEC4_STRIDE);
    for fs in &model.front_svf[..nf] {
        out.extend_from_slice(&pack_core_quad_params(
            &fs.to_direct_linear_kernel_params(rho_core),
        ));
    }
    out
}

#[inline]
pub(crate) fn sanitize_unit_f64(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
const fn hb15_sym_taps_f64(outer: [f32; 4]) -> [f64; 8] {
    [
        outer[0] as f64,
        outer[1] as f64,
        outer[2] as f64,
        outer[3] as f64,
        outer[3] as f64,
        outer[2] as f64,
        outer[1] as f64,
        outer[0] as f64,
    ]
}

const HB15_UP_TAPS_F64: [f64; 8] = hb15_sym_taps_f64(HB15_ODD_TAPS_OUTER);
const HB15_DN_TAPS_F64: [f64; 8] = hb15_sym_taps_f64(HB15_DN_ODD_TAPS_OUTER);
const _: () = assert!(HB15_HIST_LEN == 7 && HB15_ODD_DELAY_LEN == 4);

/// Upsamples `1x` stereo `(x_l, x_r)` into `2x` length using the exact `15`-tap symmetric
/// linear-phase `HbFir15` upsampler (`eval_hb15_upsample_stereo`, `CORE_OS_LIVE_LATENCY_1X = 7`).
/// Stateful `1x -> 2x` stereo `15`-tap linear-phase `HbFir15` upsampler across streaming chunks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hb15StereoUpsampleState {
    hist_l: [f64; HB15_HIST_LEN],
    hist_r: [f64; HB15_HIST_LEN],
}

impl Default for Hb15StereoUpsampleState {
    fn default() -> Self {
        Self {
            hist_l: [0.0; HB15_HIST_LEN],
            hist_r: [0.0; HB15_HIST_LEN],
        }
    }
}

impl Hb15StereoUpsampleState {
    /// Upsamples one `1x` stereo chunk (`len` frames) to `2x` (`2 * len` frames), advancing boundary history.
    pub(crate) fn step_chunk(&mut self, x_l: &[f64], x_r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = x_l.len().min(x_r.len());
        let mut up_l = Vec::with_capacity(n * 2);
        let mut up_r = Vec::with_capacity(n * 2);
        let t = HB15_ODD_TAPS_OUTER.map(f64::from);
        for i in 0..n {
            let xl = sanitize_unit_f64(x_l[i], -1.0e6, 1.0e6, 0.0);
            let xr = sanitize_unit_f64(x_r[i], -1.0e6, 1.0e6, 0.0);
            let s0_l = t[0] * (xl + self.hist_l[6])
                + t[1] * (self.hist_l[0] + self.hist_l[5])
                + t[2] * (self.hist_l[1] + self.hist_l[4])
                + t[3] * (self.hist_l[2] + self.hist_l[3]);
            let s0_r = t[0] * (xr + self.hist_r[6])
                + t[1] * (self.hist_r[0] + self.hist_r[5])
                + t[2] * (self.hist_r[1] + self.hist_r[4])
                + t[3] * (self.hist_r[2] + self.hist_r[3]);
            up_l.push(s0_l);
            up_l.push(self.hist_l[2]);
            up_r.push(s0_r);
            up_r.push(self.hist_r[2]);
            for idx in (1..HB15_HIST_LEN).rev() {
                self.hist_l[idx] = self.hist_l[idx - 1];
                self.hist_r[idx] = self.hist_r[idx - 1];
            }
            self.hist_l[0] = xl;
            self.hist_r[0] = xr;
        }
        (up_l, up_r)
    }
}

/// Upsamples `1x` stereo `(x_l, x_r)` to `2x` (`len = 2 * n`) using the exact `15`-tap
/// symmetric linear-phase `HbFir15` half-band filter (`eval_hb15_upsample_stereo`).
#[must_use]
pub(crate) fn upsample_stereo_2x_f64(x_l: &[f64], x_r: &[f64]) -> (Vec<f64>, Vec<f64>) {
    Hb15StereoUpsampleState::default().step_chunk(x_l, x_r)
}

/// Stateful `2x -> 1x` single-lane `15`-tap linear-phase `HbFir15` decimator across streaming chunks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hb15LaneDownsampleState {
    even_hist: [f64; HB15_HIST_LEN],
    odd_delay: [f64; HB15_ODD_DELAY_LEN],
}

impl Default for Hb15LaneDownsampleState {
    fn default() -> Self {
        Self {
            even_hist: [0.0; HB15_HIST_LEN],
            odd_delay: [0.0; HB15_ODD_DELAY_LEN],
        }
    }
}

impl Hb15LaneDownsampleState {
    /// Decimates one `2x` chunk (`2 * n` subframes) to `1x` (`n` frames), advancing boundary history.
    pub(crate) fn step_chunk(&mut self, sig_2x: &[f64]) -> Vec<f64> {
        let n = sig_2x.len() / 2;
        let mut out = Vec::with_capacity(n);
        let d = HB15_DN_ODD_TAPS_OUTER.map(f64::from);
        for i in 0..n {
            let sub0 = sig_2x[2 * i];
            let sub1 = sig_2x[2 * i + 1];
            let odd_delayed = self.odd_delay[HB15_ODD_DELAY_LEN - 1];
            let y = 0.5 * odd_delayed
                + d[0] * (sub0 + self.even_hist[6])
                + d[1] * (self.even_hist[0] + self.even_hist[5])
                + d[2] * (self.even_hist[1] + self.even_hist[4])
                + d[3] * (self.even_hist[2] + self.even_hist[3]);
            out.push(y);
            for idx in (1..HB15_HIST_LEN).rev() {
                self.even_hist[idx] = self.even_hist[idx - 1];
            }
            self.even_hist[0] = sub0;
            for idx in (1..HB15_ODD_DELAY_LEN).rev() {
                self.odd_delay[idx] = self.odd_delay[idx - 1];
            }
            self.odd_delay[0] = sub1;
        }
        out
    }
}

/// Decimates one `2x` stream (`2 * n` samples) back to `1x` (`n` samples) using the exact `15`-tap
/// symmetric linear-phase `HbFir15` downsampler (`eval_hb15_downsample_stereo`).
#[must_use]
pub(crate) fn downsample_lane_2x_f64(sig_2x: &[f64]) -> Vec<f64> {
    Hb15LaneDownsampleState::default().step_chunk(sig_2x)
}

/// Future `7`-frame (`1x`) `2x` sensitivity halo for streaming [`upsample_lane_2x_adjoint_f64`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hb15UpsampleAdjointHalo {
    future_2x: [[f64; 2]; HB15_HIST_LEN],
}

impl Default for Hb15UpsampleAdjointHalo {
    fn default() -> Self {
        Self {
            future_2x: [[0.0; 2]; HB15_HIST_LEN],
        }
    }
}

impl Hb15UpsampleAdjointHalo {
    /// Pulls back `d_sig_2x` (`2 * n`) across chunk `c` (`c = C-1 ..= 0`) into `n` `1x` sensitivities.
    pub(crate) fn step_reverse_chunk(&mut self, d_sig_2x: &[f64]) -> Vec<f64> {
        let n = d_sig_2x.len() / 2;
        let mut out = vec![0.0_f64; n];
        let at_2x = |t: usize| -> [f64; 2] {
            if t < n {
                [d_sig_2x[2 * t], d_sig_2x[2 * t + 1]]
            } else {
                self.future_2x[t - n]
            }
        };
        for (t, dst) in out.iter_mut().enumerate() {
            let mut acc = at_2x(t + 3)[1];
            for (k, &wk) in HB15_UP_TAPS_F64.iter().enumerate() {
                acc += wk * at_2x(t + k)[0];
            }
            *dst = acc;
        }
        let take = n.min(HB15_HIST_LEN);
        let mut next_halo = [[0.0_f64; 2]; HB15_HIST_LEN];
        for (i, dst) in next_halo.iter_mut().enumerate().take(take) {
            *dst = [d_sig_2x[2 * i], d_sig_2x[2 * i + 1]];
        }
        next_halo[take..HB15_HIST_LEN].copy_from_slice(&self.future_2x[..(HB15_HIST_LEN - take)]);
        self.future_2x = next_halo;
        out
    }
}

/// Future `7`-frame `1x` sensitivity halo for streaming [`downsample_lane_2x_adjoint_f64`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hb15DownsampleAdjointHalo {
    future_1x: [f64; HB15_HIST_LEN],
}

impl Default for Hb15DownsampleAdjointHalo {
    fn default() -> Self {
        Self {
            future_1x: [0.0; HB15_HIST_LEN],
        }
    }
}

impl Hb15DownsampleAdjointHalo {
    /// Pulls back `d_sig_1x` (`n`) across chunk `c` (`c = C-1 ..= 0`) into `2 * n` `2x` sensitivities.
    pub(crate) fn step_reverse_chunk(&mut self, d_sig_1x: &[f64]) -> Vec<f64> {
        let n = d_sig_1x.len();
        let mut out = vec![0.0_f64; n * 2];
        let at_1x = |t: usize| -> f64 {
            if t < n {
                d_sig_1x[t]
            } else {
                self.future_1x[t - n]
            }
        };
        for t in 0..n {
            let mut even_acc = 0.0_f64;
            for (k, &dk) in HB15_DN_TAPS_F64.iter().enumerate() {
                even_acc += dk * at_1x(t + k);
            }
            out[2 * t] = even_acc;
            out[2 * t + 1] = 0.5 * at_1x(t + HB15_ODD_DELAY_LEN);
        }
        let take = n.min(HB15_HIST_LEN);
        let mut next_halo = [0.0_f64; HB15_HIST_LEN];
        next_halo[..take].copy_from_slice(&d_sig_1x[..take]);
        next_halo[take..HB15_HIST_LEN].copy_from_slice(&self.future_1x[..(HB15_HIST_LEN - take)]);
        self.future_1x = next_halo;
        out
    }
}

/// Exact linear adjoint (transpose) of [`upsample_stereo_2x_f64`] for a single channel: maps `2x`
/// core sensitivities (`len = 2 * n`) back to `1x` post-`Op-N[Pre]` sensitivities (`len = n`).
#[must_use]
pub(crate) fn upsample_lane_2x_adjoint_f64(d_sig_2x: &[f64]) -> Vec<f64> {
    let n = d_sig_2x.len() / 2;
    let mut out = vec![0.0_f64; n];
    for t in 0..n {
        let d0 = d_sig_2x[2 * t];
        let d1 = d_sig_2x[2 * t + 1];
        if t >= 3 {
            out[t - 3] += d1;
        }
        for (k, &wk) in HB15_UP_TAPS_F64.iter().enumerate() {
            if t >= k {
                out[t - k] += wk * d0;
            }
        }
    }
    out
}

/// Exact linear adjoint (transpose) of [`downsample_lane_2x_f64`]: maps `1x` core readout/bus
/// sensitivities (`len = n`) back to `2x` sub-sample sensitivities (`len = 2 * n`).
#[must_use]
pub(crate) fn downsample_lane_2x_adjoint_f64(d_sig_1x: &[f64]) -> Vec<f64> {
    let n = d_sig_1x.len();
    let mut out = vec![0.0_f64; n * 2];
    for (t, &d) in d_sig_1x.iter().enumerate() {
        if t >= HB15_ODD_DELAY_LEN {
            out[2 * (t - HB15_ODD_DELAY_LEN) + 1] += 0.5 * d;
        }
        for (k, &dk) in HB15_DN_TAPS_F64.iter().enumerate() {
            if t >= k {
                out[2 * (t - k)] += dk * d;
            }
        }
    }
    out
}

/// Evaluates active `CoreQuad` blocks in canonical `SONA_ULTRA_QUAD_TRAVERSAL_ORDER` with
/// M/S input coupling, causal `SONA_INTERBLOCK_TILES`, and ZOH rescaling at `rho_core`.
#[cfg(test)]
pub(crate) fn run_causal_core_cascade_stereo(
    runner: &TrainRunner,
    model: &SonaModelF64,
    ux_l: &[f64],
    ux_r: &[f64],
    active_quads: usize,
    rho_core: f64,
    write_checkpoints: bool,
) -> Result<CausalCascadeOutput, TrainError> {
    run_causal_core_cascade_with_crossbar(
        runner,
        model,
        ux_l,
        ux_r,
        CascadeCrossbarSpec {
            active_quads,
            rho_core,
            write_checkpoints,
            crossbar_add: None,
        },
    )
}

/// Borrowed per-frame `(cb_add_l, cb_add_r)` crossbar injections indexed as `[q * n + t][lane]`.
pub(crate) type CrossbarInjection<'a> = (&'a [[f64; 4]], &'a [[f64; 4]]);

/// Execution configuration passed to [`run_causal_core_cascade_with_crossbar`].
#[derive(Clone, Copy)]
pub(crate) struct CascadeCrossbarSpec<'a> {
    pub active_quads: usize,
    pub rho_core: f64,
    pub write_checkpoints: bool,
    pub crossbar_add: Option<CrossbarInjection<'a>>,
}

/// Packs ZOH-rescaled `CoreQuad` parameters (`q_count * 28`) and active causal
/// `SONA_V4_INTERBLOCK_TILES` descriptors (`active_tiles * 13`) for wave-batched GPU/CPU cascade
/// and adjoint execution.
pub(crate) fn pack_wave_quads_and_tiles(
    model: &SonaModelF64,
    q_count: usize,
    active_tiles: usize,
    rho_core: f64,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut quad_params = Vec::with_capacity(q_count * QUAD_PARAMS_VEC4_STRIDE);
    for q in 0..q_count {
        let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q].0 as u32;
        let quad = model.core_quads[q].rescaled_for_rho(rho_core);
        quad_params.extend_from_slice(&pack_core_quad_params(
            &quad.to_v4_kernel_params_for_block(block_idx),
        ));
    }

    let mut tile_descriptors = Vec::with_capacity(active_tiles * TILE_DESC_VEC4_STRIDE);
    for (tile_idx, &(src_q, dst_q)) in SONA_V4_INTERBLOCK_TILES[..active_tiles].iter().enumerate() {
        let src_block = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[src_q].0 as u32;
        let dst_block = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[dst_q].0 as u32;
        let (wo, we, wl) = if src_q < q_count && dst_q < q_count {
            let tile = &model.tiles[tile_idx];
            let mut wo = [[0.0_f32; 4]; 4];
            let mut we = [[0.0_f32; 4]; 4];
            let mut wl = [[0.0_f32; 4]; 4];
            for s in 0..4 {
                for d in 0..4 {
                    wo[s][d] = sanitize_unit_f64(tile.w_odd_4x4[s][d], -8.0, 8.0, 0.0) as f32;
                    we[s][d] = sanitize_unit_f64(tile.w_even_4x4[s][d], -8.0, 8.0, 0.0) as f32;
                    wl[s][d] = sanitize_unit_f64(tile.w_lru_4x4[s][d], -8.0, 8.0, 0.0) as f32;
                }
            }
            (wo, we, wl)
        } else {
            ([[0.0; 4]; 4], [[0.0; 4]; 4], [[0.0; 4]; 4])
        };
        tile_descriptors.extend_from_slice(&pack_tile_descriptor(
            src_q as u32,
            dst_q as u32,
            src_block,
            dst_block,
            &wo,
            &we,
            &wl,
        ));
    }

    (quad_params, tile_descriptors)
}

/// Evaluates active `CoreQuad` blocks with optional precomputed per-quad `Crossbar` injections
/// `(cb_add_l, cb_add_r)` indexed as `[q * n + t][lane]` via wave-batched `Waves 0..=3` +
/// `tile_mix_fwd_adj(0)` execution.
pub(crate) fn run_causal_core_cascade_with_crossbar(
    runner: &TrainRunner,
    model: &SonaModelF64,
    ux_l: &[f64],
    ux_r: &[f64],
    spec: CascadeCrossbarSpec<'_>,
) -> Result<CausalCascadeOutput, TrainError> {
    let CascadeCrossbarSpec {
        active_quads,
        rho_core,
        write_checkpoints,
        crossbar_add,
    } = spec;
    let n = ux_l.len().min(ux_r.len());
    if n == 0 {
        return Ok(CausalCascadeOutput {
            core_inputs: Vec::new(),
            tile_checkpoints: Vec::new(),
            feature_outputs: Vec::new(),
            front_svf_inputs: Vec::new(),
            front_svf_checkpoints: Vec::new(),
            front_svf_outputs: Vec::new(),
        });
    }
    let q_count = active_quads.clamp(1, super::NUM_CORE_QUADS_ULTRA);
    let active_tiles = match q_count {
        0..=4 => SONA_V4_TILE_COUNTS[0],
        5..=6 => SONA_V4_TILE_COUNTS[1],
        7..=8 => SONA_V4_TILE_COUNTS[2],
        _ => SONA_V4_TILE_COUNTS[3],
    };

    let mut base_core_inputs = vec![[0.0_f32; 4]; q_count * n * CORE_INPUT_VEC4_STRIDE];
    for q in 0..q_count {
        let quad = &model.core_quads[q];
        let in_mid: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_mid_weight[d], -16.0, 16.0, 0.0));
        let in_side: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_side_weight[d], -16.0, 16.0, 0.0));
        for t in 0..n {
            let ul = sanitize_unit_f64(ux_l[t], -1.0e6, 1.0e6, 0.0);
            let ur = sanitize_unit_f64(ux_r[t], -1.0e6, 1.0e6, 0.0);
            let mid = 0.5 * (ul + ur);
            let side = 0.5 * (ul - ur);
            let cb_idx = q * n + t;
            let (cb_l, cb_r) = match crossbar_add {
                Some((cl, cr)) if cb_idx < cl.len() && cb_idx < cr.len() => {
                    (cl[cb_idx], cr[cb_idx])
                }
                _ => ([0.0; 4], [0.0; 4]),
            };
            let mut acc_l = [0.0_f32; 4];
            let mut acc_r = [0.0_f32; 4];
            for d in 0..4 {
                acc_l[d] = (in_mid[d] * mid + in_side[d] * side + cb_l[d]) as f32;
                acc_r[d] = (in_mid[d] * mid - in_side[d] * side + cb_r[d]) as f32;
            }
            let base = (q * n + t) * CORE_INPUT_VEC4_STRIDE;
            base_core_inputs[base] = acc_l;
            base_core_inputs[base + 1] = acc_r;
        }
    }

    let num_front = front_svf_count_for_quads(q_count).min(3);
    let mut front_svf_inputs = vec![[0.0_f32; 4]; num_front * n * CORE_INPUT_VEC4_STRIDE];
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        let src_base = cq * n * CORE_INPUT_VEC4_STRIDE;
        let dst_base = fi * n * CORE_INPUT_VEC4_STRIDE;
        let span = n * CORE_INPUT_VEC4_STRIDE;
        front_svf_inputs[dst_base..dst_base + span]
            .copy_from_slice(&base_core_inputs[src_base..src_base + span]);
    }
    let front_params = pack_front_svf_params(model, num_front, rho_core);
    let num_tiles = n.div_ceil(TILE_FRAMES);
    let front_scan = runner.fused_core_scan_256(&FusedCoreScanInput {
        uniforms: FusedScanUniforms {
            num_frames: n as u32,
            num_tiles: num_tiles as u32,
            num_quads: num_front as u32,
            num_stems: 1,
            tile_start: 0,
            soft_rect_eps: SOFT_RECT_EPS,
            tiny_crossing_eps: TINY_CROSSING_EPS,
            block_idx: BLOCK_IDX_DIRECT_LINEAR,
        },
        core_inputs: &front_svf_inputs,
        quad_params: &front_params,
        initial_checkpoints: None,
    })?;
    for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
        for t in 0..n {
            let f_base = (fi * n + t) * FEATURE_VEC4_STRIDE;
            let in_base = (cq * n + t) * CORE_INPUT_VEC4_STRIDE;
            base_core_inputs[in_base] = front_scan.feature_outputs[f_base + 2];
            base_core_inputs[in_base + 1] = front_scan.feature_outputs[f_base + 3];
        }
    }

    let (quad_params, tile_descriptors) =
        pack_wave_quads_and_tiles(model, q_count, active_tiles, rho_core);
    let wave = runner.run_wave_core_cascade(&WaveCoreCascadeInput {
        num_frames: n,
        num_quads: q_count,
        num_stems: 1,
        active_tiles,
        write_checkpoints,
        fixed_point_scan: false,
        soft_rect_eps: SOFT_RECT_EPS,
        tiny_crossing_eps: TINY_CROSSING_EPS,
        base_core_inputs: &base_core_inputs,
        quad_params: &quad_params,
        tile_descriptors: &tile_descriptors,
        has_prev: false,
        has_next: false,
        front_svf_params: None,
        front_seed_ckpt: None,
        wave_seed_ckpt: None,
    })?;

    Ok(CausalCascadeOutput {
        core_inputs: wave.core_inputs,
        tile_checkpoints: wave.tile_checkpoints,
        feature_outputs: wave.feature_outputs,
        front_svf_inputs: if write_checkpoints {
            front_svf_inputs
        } else {
            Vec::new()
        },
        front_svf_checkpoints: if write_checkpoints {
            front_scan.tile_checkpoints
        } else {
            Vec::new()
        },
        front_svf_outputs: if write_checkpoints {
            front_scan.feature_outputs
        } else {
            Vec::new()
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_upsample_downsample_and_causal_cascade_topology() {
        let runner = TrainRunner::cpu();
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].adaa_drive = [1.2; 4];
        model.tiles[0].w_odd_4x4[0][0] = 0.5;
        let x_l: Vec<f64> = (0..64).map(|t| 0.3 * ((t as f64) * 0.1).sin()).collect();
        let x_r: Vec<f64> = (0..64).map(|t| -0.2 * ((t as f64) * 0.17).cos()).collect();
        let out =
            run_causal_core_cascade_stereo(&runner, &model, &x_l, &x_r, 4, 1.0, false).unwrap();
        assert_eq!(out.feature_outputs.len(), 4 * 64 * 6);
        // Tile 0 connects quad 0 -> quad 1: quad 1 input must incorporate quad 0 odd output.
        assert!((out.core_inputs[64 * 2 + 20][0] - out.core_inputs[20][0]).abs() > 1.0e-5);

        let (up_l, up_r) = upsample_stereo_2x_f64(&x_l, &x_r);
        assert_eq!(up_l.len(), 128);
        assert_eq!(up_r.len(), 128);
        let dec = downsample_lane_2x_f64(&up_l);
        assert_eq!(dec.len(), 64);
        assert!(dec.iter().all(|v| v.is_finite()));

        // Adjoint dot-product identities `<A x, y> == <x, A^T y>` to machine precision.
        let y_2x: Vec<f64> = (0..128)
            .map(|i| 0.4 * ((i as f64) * 0.23).cos() - 0.15 * ((i as f64) * 0.07).sin())
            .collect();
        let adj_up = upsample_lane_2x_adjoint_f64(&y_2x);
        let lhs_up: f64 = up_l.iter().zip(&y_2x).map(|(a, b)| a * b).sum();
        let rhs_up: f64 = x_l.iter().zip(&adj_up).map(|(a, b)| a * b).sum();
        assert!((lhs_up - rhs_up).abs() < 1.0e-13, "up {lhs_up} vs {rhs_up}");

        let dec_x = downsample_lane_2x_f64(&y_2x);
        let adj_dec = downsample_lane_2x_adjoint_f64(&x_r);
        let lhs_dec: f64 = dec_x.iter().zip(&x_r).map(|(a, b)| a * b).sum();
        let rhs_dec: f64 = y_2x.iter().zip(&adj_dec).map(|(a, b)| a * b).sum();
        assert!(
            (lhs_dec - rhs_dec).abs() < 1.0e-13,
            "dec {lhs_dec} vs {rhs_dec}"
        );

        let split_lens = [5_usize, 3, 19, 17, 20];
        let mut up_st = Hb15StereoUpsampleState::default();
        let mut dec_st = Hb15LaneDownsampleState::default();
        let mut chunk_up_l = Vec::new();
        let mut chunk_dec = Vec::new();
        let mut off = 0_usize;
        for &cl in &split_lens {
            let (ul, _) = up_st.step_chunk(&x_l[off..off + cl], &x_r[off..off + cl]);
            chunk_dec.extend_from_slice(&dec_st.step_chunk(&y_2x[2 * off..2 * (off + cl)]));
            chunk_up_l.extend_from_slice(&ul);
            off += cl;
        }
        for i in 0..up_l.len() {
            assert!((up_l[i] - chunk_up_l[i]).abs() < 1.0e-15);
        }
        for i in 0..dec_x.len() {
            assert!((dec_x[i] - chunk_dec[i]).abs() < 1.0e-15);
        }

        let mut up_halo = Hb15UpsampleAdjointHalo::default();
        let mut dec_halo = Hb15DownsampleAdjointHalo::default();
        let mut rev_up = vec![0.0_f64; x_l.len()];
        let mut rev_dec = vec![0.0_f64; y_2x.len()];
        let mut cur_end = x_l.len();
        for &cl in split_lens.iter().rev() {
            let cur_start = cur_end - cl;
            let u_part = up_halo.step_reverse_chunk(&y_2x[2 * cur_start..2 * cur_end]);
            let d_part = dec_halo.step_reverse_chunk(&x_r[cur_start..cur_end]);
            rev_up[cur_start..cur_end].copy_from_slice(&u_part);
            rev_dec[2 * cur_start..2 * cur_end].copy_from_slice(&d_part);
            cur_end = cur_start;
        }
        for i in 0..adj_up.len() {
            assert!((adj_up[i] - rev_up[i]).abs() < 1.0e-15);
        }
        for i in 0..adj_dec.len() {
            assert!((adj_dec[i] - rev_dec[i]).abs() < 1.0e-15);
        }
    }
}
