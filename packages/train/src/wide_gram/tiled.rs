//! L1D register-tiled (`4x4` / `8x4`) `uplo='U'` Gram and RHS contraction dispatched cleanly
//! through [`TrainerMathBackend`] with automatic per-tile [`Wide192Accum`] fallback on extreme
//! scales or intra-batch cancellation (`ref[train.gram.wide192]`).

use super::cross_only::{contract_dim_cross_only_wide192, integral_stride_and_step};
use super::{WIDE_GRAM_BATCH_FRAMES, Wide192Accum, uplo_u_index, uplo_u_packed_len};
use crate::math::{TrainerMathBackend, TrainerTask, dispatch_trainer};

/// Half-mantissa quadratic `f64` boundary (`(2^26)^2 = 2^52 < 2^53`): catches adversarial
/// multi-scale cancellations (`2^-28`, `2^-30`, `1e8 / 2^-30`) without falling back to scalar
/// `Wide192Accum` on ordinary `f32` audio zero-crossings (`ref[train.gram.wide192]`,
/// `ref[repo.code.constant-eval-and-derivations]`).
const FAST_DYNAMIC_SPAN_RATIO: f64 = (1_u64 << 26) as f64;
const FAST_ABS_UPPER: f64 = 1.0e40;
const FAST_ABS_LOWER: f64 = 1.0e-40;
/// Cancellation tolerance (`2^12 = 4096`): by Higham's error bound over `<= 256` frames,
/// `sum_abs_prod <= 4096 * |tile_val|` bounds relative rounding error below `2^8 * 2^-53 * 2^12 = 2^-33`
/// while preserving `> 128x` headroom before adversarial cancellation thresholds (`ref[train.gram.wide192]`).
const FAST_CANCEL_RATIO: f64 = (1_u64 << 12) as f64;

const _: () = assert!(FAST_DYNAMIC_SPAN_RATIO == 67_108_864.0);
const _: () = assert!(FAST_CANCEL_RATIO == 4_096.0);
const _: () = assert!(FAST_ABS_LOWER > 0.0 && FAST_ABS_UPPER > FAST_ABS_LOWER);

#[derive(Default)]
struct BlockBatchBuffer {
    f: Vec<[f64; 4]>,
    wf: Vec<[f64; 4]>,
    raw_w: Vec<f64>,
    sum_sq_f: [f64; 4],
    sum_sq_wf: [f64; 4],
    max_abs: [f64; 4],
    min_nz_abs: [f64; 4],
    max_w_abs: f64,
    min_nz_w_abs: f64,
    has_extreme: bool,
}

impl BlockBatchBuffer {
    fn new(cap: usize) -> Self {
        Self {
            f: Vec::with_capacity(cap),
            wf: Vec::with_capacity(cap),
            raw_w: Vec::with_capacity(cap),
            sum_sq_f: [0.0; 4],
            sum_sq_wf: [0.0; 4],
            max_abs: [0.0; 4],
            min_nz_abs: [f64::INFINITY; 4],
            max_w_abs: 0.0,
            min_nz_w_abs: f64::INFINITY,
            has_extreme: false,
        }
    }

    fn clear(&mut self) {
        self.f.clear();
        self.wf.clear();
        self.raw_w.clear();
        self.sum_sq_f = [0.0; 4];
        self.sum_sq_wf = [0.0; 4];
        self.max_abs = [0.0; 4];
        self.min_nz_abs = [f64::INFINITY; 4];
        self.max_w_abs = 0.0;
        self.min_nz_w_abs = f64::INFINITY;
        self.has_extreme = false;
    }

    fn push(&mut self, row: &[f32], col_base: usize, active_cols: usize, w_eff: f64) {
        let mut f4 = [0.0_f64; 4];
        let mut wf4 = [0.0_f64; 4];
        let w_abs = w_eff.abs();
        if !w_eff.is_finite()
            || (w_abs > 0.0 && !(FAST_ABS_LOWER..=FAST_ABS_UPPER).contains(&w_abs))
        {
            self.has_extreme = true;
        } else if w_abs > 0.0 {
            if w_abs > self.max_w_abs {
                self.max_w_abs = w_abs;
            }
            if w_abs < self.min_nz_w_abs {
                self.min_nz_w_abs = w_abs;
            }
        }
        for c in 0..active_cols {
            let fv = f64::from(row[col_base + c]);
            let fa = fv.abs();
            f4[c] = fv;
            let wfv = w_eff * fv;
            wf4[c] = wfv;
            if !fv.is_finite() {
                self.has_extreme = true;
            } else if fa > 0.0 {
                let wfa = wfv.abs();
                if !(FAST_ABS_LOWER..=FAST_ABS_UPPER).contains(&fa)
                    || (wfa > 0.0 && !(FAST_ABS_LOWER..=FAST_ABS_UPPER).contains(&wfa))
                {
                    self.has_extreme = true;
                }
                self.sum_sq_f[c] += fv * fv;
                self.sum_sq_wf[c] += wfv * wfv;
                if fa > self.max_abs[c] {
                    self.max_abs[c] = fa;
                }
                if fa < self.min_nz_abs[c] {
                    self.min_nz_abs[c] = fa;
                }
            }
        }
        self.f.push(f4);
        self.wf.push(wf4);
        self.raw_w.push(w_eff);
    }

    fn needs_wide_column(&self, c: usize) -> bool {
        self.has_extreme
            || (self.max_abs[c] > 0.0
                && self.max_abs[c] > self.min_nz_abs[c] * FAST_DYNAMIC_SPAN_RATIO)
            || (self.max_w_abs > 0.0
                && self.max_w_abs > self.min_nz_w_abs * FAST_DYNAMIC_SPAN_RATIO)
    }
}

struct WideGramScratch {
    blocks: Vec<BlockBatchBuffer>,
    gram: Vec<Wide192Accum>,
}

impl WideGramScratch {
    fn new(dim: usize) -> Self {
        let num_blocks = dim.div_ceil(4);
        let blocks = (0..num_blocks)
            .map(|_| BlockBatchBuffer::new(WIDE_GRAM_BATCH_FRAMES))
            .collect();
        let gram = vec![Wide192Accum::zero(); uplo_u_packed_len(dim)];
        Self { blocks, gram }
    }

    fn clear_batch(&mut self) {
        for blk in &mut self.blocks {
            blk.clear();
        }
    }
}

#[derive(Copy, Clone)]
struct TileCellCoord {
    gi: usize,
    gj: usize,
    li: usize,
    lj: usize,
}

#[inline]
fn merge_tile_cell(
    gram: &mut [Wide192Accum],
    gram_offset: usize,
    b_i: &BlockBatchBuffer,
    b_j: &BlockBatchBuffer,
    coord: TileCellCoord,
    tile_val: f64,
) {
    if b_i.max_abs[coord.li] == 0.0 || b_j.max_abs[coord.lj] == 0.0 {
        return;
    }
    let idx = uplo_u_index(coord.gi, coord.gj) - gram_offset;
    let m = b_i.f.len().min(b_j.f.len());
    let is_wide_inputs = b_i.needs_wide_column(coord.li) || b_j.needs_wide_column(coord.lj);
    if !is_wide_inputs && tile_val.is_finite() {
        let thresh = tile_val.abs() * FAST_CANCEL_RATIO;
        let cs_bound_sq = b_i.sum_sq_f[coord.li] * b_j.sum_sq_wf[coord.lj];
        if cs_bound_sq <= thresh * thresh {
            if tile_val != 0.0 {
                gram[idx].add_f64(tile_val);
            }
            return;
        }
        let mut sum_abs_prod = 0.0_f64;
        for t in 0..m {
            sum_abs_prod += (b_i.f[t][coord.li] * b_j.wf[t][coord.lj]).abs();
        }
        if sum_abs_prod <= thresh {
            if tile_val != 0.0 {
                gram[idx].add_f64(tile_val);
            }
            return;
        }
    }
    for t in 0..m {
        gram[idx].add_triple_product(b_j.raw_w[t], b_i.f[t][coord.li], b_j.f[t][coord.lj]);
    }
}

#[derive(Clone, Copy)]
struct TileMergeSpan {
    gram_offset: usize,
    base_i: usize,
    base_j: usize,
    dim: usize,
}

#[inline]
fn merge_4x4_tile_to_uplo(
    gram: &mut [Wide192Accum],
    b_i: &BlockBatchBuffer,
    b_j: &BlockBatchBuffer,
    span: TileMergeSpan,
    tile: &[[f64; 4]; 4],
) {
    let ci_max = (span.dim - span.base_i).min(4);
    let cj_max = (span.dim - span.base_j).min(4);
    for lj in 0..cj_max {
        let gj = span.base_j + lj;
        for li in 0..ci_max {
            let gi = span.base_i + li;
            if gi <= gj {
                merge_tile_cell(
                    gram,
                    span.gram_offset,
                    b_i,
                    b_j,
                    TileCellCoord { gi, gj, li, lj },
                    tile[lj][li],
                );
            }
        }
    }
}

#[inline]
fn accumulate_wide_block_pair_offset(
    gram: &mut [Wide192Accum],
    gram_offset: usize,
    b_i: &BlockBatchBuffer,
    b_j: &BlockBatchBuffer,
    base_i: usize,
    base_j: usize,
    dim: usize,
) {
    let m = b_i.f.len().min(b_j.f.len());
    let ci_max = (dim - base_i).min(4);
    let cj_max = (dim - base_j).min(4);
    for t in 0..m {
        let w = b_j.raw_w[t];
        if w == 0.0 {
            continue;
        }
        for lj in 0..cj_max {
            let fj = b_j.f[t][lj];
            if fj == 0.0 {
                continue;
            }
            let gj = base_j + lj;
            for li in 0..ci_max {
                let gi = base_i + li;
                if gi <= gj && b_i.f[t][li] != 0.0 {
                    gram[uplo_u_index(gi, gj) - gram_offset].add_triple_product(
                        w,
                        b_i.f[t][li],
                        fj,
                    );
                }
            }
        }
    }
}

fn flush_col_block_tiled<B: TrainerMathBackend>(
    gram_col_band: &mut [Wide192Accum],
    gram_offset: usize,
    blocks: &[BlockBatchBuffer],
    bj: usize,
    dim: usize,
) {
    let base_j = bj * 4;
    let b_j = &blocks[bj];
    if b_j.max_abs == [0.0; 4] && !b_j.has_extreme {
        return;
    }
    if b_j.has_extreme {
        for (bi, b_i) in blocks.iter().enumerate().take(bj + 1) {
            accumulate_wide_block_pair_offset(
                gram_col_band,
                gram_offset,
                b_i,
                b_j,
                bi * 4,
                base_j,
                dim,
            );
        }
        return;
    }
    let mut bi = 0usize;
    while bi < bj {
        let b_i0 = &blocks[bi];
        let b_i1 = &blocks[bi + 1];
        if b_i0.has_extreme || b_i1.has_extreme {
            accumulate_wide_block_pair_offset(
                gram_col_band,
                gram_offset,
                b_i0,
                b_j,
                bi * 4,
                base_j,
                dim,
            );
            accumulate_wide_block_pair_offset(
                gram_col_band,
                gram_offset,
                b_i1,
                b_j,
                (bi + 1) * 4,
                base_j,
                dim,
            );
        } else {
            let (t0, t1) = B::contract_tile_8x4_ieee_f64(&b_i0.f, &b_i1.f, &b_j.wf);
            merge_4x4_tile_to_uplo(
                gram_col_band,
                b_i0,
                b_j,
                TileMergeSpan {
                    gram_offset,
                    base_i: bi * 4,
                    base_j,
                    dim,
                },
                &t0,
            );
            merge_4x4_tile_to_uplo(
                gram_col_band,
                b_i1,
                b_j,
                TileMergeSpan {
                    gram_offset,
                    base_i: (bi + 1) * 4,
                    base_j,
                    dim,
                },
                &t1,
            );
        }
        bi += 2;
    }
    while bi <= bj {
        let b_i = &blocks[bi];
        if b_i.has_extreme {
            accumulate_wide_block_pair_offset(
                gram_col_band,
                gram_offset,
                b_i,
                b_j,
                bi * 4,
                base_j,
                dim,
            );
        } else {
            let tile = B::contract_tile_4x4_ieee_f64(&b_i.f, &b_j.wf);
            merge_4x4_tile_to_uplo(
                gram_col_band,
                b_i,
                b_j,
                TileMergeSpan {
                    gram_offset,
                    base_i: bi * 4,
                    base_j,
                    dim,
                },
                &tile,
            );
        }
        bi += 1;
    }
}

fn flush_batch_tiled<B: TrainerMathBackend>(scratch: &mut WideGramScratch, dim: usize) {
    let num_blocks = scratch.blocks.len();
    for bj in 0..num_blocks {
        let start = uplo_u_packed_len(bj * 4);
        let end = uplo_u_packed_len(((bj + 1) * 4).min(dim));
        flush_col_block_tiled::<B>(
            &mut scratch.gram[start..end],
            start,
            &scratch.blocks,
            bj,
            dim,
        );
    }
    scratch.clear_batch();
}

/// Contracts the packed `uplo='U'` Gram matrix `G = F^T diag(w) F` and 2-channel cross RHS
/// `c = F^T diag(w) Y` using register-tiled SIMD contractions and [`Wide192Accum`] with an
/// explicit [`TrainerMathBackend`] (`ref[train.gram.wide192]`).
#[must_use]
pub fn contract_dim_gram_tiled_wide192_with_backend<B: TrainerMathBackend>(
    features: &[f32],
    targets: &[[f64; 2]],
    weights: &[f64],
    dim: usize,
    stride: usize,
) -> (Vec<f64>, Vec<[f64; 2]>) {
    let packed_len = uplo_u_packed_len(dim);
    let rhs = contract_dim_cross_only_wide192(features, targets, weights, dim, stride);
    if dim == 0 || targets.is_empty() || weights.is_empty() || features.len() < dim {
        return (vec![0.0_f64; packed_len], rhs);
    }
    let avail_frames = (features.len() / dim).min(targets.len()).min(weights.len());
    if avail_frames == 0 {
        return (vec![0.0_f64; packed_len], rhs);
    }
    let (step, stride_scale) = integral_stride_and_step(avail_frames, stride);
    let mut scratch = WideGramScratch::new(dim);
    let num_blocks = scratch.blocks.len();

    let mut frame_idx = 0usize;
    let mut in_batch = 0usize;
    while frame_idx < avail_frames {
        let w_eff = weights[frame_idx] * stride_scale;
        let row = &features[frame_idx * dim..(frame_idx + 1) * dim];
        for blk_idx in 0..num_blocks {
            let base = blk_idx * 4;
            let active_cols = (dim - base).min(4);
            scratch.blocks[blk_idx].push(row, base, active_cols, w_eff);
        }
        in_batch += 1;
        if in_batch == WIDE_GRAM_BATCH_FRAMES {
            flush_batch_tiled::<B>(&mut scratch, dim);
            in_batch = 0;
        }
        frame_idx += step;
    }
    if in_batch > 0 {
        flush_batch_tiled::<B>(&mut scratch, dim);
    }

    let gram_out = scratch.gram.iter().map(Wide192Accum::to_f64).collect();
    (gram_out, rhs)
}

/// Contracts the packed `uplo='U'` Gram matrix `G = F^T diag(w) F` and 2-channel cross RHS
/// `c = F^T diag(w) Y` using runtime-detected host SIMD (`DynamicTrainer::detect()`).
#[must_use]
pub fn contract_dim_gram_tiled_wide192(
    features: &[f32],
    targets: &[[f64; 2]],
    weights: &[f64],
    dim: usize,
    stride: usize,
) -> (Vec<f64>, Vec<[f64; 2]>) {
    struct TiledTask<'a> {
        features: &'a [f32],
        targets: &'a [[f64; 2]],
        weights: &'a [f64],
        dim: usize,
        stride: usize,
    }
    impl TrainerTask<(Vec<f64>, Vec<[f64; 2]>)> for TiledTask<'_> {
        fn run<B: TrainerMathBackend>(self) -> (Vec<f64>, Vec<[f64; 2]>) {
            contract_dim_gram_tiled_wide192_with_backend::<B>(
                self.features,
                self.targets,
                self.weights,
                self.dim,
                self.stride,
            )
        }
    }
    dispatch_trainer(TiledTask {
        features,
        targets,
        weights,
        dim,
        stride,
    })
}

/// Convenience wrapper for `[f32; 256]` stacked feature frames (`ref[train.gram.wide192]`).
#[must_use]
pub fn contract_256d_gram_tiled_wide192(
    feats: &[[f32; 256]],
    targets: &[[f64; 2]],
    weights: &[f64],
    stride: usize,
) -> (Vec<f64>, Vec<[f64; 2]>) {
    let flat: Vec<f32> = feats.iter().flat_map(|row| row.iter().copied()).collect();
    contract_dim_gram_tiled_wide192(&flat, targets, weights, 256, stride)
}

/// Contracts column-major `features_col` (`feature_dim × num_frames`) and `targets_col`
/// (`target_channels × num_frames`) into packed `uplo='U'` `G = F^T F` and `RHS = F^T Y` in
/// L2-resident `WIDE_GRAM_BATCH_FRAMES` (`256`-frame) batches without materializing an `N × D`
/// row-major transpose (`ref[train.gram.wide192]`).
#[must_use]
pub fn contract_col_major_gram_tiled_wide192_with_backend<B: TrainerMathBackend>(
    features_col: &[f32],
    targets_col: &[f32],
    num_frames: usize,
    feature_dim: usize,
    target_channels: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let packed_len = uplo_u_packed_len(feature_dim);
    let mut rhs = vec![vec![0.0_f64; target_channels]; feature_dim];
    if num_frames == 0 || feature_dim == 0 || features_col.len() < num_frames * feature_dim {
        return (vec![0.0_f64; packed_len], rhs);
    }

    let run_range =
        |frame_start: usize, frame_end: usize| -> (Vec<Wide192Accum>, Vec<Vec<Wide192Accum>>) {
            let mut scratch = WideGramScratch::new(feature_dim);
            let num_blocks = scratch.blocks.len();
            let mut row_buf = vec![0.0_f32; WIDE_GRAM_BATCH_FRAMES * feature_dim];
            let mut global_rhs = vec![vec![Wide192Accum::zero(); target_channels]; feature_dim];
            let mut batch_rhs = vec![vec![Wide192Accum::zero(); target_channels]; feature_dim];
            let mut nz_cols: Vec<usize> = Vec::with_capacity(feature_dim);
            for c in 0..feature_dim {
                let col = &features_col[c * num_frames + frame_start..c * num_frames + frame_end];
                if col.iter().any(|&v| v != 0.0) {
                    nz_cols.push(c);
                }
            }

            let mut batch_start = frame_start;
            while batch_start < frame_end {
                let batch_len = (frame_end - batch_start).min(WIDE_GRAM_BATCH_FRAMES);
                row_buf[..batch_len * feature_dim].fill(0.0);
                for &c in &nz_cols {
                    let col_slice = &features_col
                        [c * num_frames + batch_start..c * num_frames + batch_start + batch_len];
                    for (local_t, &fv) in col_slice.iter().enumerate() {
                        row_buf[local_t * feature_dim + c] = fv;
                    }
                }
                for local_t in 0..batch_len {
                    let row = &row_buf[local_t * feature_dim..(local_t + 1) * feature_dim];
                    for blk_idx in 0..num_blocks {
                        let base = blk_idx * 4;
                        let active_cols = (feature_dim - base).min(4);
                        scratch.blocks[blk_idx].push(row, base, active_cols, 1.0);
                    }
                    let gt = batch_start + local_t;
                    for ch in 0..target_channels {
                        let yd = f64::from(targets_col[ch * num_frames + gt]);
                        if yd != 0.0 {
                            for &d in &nz_cols {
                                let fd = f64::from(row[d]);
                                if fd != 0.0 {
                                    batch_rhs[d][ch].add_triple_product(1.0, fd, yd);
                                }
                            }
                        }
                    }
                }
                flush_batch_tiled::<B>(&mut scratch, feature_dim);
                for &d in &nz_cols {
                    for ch in 0..target_channels {
                        global_rhs[d][ch].add_wide(&batch_rhs[d][ch]);
                        batch_rhs[d][ch] = Wide192Accum::zero();
                    }
                }
                batch_start += batch_len;
            }
            (scratch.gram, global_rhs)
        };

    let (total_gram, total_rhs) =
        if !cfg!(target_arch = "wasm32") && num_frames >= 2_048 && feature_dim >= 32 {
            let workers = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .clamp(2, 8)
                .min(num_frames.div_ceil(WIDE_GRAM_BATCH_FRAMES));
            if workers <= 1 {
                run_range(0, num_frames)
            } else {
                let total_batches = num_frames.div_ceil(WIDE_GRAM_BATCH_FRAMES);
                let batches_per_worker = total_batches.div_ceil(workers);
                let partials: Vec<(Vec<Wide192Accum>, Vec<Vec<Wide192Accum>>)> =
                    std::thread::scope(|s| {
                        let mut handles = Vec::new();
                        let mut cur_batch = 0_usize;
                        while cur_batch < total_batches {
                            let b0 = cur_batch;
                            let b1 = (cur_batch + batches_per_worker).min(total_batches);
                            cur_batch = b1;
                            let f0 = b0 * WIDE_GRAM_BATCH_FRAMES;
                            let f1 = (b1 * WIDE_GRAM_BATCH_FRAMES).min(num_frames);
                            handles.push(s.spawn(move || run_range(f0, f1)));
                        }
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("wide192 worker"))
                            .collect()
                    });
                let mut acc_gram = vec![Wide192Accum::zero(); packed_len];
                let mut acc_rhs = vec![vec![Wide192Accum::zero(); target_channels]; feature_dim];
                for (pg, pr) in partials {
                    for (dst, src) in acc_gram.iter_mut().zip(&pg) {
                        dst.add_wide(src);
                    }
                    for d in 0..feature_dim {
                        for ch in 0..target_channels {
                            acc_rhs[d][ch].add_wide(&pr[d][ch]);
                        }
                    }
                }
                (acc_gram, acc_rhs)
            }
        } else {
            run_range(0, num_frames)
        };

    let gram_out = total_gram.iter().map(Wide192Accum::to_f64).collect();
    for d in 0..feature_dim {
        for ch in 0..target_channels {
            rhs[d][ch] = total_rhs[d][ch].to_f64();
        }
    }
    (gram_out, rhs)
}

/// Runtime-dispatched column-major streaming variant of [`contract_dim_gram_tiled_wide192`].
#[must_use]
pub fn contract_col_major_gram_tiled_wide192(
    features_col: &[f32],
    targets_col: &[f32],
    num_frames: usize,
    feature_dim: usize,
    target_channels: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    struct ColTiledTask<'a> {
        features_col: &'a [f32],
        targets_col: &'a [f32],
        num_frames: usize,
        feature_dim: usize,
        target_channels: usize,
    }
    impl TrainerTask<(Vec<f64>, Vec<Vec<f64>>)> for ColTiledTask<'_> {
        fn run<B: TrainerMathBackend>(self) -> (Vec<f64>, Vec<Vec<f64>>) {
            contract_col_major_gram_tiled_wide192_with_backend::<B>(
                self.features_col,
                self.targets_col,
                self.num_frames,
                self.feature_dim,
                self.target_channels,
            )
        }
    }
    dispatch_trainer(ColTiledTask {
        features_col,
        targets_col,
        num_frames,
        feature_dim,
        target_channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::ScalarBackend;

    #[test]
    fn test_tiled_wide192_edge_cancellations_extreme_scales_and_backend_parity() {
        // verify[train.gram.wide192]
        let tiny = 2.0_f32.powi(-30);
        let two_neg60 = 2.0_f64.powi(-60);
        let mut feats = vec![[0.0_f32; 256]; 8];
        let mut targets = vec![[0.0_f64; 2]; 8];
        let weights = vec![1.0_f64; 8];
        feats[0][0] = 1.0;
        feats[0][7] = 1.0;
        feats[0][1] = 1.0;
        feats[0][2] = 1.0;
        feats[0][3] = 2.0;
        feats[0][6] = 3.0;
        feats[0][12] = 1.0;
        targets[0] = [1.0, -1.0];

        feats[1][0] = tiny;
        feats[1][7] = tiny;
        feats[1][1] = tiny;
        feats[1][2] = tiny;
        feats[1][12] = 1.0;
        targets[1] = [two_neg60, two_neg60];

        feats[2][0] = -1.0;
        feats[2][7] = 1.0;
        feats[2][1] = -1.0;
        feats[2][2] = 1.0;
        feats[2][12] = 1.0;
        targets[2] = [-1.0, 1.0];

        let (g, c) = contract_256d_gram_tiled_wide192(&feats, &targets, &weights, 1);
        assert_eq!(g[uplo_u_index(0, 7)].to_bits(), two_neg60.to_bits());
        assert_eq!(g[uplo_u_index(1, 2)].to_bits(), two_neg60.to_bits());
        assert_eq!(g[uplo_u_index(3, 3)], 4.0);
        assert_eq!(g[uplo_u_index(3, 6)], 6.0);
        assert_eq!(c[12][0].to_bits(), two_neg60.to_bits());
        assert_eq!(c[12][1].to_bits(), two_neg60.to_bits());

        // Cross-batch cancellation + partial intra-batch cancellation across 520 frames.
        let mut adv = vec![0.0_f32; 520 * 16];
        let adv_t = vec![[0.0_f64; 2]; 520];
        let adv_w = vec![1.0_f64; 520];
        adv[0] = 1.0;
        adv[7] = 1.0;
        adv[16] = 2.0_f32.powi(-28);
        adv[16 + 7] = 2.0_f32.powi(-28);
        adv[32] = -1.0;
        adv[32 + 7] = 1.0;
        adv[48] = 2.0_f32.powi(-9);
        adv[48 + 7] = 2.0_f32.powi(-9);
        adv[4] = 1.0;
        adv[11] = 1.0;
        adv[256 * 16 + 4] = tiny;
        adv[256 * 16 + 11] = tiny;
        adv[512 * 16 + 4] = -1.0;
        adv[512 * 16 + 11] = 1.0;

        let (g_adv, _) = contract_dim_gram_tiled_wide192(&adv, &adv_t, &adv_w, 16, 1);
        let (g_scl, _) = contract_dim_gram_tiled_wide192_with_backend::<ScalarBackend>(
            &adv, &adv_t, &adv_w, 16, 1,
        );
        let expected_partial = 2.0_f64.powi(-18) + 2.0_f64.powi(-56);
        assert_eq!(
            g_adv[uplo_u_index(0, 7)].to_bits(),
            expected_partial.to_bits()
        );
        assert_eq!(g_adv[uplo_u_index(4, 11)].to_bits(), two_neg60.to_bits());
        assert_eq!(
            g_adv[uplo_u_index(0, 7)].to_bits(),
            g_scl[uplo_u_index(0, 7)].to_bits()
        );

        // Extreme multi-scale weights without overflow/underflow
        let mut fb = [0.0_f32; 8];
        fb[0] = 1.0e35;
        fb[3] = 1.0e-35;
        fb[1] = 1.0e-35;
        fb[4] = 1.0e35;
        let feats_ext = [fb, fb].concat();
        let (g_ext, _) =
            contract_dim_gram_tiled_wide192(&feats_ext, &[[0.0; 2]; 2], &[1.0e-300, 1.0e300], 8, 1);
        let expected_hi = 1.0e300_f64 * (f64::from(1.0e-35_f32) * f64::from(1.0e35_f32));
        assert!(
            g_ext[uplo_u_index(1, 4)].is_finite()
                && (g_ext[uplo_u_index(1, 4)] - expected_hi).abs() <= 1.0e285
        );

        let const_feats = vec![1.0_f32; 100 * 6];
        let (g_s7, _) = contract_dim_gram_tiled_wide192(
            &const_feats,
            &vec![[0.0; 2]; 100],
            &vec![1.0; 100],
            6,
            7,
        );
        assert!((g_s7[uplo_u_index(0, 0)] - 100.0).abs() <= 1.0e-11);

        // NaN entry flags has_extreme via wide path and skips non-finite product safely.
        let mut nan_feats = vec![1.0_f32; 8];
        nan_feats[2] = f32::NAN;
        let (g_nan, _) =
            contract_dim_gram_tiled_wide192(&nan_feats, &[[0.0; 2]; 2], &[1.0, 1.0], 4, 1);
        assert!((g_nan[uplo_u_index(0, 0)] - 2.0).abs() <= 1.0e-12);
        assert_eq!(g_nan[uplo_u_index(2, 2)], 1.0);

        // Column-major streaming Wide192 matches row-major contraction to exact IEEE bits (`0 ULP`).
        let n_col = 600_usize;
        let dim_col = 19_usize;
        let f_col: Vec<f32> = (0..n_col * dim_col)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let y_col: Vec<f32> = (0..n_col * 2)
            .map(|i| ((i as f32) * 0.071).cos() * 0.4)
            .collect();
        let mut f_row = vec![0.0_f32; n_col * dim_col];
        for c in 0..dim_col {
            for t in 0..n_col {
                f_row[t * dim_col + c] = f_col[c * n_col + t];
            }
        }
        let y_pairs: Vec<[f64; 2]> = (0..n_col)
            .map(|t| [f64::from(y_col[t]), f64::from(y_col[n_col + t])])
            .collect();
        let w_unit = vec![1.0_f64; n_col];
        let (g_row, r_row) = contract_dim_gram_tiled_wide192(&f_row, &y_pairs, &w_unit, dim_col, 1);
        let (g_cm, r_cm) = contract_col_major_gram_tiled_wide192(&f_col, &y_col, n_col, dim_col, 2);
        assert_eq!(g_row.len(), g_cm.len());
        for (a, b) in g_row.iter().zip(&g_cm) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for d in 0..dim_col {
            assert_eq!(r_row[d][0].to_bits(), r_cm[d][0].to_bits());
            assert_eq!(r_row[d][1].to_bits(), r_cm[d][1].to_bits());
        }

        // Parallel multi-worker path (`n >= 2048, dim >= 32`) also matches row-major to `0 ULP`.
        let (n_par, dim_par) = (2_560_usize, 36_usize);
        let f_par_col: Vec<f32> = (0..n_par * dim_par)
            .map(|i| {
                let c = i / n_par;
                if c % 5 == 0 {
                    0.0
                } else {
                    ((i as f32) * 0.019).sin() * 0.45
                }
            })
            .collect();
        let y_par_col: Vec<f32> = (0..n_par)
            .map(|i| ((i as f32) * 0.053).cos() * 0.5)
            .collect();
        let mut f_par_row = vec![0.0_f32; n_par * dim_par];
        for c in 0..dim_par {
            for t in 0..n_par {
                f_par_row[t * dim_par + c] = f_par_col[c * n_par + t];
            }
        }
        let y_par_pairs: Vec<[f64; 2]> = y_par_col.iter().map(|&v| [f64::from(v), 0.0]).collect();
        let w_par = vec![1.0_f64; n_par];
        let (gp_row, rp_row) =
            contract_dim_gram_tiled_wide192(&f_par_row, &y_par_pairs, &w_par, dim_par, 1);
        let (gp_cm, rp_cm) =
            contract_col_major_gram_tiled_wide192(&f_par_col, &y_par_col, n_par, dim_par, 1);
        assert_eq!(gp_row.len(), gp_cm.len());
        for (i, (a, b)) in gp_row.iter().zip(&gp_cm).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "gram mismatch at {i}: {a} vs {b}");
        }
        for d in 0..dim_par {
            assert_eq!(
                rp_row[d][0].to_bits(),
                rp_cm[d][0].to_bits(),
                "rhs mismatch d={d}"
            );
        }
    }
}
