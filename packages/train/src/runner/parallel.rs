//! Deterministic `0-ULP` multi-core CPU sharding runner (`REQ-4.3`, `ADR-0030`).
//!
//! Native targets shard independent stems, candidate restarts, chunk slices, or `STAT`
//! blocks across a bounded `std::thread::scope` pool (defaulting to physical/logical
//! parallelism while suppressing nested inner pools) and merge outputs strictly in
//! ascending canonical index order. `wasm32` targets fall back cleanly to sequential
//! execution while exposing [`execute_indexed_slice`] and [`reduce_indexed_slices_canonical`]
//! for external Web Worker pools (`0-ULP` `1`-thread == `N`-thread identity).

use crate::error::TrainError;
use crate::wide_gram::Wide192Accum;

/// Configuration for deterministic multi-core CPU sharding (`REQ-4.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelRunnerConfig {
    /// Maximum concurrent worker threads (`0` = auto-detect `available_parallelism()`, `1` = sequential).
    pub max_threads: usize,
    /// Minimum item count before spawning worker threads (defaults to `2`).
    pub min_parallel_items: usize,
}

impl Default for ParallelRunnerConfig {
    fn default() -> Self {
        Self {
            max_threads: 0,
            min_parallel_items: 2,
        }
    }
}

impl ParallelRunnerConfig {
    /// Single-threaded deterministic configuration (identical `0-ULP` results to multi-core).
    #[inline]
    #[must_use]
    pub const fn single_thread() -> Self {
        Self {
            max_threads: 1,
            min_parallel_items: usize::MAX,
        }
    }

    /// Bounded worker pool configuration capped at `threads` (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn with_threads(threads: usize) -> Self {
        Self {
            max_threads: if threads == 0 { 1 } else { threads },
            min_parallel_items: 2,
        }
    }

    /// Resolves the active worker count for `item_count` independent work items.
    #[must_use]
    pub fn effective_workers(&self, item_count: usize) -> usize {
        if item_count < self.min_parallel_items.max(2) || self.max_threads == 1 {
            return 1;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if !crate::cpu::inner_quad_threads_allowed() {
                return 1;
            }
            let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
            let cap = if self.max_threads == 0 {
                hw
            } else {
                self.max_threads.min(hw.max(self.max_threads))
            };
            cap.min(item_count).max(1)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = item_count;
            1
        }
    }
}

/// Deterministic shard range `[start..end)` assigned to one worker or Web Worker slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardRange {
    /// Zero-based shard index in ascending canonical order.
    pub shard_index: usize,
    /// Inclusive starting work-item index.
    pub start: usize,
    /// Exclusive ending work-item index.
    pub end: usize,
}

/// Partitions `0..item_count` into contiguous ascending [`ShardRange`]s across `num_shards`.
#[must_use]
pub fn partition_canonical_shards(item_count: usize, num_shards: usize) -> Vec<ShardRange> {
    if item_count == 0 {
        return Vec::new();
    }
    let s = num_shards.clamp(1, item_count);
    let base = item_count / s;
    let rem = item_count % s;
    let mut out = Vec::with_capacity(s);
    let mut cursor = 0_usize;
    for shard_index in 0..s {
        let len = base + usize::from(shard_index < rem);
        let end = cursor + len;
        out.push(ShardRange {
            shard_index,
            start: cursor,
            end,
        });
        cursor = end;
    }
    out
}

/// Executes one contiguous shard range `[range.start..range.end)` in ascending canonical index
/// order, returning `(index, output)` pairs suitable for Web Worker transfer or local merging.
pub fn execute_indexed_slice<T, F>(
    range: ShardRange,
    map_fn: F,
) -> Result<Vec<(usize, T)>, TrainError>
where
    F: Fn(usize) -> Result<T, TrainError>,
{
    let mut out = Vec::with_capacity(range.end.saturating_sub(range.start));
    for idx in range.start..range.end {
        out.push((idx, map_fn(idx)?));
    }
    Ok(out)
}

/// Merges arbitrarily ordered `(index, T)` shard outputs strictly in ascending canonical index
/// order into `init` via `reduce_fn`, guaranteeing `0-ULP` worker-count invariance (`REQ-4.3`).
pub fn reduce_indexed_slices_canonical<T, Acc, R>(
    mut slices: Vec<Vec<(usize, T)>>,
    expected_count: usize,
    mut init: Acc,
    mut reduce_fn: R,
) -> Result<Acc, TrainError>
where
    R: FnMut(&mut Acc, usize, T),
{
    let total: usize = slices.iter().map(Vec::len).sum();
    if total != expected_count {
        return Err(TrainError::InvalidDimensions {
            context: "reduce_indexed_slices_canonical",
            expected: expected_count,
            actual: total,
        });
    }
    let mut flat: Vec<(usize, T)> = Vec::with_capacity(total);
    for slice in &mut slices {
        flat.append(slice);
    }
    flat.sort_by_key(|(idx, _)| *idx);
    for (expected_idx, (idx, val)) in flat.into_iter().enumerate() {
        if idx != expected_idx {
            return Err(TrainError::KernelMismatch {
                context: "reduce_indexed_slices_canonical",
                detail: "non-contiguous or duplicate canonical item indices",
            });
        }
        reduce_fn(&mut init, idx, val);
    }
    Ok(init)
}

/// Evaluates `map_fn(idx)` for `idx in 0..item_count` across up to `cfg.effective_workers()`
/// threads, returning outputs strictly in canonical ascending `0..item_count` order.
pub fn deterministic_map_ordered<T, F>(
    item_count: usize,
    cfg: ParallelRunnerConfig,
    map_fn: F,
) -> Result<Vec<T>, TrainError>
where
    T: Send,
    F: Fn(usize) -> Result<T, TrainError> + Sync,
{
    if item_count == 0 {
        return Ok(Vec::new());
    }
    let workers = cfg.effective_workers(item_count);
    if workers <= 1 {
        let mut out = Vec::with_capacity(item_count);
        for idx in 0..item_count {
            out.push(map_fn(idx)?);
        }
        return Ok(out);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _guard = crate::cpu::enter_parallel_tier();
        let shards = partition_canonical_shards(item_count, workers);
        let f_ref = &map_fn;
        let shard_results: Vec<Result<Vec<T>, TrainError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(shards.len().saturating_sub(1));
            for &shard in shards.iter().skip(1) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::with_capacity(shard.end - shard.start);
                    for idx in shard.start..shard.end {
                        local.push(f_ref(idx)?);
                    }
                    Ok(local)
                }));
            }
            let first = shards[0];
            let mut first_local = Vec::with_capacity(first.end - first.start);
            let mut first_res: Result<Vec<T>, TrainError> = Ok(Vec::new());
            for idx in first.start..first.end {
                match f_ref(idx) {
                    Ok(v) => first_local.push(v),
                    Err(e) => {
                        first_res = Err(e);
                        break;
                    }
                }
            }
            if first_res.is_ok() {
                first_res = Ok(first_local);
            }
            let mut all = Vec::with_capacity(shards.len());
            all.push(first_res);
            for h in handles {
                match h.join() {
                    Ok(res) => all.push(res),
                    Err(_) => all.push(Err(TrainError::KernelMismatch {
                        context: "deterministic_map_ordered",
                        detail: "worker thread panicked during parallel shard evaluation",
                    })),
                }
            }
            all
        });

        let mut merged = Vec::with_capacity(item_count);
        for res in shard_results {
            merged.extend(res?);
        }
        Ok(merged)
    }

    #[cfg(target_arch = "wasm32")]
    {
        let mut out = Vec::with_capacity(item_count);
        for idx in 0..item_count {
            out.push(map_fn(idx)?);
        }
        Ok(out)
    }
}

/// Evaluates `0..item_count` items in parallel via [`deterministic_map_ordered`] and folds them
/// strictly in canonical ascending index order `0..item_count` (`0-ULP` `1`-thread == `N`-thread).
pub fn deterministic_map_reduce<T, Acc, F, R>(
    item_count: usize,
    cfg: ParallelRunnerConfig,
    init: Acc,
    map_fn: F,
    mut reduce_fn: R,
) -> Result<Acc, TrainError>
where
    T: Send,
    F: Fn(usize) -> Result<T, TrainError> + Sync,
    R: FnMut(&mut Acc, usize, T),
{
    let items = deterministic_map_ordered(item_count, cfg, map_fn)?;
    let mut acc = init;
    for (idx, item) in items.into_iter().enumerate() {
        reduce_fn(&mut acc, idx, item);
    }
    Ok(acc)
}

/// Deterministically accumulates per-item `f64` gradient vectors strictly in ascending item order.
pub fn reduce_f64_grads_canonical(
    grad_len: usize,
    per_item_grads: &[Vec<f64>],
) -> Result<Vec<f64>, TrainError> {
    let mut total = vec![0.0_f64; grad_len];
    for g in per_item_grads {
        if g.len() != grad_len {
            return Err(TrainError::InvalidDimensions {
                context: "reduce_f64_grads_canonical",
                expected: grad_len,
                actual: g.len(),
            });
        }
        for (dst, &src) in total.iter_mut().zip(g) {
            *dst += src;
        }
    }
    Ok(total)
}

/// Deterministically merges per-shard `Wide192Accum` upper-triangular Gram/RHS accumulators
/// strictly in ascending shard order (`0-ULP` `1`-thread == `N`-thread `STAT` accumulation).
pub fn reduce_wide192_slices_canonical(
    packed_len: usize,
    per_shard: &[Vec<Wide192Accum>],
) -> Result<Vec<Wide192Accum>, TrainError> {
    let mut total = vec![Wide192Accum::zero(); packed_len];
    for shard in per_shard {
        if shard.len() != packed_len {
            return Err(TrainError::InvalidDimensions {
                context: "reduce_wide192_slices_canonical",
                expected: packed_len,
                actual: shard.len(),
            });
        }
        for (dst, src) in total.iter_mut().zip(shard) {
            dst.merge(src);
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::SonaV5ModelF64;

    #[test]
    fn test_parallel_runner_0ulp_gradients_wide192_and_2mib_stack_safety() {
        let num_items = 24_usize;
        let grad_dim = 64_usize;
        let gram_dim = 16_usize;

        let map_grad = |idx: usize| -> Result<(Vec<f64>, Vec<Wide192Accum>, f64), TrainError> {
            let mut g = vec![0.0_f64; grad_dim];
            for (k, slot) in g.iter_mut().enumerate() {
                let phase = ((idx * 31 + k * 17) as f64) * 0.037;
                *slot = phase.sin() * 1.125 - (0.7 * phase).cos() * 0.375;
            }
            let mut w192 = vec![Wide192Accum::zero(); gram_dim];
            for (k, acc) in w192.iter_mut().enumerate() {
                let a = (((idx + 1) * (k + 3)) as f64) * 0.019;
                acc.add_product(a.sin(), a.cos());
                acc.add_product(a.cos() * 1.0e-4, -a.sin() * 1.0e-4);
            }
            let score = ((idx as f64) * 0.41).sin() + 0.25 * (idx as f64);
            Ok((g, w192, score))
        };

        let run_with_cfg = |cfg: ParallelRunnerConfig| {
            deterministic_map_reduce(
                num_items,
                cfg,
                (
                    vec![0.0_f64; grad_dim],
                    vec![Wide192Accum::zero(); gram_dim],
                    Vec::<f64>::with_capacity(num_items),
                ),
                map_grad,
                |acc, _idx, (g, w, sc)| {
                    for (d, s) in acc.0.iter_mut().zip(g) {
                        *d += s;
                    }
                    for (d, s) in acc.1.iter_mut().zip(w) {
                        d.merge(&s);
                    }
                    acc.2.push(sc);
                },
            )
            .unwrap()
        };

        let (g1, w1, s1) = run_with_cfg(ParallelRunnerConfig::single_thread());
        for threads in [2_usize, 4, 8] {
            let (gn, wn, sn) = run_with_cfg(ParallelRunnerConfig::with_threads(threads));
            // Exact 0-ULP bit identity across 1-thread vs N-thread!
            let g1_bits: Vec<u64> = g1.iter().copied().map(f64::to_bits).collect();
            let gn_bits: Vec<u64> = gn.iter().copied().map(f64::to_bits).collect();
            assert_eq!(g1_bits, gn_bits, "gradient mismatch for threads={threads}");

            let w1_bits: Vec<u64> = w1.iter().map(|a| a.to_f64().to_bits()).collect();
            let wn_bits: Vec<u64> = wn.iter().map(|a| a.to_f64().to_bits()).collect();
            assert_eq!(w1_bits, wn_bits, "Wide192 mismatch for threads={threads}");

            let s1_bits: Vec<u64> = s1.iter().copied().map(f64::to_bits).collect();
            let sn_bits: Vec<u64> = sn.iter().copied().map(f64::to_bits).collect();
            assert_eq!(s1_bits, sn_bits, "scores mismatch for threads={threads}");
        }

        // Verify Web Worker / out-of-order slice merge matches single-thread 0-ULP.
        let shards = partition_canonical_shards(num_items, 4);
        let mut out_of_order_slices = Vec::new();
        for &sh in shards.iter().rev() {
            out_of_order_slices.push(execute_indexed_slice(sh, map_grad).unwrap());
        }
        let (gw, ww, sw) = reduce_indexed_slices_canonical(
            out_of_order_slices,
            num_items,
            (
                vec![0.0_f64; grad_dim],
                vec![Wide192Accum::zero(); gram_dim],
                Vec::<f64>::with_capacity(num_items),
            ),
            |acc, _idx, (g, w, sc)| {
                for (d, s) in acc.0.iter_mut().zip(g) {
                    *d += s;
                }
                for (d, s) in acc.1.iter_mut().zip(w) {
                    d.merge(&s);
                }
                acc.2.push(sc);
            },
        )
        .unwrap();
        assert_eq!(
            g1.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
            gw.iter().copied().map(f64::to_bits).collect::<Vec<_>>()
        );
        assert_eq!(
            w1.iter().map(|a| a.to_f64().to_bits()).collect::<Vec<_>>(),
            ww.iter().map(|a| a.to_f64().to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            s1.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
            sw.iter().copied().map(f64::to_bits).collect::<Vec<_>>()
        );

        // Verify helper functions & error guards.
        let per_g = vec![vec![1.0, -2.0], vec![0.5, 3.0]];
        assert_eq!(
            reduce_f64_grads_canonical(2, &per_g).unwrap(),
            vec![1.5, 1.0]
        );
        assert!(reduce_f64_grads_canonical(3, &per_g).is_err());

        let mut a = Wide192Accum::zero();
        a.add_product(2.0, 3.0);
        let merged_w = reduce_wide192_slices_canonical(1, &[vec![a], vec![a]]).unwrap();
        assert_eq!(merged_w[0].to_f64(), 12.0);
        assert!(reduce_wide192_slices_canonical(2, &[vec![a]]).is_err());

        // Verify stack-safety inside an explicit 2 MiB thread stack holding SonaV5ModelF64.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let handle = std::thread::Builder::new()
                .name("sona_v5_2mib_stack_check".into())
                .stack_size(2 * 1024 * 1024)
                .spawn(move || {
                    let model = SonaV5ModelF64::new(48_000.0);
                    let res =
                        deterministic_map_ordered(8, ParallelRunnerConfig::with_threads(4), |i| {
                            Ok(model.sample_rate_hz + (i as f64))
                        })
                        .unwrap();
                    assert_eq!(res.len(), 8);
                    assert_eq!(res[7], 48_007.0);
                })
                .unwrap();
            handle.join().unwrap();
        }
    }
}
