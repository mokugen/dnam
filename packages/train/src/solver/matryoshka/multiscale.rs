//! Multi-scale causal windowing (`4,096`-frame crest-stratified transient tiles paired with
//! `32,768+`-frame causal macro windows, zero `85 ms` multi-stem truncation) and deterministic
//! `0-ULP` stratified minibatch scheduling across stationary stems and `MODE_A_SWEEP` trajectories
//! (`ADR-0030`, `REQ-1.6`, `REQ-1.9`, `ref[train.pipeline.backbone-trajectory-opt]`,
//! `ref[train.pipeline.control-projection-fit]`).

use core::ops::Range;
use std::sync::Mutex;

use dnam_vm::bin::ControlClampDescriptorWire;
use dnam_vm::control::bus::dispatch::control_stride_for_rate;
use dnam_vm::control::gra::GRA_MAX_XI;

use crate::error::TrainError;
use crate::perceptual::loss::{
    UattLossConfig, UattLossEvaluator, UattLossWeights, build_dry_guide_signal,
};
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::gra::{
    GraControlStem, compute_audio_only_stem_uatt_weights, fill_xi_from_controls_f64,
};

/// Canonical fast transient-tile horizon (`4,096` host frames = `~85.33 ms` at `48 kHz`).
pub const DEFAULT_TRANSIENT_TILE_FRAMES: usize = 4_096;

/// Minimum causal macro-window horizon (`32,768` host frames = `~682.67 ms` at `48 kHz`),
/// preserving `105 ms` B+ sag, `350 ms+` delay/FDN tails, and slow dynamic release knees.
pub const DEFAULT_MIN_MACRO_WINDOW_FRAMES: usize = 32_768;

/// Default causal macro-window ceiling (`131,072` host frames = `~2,730.67 ms` at `48 kHz`),
/// preserving full `0.5 Hz` (`2,000 ms`) LFO cycles and `500..2,000 ms` optical compressor release.
pub const DEFAULT_MAX_MACRO_WINDOW_FRAMES: usize = 131_072;

/// Default deterministic multi-stem minibatch size per outer `AdamW` step (`P >= 1`).
pub const DEFAULT_MINIBATCH_STEMS: usize = 8;

const _: () = assert!(DEFAULT_TRANSIENT_TILE_FRAMES == 4_096);
const _: () = assert!(DEFAULT_MIN_MACRO_WINDOW_FRAMES >= 32_768);
const _: () = assert!(DEFAULT_MAX_MACRO_WINDOW_FRAMES >= 4 * DEFAULT_MIN_MACRO_WINDOW_FRAMES);
const _: () = assert!(DEFAULT_MINIBATCH_STEMS >= 2);

/// Multi-scale time-horizon and deterministic minibatch configuration for `P >= 1` bi-level
/// optimization (`0` `85 ms` truncation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiScaleWindowConfig {
    /// High-crest transient tile length in host frames (`4,096` default).
    pub transient_tile_frames: usize,
    /// Minimum causal macro-window floor in host frames (`32,768` default).
    pub min_macro_window_frames: usize,
    /// Maximum causal macro-window cap in host frames (`131,072` default, `> 2.7 s` at `48 kHz`).
    pub max_macro_window_frames: usize,
    /// Number of stems sampled per minibatch step (`8` default, always anchoring `StarCenter`).
    pub minibatch_stems: usize,
    /// Run a causal macro-window step every `macro_step_period` iterations (`2` default; `1` = every step).
    pub macro_step_period: usize,
}

impl Default for MultiScaleWindowConfig {
    fn default() -> Self {
        Self {
            transient_tile_frames: DEFAULT_TRANSIENT_TILE_FRAMES,
            min_macro_window_frames: DEFAULT_MIN_MACRO_WINDOW_FRAMES,
            max_macro_window_frames: DEFAULT_MAX_MACRO_WINDOW_FRAMES,
            minibatch_stems: DEFAULT_MINIBATCH_STEMS,
            macro_step_period: 2,
        }
    }
}

impl MultiScaleWindowConfig {
    /// Resolves the causal macro-window length `0..macro_len` for a stem of length `full_len`
    /// without ever truncating long captures down to `4,096` samples.
    #[inline]
    #[must_use]
    pub fn resolve_macro_len(&self, full_len: usize) -> usize {
        let cap = self
            .max_macro_window_frames
            .max(self.min_macro_window_frames)
            .max(self.transient_tile_frames)
            .max(256);
        full_len.min(cap)
    }

    /// Returns `true` when outer step `step` (out of `total_steps`, with `in_ste_phase`) evaluates
    /// on the `>= 32,768`-frame causal macro window rather than the `4,096`-frame transient tile.
    #[inline]
    #[must_use]
    pub const fn is_macro_step(&self, step: usize, total_steps: usize, in_ste_phase: bool) -> bool {
        if in_ste_phase || step == 0 || step + 1 >= total_steps {
            return true;
        }
        let p = if self.macro_step_period == 0 {
            1
        } else {
            self.macro_step_period
        };
        step.is_multiple_of(p)
    }
}

/// Deterministically selects the highest-transient-salience (`peak * rms`) window of length
/// `tile_frames` inside `dry_guide[0..total_len]`, aligned to the `3 kHz` control tick stride so
/// `MODE_A_SWEEP` tick slicing aligns to `0-ULP` with frame `tile_start`.
#[must_use]
pub fn select_crest_stratified_transient_range(
    dry_guide: &[f64],
    tile_frames: usize,
    sample_rate_hz: f64,
) -> Range<usize> {
    let n = dry_guide.len();
    let win = tile_frames.max(256).min(n);
    if win >= n {
        return 0..n;
    }
    let ctrl_stride = (control_stride_for_rate(sample_rate_hz as f32) as usize).max(4);
    let hop = ((win / 2) / ctrl_stride).max(1) * ctrl_stride;

    let mut best_start = 0_usize;
    let mut best_score = -1.0_f64;
    let mut start = 0_usize;
    loop {
        let end = (start + win).min(n);
        let eff_start = end.saturating_sub(win) / ctrl_stride * ctrl_stride;
        let eff_end = (eff_start + win).min(n);
        let slice = &dry_guide[eff_start..eff_end];
        if !slice.is_empty() {
            let mut sum_sq = 0.0_f64;
            let mut peak = 0.0_f64;
            for &x in slice {
                let ax = x.abs();
                sum_sq += x * x;
                if ax > peak {
                    peak = ax;
                }
            }
            let rms = (sum_sq / (slice.len() as f64)).sqrt();
            let score = peak * rms;
            if score > best_score {
                best_score = score;
                best_start = eff_start;
            }
        }
        if end >= n {
            break;
        }
        start = start.saturating_add(hop);
    }
    best_start..(best_start + win).min(n)
}

/// Precomputed dual-horizon (`4,096`-frame transient tile + `32,768+`-frame causal macro window)
/// views, `3 kHz` `xi` trajectories, audio-only divergence weights, and `UattLossEvaluator` caches
/// for one training stem.
pub(super) struct PreparedMultiScaleStem {
    pub(super) stem_idx: usize,
    pub(super) is_star_center: bool,
    pub(super) is_sweep: bool,
    pub(super) stem_weight: f64,
    pub(super) xi: [f64; GRA_MAX_XI],
    pub(super) macro_range: Range<usize>,
    pub(super) transient_range: Range<usize>,
    pub(super) sweep_macro_ticks: Option<Vec<[f64; GRA_MAX_XI]>>,
    pub(super) sweep_transient_ticks: Option<Vec<[f64; GRA_MAX_XI]>>,
    pub(super) uatt_weights: UattLossWeights,
    pub(super) macro_uatt: Mutex<UattLossEvaluator>,
    pub(super) transient_uatt: Mutex<UattLossEvaluator>,
}

impl PreparedMultiScaleStem {
    #[inline]
    pub(super) fn range_for(&self, use_macro: bool) -> Range<usize> {
        if use_macro {
            self.macro_range.clone()
        } else {
            self.transient_range.clone()
        }
    }

    #[inline]
    pub(super) fn sweep_ticks_for(&self, use_macro: bool) -> Option<&[[f64; GRA_MAX_XI]]> {
        if use_macro {
            self.sweep_macro_ticks.as_deref()
        } else {
            self.sweep_transient_ticks.as_deref()
        }
    }

    #[inline]
    pub(super) fn lock_uatt(
        &self,
        use_macro: bool,
    ) -> std::sync::MutexGuard<'_, UattLossEvaluator> {
        let m = if use_macro {
            &self.macro_uatt
        } else {
            &self.transient_uatt
        };
        m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Prebuilds deterministic multi-scale stem contexts across all active stems (`stem_weight > 0`
/// or `is_star_center`), preserving full `32,768+`-frame macro windows (`0` `85 ms` truncation).
pub(super) fn prepare_multiscale_stems(
    stems: &[GraControlStem<'_>],
    controls: &[ControlClampDescriptorWire],
    sample_rate_hz: f64,
    warmup_frames: usize,
    is_stereo: bool,
    win_cfg: &MultiScaleWindowConfig,
    parallel: ParallelRunnerConfig,
) -> Result<Vec<PreparedMultiScaleStem>, TrainError> {
    let star_ref = stems.iter().find(|s| s.is_star_center);
    let active_indices: Vec<usize> = stems
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_star_center || s.stem_weight > 0.0)
        .map(|(i, _)| i)
        .collect();
    let ctrl_stride = (control_stride_for_rate(sample_rate_hz as f32) as usize).max(4);

    deterministic_map_ordered(active_indices.len(), parallel, |local_k| {
        let stem_idx = active_indices[local_k];
        let s = &stems[stem_idx];
        let full_len = s
            .dry_l
            .len()
            .min(s.dry_r.len())
            .min(s.target_l.len())
            .min(s.target_r.len());
        if full_len < 256 {
            return Err(TrainError::InvalidDimensions {
                context: "prepare_multiscale_stems: min stem frames",
                expected: 256,
                actual: full_len,
            });
        }
        let macro_len = win_cfg.resolve_macro_len(full_len);
        let macro_range = 0..macro_len;
        let single_in = s.dry_l[..macro_len] == s.dry_r[..macro_len];
        let dry_guide_macro =
            build_dry_guide_signal(&s.dry_l[..macro_len], &s.dry_r[..macro_len], single_in);
        let transient_range = select_crest_stratified_transient_range(
            &dry_guide_macro,
            win_cfg.transient_tile_frames,
            sample_rate_hz,
        );

        let (xi, _) = if s.is_star_center {
            ([0.0; GRA_MAX_XI], 0)
        } else {
            fill_xi_from_controls_f64(controls, s.phys_controls)
        };

        let (sweep_macro_ticks, sweep_transient_ticks) = if s.is_sweep
            && let Some(ticks) = s.sweep_phys_ticks
        {
            let all_xi: Vec<[f64; GRA_MAX_XI]> = ticks
                .iter()
                .map(|u_t| fill_xi_from_controls_f64(controls, u_t).0)
                .collect();
            let macro_n_ticks = macro_len.div_ceil(ctrl_stride).max(1).min(all_xi.len());
            let m_ticks = all_xi[..macro_n_ticks].to_vec();

            let t_tick_start =
                (transient_range.start / ctrl_stride).min(all_xi.len().saturating_sub(1));
            let t_tick_cnt = transient_range.len().div_ceil(ctrl_stride).max(1);
            let t_tick_end = (t_tick_start + t_tick_cnt).min(all_xi.len());
            let t_ticks = all_xi[t_tick_start..t_tick_end].to_vec();
            (Some(m_ticks), Some(t_ticks))
        } else {
            (None, None)
        };

        let uatt_weights = if s.is_star_center {
            UattLossWeights::default()
        } else if let Some(sr_stem) = star_ref {
            let cmp_n = macro_len
                .min(sr_stem.target_l.len())
                .min(sr_stem.target_r.len());
            compute_audio_only_stem_uatt_weights(
                &sr_stem.target_l[..cmp_n],
                &sr_stem.target_r[..cmp_n],
                &s.target_l[..cmp_n],
                &s.target_r[..cmp_n],
                sample_rate_hz,
                is_stereo,
            )
        } else {
            UattLossWeights::default()
        };

        let loss_cfg = UattLossConfig {
            sample_rate_hz,
            warmup: warmup_frames.min(macro_len / 4),
            is_stereo,
            ..UattLossConfig::default()
        };
        let macro_uatt = UattLossEvaluator::new(
            &dry_guide_macro,
            &s.target_l[macro_range.clone()],
            &s.target_r[macro_range.clone()],
            loss_cfg,
        )?;
        let tr_len = transient_range.len();
        let tr_loss_cfg = UattLossConfig {
            sample_rate_hz,
            warmup: warmup_frames.min(tr_len / 4),
            is_stereo,
            ..UattLossConfig::default()
        };
        let transient_uatt = UattLossEvaluator::new(
            &dry_guide_macro[transient_range.clone()],
            &s.target_l[transient_range.clone()],
            &s.target_r[transient_range.clone()],
            tr_loss_cfg,
        )?;

        Ok(PreparedMultiScaleStem {
            stem_idx,
            is_star_center: s.is_star_center,
            is_sweep: s.is_sweep && sweep_macro_ticks.is_some(),
            stem_weight: if s.is_star_center {
                s.stem_weight.max(1.0)
            } else {
                s.stem_weight
            },
            xi,
            macro_range,
            transient_range,
            sweep_macro_ticks,
            sweep_transient_ticks,
            uatt_weights,
            macro_uatt: Mutex::new(macro_uatt),
            transient_uatt: Mutex::new(transient_uatt),
        })
    })
}

/// Deterministically selects a stratified minibatch of indices into `prepared` for iteration `step`:
/// - Always includes `StarCenter` (when present) so `GRA(0) === 0` and base readouts stay anchored,
/// - Always includes at least one `MODE_A_SWEEP` trajectory stem (when present),
/// - Rotates deterministically across all remaining off-center stationary & sweep stems so 100% of
///   the dataset is sampled uniformly without full-batch `L-BFGS` line-search failures, and
/// - Emits indices in strictly ascending canonical order (`0-ULP` `1`-vs-`N`-thread parity).
#[must_use]
pub(super) fn select_deterministic_minibatch(
    prepared: &[PreparedMultiScaleStem],
    step: usize,
    minibatch_cap: usize,
) -> Vec<usize> {
    let total = prepared.len();
    let cap = minibatch_cap.max(2);
    if total <= cap {
        return (0..total).collect();
    }

    let mut chosen = Vec::with_capacity(cap);
    for (i, p) in prepared.iter().enumerate() {
        if p.is_star_center {
            chosen.push(i);
            break;
        }
    }

    let sweep_pool: Vec<usize> = prepared
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.is_star_center && p.is_sweep)
        .map(|(i, _)| i)
        .collect();
    if !sweep_pool.is_empty() && chosen.len() < cap {
        chosen.push(sweep_pool[step % sweep_pool.len()]);
    }

    let rest_pool: Vec<usize> = (0..total).filter(|i| !chosen.contains(i)).collect();
    if !rest_pool.is_empty() && chosen.len() < cap {
        let need = (cap - chosen.len()).min(rest_pool.len());
        let stride = 5_usize;
        let offset = (step.wrapping_mul(need)) % rest_pool.len();
        let mut cursor = offset;
        let mut guard = 0_usize;
        while chosen.len() < cap && guard < rest_pool.len() * 2 {
            let cand = rest_pool[cursor % rest_pool.len()];
            if !chosen.contains(&cand) {
                chosen.push(cand);
            }
            cursor = cursor.wrapping_add(stride);
            guard += 1;
        }
        if chosen.len() < cap {
            for &cand in &rest_pool {
                if !chosen.contains(&cand) {
                    chosen.push(cand);
                    if chosen.len() >= cap {
                        break;
                    }
                }
            }
        }
    }

    chosen.sort_unstable();
    chosen
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;

    fn make_range_desc(min: f32, max: f32, def: f32) -> ControlClampDescriptorWire {
        let (scale, offset) = compute_scale_offset_norm(min, max);
        let mut w = ControlClampDescriptorWire::new_zeroed();
        w.ctrl_kind = 0;
        w.lobatto_degree = 3;
        w.default_val = F32::new(def);
        w.safe_min_base = F32::new(min);
        w.safe_max_base = F32::new(max);
        w.scale_norm = F32::new(scale);
        w.offset_norm = F32::new(offset);
        w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
        w
    }

    #[test]
    fn test_multiscale_windows_preserve_long_32k_horizons_and_locate_late_transients() {
        let sr = 48_000.0;
        let n = 40_960_usize;
        // Quiet intro on `0..20_480`, high-crest burst at `24_576..28_672`.
        let dry: Vec<f64> = (0..n)
            .map(|i| {
                let env = if (24_576..28_672).contains(&i) {
                    0.90
                } else {
                    0.04
                };
                env * (TAU * 330.0 * (i as f64) / sr).sin()
            })
            .collect();
        let tr_range = select_crest_stratified_transient_range(&dry, 4_096, sr);
        assert_eq!(tr_range.len(), 4_096);
        assert!(
            tr_range.start >= 20_480 && tr_range.end <= 32_768,
            "transient selector must locate late high-crest burst instead of blind 0..4096 prefix: {tr_range:?}"
        );
        assert_eq!(tr_range.start % 16, 0, "aligned to 48 kHz 3 kHz stride");

        let controls = [make_range_desc(0.0, 1.0, 0.5)];
        let sweep_ticks: Vec<Vec<f64>> = (0..n / 16)
            .map(|k| vec![(k as f64) / ((n / 16) as f64)])
            .collect();
        let u0 = [0.5];
        let u1 = [0.1];
        let u2 = [0.9];
        let stems: Vec<GraControlStem<'_>> = (0..10)
            .map(|idx| GraControlStem {
                stem_id: "s",
                is_star_center: idx == 0,
                is_sweep: idx == 9,
                dry_l: &dry,
                dry_r: &dry,
                target_l: &dry,
                target_r: &dry,
                phys_controls: if idx == 0 {
                    &u0
                } else if idx % 2 == 0 {
                    &u1
                } else {
                    &u2
                },
                sweep_phys_ticks: (idx == 9).then_some(sweep_ticks.as_slice()),
                stem_weight: 1.0,
            })
            .collect();

        let cfg = MultiScaleWindowConfig {
            minibatch_stems: 4,
            ..MultiScaleWindowConfig::default()
        };
        let prep = prepare_multiscale_stems(
            &stems,
            &controls,
            sr,
            64,
            false,
            &cfg,
            ParallelRunnerConfig::with_threads(2),
        )
        .unwrap();
        assert_eq!(prep.len(), 10);
        // Zero 85 ms truncation: full 40,960-frame macro window is preserved!
        assert_eq!(prep[0].macro_range, 0..n);
        assert_eq!(prep[9].macro_range, 0..n);
        assert_eq!(prep[9].transient_range.len(), 4_096);

        let mut seen = [false; 10];
        for step in 0..8 {
            let mb = select_deterministic_minibatch(&prep, step, cfg.minibatch_stems);
            assert_eq!(mb.len(), 4);
            assert!(
                mb.windows(2).all(|w| w[0] < w[1]),
                "canonical ascending order"
            );
            assert!(mb.contains(&0), "StarCenter anchored in every minibatch");
            assert!(mb.contains(&9), "MODE_A_SWEEP included in every minibatch");
            for &i in &mb {
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&b| b), "all 10 stems visited across steps");
    }
}
