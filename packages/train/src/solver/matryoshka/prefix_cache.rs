//! Frozen lower-tier trajectory cache (`MatryoshkaPrefixCache`) across all enabled stems
//! (`M >= 1`) after locking tier `t - 1` (`ADR-0030`, `REQ-5.6`).
//!
//! Evaluates the exact compiled `DnamBinView` via `SonaVm::<DefaultMathBackend>` at every stem's
//! control pose `(switch_opts, u_norm)` in both `Live 2x` and `Master 4x` (using deterministic
//! `0-ULP` `deterministic_map_ordered` parallel execution), guaranteeing `0-ULP` parity with
//! `strip_dnam_bin_to_tier` runtime execution while providing:
//! - Per-stem frozen outputs `(y_hat_m^{(<t)})` for Multi-RHS upper-tier strip co-training,
//! - `1.5-Entmax` cross-stem residual salience (`0.30` `ReferencePivot` anchor floor + `0.70`
//!   residual excess) selecting `K_rep <= 4` diverse representative stems,
//! - Attended cross-stem ERB residual peaks driving topological upper-strip seeding, and
//! - Apples-to-apples full-coreset cross-stem `UattTierSummary` monotonicity gating.

use dnam_kernels::SONA_V5_MASTER_4X_PDC;
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use crate::error::TrainError;
use crate::perceptual::loss::build_dry_guide_signal;
use crate::perceptual::uatt::UattEvaluator;
use crate::runner::parallel::{ParallelRunnerConfig, deterministic_map_ordered};
use crate::solver::afars::attention::compute_cross_stem_residual_salience;
use crate::solver::afars::stem::{AfarsControlMeta, AfarsControlStem};
use crate::solver::afars::tier_boost::accept::StemModeScores;
use crate::solver::booster::find_top_erb_residual_peaks;
use crate::solver::eval::CORE_PDC_LIVE_2X;
use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};
use crate::solver::varpro::{MAX_MULTI_RHS_AUX_STEMS, MultiRhsAuxStem};

/// Stereo `f64` trajectory buffer pair `(left, right)`.
pub(crate) type StereoF64Pair = (Vec<f64>, Vec<f64>);

/// Evaluated `Live 2x` output pair bundled with `Live 2x` / `Master 4x` stem scores.
pub(crate) type StemLiveMasterEval = (Vec<f64>, Vec<f64>, StemModeScores);

/// Representative auxiliary stems paired with their frozen lower-tier trajectory outputs.
pub(crate) type MultiRhsRepSelection = (Vec<MultiRhsAuxStem>, Vec<Option<StereoF64Pair>>);

/// Runtime parameters for building a [`MatryoshkaPrefixCache`].
pub(crate) struct PrefixCacheBuildSpec {
    pub sample_rate_hz: f64,
    pub oversample_factor: u16,
    pub warmup_frames: usize,
    pub is_stereo: bool,
    pub max_eval_frames: usize,
    pub star_max_eval_frames: usize,
    pub parallel: ParallelRunnerConfig,
}

/// Control pose and mode parameters for evaluating a compiled `.dnam-bin` view.
pub(crate) struct VmPoseEvalSpec<'a> {
    pub tier: Tier,
    pub sample_rate_hz: f64,
    pub master_mode: bool,
    pub meta: &'a AfarsControlMeta,
    pub switch_opts: &'a [u8; 16],
    pub u_norm: &'a [f32; 16],
}

/// Shared runtime evaluation parameters across stems in one cache build/refresh pass.
struct StemBatchEvalSpec<'a> {
    bin: &'a [u8],
    tier: Tier,
    sample_rate_hz: f64,
    is_stereo: bool,
    meta: &'a AfarsControlMeta,
}

/// One stationary enabled stem's prebuilt `UattEvaluator`, clipped dry/target buffers, and frozen
/// wire-evaluated lower-tier outputs & scores.
pub(crate) struct StemPrefixEntry {
    pub stem_index: u16,
    pub is_star: bool,
    pub switch_opts: [u8; 16],
    pub u_norm: [f32; 16],
    pub dry_l: Vec<f64>,
    pub dry_r: Vec<f64>,
    pub target_l: Vec<f64>,
    pub target_r: Vec<f64>,
    pub warmup: usize,
    pub live_eval: UattEvaluator,
    pub eval_master: bool,
    pub live_out_l: Vec<f64>,
    pub live_out_r: Vec<f64>,
    pub scores: StemModeScores,
}

/// Frozen lower-tier trajectory cache spanning `ReferencePivot` and all enabled stationary stems.
pub(crate) struct MatryoshkaPrefixCache {
    pub locked_tier: Tier,
    pub entries: Vec<StemPrefixEntry>,
    pub star_entry_idx: usize,
}

fn signal_rms_db(l: &[f64], r: &[f64], is_stereo: bool) -> f64 {
    let n = l.len().min(r.len());
    if n == 0 {
        return -120.0;
    }
    let mut e = 0.0_f64;
    for i in 0..n {
        e += l[i] * l[i];
        if is_stereo {
            e += r[i] * r[i];
        }
    }
    let denom = if is_stereo {
        2.0 * (n as f64)
    } else {
        n as f64
    };
    let rms = (e / denom).sqrt();
    if rms > 1.0e-12 {
        20.0 * rms.log10()
    } else {
        -120.0
    }
}

/// Evaluates `view` at one fixed control pose `(switch_opts, u_norm)` in `Live 2x` or `Master 4x`,
/// aligning `Master 4x` (`PDC = 38`) against `Live 2x`-PDC training targets (`delta_pdc = 18`).
pub(crate) fn eval_vm_view_at_pose(
    view: &DnamBinView<'_>,
    spec: &VmPoseEvalSpec<'_>,
    dry_l: &[f64],
    dry_r: &[f64],
) -> Option<StereoF64Pair> {
    let mut vm = SonaVm::<DefaultMathBackend>::from_view_owned(
        view,
        spec.tier,
        spec.sample_rate_hz as f32,
        spec.master_mode,
    )
    .ok()?;
    let p = spec.meta.num_controls.min(16);
    if p > 0 {
        let mut pairs = [(0_usize, 0.0_f32); 16];
        for (c, slot) in pairs.iter_mut().enumerate().take(p) {
            let val = if spec.meta.is_switch(c) {
                f32::from(spec.switch_opts[c])
            } else if let Some(desc) = spec.meta.descriptors.get(c) {
                let scale = desc.scale_norm.get();
                let offset = desc.offset_norm.get();
                if scale.abs() > 1.0e-9 {
                    (spec.u_norm[c] - offset) / scale
                } else {
                    desc.default_val.get()
                }
            } else {
                spec.u_norm[c]
            };
            *slot = (c, val);
        }
        vm.set_controls_batch(&pairs[..p]).ok()?;
    }
    let pdc = vm.get_latency_samples();
    let n = dry_l.len().min(dry_r.len());
    let delta_pdc = if spec.master_mode && pdc >= CORE_PDC_LIVE_2X {
        pdc - CORE_PDC_LIVE_2X
    } else {
        0
    };
    let n_pad = n + delta_pdc;
    let mut in_l = Vec::with_capacity(n_pad);
    let mut in_r = Vec::with_capacity(n_pad);
    in_l.extend(dry_l[..n].iter().map(|&v| v as f32));
    in_r.extend(dry_r[..n].iter().map(|&v| v as f32));
    in_l.resize(n_pad, 0.0);
    in_r.resize(n_pad, 0.0);
    let mut out_l = vec![0.0_f32; n_pad];
    let mut out_r = vec![0.0_f32; n_pad];
    vm.process_block(&in_l, &in_r, &mut out_l, &mut out_r)
        .ok()?;
    let yl: Vec<f64> = out_l[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let yr: Vec<f64> = out_r[delta_pdc..delta_pdc + n]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    Some((yl, yr))
}

struct StemEvalTarget<'a> {
    switch_opts: &'a [u8; 16],
    u_norm: &'a [f32; 16],
    dl: &'a [f64],
    dr: &'a [f64],
    warmup: usize,
    live_eval: &'a UattEvaluator,
    eval_master: bool,
}

fn eval_live_and_master_for_stem(
    batch: &StemBatchEvalSpec<'_>,
    stem: &StemEvalTarget<'_>,
) -> Option<StemLiveMasterEval> {
    let view = DnamBinView::parse(batch.bin).ok()?;
    let (yl_live, yr_live) = eval_vm_view_at_pose(
        &view,
        &VmPoseEvalSpec {
            tier: batch.tier,
            sample_rate_hz: batch.sample_rate_hz,
            master_mode: false,
            meta: batch.meta,
            switch_opts: stem.switch_opts,
            u_norm: stem.u_norm,
        },
        stem.dl,
        stem.dr,
    )?;
    let live = stem
        .live_eval
        .evaluate(
            batch.tier,
            &yl_live[stem.warmup..],
            &yr_live[stem.warmup..],
            false,
        )
        .ok()?;
    let rms_db_live = signal_rms_db(
        &yl_live[stem.warmup..],
        &yr_live[stem.warmup..],
        batch.is_stereo,
    );
    let (master, rms_db_master) = if stem.eval_master {
        let (yl_m4, yr_m4) = eval_vm_view_at_pose(
            &view,
            &VmPoseEvalSpec {
                tier: batch.tier,
                sample_rate_hz: batch.sample_rate_hz,
                master_mode: true,
                meta: batch.meta,
                switch_opts: stem.switch_opts,
                u_norm: stem.u_norm,
            },
            stem.dl,
            stem.dr,
        )?;
        let m_sum = stem
            .live_eval
            .evaluate(
                batch.tier,
                &yl_m4[stem.warmup..],
                &yr_m4[stem.warmup..],
                false,
            )
            .ok()?;
        let m_rms = signal_rms_db(
            &yl_m4[stem.warmup..],
            &yr_m4[stem.warmup..],
            batch.is_stereo,
        );
        (Some(m_sum), Some(m_rms))
    } else {
        (None, None)
    };
    Some((
        yl_live,
        yr_live,
        StemModeScores {
            live,
            master,
            rms_db_live,
            rms_db_master,
        },
    ))
}

impl MatryoshkaPrefixCache {
    /// Builds a frozen wire-evaluated trajectory cache for `locked_tier` across `ReferencePivot`
    /// and all enabled stationary stems (`0-ULP` parallel via `deterministic_map_ordered`).
    pub(crate) fn build_for_tier(
        model: &SonaV5ModelF64,
        locked_tier: Tier,
        stems: &[AfarsControlStem<'_>],
        meta: &AfarsControlMeta,
        spec: &PrefixCacheBuildSpec,
    ) -> Result<Self, TrainError> {
        let use_master4x = spec.oversample_factor >= 2 && spec.sample_rate_hz <= 100_000.0;
        let active_positions: Vec<usize> = stems
            .iter()
            .enumerate()
            .filter(|(_, s)| s.enabled && !s.is_sweep && s.aligned_len() >= 256)
            .map(|(i, _)| i)
            .collect();
        let bin = encode_v5_model_to_dnam_bin(model, locked_tier)?;
        let batch = StemBatchEvalSpec {
            bin: &bin,
            tier: locked_tier,
            sample_rate_hz: spec.sample_rate_hz,
            is_stereo: spec.is_stereo,
            meta,
        };
        let built: Vec<Option<StemPrefixEntry>> =
            deterministic_map_ordered(active_positions.len(), spec.parallel, |idx| {
                let pos = active_positions[idx];
                let s = &stems[pos];
                let cap = if s.is_reference_pivot {
                    spec.star_max_eval_frames
                } else {
                    spec.max_eval_frames
                };
                let n = if cap > 0 {
                    s.aligned_len().min(cap)
                } else {
                    s.aligned_len()
                };
                let w = spec.warmup_frames.min(n / 4);
                if n <= w + 128 {
                    return Ok(None);
                }
                let dl = s.dry_l[..n].to_vec();
                let dr = if spec.is_stereo {
                    s.dry_r[..n].to_vec()
                } else {
                    dl.clone()
                };
                let tl = s.target_l[..n].to_vec();
                let tr = if spec.is_stereo {
                    s.target_r[..n].to_vec()
                } else {
                    tl.clone()
                };
                let guide = build_dry_guide_signal(&dl, &dr, !spec.is_stereo);
                let Ok(live_eval) = UattEvaluator::new(
                    &guide[w..],
                    &tl[w..],
                    &tr[w..],
                    spec.sample_rate_hz,
                    0.0,
                    spec.is_stereo,
                ) else {
                    return Ok(None);
                };
                let eval_master = use_master4x && n > SONA_V5_MASTER_4X_PDC + w + 256;
                let Some((yl_live, yr_live, scores)) = eval_live_and_master_for_stem(
                    &batch,
                    &StemEvalTarget {
                        switch_opts: &s.switch_opts,
                        u_norm: &s.u_norm,
                        dl: &dl,
                        dr: &dr,
                        warmup: w,
                        live_eval: &live_eval,
                        eval_master,
                    },
                ) else {
                    return Ok(None);
                };
                Ok(Some(StemPrefixEntry {
                    stem_index: s.stem_index,
                    is_star: s.is_reference_pivot,
                    switch_opts: s.switch_opts,
                    u_norm: s.u_norm,
                    dry_l: dl,
                    dry_r: dr,
                    target_l: tl,
                    target_r: tr,
                    warmup: w,
                    live_eval,
                    eval_master,
                    live_out_l: yl_live,
                    live_out_r: yr_live,
                    scores,
                }))
            })?;
        let entries: Vec<StemPrefixEntry> = built.into_iter().flatten().collect();
        let star_entry_idx = entries.iter().position(|e| e.is_star).unwrap_or(0);
        Ok(Self {
            locked_tier,
            entries,
            star_entry_idx,
        })
    }

    /// Refreshes frozen trajectories & scores in place after locking `new_tier`.
    pub(crate) fn refresh_for_locked_tier(
        &mut self,
        model: &SonaV5ModelF64,
        new_tier: Tier,
        meta: &AfarsControlMeta,
        sample_rate_hz: f64,
        is_stereo: bool,
        parallel: ParallelRunnerConfig,
    ) -> Result<(), TrainError> {
        let bin = encode_v5_model_to_dnam_bin(model, new_tier)?;
        let batch = StemBatchEvalSpec {
            bin: &bin,
            tier: new_tier,
            sample_rate_hz,
            is_stereo,
            meta,
        };
        let updated: Vec<Option<StemLiveMasterEval>> =
            deterministic_map_ordered(self.entries.len(), parallel, |idx| {
                let e = &self.entries[idx];
                Ok(eval_live_and_master_for_stem(
                    &batch,
                    &StemEvalTarget {
                        switch_opts: &e.switch_opts,
                        u_norm: &e.u_norm,
                        dl: &e.dry_l,
                        dr: &e.dry_r,
                        warmup: e.warmup,
                        live_eval: &e.live_eval,
                        eval_master: e.eval_master,
                    },
                ))
            })?;
        for (entry, upd) in self.entries.iter_mut().zip(updated) {
            if let Some((yl, yr, sc)) = upd {
                entry.live_out_l = yl;
                entry.live_out_r = yr;
                entry.scores = sc;
            }
        }
        self.locked_tier = new_tier;
        Ok(())
    }

    /// Evaluates a candidate `model` at `tier` across all cached stems in `0-ULP` parallel order.
    pub(crate) fn eval_candidate_scores(
        &self,
        model: &SonaV5ModelF64,
        tier: Tier,
        meta: &AfarsControlMeta,
        sample_rate_hz: f64,
        is_stereo: bool,
        parallel: ParallelRunnerConfig,
    ) -> Option<Vec<StemModeScores>> {
        let bin = encode_v5_model_to_dnam_bin(model, tier).ok()?;
        let batch = StemBatchEvalSpec {
            bin: &bin,
            tier,
            sample_rate_hz,
            is_stereo,
            meta,
        };
        let res: Vec<Option<StemModeScores>> =
            deterministic_map_ordered(self.entries.len(), parallel, |idx| {
                let e = &self.entries[idx];
                Ok(eval_live_and_master_for_stem(
                    &batch,
                    &StemEvalTarget {
                        switch_opts: &e.switch_opts,
                        u_norm: &e.u_norm,
                        dl: &e.dry_l,
                        dr: &e.dry_r,
                        warmup: e.warmup,
                        live_eval: &e.live_eval,
                        eval_master: e.eval_master,
                    },
                )
                .map(|(_, _, sc)| sc))
            })
            .ok()?;
        res.into_iter().collect()
    }

    #[must_use]
    pub(crate) fn current_scores(&self) -> Vec<StemModeScores> {
        self.entries.iter().map(|e| e.scores.clone()).collect()
    }

    /// Computes permutation-invariant `1.5-Entmax` cross-stem residual salience (`0.30`
    /// `ReferencePivot` anchor floor + `0.70` residual excess).
    #[must_use]
    pub(crate) fn compute_entmax_stem_salience(&self, is_stereo: bool) -> Vec<(u16, f64)> {
        let excess_scores: Vec<f64> = self
            .entries
            .iter()
            .map(|e| {
                e.scores
                    .master
                    .as_ref()
                    .unwrap_or(&e.scores.live)
                    .composite_score(is_stereo, false)
            })
            .collect();
        let pivot_opt = self.entries.iter().position(|e| e.is_star);
        let weights = compute_cross_stem_residual_salience(&excess_scores, pivot_opt, 0.25);
        self.entries
            .iter()
            .zip(weights)
            .map(|(e, w)| (e.stem_index, w))
            .collect()
    }

    /// Selects up to `MAX_MULTI_RHS_AUX_STEMS` (`3`, so `K_rep <= 4` including `ReferencePivot`)
    /// highest-salience off-pivot stems sharing at least `fit_len` frames, returning both their
    /// targets and their exact frozen lower-tier outputs `y_hat_m^{(<t)}`.
    #[must_use]
    pub(crate) fn select_multi_rhs_reps(
        &self,
        fit_len: usize,
        is_stereo: bool,
    ) -> MultiRhsRepSelection {
        let salience = self.compute_entmax_stem_salience(is_stereo);
        let mut ranked: Vec<(usize, u16, f64)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.is_star && e.target_l.len() >= fit_len && e.live_out_l.len() >= fit_len
            })
            .map(|(i, e)| {
                let w = salience
                    .iter()
                    .find(|&&(id, _)| id == e.stem_index)
                    .map_or(0.0, |&(_, w)| w);
                (i, e.stem_index, w)
            })
            .collect();
        ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.1.cmp(&b.1)));
        ranked.truncate(MAX_MULTI_RHS_AUX_STEMS);

        let mut aux_stems = Vec::with_capacity(ranked.len());
        let mut locked_lower = Vec::with_capacity(ranked.len());
        for (idx, _, _) in ranked {
            let e = &self.entries[idx];
            aux_stems.push(MultiRhsAuxStem {
                target_l: e.target_l[..fit_len].to_vec(),
                target_r: e.target_r[..fit_len].to_vec(),
            });
            locked_lower.push(Some((
                e.live_out_l[..fit_len].to_vec(),
                e.live_out_r[..fit_len].to_vec(),
            )));
        }
        (aux_stems, locked_lower)
    }

    /// Computes `1.5-Entmax` salience-weighted residual ERB peaks across all cached stems so
    /// upper-tier topological strip candidates target real multi-stem residuals.
    #[must_use]
    pub(crate) fn attended_residual_peaks(
        &self,
        fit_len: usize,
        warmup: usize,
        sample_rate_hz: f64,
        is_stereo: bool,
    ) -> [f64; 4] {
        let salience = self.compute_entmax_stem_salience(is_stereo);
        let mut mix_l = vec![0.0_f64; fit_len];
        let mut mix_r = vec![0.0_f64; fit_len];
        for e in &self.entries {
            let w = salience
                .iter()
                .find(|&&(id, _)| id == e.stem_index)
                .map_or(0.0, |&(_, w)| w);
            if w <= 1.0e-9 {
                continue;
            }
            let sw = w.sqrt();
            let n = fit_len.min(e.target_l.len()).min(e.live_out_l.len());
            for i in 0..n {
                mix_l[i] += sw * (e.target_l[i] - e.live_out_l[i]);
                mix_r[i] += sw * (e.target_r[i] - e.live_out_r[i]);
            }
        }
        find_top_erb_residual_peaks(&mix_l, &mix_r, sample_rate_hz, warmup)
    }
}
