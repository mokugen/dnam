//! Stratified 4-regime warm-carry multiple-shooting window planner, single-pass
//! [`SonaV5CarryState`] latching, and macro-horizon polish trigger classification (`ADR-0030`,
//! `REQ-4.3`, `ref[train.pipeline.control-projection-fit]`).

use dnam_vm::bin::{AfarsTargetKind, StripLParam};

use crate::error::TrainError;
use crate::solver::eval::{
    SonaV5CarryState, SonaV5EvalConfig, eval_v5_model_forward_carrying_state,
};
use crate::solver::model::SonaV5ModelF64;

/// Number of stratified excitation regimes in a multiple-shooting composite (`R1..R4`).
pub const MULTIPLE_SHOOTING_NUM_SHOTS: usize = 4;

/// Settled `Regime 1` (broadband odd-random multisine) shot length in host frames (`85.3 ms` at `48 kHz`).
pub const SHOT_LEN_R1: usize = 4_096;

/// `Regime 2` (hot `-12 -> -1.5 dBFS` step & silent decay gap) shot length in host frames (`128 ms` at `48 kHz`).
pub const SHOT_LEN_R2: usize = 6_144;

/// `Regime 3` (log chirp / intermodulation) shot length in host frames (`64 ms` at `48 kHz`).
pub const SHOT_LEN_R3: usize = 3_072;

/// `Regime 4` (stereo / topology contrast) shot length in host frames (`64 ms` at `48 kHz`).
pub const SHOT_LEN_R4: usize = 3_072;

/// Total host frames across all `4` stratified warm-carried shooting windows (`16,384` frames).
pub const MULTIPLE_SHOOTING_TOTAL_FRAMES: usize =
    SHOT_LEN_R1 + SHOT_LEN_R2 + SHOT_LEN_R3 + SHOT_LEN_R4;

/// Minimum contiguous frame span for macro-horizon polish (`682.7 ms` at `48 kHz`).
pub const MACRO_POLISH_MIN_FRAMES: usize = 32_768;

/// Maximum contiguous frame span for macro-horizon polish (`1,024 ms` at `48 kHz`).
pub const MACRO_POLISH_MAX_FRAMES: usize = 49_152;

/// Number of `Subspace-LM` trust-region polish iterations on the contiguous macro-horizon window.
pub const MACRO_POLISH_STEPS: usize = 4;

/// Canonical `2.5 s` (`120,000`-frame) coreset regime boundaries used as proportional fallback.
const FALLBACK_CORESET_OFFSETS: [usize; 5] = [0, 32_768, 73_568, 99_968, 120_000];
const R2_SCAN_STRIDE: usize = 256;
const R2_HOT_PREFIX_FRAMES: usize = 2_560;
const MACRO_R1_LEAD_IN_FRAMES: usize = 8_192;

const _: () = assert!(MULTIPLE_SHOOTING_NUM_SHOTS == 4);
const _: () = assert!(MULTIPLE_SHOOTING_TOTAL_FRAMES == 16_384);
const _: () = assert!(R2_HOT_PREFIX_FRAMES < SHOT_LEN_R2);
const _: () = assert!(
    MACRO_POLISH_MIN_FRAMES == 32_768
        && MACRO_POLISH_MAX_FRAMES == 49_152
        && MACRO_POLISH_STEPS == 4
);

/// One contiguous host-frame window `[start, start + len)` inside a full-length capture stem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShootingWindow {
    /// Regime tag (`0 = R1`, `1 = R2`, `2 = R3`, `3 = R4`, `4 = MacroHorizon`).
    pub regime_index: u8,
    /// Starting host frame offset inside the full stem (`0..n_full`).
    pub start: usize,
    /// Contiguous window length in host frames.
    pub len: usize,
}

impl ShootingWindow {
    /// Exclusive end frame index `start + len`.
    #[inline]
    #[must_use]
    pub const fn end(self) -> usize {
        self.start + self.len
    }
}

/// Stratified 4-regime warm-carried multiple-shooting plan and optional contiguous macro-horizon
/// polish window for one stationary capture stem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultipleShootingPlan {
    /// Four strictly ascending, disjoint regime windows summing to [`MULTIPLE_SHOOTING_TOTAL_FRAMES`].
    pub shots: [ShootingWindow; MULTIPLE_SHOOTING_NUM_SHOTS],
    /// Sum of `shots[*].len` (`== 16,384`).
    pub total_frames: usize,
    /// Optional contiguous `>= 32,768`-frame macro-horizon window spanning `R1 -> R2` transitions.
    pub macro_window: Option<ShootingWindow>,
}

fn resolve_regime_boundaries(n_full: usize, offsets: Option<[u32; 5]>) -> [usize; 5] {
    if let Some(o) = offsets {
        let b = o.map(|v| v as usize);
        if b[0] == 0 && b[1] > 0 && b[1] < b[2] && b[2] < b[3] && b[3] < b[4] {
            if b[4] == n_full {
                return b;
            }
            let denom = b[4] as u64;
            let s1 = (((b[1] as u64) * (n_full as u64)) / denom) as usize;
            let s2 = (((b[2] as u64) * (n_full as u64)) / denom) as usize;
            let s3 = (((b[3] as u64) * (n_full as u64)) / denom) as usize;
            if s1 > 0 && s1 < s2 && s2 < s3 && s3 < n_full {
                return [0, s1, s2, s3, n_full];
            }
        }
    }
    let denom = FALLBACK_CORESET_OFFSETS[4] as u64;
    let b1 = (((FALLBACK_CORESET_OFFSETS[1] as u64) * (n_full as u64)) / denom) as usize;
    let b2 = (((FALLBACK_CORESET_OFFSETS[2] as u64) * (n_full as u64)) / denom) as usize;
    let b3 = (((FALLBACK_CORESET_OFFSETS[3] as u64) * (n_full as u64)) / denom) as usize;
    [0, b1, b2, b3, n_full]
}

fn slice_rms_stereo(dry_l: &[f64], dry_r: &[f64], start: usize, end: usize) -> f64 {
    let n = end
        .saturating_sub(start)
        .min(dry_l.len().saturating_sub(start));
    if n == 0 {
        return 0.0;
    }
    let r_ok = dry_r.len() >= start + n;
    let mut acc = 0.0_f64;
    for i in start..(start + n) {
        let l = dry_l[i];
        let e = if r_ok {
            let r = dry_r[i];
            0.5 * (l * l + r * r)
        } else {
            l * l
        };
        acc += e;
    }
    (acc / (n as f64)).sqrt()
}

/// Locates the `6,144`-frame `Regime 2` shot start that maximizes hot `-1.5 dBFS` burst energy
/// paired with a sharp trailing decay gap or amplitude step transition.
fn pick_r2_hot_step_and_gap_start(
    dry_l: &[f64],
    dry_r: &[f64],
    r2_lo: usize,
    r2_hi: usize,
) -> usize {
    let max_start = r2_hi.saturating_sub(SHOT_LEN_R2);
    if max_start <= r2_lo {
        return r2_lo;
    }
    let mut best_start = r2_lo + (max_start - r2_lo) / 2;
    let mut best_score = -1.0_f64;
    let mut s = r2_lo;
    while s <= max_start {
        let mid = s + R2_HOT_PREFIX_FRAMES;
        let end = s + SHOT_LEN_R2;
        let e_front = slice_rms_stereo(dry_l, dry_r, s, mid);
        let e_back = slice_rms_stereo(dry_l, dry_r, mid, end);
        let e_max = e_front.max(e_back);
        if e_max > 1.0e-7 {
            let gap_bonus = if e_front > 1.0e-6 && e_back < 0.25 * e_front {
                2.0 + (1.0 - e_back / e_front)
            } else {
                1.0
            };
            let step_bonus = 1.0 + ((e_back - e_front).abs() / e_max);
            let score = e_max * gap_bonus * step_bonus;
            if score > best_score + 1.0e-12 {
                best_score = score;
                best_start = s;
            }
        }
        s += R2_SCAN_STRIDE;
    }
    // Check exact right edge `max_start` when not aligned to `R2_SCAN_STRIDE`.
    if max_start > r2_lo && !(max_start - r2_lo).is_multiple_of(R2_SCAN_STRIDE) {
        let mid = max_start + R2_HOT_PREFIX_FRAMES;
        let end = max_start + SHOT_LEN_R2;
        let e_front = slice_rms_stereo(dry_l, dry_r, max_start, mid);
        let e_back = slice_rms_stereo(dry_l, dry_r, mid, end);
        let e_max = e_front.max(e_back);
        if e_max > 1.0e-7 {
            let gap_bonus = if e_front > 1.0e-6 && e_back < 0.25 * e_front {
                2.0 + (1.0 - e_back / e_front)
            } else {
                1.0
            };
            let step_bonus = 1.0 + ((e_back - e_front).abs() / e_max);
            let score = e_max * gap_bonus * step_bonus;
            if score > best_score + 1.0e-12 {
                best_start = max_start;
            }
        }
    }
    best_start
}

/// Builds a deterministic stratified 4-regime multiple-shooting plan summing to exactly `16,384`
/// host frames (`4,096` `R1` + `6,144` `R2` + `3,072` `R3` + `3,072` `R4`), plus an optional
/// `>= 32,768`-frame contiguous macro-horizon polish window when `n_full >= 32,768`.
///
/// Returns `None` when `n_full < 16,384` (single-window optimization already covers the entire clip).
#[must_use]
pub fn build_four_regime_shooting_plan(
    dry_l: &[f64],
    dry_r: &[f64],
    n_full: usize,
    coreset_regime_offsets: Option<[u32; 5]>,
) -> Option<MultipleShootingPlan> {
    if n_full < MULTIPLE_SHOOTING_TOTAL_FRAMES {
        return None;
    }
    let b = resolve_regime_boundaries(n_full, coreset_regime_offsets);
    let lens = [SHOT_LEN_R1, SHOT_LEN_R2, SHOT_LEN_R3, SHOT_LEN_R4];

    // Nominal per-regime placements before strict disjointness clamping.
    let s0_nom = b[1].saturating_sub(SHOT_LEN_R1);
    let r2_lo = b[1].max(SHOT_LEN_R1);
    let r2_hi = b[2].min(n_full.saturating_sub(SHOT_LEN_R3 + SHOT_LEN_R4));
    let s1_nom = pick_r2_hot_step_and_gap_start(dry_l, dry_r, r2_lo, r2_hi);
    let r3_span = b[3].saturating_sub(b[2]);
    let s2_nom = b[2] + r3_span.saturating_sub(SHOT_LEN_R3) / 2;
    let r4_span = b[4].saturating_sub(b[3]);
    let s3_nom = b[3] + r4_span.saturating_sub(SHOT_LEN_R4) / 2;

    let mut starts = [s0_nom, s1_nom, s2_nom, s3_nom];

    // Backward pass ensures room for every trailing shot inside `0..n_full`.
    let mut upper = n_full;
    for k in (0..MULTIPLE_SHOOTING_NUM_SHOTS).rev() {
        let max_s = upper.saturating_sub(lens[k]);
        starts[k] = starts[k].min(max_s);
        upper = starts[k];
    }
    // Forward pass enforces strict non-overlap `shots[k - 1].end() <= shots[k].start`.
    let mut lower = 0_usize;
    for k in 0..MULTIPLE_SHOOTING_NUM_SHOTS {
        starts[k] = starts[k].max(lower);
        lower = starts[k] + lens[k];
    }

    let shots = core::array::from_fn(|k| ShootingWindow {
        regime_index: k as u8,
        start: starts[k],
        len: lens[k],
    });

    let macro_window = if n_full >= MACRO_POLISH_MIN_FRAMES {
        let macro_len = n_full.min(MACRO_POLISH_MAX_FRAMES);
        let max_start = n_full - macro_len;
        let ideal_start = b[1].saturating_sub(MACRO_R1_LEAD_IN_FRAMES);
        Some(ShootingWindow {
            regime_index: 4,
            start: ideal_start.min(max_start),
            len: macro_len,
        })
    } else {
        None
    };

    Some(MultipleShootingPlan {
        shots,
        total_frames: MULTIPLE_SHOOTING_TOTAL_FRAMES,
        macro_window,
    })
}

/// Returns `true` when any routed target belongs to `temporal`, `dynamic`, or `carrier_lfo`
/// classes requiring the contiguous `>= 32,768`-frame macro-horizon polish pass.
#[must_use]
pub fn requires_macro_horizon_polish(target_kinds: &[AfarsTargetKind]) -> bool {
    target_kinds.iter().any(|kind| {
        matches!(
            kind,
            AfarsTargetKind::OpTQuad { .. }
                | AfarsTargetKind::ReflTap { .. }
                | AfarsTargetKind::ReflBankGain { .. }
                | AfarsTargetKind::GlobalReflGainMod
                | AfarsTargetKind::StripD { .. }
                | AfarsTargetKind::D0SenseVcaLogBias
                | AfarsTargetKind::DynGateCh { .. }
                | AfarsTargetKind::StripL {
                    param: StripLParam::EnvWG | StripLParam::PWG | StripLParam::EnvWK,
                    ..
                }
                | AfarsTargetKind::PooledPPhasorRateOct
                | AfarsTargetKind::LfoRateDelta { .. }
                | AfarsTargetKind::LfoSkewDelta { .. }
        )
    })
}

/// Latches exact warm-carried states `[SonaV5CarryState; 4]` at the start of each shooting window
/// using a single linear forward pass over `0 .. shots[3].start` (zero prefix recomputation and
/// `0-ULP` parity against monolithic `0 .. shots[k].end()` rollouts).
pub fn latch_multiple_shooting_carries(
    model: &SonaV5ModelF64,
    eval_cfg: &SonaV5EvalConfig,
    dry_l: &[f64],
    dry_r: &[f64],
    shots: &[ShootingWindow; MULTIPLE_SHOOTING_NUM_SHOTS],
) -> Result<[SonaV5CarryState; MULTIPLE_SHOOTING_NUM_SHOTS], TrainError> {
    let n_avail = dry_l.len().min(dry_r.len());
    let mut prev_pos = 0_usize;
    let mut carries: Vec<SonaV5CarryState> = Vec::with_capacity(MULTIPLE_SHOOTING_NUM_SHOTS);
    let mut cur_carry: Option<SonaV5CarryState> = None;

    for shot in shots {
        if shot.start > n_avail || shot.start < prev_pos {
            return Err(TrainError::InvalidDimensions {
                context: "afars.shooting.latch_window_start",
                expected: n_avail,
                actual: shot.start,
            });
        }
        let (_, next_carry) = eval_v5_model_forward_carrying_state(
            model,
            &dry_l[prev_pos..shot.start],
            &dry_r[prev_pos..shot.start],
            eval_cfg,
            cur_carry.as_ref(),
        )?;
        carries.push(next_carry.clone());
        cur_carry = Some(next_carry);
        prev_pos = shot.start;
    }

    let mut iter = carries.into_iter();
    Ok(core::array::from_fn(|_| iter.next().unwrap_or_default()))
}

/// Latches a single warm [`SonaV5CarryState`] at `start_frame` via one forward prefix rollout
/// over `0..start_frame` (including proper zero-frame `pooled_p` initialization when `start == 0`).
pub fn latch_prefix_carry(
    model: &SonaV5ModelF64,
    eval_cfg: &SonaV5EvalConfig,
    dry_l: &[f64],
    dry_r: &[f64],
    start_frame: usize,
) -> Result<SonaV5CarryState, TrainError> {
    let n_avail = dry_l.len().min(dry_r.len());
    if start_frame > n_avail {
        return Err(TrainError::InvalidDimensions {
            context: "afars.shooting.latch_prefix_carry",
            expected: n_avail,
            actual: start_frame,
        });
    }
    let (_, carry) = eval_v5_model_forward_carrying_state(
        model,
        &dry_l[..start_frame],
        &dry_r[..start_frame],
        eval_cfg,
        None,
    )?;
    Ok(carry)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::{OpTQuadParam, StripDParam, StripSParam};

    use super::*;
    use crate::solver::eval::eval_v5_model_forward;

    fn make_synthetic_four_regime_dry(n: usize, r2_start: usize, r2_end: usize) -> Vec<f64> {
        let sr = 48_000.0;
        let mut dry = vec![0.0_f64; n];
        let burst_start = r2_start + (r2_end - r2_start) / 2;
        let burst_end = (burst_start + 5_000).min(r2_end);
        let gap_end = (burst_end + 10_000).min(r2_end);
        for (i, d) in dry.iter_mut().enumerate() {
            let t = (i as f64) / sr;
            if i < r2_start {
                *d = 0.25 * (TAU * 220.0 * t).sin() + 0.15 * (TAU * 1_100.0 * t).cos();
            } else if i < burst_start {
                *d = 0.18 * (TAU * 330.0 * t).sin();
            } else if i < burst_end {
                *d = 0.84 * (TAU * 440.0 * t).sin();
            } else if i < gap_end {
                *d = 0.0;
            } else {
                *d = 0.25 * (TAU * 750.0 * t).sin();
            }
        }
        dry
    }

    #[test]
    fn test_four_regime_plan_selects_disjoint_16384_frames_and_locks_r2_hot_gap() {
        assert!(
            build_four_regime_shooting_plan(&[0.0; 4_096], &[0.0; 4_096], 4_096, None).is_none()
        );

        let offsets_25s = [0_u32, 32_768, 73_568, 99_968, 120_000];
        let dry = make_synthetic_four_regime_dry(120_000, 32_768, 73_568);
        let plan = build_four_regime_shooting_plan(&dry, &dry, 120_000, Some(offsets_25s))
            .expect("2.5s plan");
        assert_eq!(plan.total_frames, MULTIPLE_SHOOTING_TOTAL_FRAMES);
        assert_eq!(plan.shots[0].len, SHOT_LEN_R1);
        assert_eq!(plan.shots[1].len, SHOT_LEN_R2);
        assert_eq!(plan.shots[2].len, SHOT_LEN_R3);
        assert_eq!(plan.shots[3].len, SHOT_LEN_R4);
        for k in 1..4 {
            assert!(plan.shots[k - 1].end() <= plan.shots[k].start);
        }
        assert!(plan.shots[3].end() <= 120_000);
        // R2 shot must straddle the hot `-1.5 dBFS` burst -> silent decay gap transition (`58_168`).
        let transition = 32_768 + (73_568 - 32_768) / 2 + 5_000;
        assert!(
            plan.shots[1].start < transition && plan.shots[1].end() > transition,
            "R2 window {:?} did not straddle hot->gap transition {transition}",
            plan.shots[1]
        );
        let mw = plan.macro_window.expect("macro window for 120k stem");
        assert!(mw.len >= MACRO_POLISH_MIN_FRAMES && mw.len <= MACRO_POLISH_MAX_FRAMES);
        assert!(mw.start <= 32_768 && mw.end() >= 73_568);

        // Fallback proportions work cleanly when offsets are absent or malformed.
        let plan_fb = build_four_regime_shooting_plan(&dry, &dry, 120_000, Some([1, 2, 3, 4, 5]))
            .expect("fallback plan");
        assert_eq!(plan_fb.total_frames, MULTIPLE_SHOOTING_TOTAL_FRAMES);
        for k in 1..4 {
            assert!(plan_fb.shots[k - 1].end() <= plan_fb.shots[k].start);
        }
        // Minimal 16,384-frame boundary produces exact back-to-back tiling with no macro window.
        let dry_min = vec![0.2_f64; MULTIPLE_SHOOTING_TOTAL_FRAMES];
        let plan_min = build_four_regime_shooting_plan(
            &dry_min,
            &dry_min,
            MULTIPLE_SHOOTING_TOTAL_FRAMES,
            None,
        )
        .expect("exact 16384 plan");
        assert_eq!(plan_min.shots[0].start, 0);
        assert_eq!(plan_min.shots[3].end(), MULTIPLE_SHOOTING_TOTAL_FRAMES);
        assert!(plan_min.macro_window.is_none());
    }

    #[test]
    fn test_single_pass_carry_latching_matches_monolithic_rollout_0ulp() {
        let sr = 48_000.0;
        let n = 20_480;
        let dry = make_synthetic_four_regime_dry(n, 5_120, 13_312);
        let plan = build_four_regime_shooting_plan(&dry, &dry, n, None).expect("plan");

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        model.strips[0].w_in_mid = [0.6, 0.35, 0.25, 0.15];
        model.strips[0].w_ro_lr[0][16] = 0.7;
        model.strips[0].w_ro_lr[1][16] = 0.7;
        model.strips[0].stages_d[0].tau_atk_inv_hz = [125.0; 4];
        model.strips[0].stages_d[0].tau_rel_inv_hz = [8.33; 4];
        model.strips[0].stages_d[0].beta_rect = [1.0; 4];
        model.strips[0].stages_d[0].vca_slope = [-1.2; 4];
        model.strips[0].stages_d[0].vca_theta_lin = [0.25; 4];
        model.transport_quads[0].delay_samples = [1_200.0; 4];
        model.transport_quads[0].input_gains = [0.7, 0.0, 0.0, 0.0];
        model.transport_quads[0].wet_tap_l = [0.5, 0.0, 0.0, 0.0];
        model.transport_quads[0].wet_tap_r = [0.5, 0.0, 0.0, 0.0];
        model.transport_quads[0].g_loop = 0.45;
        model.temporal_route.quad_uin_send = 1.0;
        model.temporal_route.opt_to_lr[0] = [0.4, 0.4];

        let eval_cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let mono = eval_v5_model_forward(&model, &dry, &dry, &eval_cfg).unwrap();
        let carries =
            latch_multiple_shooting_carries(&model, &eval_cfg, &dry, &dry, &plan.shots).unwrap();

        for (k, shot) in plan.shots.iter().enumerate() {
            let (seg, _) = eval_v5_model_forward_carrying_state(
                &model,
                &dry[shot.start..shot.end()],
                &dry[shot.start..shot.end()],
                &eval_cfg,
                Some(&carries[k]),
            )
            .unwrap();
            assert_eq!(
                seg.out_l,
                mono.out_l[shot.start..shot.end()],
                "0-ULP carry mismatch on shot {k} left"
            );
            assert_eq!(
                seg.out_r,
                mono.out_r[shot.start..shot.end()],
                "0-ULP carry mismatch on shot {k} right"
            );
        }

        // Verify prefix carry helper matches monolithic rollout as well.
        let p_carry = latch_prefix_carry(&model, &eval_cfg, &dry, &dry, 4_096).unwrap();
        let (tail, _) = eval_v5_model_forward_carrying_state(
            &model,
            &dry[4_096..6_144],
            &dry[4_096..6_144],
            &eval_cfg,
            Some(&p_carry),
        )
        .unwrap();
        assert_eq!(tail.out_l, mono.out_l[4_096..6_144]);
        assert!(latch_prefix_carry(&model, &eval_cfg, &dry, &dry, n + 1).is_err());
    }

    #[test]
    fn test_requires_macro_horizon_polish_classification() {
        assert!(!requires_macro_horizon_polish(&[
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
        ]));
        assert!(requires_macro_horizon_polish(&[AfarsTargetKind::OpTQuad {
            quad: 0,
            param: OpTQuadParam::DelayOct,
        }]));
        assert!(requires_macro_horizon_polish(&[AfarsTargetKind::StripD {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripDParam::Log2TauRel,
        }]));
        assert!(requires_macro_horizon_polish(&[
            AfarsTargetKind::LfoRateDelta { lfo: 0 }
        ]));
        assert!(requires_macro_horizon_polish(&[AfarsTargetKind::StripL {
            strip: 0,
            stage: 1,
            lane: 0,
            param: StripLParam::EnvWG,
        }]));
    }
}
