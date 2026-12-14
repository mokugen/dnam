#![forbid(unsafe_code)]
//! Live Waveform, 32-Band ERBlet Spectral Error & Top-16 Strip Modal Pole Projection into `DNPR`
//! Words `56..64` (`solver::progress::telemetry`, `ref[container.proj.preamble-and-directory]`).
//!
//! Invoked strictly at coarse training boundaries when `TrainerProgressHandle::is_active()` is `true`
//! (`0` allocations and `0` CPU cycles when no UI listener/seqlock is attached).

use core::f64::consts::{PI, TAU};

use dnam_train::perceptual::{UattCertTargetCache, project_36erb_to_dnpr_q20_i8};
use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin, quantize_kautz_pole_q8};
use dnam_vm::bin::DnamBinView;
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};

use super::{TrainerProgressHandle, TrainerProgressSnapshot, TrainingPhase, TrainingStatus};

const MAX_PROBE_PREFIX_SAMPLES: usize = 16_384;
const WAVE_WINDOW_SAMPLES: usize = 128;
const _: () = assert!(WAVE_WINDOW_SAMPLES <= MAX_PROBE_PREFIX_SAMPLES);

/// Precomputed peak-transient window and target Min-Phase 36-ERB reference for live UI scopes.
#[derive(Clone, Debug)]
pub struct VisualProbeAnchor {
    /// Start index of peak-transient 128-sample window.
    pub win_start: usize,
    /// Total prefix sample length.
    pub render_len: usize,
    /// Peak normalization multiplier (`127 / peak`).
    pub inv_peak: f64,
    /// Quantized target waveform slice (`64` decimated samples).
    pub target_wave_i8: [i8; 64],
    /// Post-warmup target `f64` samples (`warmup..render_len`).
    pub tgt_l_f64: Vec<f64>,
    /// Warmup frame count skipped at prefix start.
    pub warmup: usize,
    /// Sample rate in Hz.
    pub sr_hz: f64,
    /// Cached `UattCertTargetCache` for fast ERBlet band powers, `phase_lock_db`, `tone_ltas_db`, and `dyn_env_db`.
    pub uatt_cache: UattCertTargetCache,
    /// Active floor power for `project_36erb_to_dnpr_q20_i8`.
    pub floor_power: f64,
}

impl VisualProbeAnchor {
    /// Extracts the highest-energy `128`-sample post-warmup window from the first `<= 16,384` samples.
    #[must_use]
    pub fn from_stereo_probe(tgt_l: &[f32], warmup: usize, sr_hz: f64) -> Option<Self> {
        let usable = tgt_l.len();
        if usable < WAVE_WINDOW_SAMPLES {
            return None;
        }
        let render_len = usable.clamp(WAVE_WINDOW_SAMPLES, MAX_PROBE_PREFIX_SAMPLES);
        let search_lo = warmup.min(render_len.saturating_sub(WAVE_WINDOW_SAMPLES));
        let mut best_start = search_lo;
        let mut best_energy = -1.0_f64;
        for start in (search_lo..=render_len - WAVE_WINDOW_SAMPLES).step_by(32) {
            let e: f64 = tgt_l[start..start + WAVE_WINDOW_SAMPLES]
                .iter()
                .map(|&v| {
                    let x = f64::from(v);
                    x * x
                })
                .sum();
            if e > best_energy {
                best_energy = e;
                best_start = start;
            }
        }
        let peak = tgt_l[best_start..best_start + WAVE_WINDOW_SAMPLES]
            .iter()
            .fold(1.0e-6_f64, |acc, &v| acc.max(f64::from(v.abs())));
        let inv_peak = 127.0 / peak;
        let mut target_wave_i8 = [0_i8; 64];
        for (k, dst) in target_wave_i8.iter_mut().enumerate() {
            let s = f64::from(tgt_l[best_start + k * 2]);
            *dst = (s * inv_peak).round().clamp(-127.0, 127.0) as i8;
        }
        let tgt_l_f64: Vec<f64> = tgt_l[..render_len].iter().map(|&v| f64::from(v)).collect();
        let w_spec = warmup.min(render_len.saturating_sub(16));
        let sr = sr_hz.max(8_000.0);
        let post_tgt = &tgt_l_f64[w_spec..render_len];
        let uatt_cache = UattCertTargetCache::new(post_tgt, post_tgt, post_tgt, sr, 0.0).ok()?;
        let floor_power = uatt_cache.baseline().active_perceptual_floor_sq;
        Some(Self {
            win_start: best_start,
            render_len,
            inv_peak,
            target_wave_i8,
            tgt_l_f64,
            warmup: w_spec,
            sr_hz: sr,
            uatt_cache,
            floor_power,
        })
    }
}

/// Projects `SonaV5ModelF64`'s top-16 post-`S_3` `[L_4, L_5]` modal biquad poles across `strips`
/// (ranked by readout energy) into normalized `(r_u8, f_u8)` bytes for `DNPR` `256 B` seqlock
/// words `56..64` (`modal_poles_q8[16]`, `ref[container.proj.preamble-and-directory]`).
#[must_use]
pub fn encode_strip_modal_poles_q8(model: &SonaV5ModelF64, sr_hz: f64) -> [(u8, u8); 16] {
    let sr = sr_hz.max(8_000.0);
    let mut ranked: Vec<(f64, usize, (u8, u8))> = Vec::with_capacity(64);
    for (s_idx, strip) in model.strips.iter().enumerate() {
        for (blk, &stage_idx) in [4_usize, 5_usize].iter().enumerate() {
            let st = &strip.stages_l[stage_idx];
            let ro_base = if blk == 0 { 8 } else { 16 };
            for lane in 0..4 {
                let bg = strip.post_s3_b_modal[blk * 4 + lane];
                let w_lp_l = bg * strip.w_ro_lr[0][ro_base + lane];
                let w_lp_r = bg * strip.w_ro_lr[1][ro_base + lane];
                let w_bp_l = bg * strip.w_ro_lr[0][ro_base + 4 + lane];
                let w_bp_r = bg * strip.w_ro_lr[1][ro_base + 4 + lane];
                let energy = w_lp_l * w_lp_l + w_lp_r * w_lp_r + w_bp_l * w_bp_l + w_bp_r * w_bp_r;
                if energy <= 1.0e-18 || !energy.is_finite() {
                    continue;
                }
                let fc_hz = 2.0_f64
                    .powf(st.log2_fc_hz[lane].clamp(core::f64::consts::LOG2_10, 14.3))
                    .clamp(20.0, 0.48 * sr);
                let g = (PI * fc_hz / sr).tan();
                let k = st.k[lane].clamp(0.01, 8.0);
                let num = (1.0 - g * k + g * g).max(0.0);
                let den = (1.0 + g * k + g * g).max(1.0e-12);
                let r = (num / den).sqrt().clamp(0.5, 0.9999);
                let theta = TAU * fc_hz / sr;
                let [rq, fq] = quantize_kautz_pole_q8(r, theta, sr);
                let idx = s_idx * 8 + blk * 4 + lane;
                ranked.push((energy, idx, (rq, fq)));
            }
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = [(0_u8, 0_u8); 16];
    for (dst, &(_, _, q)) in out.iter_mut().zip(ranked.iter()) {
        *dst = q;
    }
    out
}

/// Computes `32`-band ERBlet spectral error in `0.05 dB` `Q20 i8` units (`[-127, 127]`) alongside
/// `(tone_ltas_db, phase_lock_db, dyn_env_db)`.
#[must_use]
pub fn compute_erb_telemetry_q20_i8(
    cache: &mut UattCertTargetCache,
    warmup: usize,
    out_l: &[f64],
    floor_power: f64,
) -> ([i8; 32], f32, f32, f32) {
    let n = out_l.len();
    let post = if n > warmup { &out_l[warmup..n] } else { out_l };
    let Ok(fast) = cache.eval_fast_cert_cached(post, post) else {
        return ([0; 32], f32::NAN, f32::NAN, f32::NAN);
    };
    let q =
        project_36erb_to_dnpr_q20_i8(&fast.model_erb_power, &fast.target_erb_power, floor_power);
    (
        q,
        fast.tone_ltas_db as f32,
        fast.phase_lock_db as f32,
        fast.dyn_env_db as f32,
    )
}

/// Scalar metadata describing a visual milestone snapshot.
#[derive(Clone, Copy, Debug)]
pub struct VisualMilestoneMeta {
    pub phase: TrainingPhase,
    pub permille: u16,
    pub step: u32,
    pub total_steps: u32,
    pub stage_step: u32,
    pub stage_total_steps: u32,
    pub tier: Tier,
    pub best_loss: f32,
    pub dyn_env_db: f32,
    pub tier_phase_lock_db: [f32; 4],
    pub tier_ltas_db: [f32; 4],
}

/// Renders a short `<= 16,384`-sample prefix of `model` via `SonaVm` and publishes a `256 B`
/// `DNPR` frame with the top-16 strip modal `(r_u8, f_u8)` poles in words `56..64`.
pub fn emit_sona_visual_milestone(
    handle: &TrainerProgressHandle,
    model: &SonaV5ModelF64,
    in_l: &[f32],
    in_r: &[f32],
    anchor: &mut VisualProbeAnchor,
    meta: VisualMilestoneMeta,
) {
    if !handle.is_active() {
        return;
    }
    let render_n = anchor.render_len.min(in_l.len()).min(in_r.len());
    if render_n <= anchor.win_start + 127 {
        return;
    }
    let Ok(dbin) = encode_v5_model_to_dnam_bin(model, meta.tier) else {
        return;
    };
    let Ok(view) = DnamBinView::parse(&dbin) else {
        return;
    };
    let offline_master = matches!(meta.tier, Tier::Pro | Tier::Ultra);
    let Ok(mut vm) = SonaVm::<DefaultMathBackend>::from_view_owned(
        &view,
        meta.tier,
        anchor.sr_hz as f32,
        offline_master,
    ) else {
        return;
    };
    let lat = vm.get_latency_samples();
    let mut pad_l = in_l[..render_n].to_vec();
    pad_l.resize(render_n + lat, 0.0);
    let mut pad_r = in_r[..render_n].to_vec();
    pad_r.resize(render_n + lat, 0.0);
    let mut pad_ol = vec![0.0_f32; render_n + lat];
    let mut pad_or = vec![0.0_f32; render_n + lat];
    if vm
        .process_block(&pad_l, &pad_r, &mut pad_ol, &mut pad_or)
        .is_err()
    {
        return;
    }
    let ol = &pad_ol[lat..lat + render_n];
    let mut model_wave_i8 = [0_i8; 64];
    for (k, dst) in model_wave_i8.iter_mut().enumerate() {
        let idx = anchor.win_start + k * 2;
        let v = f64::from(ol.get(idx).copied().unwrap_or(0.0));
        *dst = (v * anchor.inv_peak).round().clamp(-127.0, 127.0) as i8;
    }
    let out_f64: Vec<f64> = ol.iter().map(|&v| f64::from(v)).collect();
    let (ltas_error_q20_i8, meas_ltas, meas_phase_lock, meas_dyn_env) =
        compute_erb_telemetry_q20_i8(
            &mut anchor.uatt_cache,
            anchor.warmup,
            &out_f64,
            anchor.floor_power,
        );
    let w_eval = anchor.warmup.min(render_n);
    let (mut sig_sq, mut err_sq) = (0.0_f64, 0.0_f64);
    for t in w_eval..render_n {
        let y = anchor.tgt_l_f64[t];
        let d = out_f64[t] - y;
        sig_sq += y * y;
        err_sq += d * d;
    }
    let mut tier_phase_lock_db = meta.tier_phase_lock_db;
    let mut tier_ltas_db = meta.tier_ltas_db;
    let t_idx = meta.tier.index();
    if !tier_phase_lock_db[t_idx].is_finite() && meas_phase_lock.is_finite() {
        tier_phase_lock_db[t_idx] = meas_phase_lock;
    }
    if !tier_ltas_db[t_idx].is_finite() && meas_ltas.is_finite() {
        tier_ltas_db[t_idx] = meas_ltas;
    }
    let best_loss = if meta.best_loss.is_finite() {
        meta.best_loss
    } else if sig_sq > 1.0e-18 {
        (err_sq / sig_sq) as f32
    } else {
        0.0
    };
    let dyn_env_slot = if meta.dyn_env_db.is_finite() {
        meta.dyn_env_db
    } else {
        meas_dyn_env
    };

    let vm_poles = vm.modal_poles_q8();
    let modal_poles = if vm_poles.iter().any(|&p| p != (0, 0)) {
        vm_poles
    } else {
        encode_strip_modal_poles_q8(model, anchor.sr_hz)
    };

    handle.emit(&TrainerProgressSnapshot {
        status: TrainingStatus::Running,
        phase: meta.phase,
        active_tier: Some(meta.tier),
        clamped_controls: 0,
        has_visual_frame: true,
        progress_permille: meta.permille,
        step: meta.step,
        total_steps: meta.total_steps,
        stage_step: meta.stage_step,
        stage_total_steps: meta.stage_total_steps,
        best_loss,
        dyn_env_db: dyn_env_slot,
        tier_phase_lock_db,
        tier_ltas_db,
        target_wave_i8: anchor.target_wave_i8,
        model_wave_i8,
        ltas_error_q20_i8,
        kautz_poles_q8: modal_poles,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::AtomicTrainerProgress;
    use std::sync::Arc;

    #[test]
    fn test_visual_probe_anchor_and_sona_v5_modal_poles_dnpr() {
        let n = 4_096;
        let dry: Vec<f32> = (0..n)
            .map(|i| {
                let tf = (i as f64) / 48_000.0;
                let s: f64 = [80.0, 160.0, 330.0, 680.0, 1_400.0, 2_900.0, 6_100.0]
                    .iter()
                    .enumerate()
                    .map(|(k, &f)| (TAU * f * tf + 0.4 * (k as f64)).sin())
                    .sum();
                (0.08 * s) as f32
            })
            .collect();
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.g_di_lr = [0.5, 0.5];
        for i in 0..4 {
            let f = 120.0 + (i as f64) * 240.0;
            model.strips[0].stages_l[4].log2_fc_hz[i] = f.log2();
            model.strips[0].stages_l[4].k[i] = 0.08;
            model.strips[0].post_s3_b_modal[i] = 1.0;
            model.strips[0].w_ro_lr[0][12 + i] = 0.25;
            model.strips[0].w_ro_lr[1][12 + i] = 0.25;
        }
        let raw = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).expect("encode");
        let view = DnamBinView::parse(&raw).expect("parse");
        let mut vm =
            SonaVm::<DefaultMathBackend>::from_view_owned(&view, Tier::Ultra, 48_000.0, true)
                .expect("vm");
        let lat = vm.get_latency_samples();
        let mut pad_dry = dry.clone();
        pad_dry.resize(n + lat, 0.0);
        let (mut pad_tgt_l, mut pad_tgt_r) = (vec![0.0_f32; n + lat], vec![0.0_f32; n + lat]);
        vm.process_block(&pad_dry, &pad_dry, &mut pad_tgt_l, &mut pad_tgt_r)
            .expect("render");
        let tgt_l = &pad_tgt_l[lat..lat + n];

        let mut anchor =
            VisualProbeAnchor::from_stereo_probe(tgt_l, 256, 48_000.0).expect("anchor");
        assert!(anchor.win_start >= 256);

        let slot = Arc::new(AtomicTrainerProgress::new());
        let handle = TrainerProgressHandle::from_slot(Arc::clone(&slot));
        emit_sona_visual_milestone(
            &handle,
            &model,
            &dry,
            &dry,
            &mut anchor,
            VisualMilestoneMeta {
                phase: TrainingPhase::StageBBackbone,
                permille: 450,
                step: 3,
                total_steps: 7,
                stage_step: 2,
                stage_total_steps: 5,
                tier: Tier::Ultra,
                best_loss: 0.01,
                dyn_env_db: f32::NAN,
                tier_phase_lock_db: [f32::NAN; 4],
                tier_ltas_db: [f32::NAN; 4],
            },
        );
        let snap = slot.poll();
        assert!(snap.has_visual_frame);

        // Direct encode_strip_modal_poles_q8, short probe, inactive handle, and NaN/finite fallbacks.
        let poles = encode_strip_modal_poles_q8(&model, 48_000.0);
        assert!(poles[..4].iter().all(|&p| p != (0, 0)));
        assert!(VisualProbeAnchor::from_stereo_probe(&dry[..32], 0, 48_000.0).is_none());

        let inactive = TrainerProgressHandle::default();
        emit_sona_visual_milestone(
            &inactive,
            &model,
            &dry,
            &dry,
            &mut anchor,
            VisualMilestoneMeta {
                phase: TrainingPhase::StageBBackbone,
                permille: 100,
                step: 1,
                total_steps: 2,
                stage_step: 1,
                stage_total_steps: 2,
                tier: Tier::Lite,
                best_loss: f32::NAN,
                dyn_env_db: 0.25,
                tier_phase_lock_db: [f32::NAN; 4],
                tier_ltas_db: [f32::NAN; 4],
            },
        );
        emit_sona_visual_milestone(
            &handle,
            &model,
            &dry[..32],
            &dry[..32],
            &mut anchor,
            VisualMilestoneMeta {
                phase: TrainingPhase::StageBBackbone,
                permille: 200,
                step: 1,
                total_steps: 2,
                stage_step: 1,
                stage_total_steps: 2,
                tier: Tier::Lite,
                best_loss: f32::NAN,
                dyn_env_db: 0.25,
                tier_phase_lock_db: [f32::NAN; 4],
                tier_ltas_db: [f32::NAN; 4],
            },
        );
        emit_sona_visual_milestone(
            &handle,
            &model,
            &dry,
            &dry,
            &mut anchor,
            VisualMilestoneMeta {
                phase: TrainingPhase::StageBBackbone,
                permille: 700,
                step: 2,
                total_steps: 2,
                stage_step: 2,
                stage_total_steps: 2,
                tier: Tier::Lite,
                best_loss: f32::NAN,
                dyn_env_db: 0.25,
                tier_phase_lock_db: [f32::NAN; 4],
                tier_ltas_db: [f32::NAN; 4],
            },
        );
        assert_eq!(slot.poll().progress_permille, 700);
        assert!(slot.poll().best_loss.is_finite());
        assert_eq!(slot.poll().dyn_env_db, 0.25);
        assert!(snap.has_visual_frame);
        assert_eq!(snap.status, TrainingStatus::Running);
        assert_eq!(snap.progress_permille, 450);
        assert_eq!(snap.target_wave_i8, snap.model_wave_i8);
        assert!(snap.kautz_poles_q8[0].0 > 180);
        assert!(
            snap.tier_ltas_db[3].is_finite() && snap.tier_ltas_db[3] < 0.05,
            "unexpected tier_ltas_db={:?}",
            snap.tier_ltas_db
        );
    }
}
