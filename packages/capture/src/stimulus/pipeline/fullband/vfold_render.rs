#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
//! Piecewise-Linear Multi-Knot (`K = 9` Symmetric V-Fold) Full-Bandwidth Stem Rendering & Sealing
//! (`stimulus::pipeline::fullband::vfold_render`).

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;

use crate::proj::directory::StmcTrajectoryWindow;
use crate::proj::schema::LoopbackInverseFilter;
use crate::proj::vault::VaultCaptureSpec;
use crate::resampler::resampled_frame_len;
use crate::stimulus::laws::TopologyProbeMode;
use crate::stimulus::sealing::{
    SharedStemAlignment, StemSealRequest, resample_48k_channels_to_sr,
    seal_coresets_to_inpc_and_vault_with_full_align,
};
use crate::targets::{DistillationTarget, StemStimulus};

use super::{latency_tail_pad_48k, normalize_response_to_48k};

/// Input parameters for rendering and sealing a piecewise-linear multi-knot (`K = 9` V-fold)
/// full-bandwidth stem (`ref[train.capture.planner.schedule]`).
#[derive(Debug)]
pub(in crate::stimulus::pipeline) struct FullbandVFoldStemRequest<'a> {
    pub stem_id: &'a str,
    pub sample_rate_hz: u32,
    pub topology_mode: TopologyProbeMode,
    pub seed_256: &'a [u8; 256],
    pub carrier_bins: &'a [usize],
    pub valid_frames: usize,
    pub full_dry_l_48k: &'a [f32],
    pub full_dry_r_48k: Option<&'a [f32]>,
    pub aux_in_3_48k: Option<&'a [f32]>,
    pub knot_vectors: &'a [Vec<f32>],
    pub windows: Vec<StmcTrajectoryWindow>,
    pub controls_meta: BTreeMap<String, serde_json::Value>,
    pub shared_align: SharedStemAlignment,
    pub loopback_inverse: Option<&'a LoopbackInverseFilter>,
}

/// Builds sample-accurate piecewise-linear control trajectories across `K >= 2` uniformly spaced
/// knots `t_j = floor(j * (ramp_len - 1) / (K - 1))`, holding `knots[K - 1]` across any trailing
/// latency-flush padding (`len >= ramp_len`).
#[must_use]
pub(crate) fn interpolate_uniform_knot_trajectories(
    knot_vectors: &[Vec<f32>],
    ramp_len: usize,
    total_len: usize,
) -> Vec<Vec<f32>> {
    let k_cnt = knot_vectors.len();
    let p_cnt = knot_vectors.first().map_or(0, Vec::len);
    let len = total_len.max(1);
    let last_ramp = ramp_len.min(len).saturating_sub(1);
    if k_cnt == 0 || p_cnt == 0 {
        return Vec::new();
    }
    if k_cnt == 1 || last_ramp == 0 {
        return (0..p_cnt).map(|p| vec![knot_vectors[0][p]; len]).collect();
    }
    let mut trajs = Vec::with_capacity(p_cnt);
    for p in 0..p_cnt {
        let first = knot_vectors[0][p];
        let is_const = knot_vectors
            .iter()
            .all(|kv| (kv[p] - first).abs() <= 1.0e-7);
        if is_const {
            trajs.push(vec![first; len]);
            continue;
        }
        let mut tr = Vec::with_capacity(len);
        for t in 0..len {
            let tc = t.min(last_ramp);
            let mut j = 0_usize;
            while j + 1 < k_cnt - 1 && tc >= ((j + 1) * last_ramp) / (k_cnt - 1) {
                j += 1;
            }
            let t_j = (j * last_ramp) / (k_cnt - 1);
            let t_next = ((j + 1) * last_ramp) / (k_cnt - 1);
            let v0 = f64::from(knot_vectors[j][p]);
            let v1 = f64::from(knot_vectors[j + 1][p]);
            let val = if t_next <= t_j {
                v1
            } else {
                let alpha = ((tc - t_j) as f64 / (t_next - t_j) as f64).clamp(0.0, 1.0);
                v0 + alpha * (v1 - v0)
            };
            tr.push(val as f32);
        }
        trajs.push(tr);
    }
    trajs
}

/// Renders a piecewise-linear multi-knot (`K = 9` symmetric V-fold) stem through `target` and
/// seals `INPC` + `VaultCaptureSpec` under `shared_align`.
pub(in crate::stimulus::pipeline) fn render_and_seal_fullband_vfold_stem(
    target: &mut dyn DistillationTarget,
    req: FullbandVFoldStemRequest<'_>,
) -> Result<(Vec<u8>, VaultCaptureSpec), DnamError> {
    let sr = req.sample_rate_hz.clamp(8_000, 384_000);
    let need_aux = matches!(
        req.topology_mode,
        TopologyProbeMode::FourCableMethod4Cm | TopologyProbeMode::DualInToMono2To1
    );
    let eff_aux = req.aux_in_3_48k.or(need_aux.then_some(req.full_dry_l_48k));
    let pad = latency_tail_pad_48k(req.shared_align.lag_samples);

    let (dry_l_pad, dry_r_pad, aux_pad);
    let (dl_use, dr_use, aux_use) = if pad > 0 {
        dry_l_pad = {
            let mut v = Vec::with_capacity(req.full_dry_l_48k.len() + pad);
            v.extend_from_slice(req.full_dry_l_48k);
            v.resize(req.full_dry_l_48k.len() + pad, 0.0);
            v
        };
        dry_r_pad = req.full_dry_r_48k.map(|r| {
            let mut v = Vec::with_capacity(r.len() + pad);
            v.extend_from_slice(r);
            v.resize(r.len() + pad, 0.0);
            v
        });
        aux_pad = eff_aux.map(|a| {
            let mut v = Vec::with_capacity(a.len() + pad);
            v.extend_from_slice(a);
            v.resize(a.len() + pad, 0.0);
            v
        });
        (
            dry_l_pad.as_slice(),
            dry_r_pad.as_deref(),
            aux_pad.as_deref(),
        )
    } else {
        (req.full_dry_l_48k, req.full_dry_r_48k, eff_aux)
    };

    let (in_1, in_2, in_3) = resample_48k_channels_to_sr(sr, dl_use, dr_use, aux_use);
    let total_len = in_1.len().max(1);
    let ramp_len = if pad > 0 {
        resampled_frame_len(req.full_dry_l_48k.len(), 48_000, sr)
            .min(total_len)
            .max(1)
    } else {
        total_len
    };
    let trajs = interpolate_uniform_knot_trajectories(req.knot_vectors, ramp_len, total_len);
    let ctrl_start = req.knot_vectors.first().cloned().unwrap_or_default();

    let stim = StemStimulus {
        stem_id: req.stem_id.to_string(),
        sample_rate_hz: sr,
        in_1,
        in_2,
        in_3,
        in_4: None,
        control_values: ctrl_start,
        control_trajectories: (!trajs.is_empty()).then_some(trajs),
        freeze_transition_window: None,
    };
    target.reset_state();
    let resp = target.render_stem(&stim)?;
    let wet_l_48k = normalize_response_to_48k(&resp.out_1, resp.sample_rate_hz);
    let wet_r_48k = resp
        .out_2
        .as_deref()
        .map(|o2| normalize_response_to_48k(o2, resp.sample_rate_hz));

    let (inpc, spec, _, _) = seal_coresets_to_inpc_and_vault_with_full_align(
        StemSealRequest {
            stem_id: req.stem_id,
            is_reference_pivot: false,
            seed_256: req.seed_256,
            carrier_bins: req.carrier_bins,
            valid_frames: req.valid_frames,
            dry_48k_l: req.full_dry_l_48k,
            dry_48k_r: req.full_dry_r_48k,
            wet_48k_l: &wet_l_48k,
            wet_48k_r: wet_r_48k.as_deref(),
            windows: req.windows,
            controls_meta: req.controls_meta,
            user_metadata: BTreeMap::new(),
            loopback_inverse: req.loopback_inverse,
        },
        Some(req.shared_align),
    )?;
    Ok((inpc, spec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vfold_knot_trajectory_hits_all_9_symmetric_knots_and_holds_tail() {
        let knots: Vec<Vec<f32>> = [-1.0_f32, -0.5, 0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0]
            .into_iter()
            .map(|u| vec![0.5 * (u + 1.0), 0.35])
            .collect();
        let trajs = interpolate_uniform_knot_trajectories(&knots, 801, 865);
        assert_eq!(trajs.len(), 2);
        assert_eq!(trajs[0].len(), 865);
        // Swept axis hits exact V-fold symmetric knots at 0, 100, ..., 800 and holds tail [800..865).
        assert!((trajs[0][0] - 0.0).abs() < 1.0e-6);
        assert!((trajs[0][200] - 0.5).abs() < 1.0e-6);
        assert!((trajs[0][400] - 1.0).abs() < 1.0e-6);
        assert!((trajs[0][600] - 0.5).abs() < 1.0e-6);
        assert!((trajs[0][800] - 0.0).abs() < 1.0e-6);
        assert!((trajs[0][864] - 0.0).abs() < 1.0e-6);
        // Companion axis stays constant at 0.35 across all frames.
        assert!(trajs[1].iter().all(|&v| (v - 0.35).abs() < 1.0e-6));
    }
}
