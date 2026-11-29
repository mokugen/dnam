//! Target-agnostic 3-Phase control clamping (`ControlSpaceCore`), ZOH rescaling, and tempo
//! calibration inversion (`ref[sdk.ts.parameters.audio-param-semantics]`,
//! `ref[sdk.ts.model.containers-and-gram]`).

use dnam_engine::schema::{DnamJsonHeader, TempoSubdivision};
use dnam_vm::control::{
    ControlClampDescriptor, control_stride_for_rate, control_tick_ratio,
    eval_3node_calibration_f64, subdivision_phase_q32,
};
use dnam_vm::graph::{RenderMode, ZohRateContext};
use dnam_vm::math::{
    f32_bits_at_rank, f32_rank_of_bits, normalize_declared_range_bits, q32_phase_to_phasor,
};

use crate::error::{control_err, format_tagged_dnam_error, validation_err};

/// Pre-compiled 3-Phase control clamping space (`[CLAMP-RANGE]`, `[CLAMP-SWITCH]`, `[CLAMP-STABILITY]`)
/// avoiding per-call JSON header parsing.
#[derive(Debug, Clone)]
pub struct ControlSpaceCore {
    descriptors: Vec<ControlClampDescriptor>,
    num_controls: usize,
}

impl ControlSpaceCore {
    pub fn new(header_json: &str) -> Result<Self, String> {
        let header: DnamJsonHeader = DnamJsonHeader::from_json_str(header_json)
            .map_err(|e| validation_err(e.to_string()))?;
        let descriptors = header
            .compile_clamp_descriptors()
            .map_err(|e| format_tagged_dnam_error(&e))?;
        let num_controls = descriptors.len();
        Ok(Self {
            descriptors,
            num_controls,
        })
    }

    #[inline]
    pub const fn num_controls(&self) -> usize {
        self.num_controls
    }

    #[inline]
    pub fn descriptors(&self) -> &[ControlClampDescriptor] {
        &self.descriptors
    }

    /// Evaluates 3-Phase control clamping directly into caller-provided slices (`0` heap allocations).
    /// Returns a 32-bit bitmask where bit `p` (`p < 32`) is `1` if control `p` was clamped.
    #[inline]
    pub fn clamp_into(
        &self,
        raw_numeric_values: &[f32],
        clamped_out: &mut [f32],
        norm_out: &mut [f32],
    ) -> u32 {
        let n = self
            .num_controls
            .min(clamped_out.len())
            .min(norm_out.len())
            .min(256);
        let mut raw_buf = [0.0_f32; 256];
        for p in 0..n {
            raw_buf[p] = raw_numeric_values
                .get(p)
                .copied()
                .unwrap_or(self.descriptors[p].default_val);
        }
        let mut active_switches = [0_u8; 256];
        u32::from(ControlClampDescriptor::clamp_and_normalize_all(
            &self.descriptors,
            n,
            &raw_buf[..n],
            clamped_out,
            norm_out,
            &mut active_switches[..n],
        ))
    }

    pub fn clamp(&self, raw_numeric_values: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<bool>, u16) {
        let n = self.num_controls;
        let mut clamped_out = vec![0.0_f32; n];
        let mut norm_out = vec![0.0_f32; n];
        let mask = self.clamp_into(raw_numeric_values, &mut clamped_out, &mut norm_out);
        let was_clamped_out = (0..n).map(|p| (mask & (1_u32 << p)) != 0).collect();
        (
            clamped_out,
            norm_out,
            was_clamped_out,
            (mask & 0xFFFF) as u16,
        )
    }

    pub fn to_physical(&self, ctrl_idx: usize, normalized_u: f32) -> Result<f32, String> {
        let desc = self.descriptors.get(ctrl_idx).ok_or_else(|| {
            control_err(format!(
                "parameter index {ctrl_idx} out of bounds (num_controls={})",
                self.num_controls
            ))
        })?;
        let u = normalized_u.clamp(-1.0, 1.0);
        if desc.scale_norm.abs() < 1e-12 {
            return Ok(desc.default_val);
        }
        Ok((u - desc.offset_norm) / desc.scale_norm)
    }

    pub fn to_normalized(&self, ctrl_idx: usize, physical_val: f32) -> Result<f32, String> {
        let desc = self.descriptors.get(ctrl_idx).ok_or_else(|| {
            control_err(format!(
                "parameter index {ctrl_idx} out of bounds (num_controls={})",
                self.num_controls
            ))
        })?;
        let active_switches = [0_u8; 256];
        let (_, norm, _) =
            desc.clamp_and_normalize(physical_val, &active_switches[..self.num_controls]);
        Ok(norm)
    }
}

pub fn compute_zoh_core(
    sample_rate_train_hz: u32,
    sample_rate_host_hz: u32,
    render_mode_code: u8,
) -> Result<[f64; 11], String> {
    let mode = match render_mode_code {
        0 => RenderMode::Live,
        1 => RenderMode::Master,
        other => return Err(validation_err(format!("Unknown renderMode code: {other}"))),
    };
    let zoh = ZohRateContext::compute(
        sample_rate_train_hz as f32,
        sample_rate_host_hz as f32,
        mode,
    )
    .map_err(|_| {
        validation_err(format!(
            "Invalid sample rate pair ({sample_rate_train_hz} Hz -> {sample_rate_host_hz} Hz)"
        ))
    })?;
    Ok([
        f64::from(zoh.reference_rate_hz),
        f64::from(zoh.host_rate_hz),
        if matches!(zoh.render_mode, RenderMode::Master) {
            1.0
        } else {
            0.0
        },
        zoh.f_s_vm,
        zoh.rho_vm,
        zoh.m_core as f64,
        zoh.os_latency_samples as f64,
        zoh.f_s_core,
        zoh.rho_core,
        zoh.k_ctrl as f64,
        f64::from(zoh.inv_k_ctrl_f32),
    ])
}

#[inline]
pub fn control_stride_for_rate_core(sample_rate_hz: u32) -> u32 {
    control_stride_for_rate(sample_rate_hz as f32)
}

#[inline]
pub fn control_tick_ratio_core(sample_rate_hz: u32) -> f64 {
    control_tick_ratio(sample_rate_hz as f32, 48_000.0)
}

pub fn eval_subdivision_phase_core(
    beat_mod12: u8,
    within_beat_q32: u32,
    subdivision: &str,
    offset_q32: u32,
) -> Result<(u32, f32, f32), String> {
    if beat_mod12 >= 12 {
        return Err(validation_err(format!(
            "Invalid beatMod12={beat_mod12} (expected 0..12)"
        )));
    }
    let sub = TempoSubdivision::from_str_label(subdivision)
        .ok_or_else(|| validation_err(format!("Unknown tempo subdivision '{subdivision}'")))?;
    let q32 = subdivision_phase_q32(beat_mod12, within_beat_q32, sub as u8, offset_q32);
    let (cos_phi, sin_phi) = q32_phase_to_phasor(q32);
    Ok((q32, cos_phi, sin_phi))
}

#[inline]
pub fn eval_3node_calibration_core(anchors: [f64; 3], u: f64) -> f64 {
    eval_3node_calibration_f64([anchors[0] as f32, anchors[1] as f32, anchors[2] as f32], u)
}

pub fn invert_tempo_calibration_core(
    declared_range: (f32, f32),
    safe_range: (f32, f32),
    anchors: [f64; 3],
    target: f64,
    flush_subnormals: bool,
) -> Result<[f64; 5], String> {
    let (decl_min, decl_max) = declared_range;
    let (safe_min, safe_max) = safe_range;
    if !decl_min.is_finite()
        || !decl_max.is_finite()
        || !safe_min.is_finite()
        || !safe_max.is_finite()
        || !target.is_finite()
        || !anchors.iter().all(|v| v.is_finite())
        || decl_max <= decl_min
        || safe_max <= safe_min
    {
        return Err(validation_err(
            "invalid calibration range or non-finite target",
        ));
    }

    let eff_min = decl_min.max(safe_min);
    let eff_max = decl_max.min(safe_max);
    if eff_max < eff_min {
        return Err(validation_err(
            "safe calibration range does not intersect declared range",
        ));
    }

    let mut lo_rank = f32_rank_of_bits(eff_min.to_bits(), flush_subnormals)
        .ok()
        .flatten()
        .ok_or_else(|| validation_err("invalid lower calibration bound"))?;
    let mut hi_rank = f32_rank_of_bits(eff_max.to_bits(), flush_subnormals)
        .ok()
        .flatten()
        .ok_or_else(|| validation_err("invalid upper calibration bound"))?;
    if lo_rank > hi_rank {
        core::mem::swap(&mut lo_rank, &mut hi_rank);
    }

    let anchors_f32 = [anchors[0] as f32, anchors[1] as f32, anchors[2] as f32];
    let eval_at_rank = |rank: u64| -> Option<(f32, f32, f64)> {
        let bits = f32_bits_at_rank(rank, flush_subnormals)?;
        let phys = f32::from_bits(bits);
        let norm = normalize_declared_range_bits(decl_min.to_bits(), decl_max.to_bits(), bits)?;
        let val = eval_3node_calibration_f64(anchors_f32, f64::from(norm));
        Some((phys, norm, val))
    };

    let (_, _, v_lo) =
        eval_at_rank(lo_rank).ok_or_else(|| validation_err("calibration rank eval failed"))?;
    let (_, _, v_hi) =
        eval_at_rank(hi_rank).ok_or_else(|| validation_err("calibration rank eval failed"))?;
    let ascending = v_hi >= v_lo;

    let mut steps = 0_u32;
    while hi_rank.saturating_sub(lo_rank) > 1 && steps < 32 {
        let mid_rank = lo_rank + ((hi_rank - lo_rank) >> 1);
        let (_, _, v_mid) =
            eval_at_rank(mid_rank).ok_or_else(|| validation_err("calibration rank eval failed"))?;
        steps += 1;
        if (ascending && v_mid < target) || (!ascending && v_mid > target) {
            lo_rank = mid_rank;
        } else {
            hi_rank = mid_rank;
        }
    }

    let (p_lo, n_lo, r_lo) =
        eval_at_rank(lo_rank).ok_or_else(|| validation_err("calibration rank eval failed"))?;
    let (p_hi, n_hi, r_hi) =
        eval_at_rank(hi_rank).ok_or_else(|| validation_err("calibration rank eval failed"))?;
    let d_lo = (r_lo - target).abs();
    let d_hi = (r_hi - target).abs();
    let (phys, norm, realized, residual) = if d_lo <= d_hi {
        (p_lo, n_lo, r_lo, d_lo)
    } else {
        (p_hi, n_hi, r_hi, d_hi)
    };
    Ok([
        f64::from(phys),
        f64::from(norm),
        realized,
        residual,
        f64::from(steps),
    ])
}
