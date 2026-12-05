//! Acoustic-sensitivity and inverse-variance row-scale weights for joint 67-row `ControlBus GRA`
//! quadratic regression (`ref[train.pipeline.control-projection-fit]`).

use dnam_vm::control::STAGE_TARGET_SLOTS;

use crate::error::TrainError;

use super::super::model::GRA_OUT_DELTA_DIM;

const INV_VAR_EPS: f64 = 1.0e-8;
const INV_VAR_M2_FLOOR: f64 = 0.25;
const MAX_RAW_WEIGHT: f64 = 1.0e12;
const MAX_INV_VAR_RATIO: f64 = 1.0e6;

/// Per-sample `67-D` row weights for [`super::fit_and_pack_gra_audited_with_weights`].
#[derive(Clone, Debug, PartialEq)]
pub struct RowSensitivityWeights {
    /// Per-sample weights matching `samples.len()`. Non-finite or `<= 0.0` entries clamp to `0.0`.
    pub per_sample_row: Vec<[f64; GRA_OUT_DELTA_DIM]>,
    /// When `true`, latent rows `33..67` (`z_stage`, `g_edge`, `op_t_q`) use inverse-variance
    /// `1.0 / (m2_r + 1e-8)` fallback instead of `per_sample_row[s][33..67]` while preserving
    /// explicit `0.0` nullspace weights in stage slots `0..31`.
    pub fallback_latent_rows_33_to_66: bool,
}

impl RowSensitivityWeights {
    /// Selects automatic inverse-variance (`1.0 / (m2_r + 1e-8)`) normalization across all active rows.
    #[must_use]
    pub fn inverse_variance_fallback() -> Self {
        Self {
            per_sample_row: Vec::new(),
            fallback_latent_rows_33_to_66: true,
        }
    }

    /// Uses explicit per-sample `67-D` row weights across all active `GRA` outputs.
    #[must_use]
    pub fn from_per_sample_row(per_sample_row: Vec<[f64; GRA_OUT_DELTA_DIM]>) -> Self {
        Self {
            per_sample_row,
            fallback_latent_rows_33_to_66: false,
        }
    }

    /// Uses explicit per-sample stage-slot sensitivities (`0..32`, keeping `0.0` on nullspace slots)
    /// while falling back to inverse-variance scaling for active latent rows `33..67`.
    #[must_use]
    pub fn from_stage_slot_sensitivities(
        per_sample_stage_slots: Vec<[f64; STAGE_TARGET_SLOTS]>,
    ) -> Self {
        let per_sample_row = per_sample_stage_slots
            .into_iter()
            .map(|slots| {
                let mut row = [0.0_f64; GRA_OUT_DELTA_DIM];
                row[..STAGE_TARGET_SLOTS].copy_from_slice(&slots);
                row[31] = 0.0;
                row
            })
            .collect();
        Self {
            per_sample_row,
            fallback_latent_rows_33_to_66: true,
        }
    }

    /// Broadcasts one `67-D` row-scale vector uniformly across `num_samples` samples.
    #[must_use]
    pub fn from_row_scales(num_samples: usize, row_scales: [f64; GRA_OUT_DELTA_DIM]) -> Self {
        Self {
            per_sample_row: vec![row_scales; num_samples],
            fallback_latent_rows_33_to_66: false,
        }
    }
}

#[inline]
fn is_unused_architectural_row(r: usize) -> bool {
    r == 31 || r == 32 || (41..45).contains(&r)
}

#[inline]
fn sanitize_weight(w: f64) -> f64 {
    if !w.is_finite() || w <= 0.0 {
        0.0
    } else {
        w.min(MAX_RAW_WEIGHT)
    }
}

fn compute_inverse_variance_row_weights(
    off_indices: &[usize],
    y_rows: &[[f64; GRA_OUT_DELTA_DIM]],
    rows: &[usize],
) -> [f64; GRA_OUT_DELTA_DIM] {
    let mut out = [0.0_f64; GRA_OUT_DELTA_DIM];
    if off_indices.is_empty() || rows.is_empty() {
        return out;
    }
    let mut min_raw = f64::INFINITY;
    for &r in rows {
        if is_unused_architectural_row(r) {
            continue;
        }
        let mut nz_sq = 0.0_f64;
        let mut nz_cnt = 0_usize;
        for &s in off_indices {
            let y = y_rows[s][r];
            if y.is_finite() && y.abs() > 1.0e-12 {
                nz_sq += y * y;
                nz_cnt += 1;
            }
        }
        let m2_r = if nz_cnt > 0 {
            nz_sq / (nz_cnt as f64)
        } else {
            0.0
        };
        let raw = 1.0 / (m2_r.max(INV_VAR_M2_FLOOR) + INV_VAR_EPS);
        out[r] = raw;
        if raw > 0.0 && raw < min_raw {
            min_raw = raw;
        }
    }
    if min_raw.is_finite() && min_raw > 0.0 {
        let cap = min_raw * MAX_INV_VAR_RATIO;
        for &r in rows {
            if out[r] > cap {
                out[r] = cap;
            }
        }
    }
    out
}

/// Sanitizes external weights (`REQ-7.2`), applies inverse-variance fallback (`1 / (m2_r + 1e-8)`)
/// where external weights are absent or when `fallback_latent_rows_33_to_66` is enabled, and
/// normalizes active positive entries across `(off_indices, active_rows)` to global mean `1.0`.
pub fn resolve_normalized_row_weights(
    samples_len: usize,
    off_indices: &[usize],
    y_rows: &[[f64; GRA_OUT_DELTA_DIM]],
    active_rows: &[usize],
    row_weights_opt: Option<&RowSensitivityWeights>,
) -> Result<Vec<[f64; GRA_OUT_DELTA_DIM]>, TrainError> {
    let mut resolved = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; samples_len];
    if samples_len == 0 || active_rows.is_empty() || off_indices.is_empty() {
        return Ok(resolved);
    }

    let mut used_external = false;
    if let Some(rw) = row_weights_opt
        && !rw.per_sample_row.is_empty()
    {
        if rw.per_sample_row.len() != samples_len {
            return Err(TrainError::InvalidControlSpec {
                context: "fit_and_pack_gra_audited_with_weights",
                detail: "RowSensitivityWeights sample length mismatch",
            });
        }
        for (s, src) in rw.per_sample_row.iter().enumerate() {
            for &r in active_rows {
                if !is_unused_architectural_row(r) {
                    resolved[s][r] = sanitize_weight(src[r]);
                }
            }
        }
        if rw.fallback_latent_rows_33_to_66 {
            let latent_rows: Vec<usize> = active_rows
                .iter()
                .copied()
                .filter(|&r| r >= 33 && !is_unused_architectural_row(r))
                .collect();
            if !latent_rows.is_empty() {
                let mut stage_sum = 0.0_f64;
                let mut stage_cnt = 0_usize;
                for &s in off_indices {
                    for &r in active_rows {
                        if r < STAGE_TARGET_SLOTS && resolved[s][r] > 0.0 {
                            stage_sum += resolved[s][r];
                            stage_cnt += 1;
                        }
                    }
                }
                let target_latent_mean = if stage_cnt > 0 {
                    stage_sum / (stage_cnt as f64)
                } else {
                    1.0
                };
                let latent_inv_var =
                    compute_inverse_variance_row_weights(off_indices, y_rows, &latent_rows);
                let latent_raw_mean = latent_rows.iter().map(|&r| latent_inv_var[r]).sum::<f64>()
                    / (latent_rows.len() as f64);
                let latent_scale = if latent_raw_mean > 0.0 {
                    target_latent_mean / latent_raw_mean
                } else {
                    1.0
                };
                for dst in &mut resolved {
                    for &r in &latent_rows {
                        dst[r] = latent_inv_var[r] * latent_scale;
                    }
                }
            }
        }
        used_external = off_indices
            .iter()
            .any(|&s| active_rows.iter().any(|&r| resolved[s][r] > 0.0));
    }

    if !used_external {
        let fallback = compute_inverse_variance_row_weights(off_indices, y_rows, active_rows);
        for dst in &mut resolved {
            for &r in active_rows {
                if !is_unused_architectural_row(r) {
                    dst[r] = fallback[r];
                }
            }
        }
    }

    let mut pos_sum = 0.0_f64;
    let mut pos_cnt = 0_usize;
    for &s in off_indices {
        for &r in active_rows {
            let w = resolved[s][r];
            if w > 0.0 {
                pos_sum += w;
                pos_cnt += 1;
            }
        }
    }
    if pos_cnt > 0 && pos_sum > 0.0 {
        let norm_scale = (pos_cnt as f64) / pos_sum;
        for dst in &mut resolved {
            for &r in active_rows {
                dst[r] *= norm_scale;
            }
        }
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_row_weights_sanitization_nullspace_and_latent_fallback() {
        let mut y_rows = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; 3];
        y_rows[1][0] = 0.02;
        y_rows[1][1] = 20.0;
        y_rows[1][45] = 0.05;
        y_rows[2][0] = -0.02;
        y_rows[2][1] = -20.0;
        y_rows[2][45] = -0.05;
        let off = [1_usize, 2_usize];
        let active = [0_usize, 1_usize, 45_usize];

        // 1. None fallback gives inverse-variance scaling with global active mean == 1.0.
        let inv = resolve_normalized_row_weights(3, &off, &y_rows, &active, None).unwrap();
        assert!(inv[1][0] > inv[1][1] * 1_000.0);
        assert!(inv[1][45] > inv[1][1] * 100.0);
        let inv_ref = &inv;
        let mean_pos: f64 = off
            .iter()
            .flat_map(|&s| active.iter().map(move |&r| inv_ref[s][r]))
            .sum::<f64>()
            / ((off.len() * active.len()) as f64);
        assert!((mean_pos - 1.0).abs() < 1.0e-12);

        // 2. Stage-slot sensitivities preserve 0.0/NaN/-inf nullspace clamping in [0..31]
        //    WITHOUT accidentally zeroing active latent row 45 in [33..67].
        let mut stage_w = vec![[0.0_f64; STAGE_TARGET_SLOTS]; 3];
        stage_w[1][0] = 4.0;
        stage_w[1][1] = -3.0;
        stage_w[2][0] = f64::INFINITY;
        stage_w[2][1] = f64::NAN;
        let rw_stage = RowSensitivityWeights::from_stage_slot_sensitivities(stage_w);
        let res_stage =
            resolve_normalized_row_weights(3, &off, &y_rows, &active, Some(&rw_stage)).unwrap();
        assert!(res_stage[1][0] > 0.0);
        assert_eq!(res_stage[1][1], 0.0);
        assert_eq!(res_stage[2][0], 0.0);
        assert_eq!(res_stage[2][1], 0.0);
        assert!(res_stage[1][45] > 0.0 && res_stage[2][45] > 0.0);

        // 3. Mismatched sample length returns InvalidControlSpec.
        let bad = RowSensitivityWeights::from_row_scales(2, [1.0; GRA_OUT_DELTA_DIM]);
        assert!(matches!(
            resolve_normalized_row_weights(3, &off, &y_rows, &active, Some(&bad)),
            Err(TrainError::InvalidControlSpec { .. })
        ));
    }
}
