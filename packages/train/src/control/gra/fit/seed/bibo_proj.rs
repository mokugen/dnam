//! Parameter sanitization, `f32` mirror quantization, and `O(P+M)` BIBO convex-hull
//! row projection for `Stage C` `GRA` parameters.

use dnam_vm::control::STAGE_TARGET_SLOTS;

use crate::control::stability::StageTargetBounds;
use crate::error::TrainError;

use super::super::super::bibo::{GraBiboReport, audit_gra_bibo_hull_12ch};
use super::super::super::model::{
    GRA_MAX_M, GRA_NUM_EDGES, GRA_NUM_OP_T_MODS, GRA_OUT_DELTA_DIM, GraParams, PADE_DEN_MAX,
    PADE_DEN_MIN, canonicalize_zero_f64,
};

const BIBO_SAFETY_MARGIN: f64 = 0.999_5;

const _: () = assert!(BIBO_SAFETY_MARGIN > 0.0 && BIBO_SAFETY_MARGIN < 1.0);

pub(in super::super) fn sanitize_gra_params(params: &mut GraParams) {
    let clean_slice = |s: &mut [f64]| {
        for v in s {
            *v = if v.is_finite() {
                canonicalize_zero_f64(*v)
            } else {
                0.0
            };
        }
    };
    for row in &mut params.w_in {
        clean_slice(row);
    }
    for row in &mut params.w_g {
        clean_slice(row);
    }
    for row in &mut params.w_v {
        clean_slice(row);
    }
    for row in &mut params.w_o {
        clean_slice(row);
    }
    for row in &mut params.w_den {
        clean_slice(row);
        for v in row {
            *v = v.clamp(PADE_DEN_MIN, PADE_DEN_MAX);
        }
    }
    for row in &mut params.w_num {
        clean_slice(row);
    }
    for row in &mut params.v_proto {
        clean_slice(row);
    }
    for row in &mut params.w_rat_direct {
        clean_slice(row);
    }
    params.v_proto[0] = [0.0; GRA_OUT_DELTA_DIM];
    for k in 1..GRA_MAX_M {
        params.v_proto[k][31] = 0.0;
        params.v_proto[k][32] = 0.0;
    }
    params.w_rat_direct[31] = [0.0; GRA_MAX_M];
    params.w_rat_direct[32] = [0.0; GRA_MAX_M];
}

pub(in super::super) fn quantize_params_f32_mirror(params: &mut GraParams) {
    sanitize_gra_params(params);
    let quant_slice = |s: &mut [f64]| {
        for v in s {
            *v = canonicalize_zero_f64(f64::from(*v as f32));
        }
    };
    for row in &mut params.w_in {
        quant_slice(row);
    }
    for row in &mut params.w_g {
        quant_slice(row);
    }
    for row in &mut params.w_v {
        quant_slice(row);
    }
    for row in &mut params.w_o {
        quant_slice(row);
    }
    for row in &mut params.w_den {
        quant_slice(row);
    }
    for row in &mut params.w_num {
        quant_slice(row);
    }
    for row in &mut params.v_proto {
        quant_slice(row);
    }
    for row in &mut params.w_rat_direct {
        quant_slice(row);
    }
    params.v_proto[0] = [0.0; GRA_OUT_DELTA_DIM];
}

pub(in super::super) fn row_bibo_interval(
    r: usize,
    stage_bounds: &StageTargetBounds,
) -> (f64, f64) {
    if r < STAGE_TARGET_SLOTS {
        (stage_bounds.min[r], stage_bounds.max[r])
    } else if r == 32 {
        (stage_bounds.min[31], stage_bounds.max[31])
    } else if (45..45 + GRA_NUM_EDGES).contains(&r) {
        (-1.0, 1.0)
    } else if (51..51 + GRA_NUM_OP_T_MODS).contains(&r) {
        (-4.0, 4.0)
    } else {
        (-16.0, 16.0)
    }
}

pub(in super::super) fn enforce_bibo_hull_projection(
    params: &mut GraParams,
    stage_bounds: &StageTargetBounds,
) -> Result<GraBiboReport, TrainError> {
    let (_, _, m, _) = params.profile.dims();
    let mut report = audit_gra_bibo_hull_12ch(params, stage_bounds, [0.0; 4], [0.0; 4], [1.0; 4]);
    if report.is_bibo_safe {
        return Ok(report);
    }

    for &r in &report.violating_slots {
        let (lo_lim, hi_lim) = row_bibo_interval(r, stage_bounds);
        let t_min = report.total_min[r];
        let t_max = report.total_max[r];
        if !t_min.is_finite() || !t_max.is_finite() || lo_lim >= hi_lim {
            for k in 1..m {
                params.v_proto[k][r] = 0.0;
            }
            params.w_rat_direct[r] = [0.0; GRA_MAX_M];
            params.dyn_gate.dyn_to_out[r] = [0.0; 8];
            params.dyn_gate.dyn_to_out_lfo_ext[r] = [0.0; 4];
            continue;
        }
        let mut scale = 1.0_f64;
        if t_min < lo_lim {
            scale = scale.min(if lo_lim >= 0.0 || t_min == 0.0 {
                0.0
            } else {
                lo_lim / t_min
            });
        }
        if t_max > hi_lim {
            scale = scale.min(if hi_lim <= 0.0 || t_max == 0.0 {
                0.0
            } else {
                hi_lim / t_max
            });
        }
        let safe_scale = if scale.is_finite() && scale > 0.0 {
            (scale * BIBO_SAFETY_MARGIN).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for k in 1..m {
            params.v_proto[k][r] = canonicalize_zero_f64(params.v_proto[k][r] * safe_scale);
        }
        for k in 0..m {
            params.w_rat_direct[r][k] =
                canonicalize_zero_f64(params.w_rat_direct[r][k] * safe_scale);
        }
        for w in &mut params.dyn_gate.dyn_to_out[r] {
            *w = canonicalize_zero_f64(*w * safe_scale);
        }
        for w in &mut params.dyn_gate.dyn_to_out_lfo_ext[r] {
            *w = canonicalize_zero_f64(*w * safe_scale);
        }
    }

    report = audit_gra_bibo_hull_12ch(params, stage_bounds, [0.0; 4], [0.0; 4], [1.0; 4]);
    if !report.is_bibo_safe {
        return Err(TrainError::AuditViolation {
            context: "fit_and_pack_gra_audited",
            detail: "GRA O(P+M) BIBO convex hull remained unsafe after row projection",
        });
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::super::super::super::model::GraTierProfile;
    use super::*;

    #[test]
    fn test_sanitize_quantize_and_bibo_projection_branches() {
        let mut params = GraParams::zeros(GraTierProfile::Lite, 4);
        params.w_in[0][0] = f64::NAN;
        params.w_in[0][1] = -0.0;
        params.w_den[0][0] = 100.0;
        params.w_den[0][1] = -5.0;
        params.v_proto[0][0] = 5.0;
        params.v_proto[1][31] = 2.0;
        params.v_proto[1][32] = 3.0;
        params.w_rat_direct[31][0] = 1.0;
        params.w_rat_direct[32][0] = 1.0;
        sanitize_gra_params(&mut params);
        assert_eq!(params.w_in[0][0], 0.0);
        assert!(!params.w_in[0][1].is_sign_negative());
        assert_eq!(params.w_den[0][0], PADE_DEN_MAX);
        assert_eq!(params.w_den[0][1], PADE_DEN_MIN);
        assert_eq!(params.v_proto[0][0], 0.0);
        assert_eq!(params.v_proto[1][31], 0.0);
        assert_eq!(params.w_rat_direct[32][0], 0.0);

        params.w_in[0][2] = 1.0 / 3.0;
        quantize_params_f32_mirror(&mut params);
        assert_eq!(params.w_in[0][2], f64::from((1.0_f64 / 3.0) as f32));

        let bounds = StageTargetBounds::canonical_v4(true, 16.0);
        assert_eq!(
            row_bibo_interval(32, &bounds),
            (bounds.min[31], bounds.max[31])
        );
        assert_eq!(row_bibo_interval(35, &bounds), (-16.0, 16.0));
        assert_eq!(row_bibo_interval(46, &bounds), (-1.0, 1.0));
        assert_eq!(row_bibo_interval(52, &bounds), (-4.0, 4.0));

        // Violate both lower and upper BIBO limits on rows 0, 46, and 52 -> row projection scales down.
        let mut unsafe_p = GraParams::zeros(GraTierProfile::Lite, 4);
        unsafe_p.v_proto[1][0] = 250.0;
        unsafe_p.w_rat_direct[46][0] = -40.0;
        unsafe_p.dyn_gate.dyn_to_out[52][0] = 20.0;
        unsafe_p.dyn_gate.dyn_to_out_lfo_ext[52][0] = 10.0;
        let rep = enforce_bibo_hull_projection(&mut unsafe_p, &bounds).unwrap();
        assert!(rep.is_bibo_safe);

        // Non-finite weights in `dyn_gate` trigger zeroing; inverted `bounds` fail with AuditViolation.
        let mut nan_p = GraParams::zeros(GraTierProfile::Lite, 4);
        nan_p.dyn_gate.dyn_to_out[2][0] = f64::NAN;
        let rep_nan = enforce_bibo_hull_projection(&mut nan_p, &bounds).unwrap();
        assert!(rep_nan.is_bibo_safe);

        let mut bad_bounds = bounds;
        bad_bounds.min[3] = 2.0;
        bad_bounds.max[3] = 1.0;
        let mut inv_p = GraParams::zeros(GraTierProfile::Lite, 4);
        inv_p.v_proto[1][3] = 5.0;
        assert!(matches!(
            enforce_bibo_hull_projection(&mut inv_p, &bad_bounds),
            Err(TrainError::AuditViolation { .. })
        ));
    }
}
