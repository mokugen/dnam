//! Differentiable `Stage C` `ControlBus v4 (GRA)` fitter, prototype seeder,
//! `O(P+M)` BIBO hull projector, and co-resident `CP1` + `"GRA0"`/`"GRA\0"` wire packer
//! (`ref[dsp.ctrl.gra.rational-and-entmax]`, `ref[dsp.ctrl.gra.bibo-convex-hull]`).

mod seed;
mod solver;
mod weights;

pub use weights::{RowSensitivityWeights, resolve_normalized_row_weights};

use dnam_vm::bin::TempoSyncEntryWire;
use dnam_vm::control::{ControlClampDescriptor, STAGE_TARGET_SLOTS};

use crate::control::clamp::{ControlKindSpec, ControlSpec, Phase1ClampOutput};
use crate::control::cp1::{
    Cp1ControlSample, Cp1FitConfig, Cp1WireBundle, fit_and_pack_cp1_audited,
};
use crate::control::stability::StageTargetBounds;
use crate::error::TrainError;

use super::bibo::GraBiboReport;
use super::model::{
    GRA_MAX_XI, GRA_NUM_EDGES, GRA_NUM_OP_T_MODS, GRA_OUT_DELTA_DIM, GRA_Z_STAGE_DIM, GraParams,
    GraTierProfile, GraUnrotatedBasis,
};
use super::wire::pack_gra_into_wire;
use solver::fit_single_gra_tier;

const RAT_RIDGE_WEIGHT: f64 = 1.0e-7;

const _: () = assert!(GRA_OUT_DELTA_DIM == 67);

/// One Stage C calibration sample carrying full `67-D` `GRA` delta targets alongside physical
/// control coordinates (`ref[dsp.ctrl.gra.rational-and-entmax]`).
#[derive(Clone, Debug, PartialEq)]
pub struct GraControlSample {
    /// Physical parameter coordinates matching `specs` order.
    pub phys_controls: Vec<f32>,
    /// Active discrete switch option index per control (`0` for continuous ranges).
    pub switch_options: Vec<u8>,
    /// Base `Lite` `32`-slot `stage_targets` delta from `StarCenter`.
    pub stage_targets_base: [f64; STAGE_TARGET_SLOTS],
    /// Optional `Ultra` additive delta on `stage_targets`.
    pub stage_targets_ultra_delta: Option<[f64; STAGE_TARGET_SLOTS]>,
    /// Base `Lite` `8`-D `z_stage` core latent modulation delta.
    pub z_stage_base: [f64; GRA_Z_STAGE_DIM],
    /// Optional `Ultra` additive delta on `z_stage`.
    pub z_stage_ultra_delta: Option<[f64; GRA_Z_STAGE_DIM]>,
    /// Base `Lite` `6`-D crossbar `g_edge` modulation delta.
    pub g_edge_base: [f64; GRA_NUM_EDGES],
    /// Optional `Ultra` additive delta on `g_edge`.
    pub g_edge_ultra_delta: Option<[f64; GRA_NUM_EDGES]>,
    /// Base `Lite` `16`-D `Op-T` quadrature tap modulation delta.
    pub op_t_q_base: [f64; GRA_NUM_OP_T_MODS],
    /// Optional `Ultra` additive delta on `op_t_q`.
    pub op_t_q_ultra_delta: Option<[f64; GRA_NUM_OP_T_MODS]>,
}

impl GraControlSample {
    /// Promotes a `32`-slot [`Cp1ControlSample`] into a [`GraControlSample`] with zero higher-dim latents.
    #[must_use]
    pub fn from_cp1(sample: &Cp1ControlSample) -> Self {
        Self {
            phys_controls: sample.phys_controls.clone(),
            switch_options: sample.switch_options.clone(),
            stage_targets_base: sample.stage_targets_base,
            stage_targets_ultra_delta: sample.stage_targets_ultra_delta,
            z_stage_base: [0.0; GRA_Z_STAGE_DIM],
            z_stage_ultra_delta: None,
            g_edge_base: [0.0; GRA_NUM_EDGES],
            g_edge_ultra_delta: None,
            op_t_q_base: [0.0; GRA_NUM_OP_T_MODS],
            op_t_q_ultra_delta: None,
        }
    }

    fn as_cp1_sample(&self) -> Cp1ControlSample {
        Cp1ControlSample {
            phys_controls: self.phys_controls.clone(),
            switch_options: self.switch_options.clone(),
            stage_targets_base: self.stage_targets_base,
            stage_targets_ultra_delta: self.stage_targets_ultra_delta,
        }
    }

    fn target_vec67_base(&self) -> [f64; GRA_OUT_DELTA_DIM] {
        let mut out = [0.0_f64; GRA_OUT_DELTA_DIM];
        out[..STAGE_TARGET_SLOTS].copy_from_slice(&self.stage_targets_base);
        out[31] = 0.0;
        out[32] = 0.0;
        out[33..33 + GRA_Z_STAGE_DIM].copy_from_slice(&self.z_stage_base);
        out[45..45 + GRA_NUM_EDGES].copy_from_slice(&self.g_edge_base);
        out[51..51 + GRA_NUM_OP_T_MODS].copy_from_slice(&self.op_t_q_base);
        out
    }

    fn target_vec67_ultra_delta(&self) -> [f64; GRA_OUT_DELTA_DIM] {
        let mut out = [0.0_f64; GRA_OUT_DELTA_DIM];
        if let Some(st) = self.stage_targets_ultra_delta {
            out[..STAGE_TARGET_SLOTS].copy_from_slice(&st);
            out[31] = 0.0;
        }
        if let Some(zs) = self.z_stage_ultra_delta {
            out[33..33 + GRA_Z_STAGE_DIM].copy_from_slice(&zs);
        }
        if let Some(ge) = self.g_edge_ultra_delta {
            out[45..45 + GRA_NUM_EDGES].copy_from_slice(&ge);
        }
        if let Some(oq) = self.op_t_q_ultra_delta {
            out[51..51 + GRA_NUM_OP_T_MODS].copy_from_slice(&oq);
        }
        out
    }

    fn target_vec67_ultra_total(&self) -> [f64; GRA_OUT_DELTA_DIM] {
        let base = self.target_vec67_base();
        let delta = self.target_vec67_ultra_delta();
        core::array::from_fn(|r| {
            if r == 31 || r == 32 || (41..45).contains(&r) {
                0.0
            } else {
                base[r] + delta[r]
            }
        })
    }

    fn validate_finite(&self, num_controls: usize) -> Result<(), TrainError> {
        if self.phys_controls.len() != num_controls || self.switch_options.len() != num_controls {
            return Err(TrainError::InvalidControlSpec {
                context: "fit_and_pack_gra_audited",
                detail: "control vector length mismatch in GraControlSample",
            });
        }
        if self.phys_controls.iter().any(|v| !v.is_finite())
            || self.stage_targets_base.iter().any(|v| !v.is_finite())
            || self
                .stage_targets_ultra_delta
                .is_some_and(|st| st.iter().any(|v| !v.is_finite()))
            || self.z_stage_base.iter().any(|v| !v.is_finite())
            || self
                .z_stage_ultra_delta
                .is_some_and(|zs| zs.iter().any(|v| !v.is_finite()))
            || self.g_edge_base.iter().any(|v| !v.is_finite())
            || self
                .g_edge_ultra_delta
                .is_some_and(|ge| ge.iter().any(|v| !v.is_finite()))
            || self.op_t_q_base.iter().any(|v| !v.is_finite())
            || self
                .op_t_q_ultra_delta
                .is_some_and(|oq| oq.iter().any(|v| !v.is_finite()))
        {
            return Err(TrainError::NonFiniteInput {
                context: "fit_and_pack_gra_audited.samples",
            });
        }
        Ok(())
    }
}

/// Configuration for [`fit_and_pack_gra_audited`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraFitConfig {
    /// Trust-region radius for `ControlBus` blockwise 4-D clipping (`>= 0.25`).
    pub trust_radius_mh: f32,
    /// Fit additive `Ultra` `GRA` network alongside base `Lite` network.
    pub fit_ultra: bool,
    /// Maximum Adam + alternating ridge epochs per tier.
    pub max_epochs: usize,
    /// Base Adam step size for latent `SwiGLU` and Padé-[1/1] parameters.
    pub lr: f64,
    /// Ridge penalty for global rational-direct head weights.
    pub ridge_lambda: f64,
    /// Crossbar coupling stability bound selector (`true` = `5.0`-sample floor).
    pub stability_crossbar_coupled: bool,
    /// Minimum declared delay floor in samples.
    pub min_tau_samp: f64,
}

impl Default for GraFitConfig {
    fn default() -> Self {
        Self {
            trust_radius_mh: 4.0,
            fit_ultra: true,
            max_epochs: 150,
            lr: 0.03,
            ridge_lambda: RAT_RIDGE_WEIGHT,
            stability_crossbar_coupled: true,
            min_tau_samp: 5.0,
        }
    }
}

/// Fitted, `O(P+M)` BIBO-certified, and wire-packed `ControlBus v4 (GRA)` + co-resident `CP1` bundle.
#[derive(Clone, Debug)]
pub struct GraWireBundle {
    /// Packed `Arena0ControlBusWire`, `Arena3ControlBusWire`, and combined `CP1`+`GRA` overflow stream.
    pub cp1: Cp1WireBundle,
    /// Audited base `GRA` parameter tensor (`GraTierProfile::Lite`).
    pub gra_base: GraParams,
    /// Optional audited `Ultra` delta `GRA` parameter tensor (`GraTierProfile::Ultra`).
    pub gra_ultra: Option<GraParams>,
    /// `O(P+M)` convex-hull BIBO report for base `GRA` under `max_q3 = [1.0; 4]`.
    pub bibo_base: GraBiboReport,
    /// `O(P+M)` convex-hull BIBO report for `Ultra` delta `GRA`.
    pub bibo_ultra: Option<GraBiboReport>,
    /// Sample MSE across active rows for base `GRA`.
    pub fit_mse_base: f64,
    /// Sample MSE across active rows for `Ultra` delta `GRA`.
    pub fit_mse_ultra: f64,
}

/// Fits both co-resident `CP1` (`cp1_dir` / `"CP1\0"` for `SO(4)` `z_head[0..4]`) and `ControlBus v4
/// (GRA)` (`"GRA0"` inline / `"GRA\0"` overflow) from Stage C calibrated targets using automatic
/// inverse-variance row scaling, enforces `O(P+M)` `12`-channel BIBO bounds under `max_q3 = [1.0; 4]`,
/// and packs the dual wire payload cleanly.
pub fn fit_and_pack_gra_audited(
    specs: &[ControlSpec],
    phase1: &Phase1ClampOutput,
    samples: &[GraControlSample],
    tsyn: &[TempoSyncEntryWire],
    cfg: GraFitConfig,
) -> Result<GraWireBundle, TrainError> {
    fit_and_pack_gra_audited_with_weights(specs, phase1, samples, tsyn, cfg, None)
}

/// Fits both co-resident `CP1` and `ControlBus v4 (GRA)` with explicit diagonal acoustic-sensitivity
/// or row-scale [`RowSensitivityWeights`], falling back to inverse-variance row scaling where
/// external weights are omitted.
pub fn fit_and_pack_gra_audited_with_weights(
    specs: &[ControlSpec],
    phase1: &Phase1ClampOutput,
    samples: &[GraControlSample],
    tsyn: &[TempoSyncEntryWire],
    cfg: GraFitConfig,
    row_weights: Option<&RowSensitivityWeights>,
) -> Result<GraWireBundle, TrainError> {
    if !cfg.trust_radius_mh.is_finite() || cfg.trust_radius_mh <= 0.0 {
        return Err(TrainError::NonFiniteInput {
            context: "fit_and_pack_gra_audited.trust_radius_mh",
        });
    }
    if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda < 0.0 || !cfg.lr.is_finite() {
        return Err(TrainError::NonFiniteInput {
            context: "fit_and_pack_gra_audited.lr_ridge",
        });
    }
    if specs.is_empty() || phase1.wire_descriptors.len() != specs.len() {
        return Err(TrainError::InvalidControlSpec {
            context: "fit_and_pack_gra_audited",
            detail: "specs/phase1 descriptor count mismatch",
        });
    }
    if samples.is_empty() {
        return Err(TrainError::InvalidControlSpec {
            context: "fit_and_pack_gra_audited",
            detail: "samples must be non-empty",
        });
    }
    for s in samples {
        s.validate_finite(specs.len())?;
    }

    let cp1_samples: Vec<Cp1ControlSample> = samples
        .iter()
        .map(GraControlSample::as_cp1_sample)
        .collect();
    let cp1_cfg = Cp1FitConfig {
        trust_radius_mh: cfg.trust_radius_mh,
        fit_ultra: cfg.fit_ultra,
        ..Cp1FitConfig::default()
    };
    let mut cp1 = fit_and_pack_cp1_audited(specs, phase1, &cp1_samples, tsyn, cp1_cfg)?;

    let (xi_dim, xi_rows) = build_unrotated_basis_rows(specs, phase1, samples);
    let y_base_rows: Vec<[f64; GRA_OUT_DELTA_DIM]> = samples
        .iter()
        .map(GraControlSample::target_vec67_base)
        .collect();
    let stage_bounds =
        StageTargetBounds::canonical_v4(cfg.stability_crossbar_coupled, cfg.min_tau_samp);

    let (gra_base, bibo_base, fit_mse_base) = fit_single_gra_tier(
        GraTierProfile::Lite,
        xi_dim,
        &xi_rows,
        &y_base_rows,
        row_weights,
        &stage_bounds,
        cfg,
    )?;

    let y_ultra_delta_rows: Vec<[f64; GRA_OUT_DELTA_DIM]> = samples
        .iter()
        .map(GraControlSample::target_vec67_ultra_delta)
        .collect();
    let has_ultra_delta = y_ultra_delta_rows
        .iter()
        .any(|row| row.iter().any(|&v| v.abs() > 1.0e-12));
    let base_nonempty = y_base_rows
        .iter()
        .any(|row| row.iter().any(|&v| v.abs() > 1.0e-12));
    let (lite_d, _, lite_m, _) = GraTierProfile::Lite.dims();
    let fit_ultra = cfg.fit_ultra
        && (has_ultra_delta || (base_nonempty && (xi_dim > lite_d || samples.len() > lite_m)));

    let (gra_ultra, bibo_ultra, fit_mse_ultra) = if fit_ultra {
        let y_ultra_total_rows: Vec<[f64; GRA_OUT_DELTA_DIM]> = samples
            .iter()
            .map(GraControlSample::target_vec67_ultra_total)
            .collect();
        let (u_params, u_bibo, u_mse) = fit_single_gra_tier(
            GraTierProfile::Ultra,
            xi_dim,
            &xi_rows,
            &y_ultra_total_rows,
            row_weights,
            &stage_bounds,
            cfg,
        )?;
        (Some(u_params), Some(u_bibo), u_mse)
    } else {
        (None, None, 0.0)
    };

    pack_gra_into_wire(
        Some(&gra_base),
        gra_ultra.as_ref(),
        &mut cp1.arena0_cb,
        &mut cp1.arena3_cb,
        &mut cp1.cp1_overflow,
    )?;

    Ok(GraWireBundle {
        cp1,
        gra_base,
        gra_ultra,
        bibo_base,
        bibo_ultra,
        fit_mse_base,
        fit_mse_ultra,
    })
}

fn build_unrotated_basis_rows(
    specs: &[ControlSpec],
    phase1: &Phase1ClampOutput,
    samples: &[GraControlSample],
) -> (usize, Vec<[f64; GRA_MAX_XI]>) {
    let descriptors: Vec<ControlClampDescriptor> = phase1
        .wire_descriptors
        .iter()
        .map(ControlClampDescriptor::from_wire)
        .collect();
    let mut xi_dim = 0_usize;
    let mut xi_rows = Vec::with_capacity(samples.len());
    for s in samples {
        let mut norm_vals = vec![0.0_f32; specs.len()];
        for (p, spec) in specs.iter().enumerate() {
            if matches!(spec.kind, ControlKindSpec::Range { .. }) {
                norm_vals[p] = descriptors[p]
                    .clamp_and_normalize(s.phys_controls[p], &s.switch_options)
                    .1;
            }
        }
        let basis =
            GraUnrotatedBasis::from_descriptors(&descriptors, &norm_vals, &s.switch_options);
        xi_dim = xi_dim.max(basis.len);
        let mut row = [0.0_f64; GRA_MAX_XI];
        let copy_len = basis.len.min(GRA_MAX_XI);
        row[..copy_len].copy_from_slice(&basis.xi[..copy_len]);
        xi_rows.push(row);
    }
    (xi_dim.max(1), xi_rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::clamp::{ControlKindSpec, StageStabilityConstraint, audit_phase1_controls};
    use dnam_vm::Tier;
    use dnam_vm::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin};
    use dnam_vm::control::ControlBus;
    use dnam_vm::control::cp1::decode_cp1_contributors;
    use dnam_vm::math::DefaultMathBackend;

    fn make_range(min: f64, max: f64) -> ControlSpec {
        ControlSpec {
            kind: ControlKindSpec::Range {
                declared_min: min,
                declared_max: max,
                default_val: 0.5 * (min + max),
                obs_min: min,
                obs_max: max,
                unique_values: 5,
                lobatto_anchors: [min as f32, (0.5 * (min + max)) as f32, max as f32],
            },
        }
    }

    #[test]
    fn test_fit_gra_preserves_starcenter_0ulp_co_resident_cp1_and_bilinear_p16_corners() {
        let mut specs: Vec<ControlSpec> = (0..14).map(|_| make_range(-1.0, 1.0)).collect();
        specs.push(ControlSpec {
            kind: ControlKindSpec::Switch {
                num_options: 3,
                default_opt: 0,
                declared_mask: 0b111,
                observed_mask: 0b111,
            },
        });
        specs.push(ControlSpec {
            kind: ControlKindSpec::Switch {
                num_options: 3,
                default_opt: 1,
                declared_mask: 0b111,
                observed_mask: 0b111,
            },
        });
        let phase1 = audit_phase1_controls(&specs, &StageStabilityConstraint::default()).unwrap();

        let make_pt = |r0: f32, r1: f32, r13: f32, sw14: u8, sw15: u8| {
            let mut phys = vec![0.0_f32; 16];
            phys[0] = r0;
            phys[1] = r1;
            phys[13] = r13;
            let mut sw = vec![0_u8; 16];
            sw[14] = sw14;
            sw[15] = sw15;
            let mut s = GraControlSample {
                phys_controls: phys,
                switch_options: sw,
                stage_targets_base: [0.0; 32],
                stage_targets_ultra_delta: None,
                z_stage_base: [0.0; 8],
                z_stage_ultra_delta: None,
                g_edge_base: [0.0; 6],
                g_edge_ultra_delta: None,
                op_t_q_base: [0.0; 16],
                op_t_q_ultra_delta: None,
            };
            s.stage_targets_base[0] = 0.35 * f64::from(r0) + 0.25 * f64::from(r0 * r1);
            s.stage_targets_base[1] = 0.10 * f64::from(r1) - 0.08 * f64::from(r13);
            s.stage_targets_base[10] = if sw14 == 2 {
                -0.5
            } else if sw14 == 1 {
                0.4
            } else {
                0.0
            };
            s.stage_targets_base[11] = if sw15 == 0 {
                -0.35
            } else if sw15 == 2 {
                0.45
            } else {
                0.0
            };
            s.z_stage_base[0] = 0.5 * f64::from(r0 * r1);
            s.g_edge_base[2] = 0.25 * f64::from(r13);
            s.op_t_q_base[5] = 0.35 * f64::from(r0);
            s
        };

        let mut samples = vec![make_pt(0.0, 0.0, 0.0, 0, 1)];
        for &r0 in &[-1.0_f32, -0.5, 0.5, 1.0] {
            for &r1 in &[-1.0_f32, 0.0, 1.0] {
                samples.push(make_pt(r0, r1, 0.0, 0, 1));
            }
        }
        for &r13 in &[-1.0_f32, 1.0] {
            samples.push(make_pt(0.5, -0.5, r13, 0, 1));
        }
        for sw14 in 0..3_u8 {
            for sw15 in 0..3_u8 {
                samples.push(make_pt(0.0, 0.0, 0.0, sw14, sw15));
            }
        }

        let bundle =
            fit_and_pack_gra_audited(&specs, &phase1, &samples, &[], GraFitConfig::default())
                .unwrap();
        assert!(bundle.bibo_base.is_bibo_safe);
        assert!(bundle.fit_mse_base < 2.5e-3, "mse={}", bundle.fit_mse_base);

        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.control_bus_lite = bundle.cp1.arena0_cb;
        a0.control_bus_lite.tank_dry_mix_fp16 =
            zerocopy::byteorder::little_endian::U16::new(dnam_kernels::f32_to_fp16(1.0));
        let bin = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: 0.999_345_7,
            tail_time_ms: 40.0,
            ro_pole_48k: 0.9,
            switch_xfade_samples: 64,
            content_hash_prefix: [1; 8],
            controls: &phase1.wire_descriptors,
            cp1_overflow: &bundle.cp1.cp1_overflow,
            tsyn: &bundle.cp1.tsyn,
            cext: None,
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let view = DnamBinView::parse(&bin).unwrap();
        let mut bus =
            ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&view, Tier::Lite, 48_000.0)
                .unwrap();
        bus.eval_static_and_snap_if_dirty();
        assert_eq!(bus.stage_targets, [0.0; 32]);

        bus.set_control_physical(0, 1.0).unwrap();
        bus.set_control_physical(1, -1.0).unwrap();
        bus.eval_static_and_snap_if_dirty();
        assert!(
            (bus.stage_targets[0] - 0.10).abs() < 0.05,
            "s0_had={}",
            bus.stage_targets[0]
        );
        assert!(
            (bus.stage_targets[1] + 0.10).abs() < 0.05,
            "s1_had={}",
            bus.stage_targets[1]
        );
        bus.set_control_physical(13, 1.0).unwrap();
        bus.set_control_physical(14, 2.0).unwrap();
        bus.set_control_physical(15, 0.0).unwrap();
        bus.eval_static_and_snap_if_dirty();
        assert!(
            (bus.stage_targets[0] - 0.10).abs() < 0.08,
            "s0={}",
            bus.stage_targets[0]
        );
        assert!(
            (bus.stage_targets[1] + 0.18).abs() < 0.08,
            "s1={}",
            bus.stage_targets[1]
        );
        assert!(
            (bus.stage_targets[10] + 0.5).abs() < 0.30,
            "s10={}",
            bus.stage_targets[10]
        );

        let specs2 = vec![make_range(0.0, 10.0), make_range(-1.0, 1.0)];
        let p2 = audit_phase1_controls(&specs2, &StageStabilityConstraint::default()).unwrap();
        let mut s2_star = GraControlSample {
            phys_controls: vec![5.0, 0.0],
            switch_options: vec![0, 0],
            stage_targets_base: [0.0; 32],
            stage_targets_ultra_delta: None,
            z_stage_base: [0.0; 8],
            z_stage_ultra_delta: None,
            g_edge_base: [0.0; 6],
            g_edge_ultra_delta: None,
            op_t_q_base: [0.0; 16],
            op_t_q_ultra_delta: None,
        };
        let mut s2_off = s2_star.clone();
        s2_off.phys_controls = vec![8.0, 1.0];
        s2_off.stage_targets_base[2] = 0.8;
        s2_star.stage_targets_base[31] = 0.0;
        let b2 = fit_and_pack_gra_audited(
            &specs2,
            &p2,
            &[s2_star.clone(), s2_off.clone()],
            &[],
            GraFitConfig::default(),
        )
        .unwrap();
        assert!(b2.cp1.arena0_cb.cp1_dir.cp1_dir_count.get() > 0);
        let mut slots = [dnam_vm::control::Cp1ContributorSlot::zero(); 8];
        let cnt =
            decode_cp1_contributors(&b2.cp1.arena0_cb, None, &b2.cp1.cp1_overflow, 2, &mut slots)
                .unwrap();
        assert!(cnt > 0 && cnt <= 8);

        // Verify `Tier::Ultra` fits `y_base + y_ultra_delta` (not delta-only) when `stage_targets_ultra_delta` is active.
        let mut u_star = s2_star.clone();
        let mut u_off = s2_off.clone();
        u_off.stage_targets_ultra_delta = Some([0.0; 32]);
        u_off.stage_targets_ultra_delta.as_mut().unwrap()[0] = 0.25;
        u_star.stage_targets_ultra_delta = Some([0.0; 32]);
        let b_u =
            fit_and_pack_gra_audited(&specs2, &p2, &[u_star, u_off], &[], GraFitConfig::default())
                .unwrap();
        let base_bin = crate::solver::pass5_emit::encode_model_to_dnam_bin(
            &crate::SonaModelF64::new(48_000.0),
            crate::Pass5EmitConfig::default(),
        )
        .unwrap();
        let bv = DnamBinView::parse(&base_bin).unwrap();
        let mut a0_u = *bv.arena0;
        let mut a3_u = *bv.arena3.unwrap();
        a0_u.control_bus_lite = b_u.cp1.arena0_cb;
        a3_u.control_bus_ultra_delta = b_u.cp1.arena3_cb;
        let bin_u = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: bv.header.reference_sample_rate_hz.get(),
            header_flags: bv.header.flags.get(),
            ext_ring_pow2_frames: bv.runtime_meta.ext_ring_pow2_frames,
            ext_ring_lines: bv.runtime_meta.ext_ring_lines,
            ext_ring_format: bv.runtime_meta.ext_ring_format,
            declared_max_delay_48k: bv.runtime_meta.declared_max_delay_48k.get(),
            dc_blocker_pole_5hz: bv.runtime_meta.dc_blocker_pole_5hz.get(),
            tail_time_ms: bv.runtime_meta.tail_time_ms.get(),
            ro_pole_48k: bv.runtime_meta.ro_pole_48k.get(),
            switch_xfade_samples: bv.runtime_meta.switch_xfade_samples.get(),
            content_hash_prefix: bv.runtime_meta.content_hash_prefix,
            controls: &p2.wire_descriptors,
            cp1_overflow: &b_u.cp1.cp1_overflow,
            tsyn: &b_u.cp1.tsyn,
            cext: None,
            arena0: &a0_u,
            arena1: bv.arena1,
            arena2: bv.arena2,
            arena3: Some(&a3_u),
        })
        .unwrap();
        let view_u = DnamBinView::parse(&bin_u).unwrap();
        let mut bus_u =
            ControlBus::<DefaultMathBackend>::from_dnam_bin_owned(&view_u, Tier::Ultra, 48_000.0)
                .unwrap();
        bus_u.set_control_physical(0, 8.0).unwrap();
        bus_u.set_control_physical(1, 1.0).unwrap();
        bus_u.eval_static_and_snap_if_dirty();
        assert!(
            (bus_u.stage_targets[2] - 0.8).abs() < 0.08
                && (bus_u.stage_targets[0] - 0.25).abs() < 0.08,
            "Ultra must preserve base slot2=0.8 alongside delta slot0=0.25, got {:?}",
            &bus_u.stage_targets[..4]
        );
    }
}
