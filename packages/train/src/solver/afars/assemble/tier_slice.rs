//! Prefix-preserving incremental tier-slice (`Full`, `Pro`, `Ultra`) assembly for
//! [`ControlBusAfarsV5Wire`] (`ADR-0030`, `REQ-5.6`, `ref[train.pipeline.control-projection-fit]`).
//!
//! Appends exclusive tier-`t` targets (`owner_tier() == t`) into `target_ids[prev_end..new_end]`
//! while leaving all lower-tier target slots (`0..prev_end`), all `z_head` entries (`sw`,
//! `curves_1d`, `cliques`, `dyn`), all existing curve knot/warp headers, and all lower-tier
//! `terms_1d` / `clique_terms` `0-ULP` untouched. Both progressive `t = 0 -> 1 -> 2 -> 3`
//! Matryoshka training and `< 2 ms` zero-WAV `"CTLC"` Studio re-solves execute this identical
//! tier-causal path so `eval_afars_wire_point_f32(wire_ultra, k, ...)` is `0-ULP` bit-identical
//! to `eval_afars_wire_point_f32(wire_k, k, ...)` for every `k in 0..=3`.

mod fill_layers;

use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_TARGETS, AfarsTargetId, ControlBusAfarsV5Wire};
use zerocopy::byteorder::little_endian::U16;

use crate::control::afars_bibo::{
    AfarsBiboProjectionReport, build_afars_physical_bases_from_model,
    project_afars_wire_bibo_in_place,
};
use crate::error::TrainError;
use crate::solver::model::SonaV5ModelF64;

use super::super::homotopy::PerSettingSolveResult;
use super::super::stem::AfarsControlMeta;
use super::ShiftedSettingView;
use fill_layers::{
    fill_tier_slice_cliques, fill_tier_slice_curves_1d, fill_tier_slice_switch_rows,
};

/// Diagnostic summary returned by [`assemble_afars_tier_slice_preserving_prefix`].
#[derive(Clone, Debug)]
pub struct AfarsTierSliceResult {
    /// Updated BIBO-certified `ControlBusAfarsV5Wire` with tier-`t` slice appended `0-ULP`-safely.
    pub wire: Box<ControlBusAfarsV5Wire>,
    /// Authoritative `< 1.5 us` Bernstein convex-box BIBO report at `tier`.
    pub bibo_report: AfarsBiboProjectionReport,
    /// Slot range `prev_end..new_end` populated for `tier`.
    pub slice_range: core::ops::Range<usize>,
    /// Number of new 1D spline terms appended for `tier`.
    pub added_terms_1d: usize,
    /// Number of new clique terms appended for `tier`.
    pub added_clique_terms: usize,
}

/// Appends exclusive `tier` (`Full`/`Pro`/`Ultra`) target slots onto an already-assembled lower
/// wire while keeping all lower-tier slots (`0..prev_end`), `z_head`, curve knot/warp headers, and
/// lower-tier terms `0-ULP` immutable (`REQ-5.6`).
pub(super) fn append_tier_slice_to_wire_preserving_prefix(
    wire: &mut ControlBusAfarsV5Wire,
    tier: Tier,
    new_target_ids: &[AfarsTargetId],
    shifted_views: &[ShiftedSettingView<'_>],
    meta: &AfarsControlMeta,
) -> Result<(usize, usize), TrainError> {
    let t_u8 = tier.index() as u8;
    if t_u8 == 0 || new_target_ids.is_empty() {
        return Ok((0, 0));
    }
    let prev_end = usize::from(wire.hdr.num_targets);
    let new_end = prev_end + new_target_ids.len();
    if new_end > AFARS_MAX_TARGETS {
        return Err(TrainError::InvalidControlSpec {
            context: "afars.tier_slice",
            detail: "appending tier slice exceeds AFARS_MAX_TARGETS (128)",
        });
    }
    for (offset, &tid) in new_target_ids.iter().enumerate() {
        if !tid.is_valid() || tid.owner_tier() != t_u8 {
            return Err(TrainError::InvalidControlSpec {
                context: "afars.tier_slice",
                detail: "tier slice target_id does not belong exclusively to active tier",
            });
        }
        wire.target_ids[prev_end + offset] = U16::new(tid.0);
    }
    wire.hdr.num_targets = new_end as u8;
    wire.recompute_tier_target_ends()
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.tier_slice",
            detail: "tier slice target_ids violate monotonic tier ordering",
        })?;

    fill_tier_slice_switch_rows(wire, shifted_views, meta, prev_end, new_end);
    let added_1d = fill_tier_slice_curves_1d(wire, shifted_views, meta, prev_end, new_end)?;
    let added_cl =
        fill_tier_slice_cliques(wire, tier.index(), shifted_views, meta, prev_end, new_end);
    wire.validate()
        .map_err(|_| TrainError::InvalidControlSpec {
            context: "afars.tier_slice",
            detail: "tier-sliced ControlBusAfarsV5Wire failed validation",
        })?;
    Ok((added_1d, added_cl))
}

/// Incrementally appends and BIBO-certifies `tier`'s exclusive `AFARS` target slice
/// (`prev_end..new_end`) onto `prev_wire`, installs the updated wire into `model.control_bus`, and
/// preserves `0-ULP` invariance of all lower-tier (`< tier`) targets and `z_head` (`REQ-5.6`).
pub fn assemble_afars_tier_slice_preserving_prefix(
    model: &mut SonaV5ModelF64,
    prev_wire: &ControlBusAfarsV5Wire,
    tier: Tier,
    settings: &[PerSettingSolveResult],
    meta: &AfarsControlMeta,
    absorbed_deltas: &[f64],
) -> Result<AfarsTierSliceResult, TrainError> {
    let prev_end = usize::from(prev_wire.hdr.num_targets);
    let all_target_ids: Vec<AfarsTargetId> = settings
        .first()
        .map(|s| s.target_ids.clone())
        .unwrap_or_default();
    let new_end = all_target_ids.len().min(AFARS_MAX_TARGETS);
    if new_end < prev_end {
        return Err(TrainError::InvalidControlSpec {
            context: "afars.tier_slice",
            detail: "settings target_ids shorter than locked lower-tier prefix",
        });
    }
    for i in 0..prev_end {
        if all_target_ids[i].0 != prev_wire.target_ids[i].get() {
            return Err(TrainError::InvalidControlSpec {
                context: "afars.tier_slice",
                detail: "settings lower-tier target_ids prefix diverged from locked wire",
            });
        }
    }

    let mut wire = Box::new(*prev_wire);
    let new_ids = &all_target_ids[prev_end..new_end];
    let views: Vec<ShiftedSettingView<'_>> = settings
        .iter()
        .filter(|s| s.enabled && s.stem_weight.is_finite() && s.stem_weight > 0.0)
        .map(|s| {
            let mut theta = vec![0.0_f64; new_end];
            let mut diag_prec = vec![1.0e-4_f64; new_end];
            for i in 0..new_end {
                let raw = s.theta_hat_delta.get(i).copied().unwrap_or(0.0);
                let abs = absorbed_deltas.get(i).copied().unwrap_or(0.0);
                theta[i] = raw - abs;
                let mut p = s.hess_diag.get(i).copied().unwrap_or(1.0e-4).max(1.0e-4);
                for row in &s.pullback_b_rows {
                    if let Some(&b) = row.get(i) {
                        p += f64::from(b) * f64::from(b);
                    }
                }
                diag_prec[i] = p;
            }
            let mut z_head = [0.0_f64; 8];
            for (dst, &src) in z_head.iter_mut().zip(&s.z_head_hat_per_strip[0]) {
                *dst = f64::from(src);
            }
            ShiftedSettingView {
                is_sweep: s.is_sweep,
                switch_opts: s.switch_opts,
                u_norm: s.u_norm,
                effective_weight: s.stem_weight,
                theta,
                z_head,
                z_prec: s.z_head_prec[0],
                diag_prec,
                _marker: core::marker::PhantomData,
            }
        })
        .collect();

    let (added_terms_1d, added_clique_terms) =
        append_tier_slice_to_wire_preserving_prefix(&mut wire, tier, new_ids, &views, meta)?;

    let bases = build_afars_physical_bases_from_model(model);
    let min_tau = if model.is_temporal_crossbar_coupled() {
        crate::control::stability::MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        crate::control::stability::MIN_DELAY_STANDALONE_SAMP as f32
    };
    let bibo_report = project_afars_wire_bibo_in_place(
        &mut wire,
        &meta.descriptors,
        tier,
        min_tau,
        Some(&bases),
    )?;
    if !bibo_report.vm_report.is_bibo_safe {
        return Err(TrainError::AuditViolation {
            context: "afars.tier_slice",
            detail: "tier-sliced AFARS wire failed cubic-Bernstein BIBO certification",
        });
    }

    *model.control_bus = *wire;
    model.controls = meta.descriptors.clone();

    Ok(AfarsTierSliceResult {
        wire,
        bibo_report,
        slice_range: prev_end..new_end,
        added_terms_1d,
        added_clique_terms,
    })
}

#[cfg(test)]
mod tests {
    use dnam_kernels::SONA_V5_MAX_STRIPS;
    use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetKind, StripSParam};
    use dnam_vm::control::ControlClampDescriptor;
    use dnam_vm::control::afars::eval_afars_wire_point_f32;

    use super::*;
    use crate::solver::afars::assemble::{
        AfarsAssemblyConfig, assemble_afars_from_solved_settings,
        resolve_afars_from_vault_ctlc_zero_wav,
    };
    use crate::solver::afars::ctlc_capsule::{
        AfarsCtlcBuildInput, AfarsCtlcCapsuleWire, CTLC_FLAG_ENABLED, CTLC_FLAG_REFERENCE_PIVOT,
    };
    use crate::solver::afars::stem::compute_board_digest;

    fn mk_setting(
        idx: u16,
        is_star: bool,
        sw: [u8; 16],
        u: [f32; 16],
        tids: &[AfarsTargetId],
        theta: Vec<f64>,
        z0: [f32; 8],
    ) -> PerSettingSolveResult {
        let mut zh = [[0.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        let mut zp = [[1.0_f32; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        zh[0] = z0;
        zp[0] = [10.0; AFARS_Z_HEAD_DIM];
        PerSettingSolveResult {
            stem_index: idx,
            is_reference_pivot: is_star,
            is_sweep: false,
            is_switch_flip: sw != [0; 16],
            enabled: true,
            stem_weight: 1.0,
            switch_opts: sw,
            u_norm: u,
            uatt_loss: 0.01,
            target_ids: tids.to_vec(),
            theta_hat_delta: theta,
            z_head_hat_per_strip: zh,
            z_head_prec: zp,
            hess_diag: vec![8.0; tids.len()],
            pullback_b_rows: vec![vec![1.0; tids.len()]],
        }
    }

    #[test]
    fn test_tier_slice_assembly_preserves_0ulp_prefix_and_zero_wav_ctlc_parity() {
        let mut meta = AfarsControlMeta {
            num_controls: 3,
            switch_ctrl_mask: 1 << 2,
            ..AfarsControlMeta::default()
        };
        meta.descriptors = vec![
            ControlClampDescriptor::range(0.0, 10.0, 5.0, 3, [-1.0, 0.0, 1.0]).to_wire(),
            ControlClampDescriptor::range(0.0, 10.0, 5.0, 3, [-1.0, 0.0, 1.0]).to_wire(),
            ControlClampDescriptor::switch(2, 0b11, 0).to_wire(),
        ];

        let t_lite = vec![
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
        ];
        let t_full = vec![
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 1 }).unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: 1,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap(),
        ];
        let t_pro =
            vec![AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 2 }).unwrap()];
        let t_ultra =
            vec![AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 4 }).unwrap()];

        let mut tids_all = Vec::new();
        tids_all.extend_from_slice(&t_lite);
        tids_all.extend_from_slice(&t_full);
        tids_all.extend_from_slice(&t_pro);
        tids_all.extend_from_slice(&t_ultra);

        let u_pose = |u0: f32, u1: f32| {
            let mut u = [0.0_f32; 16];
            u[0] = u0;
            u[1] = u1;
            u
        };
        let sw_pose = |opt: u8| {
            let mut s = [0_u8; 16];
            s[2] = opt;
            s
        };
        let eval_truth = |u0: f64, u1: f64, sw: u8| -> Vec<f64> {
            let sw_f = if sw == 1 { 1.0 } else { 0.0 };
            vec![
                0.4 * u0 + 0.15 * sw_f,
                0.8 * u0 - 0.2 * u1 + 0.25 * u0 * u1,
                -0.3 * u0 + 0.35 * u1 + 0.2 * sw_f,
                0.5 * u1 + 0.3 * u0 * u1,
                0.22 * u0 - 0.18 * u1,
                -0.16 * u0 + 0.28 * u1,
            ]
        };
        let poses = [
            (0.0_f32, 0.0_f32, 0_u8, true),
            (-1.0, 0.0, 0, false),
            (1.0, 0.0, 0, false),
            (0.0, -1.0, 0, false),
            (0.0, 1.0, 0, false),
            (0.0, 0.0, 1, false),
            (1.0, 1.0, 0, false),
        ];

        let lite_settings: Vec<PerSettingSolveResult> = poses
            .iter()
            .enumerate()
            .map(|(i, &(u0, u1, sw, star))| {
                let th = eval_truth(f64::from(u0), f64::from(u1), sw);
                mk_setting(
                    i as u16,
                    star,
                    sw_pose(sw),
                    u_pose(u0, u1),
                    &t_lite,
                    th[..2].to_vec(),
                    [0.2 * u0, -0.1 * u1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                )
            })
            .collect();

        let board = SonaV5ModelF64::new(48_000.0);
        let asm_lite = assemble_afars_from_solved_settings(
            &board,
            &lite_settings,
            &meta,
            &[],
            &AfarsAssemblyConfig {
                tier: Tier::Lite,
                enable_origin_shift: false,
                ..AfarsAssemblyConfig::default()
            },
        )
        .unwrap();

        let mut prog_model = asm_lite.model.clone();
        let mut prev_wire = *asm_lite.wire.clone();
        let mut wire_per_tier = [prev_wire; 4];
        for (tier, end_len) in [(Tier::Full, 4_usize), (Tier::Pro, 5), (Tier::Ultra, 6)] {
            let st_t: Vec<PerSettingSolveResult> = poses
                .iter()
                .enumerate()
                .map(|(i, &(u0, u1, sw, star))| {
                    let th = eval_truth(f64::from(u0), f64::from(u1), sw);
                    mk_setting(
                        i as u16,
                        star,
                        sw_pose(sw),
                        u_pose(u0, u1),
                        &tids_all[..end_len],
                        th[..end_len].to_vec(),
                        [0.2 * u0, -0.1 * u1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    )
                })
                .collect();
            let res = assemble_afars_tier_slice_preserving_prefix(
                &mut prog_model,
                &prev_wire,
                tier,
                &st_t,
                &meta,
                &asm_lite.absorbed_deltas,
            )
            .unwrap();
            assert!(res.bibo_report.vm_report.is_bibo_safe);
            prev_wire = *res.wire;
            wire_per_tier[tier.index()] = prev_wire;
        }

        let zero_lfo = [0.0_f32; 8];
        let zero_env = [0.0_f32; 4];
        let probe_poses = [
            (sw_pose(0), u_pose(0.0, 0.0)),
            (sw_pose(0), u_pose(0.7, -0.4)),
            (sw_pose(1), u_pose(0.0, 0.0)),
            (sw_pose(0), u_pose(1.0, 1.0)),
        ];
        for (sw, u) in &probe_poses {
            for (k, wire_k) in wire_per_tier.iter().enumerate() {
                let (tk_ref, zk_ref) =
                    eval_afars_wire_point_f32(wire_k, k, sw, u, &zero_lfo, &zero_env);
                let (tk_ult, zk_ult) =
                    eval_afars_wire_point_f32(&wire_per_tier[3], k, sw, u, &zero_lfo, &zero_env);
                for i in 0..AFARS_MAX_TARGETS {
                    assert_eq!(
                        tk_ult[i].to_bits(),
                        tk_ref[i].to_bits(),
                        "tier {k} slot {i}"
                    );
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    assert_eq!(zk_ult[m].to_bits(), zk_ref[m].to_bits(), "tier {k} z[{m}]");
                }
            }
        }
        let (t_ult_10, _) = eval_afars_wire_point_f32(
            &wire_per_tier[3],
            3,
            &sw_pose(0),
            &u_pose(1.0, 0.0),
            &zero_lfo,
            &zero_env,
        );
        assert!((t_ult_10[2] - (-0.3)).abs() < 0.02);
        assert!((t_ult_10[4] - 0.22).abs() < 0.02);
        assert!((t_ult_10[5] - (-0.16)).abs() < 0.02);

        let digest = compute_board_digest(&prog_model, Tier::Ultra);
        let full_settings: Vec<PerSettingSolveResult> = poses
            .iter()
            .enumerate()
            .map(|(i, &(u0, u1, sw, star))| {
                let th = eval_truth(f64::from(u0), f64::from(u1), sw);
                mk_setting(
                    i as u16,
                    star,
                    sw_pose(sw),
                    u_pose(u0, u1),
                    &tids_all,
                    th,
                    [0.2 * u0, -0.1 * u1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                )
            })
            .collect();
        let caps: Vec<Box<AfarsCtlcCapsuleWire>> = full_settings
            .iter()
            .map(|s| {
                let b_refs: Vec<&[f32]> = s.pullback_b_rows.iter().map(Vec::as_slice).collect();
                AfarsCtlcCapsuleWire::from_components(&AfarsCtlcBuildInput {
                    stem_index: s.stem_index,
                    num_controls: meta.num_controls as u8,
                    active_tier: Tier::Ultra.index() as u8,
                    flags: CTLC_FLAG_ENABLED
                        | if s.is_reference_pivot {
                            CTLC_FLAG_REFERENCE_PIVOT
                        } else {
                            0
                        },
                    stem_weight: s.stem_weight,
                    uatt_loss: s.uatt_loss,
                    switch_opts: s.switch_opts,
                    u_norm: s.u_norm,
                    board_digest: digest,
                    target_ids: &s.target_ids,
                    theta_hat_delta: &s.theta_hat_delta,
                    z_head_hat_per_strip: s.z_head_hat_per_strip,
                    z_head_prec: s.z_head_prec,
                    hess_diag: &s.hess_diag,
                    pullback_b_rows: &b_refs,
                })
                .unwrap()
            })
            .collect();
        let cap_refs: Vec<&AfarsCtlcCapsuleWire> = caps.iter().map(Box::as_ref).collect();
        let zero_wav = resolve_afars_from_vault_ctlc_zero_wav(
            &prog_model,
            &cap_refs,
            None,
            &meta,
            &[],
            &AfarsAssemblyConfig {
                tier: Tier::Ultra,
                enable_origin_shift: false,
                ..AfarsAssemblyConfig::default()
            },
        )
        .unwrap();
        for (sw, u) in &probe_poses {
            let (t_prog, z_prog) =
                eval_afars_wire_point_f32(&wire_per_tier[3], 3, sw, u, &zero_lfo, &zero_env);
            let (t_zw, z_zw) =
                eval_afars_wire_point_f32(&zero_wav.wire, 3, sw, u, &zero_lfo, &zero_env);
            for i in 0..AFARS_MAX_TARGETS {
                assert_eq!(t_zw[i].to_bits(), t_prog[i].to_bits(), "zero-WAV slot {i}");
            }
            for m in 0..AFARS_Z_HEAD_DIM {
                assert_eq!(z_zw[m].to_bits(), z_prog[m].to_bits(), "zero-WAV z[{m}]");
            }
        }
    }
}
