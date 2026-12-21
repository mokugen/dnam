#![forbid(unsafe_code)]
//! Direct `< 30 s` `PAFA` acquisition micro-oracles and `< 1.5 ms` `P = 16` timing contract
//! (`docs/specs/training/control_space_audit.md` §2 `ref[train.audit.report.prescription]`).

use std::time::Instant;

use dnam_kernels::SONA_V5_MAX_STRIPS;
use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, StripLParam, StripSParam};

use dnam_train::{
    AfarsGrasBuildInput, AfarsGrasCapsuleWire, GRAS_FLAG_ENABLED, PafaConfig, PafaControlDesc,
    PafaControlKind, PafaInput, PafaObservationPose, recommend_pafa_probes,
};

const CANON_5_KNOTS: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];

fn mk_range_ctrl(id: &str, idx: usize, def: f64, piv: f64) -> PafaControlDesc {
    PafaControlDesc {
        control_id: id.into(),
        wire_ctrl_idx: idx,
        kind: PafaControlKind::Range {
            safe_min: 0.0,
            safe_max: 1.0,
            default_val: def,
            pivot_val: piv,
        },
    }
}

fn mk_gras_cap(
    stem_index: u16,
    num_controls: u8,
    u: [f32; 16],
    tids: &[AfarsTargetId],
    theta: &[f64],
    hess_diag: &[f64],
    pullback_rows: &[&[f32]],
) -> Box<AfarsGrasCapsuleWire> {
    AfarsGrasCapsuleWire::from_components(&AfarsGrasBuildInput {
        stem_index,
        flags: GRAS_FLAG_ENABLED,
        num_controls,
        active_tier: 0,
        switch_opts: [0; 16],
        u_norm: u,
        stem_weight: 1.0,
        uatt_loss: 0.01,
        board_digest: [0; 32],
        target_ids: tids,
        theta_hat_delta: theta,
        z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
        z_head_prec: [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS],
        hess_diag,
        pullback_b_rows: pullback_rows,
    })
    .unwrap()
}

// verify[train.audit.report.prescription]
#[test]
fn test_pafa_oracle1_alias_aware_unobserved_confounded_and_stop_gate() {
    let ctrls = vec![
        mk_range_ctrl("k0", 0, 0.5, 0.5),
        mk_range_ctrl("k1", 1, 0.5, 0.5),
        mk_range_ctrl("k2", 2, 0.5, 0.5),
    ];
    let tids = [
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap(),
    ];
    let b_row = [2.0_f32, 2.0];
    let mut caps = Vec::new();
    let mut idx = 0_u16;
    for axis in 0..3 {
        for &k in &CANON_5_KNOTS {
            let mut u = [0.0_f32; 16];
            u[axis] = k as f32;
            let th = [f64::from(u[0] + u[2]), f64::from(u[1] + u[2])];
            caps.push(mk_gras_cap(idx, 3, u, &tids, &th, &[16.0, 16.0], &[&b_row]));
            idx += 1;
        }
    }
    for &s0 in &[-0.75_f32, 0.75] {
        for &s1 in &[-0.75_f32, 0.75] {
            let mut u = [0.0_f32; 16];
            u[0] = s0;
            u[1] = s1;
            caps.push(mk_gras_cap(
                idx,
                3,
                u,
                &tids,
                &[f64::from(s0), f64::from(s1)],
                &[16.0, 16.0],
                &[&b_row],
            ));
            idx += 1;
        }
    }
    let refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();
    let out = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls,
        gras_capsules: &refs,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .unwrap();
    assert!(!out.recommendations.is_empty());
    let top = &out.recommendations[0];
    assert!(
        (top.control_values[2] - 0.5).abs() > 0.2,
        "top probe must explore unobserved k2 interaction: {top:?}"
    );
    assert!(top.prescription.starts_with("[AFARS-PROBE] Probe ("));

    // Diagonally confounded sweep `u0 == u1`: must trigger an off-diagonal probe.
    let ctrls2 = vec![
        mk_range_ctrl("a", 0, 0.5, 0.5),
        mk_range_ctrl("b", 1, 0.5, 0.5),
    ];
    let mut diag_caps = Vec::new();
    for (i, &k) in CANON_5_KNOTS.iter().enumerate() {
        let mut u = [0.0_f32; 16];
        u[0] = k as f32;
        u[1] = k as f32;
        diag_caps.push(mk_gras_cap(
            i as u16,
            2,
            u,
            &tids,
            &[k, k],
            &[16.0, 16.0],
            &[&b_row],
        ));
    }
    let drefs: Vec<&AfarsGrasCapsuleWire> = diag_caps.iter().map(Box::as_ref).collect();
    let out_diag = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls2,
        gras_capsules: &drefs,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .unwrap();
    assert!(!out_diag.recommendations.is_empty());
    let p_diag = &out_diag.recommendations[0].control_values;
    assert!(
        (p_diag[0] - p_diag[1]).abs() > 0.4,
        "confounded diagonal must trigger off-diagonal probe: {p_diag:?}"
    );

    // Fully measured 2D space (1D 5-knot sweeps + all 4 corners): `0.15 uatt_jnd` stop gate halts cleanly.
    let mut full_caps = Vec::new();
    let mut fi = 0_u16;
    for &u0 in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
        for &u1 in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
            if u0 == 0.0 || u1 == 0.0 || (u0.abs() == 1.0 && u1.abs() == 1.0) {
                let mut u = [0.0_f32; 16];
                u[0] = u0;
                u[1] = u1;
                full_caps.push(mk_gras_cap(
                    fi,
                    2,
                    u,
                    &tids,
                    &[f64::from(u0), f64::from(u1)],
                    &[16.0, 16.0],
                    &[&b_row],
                ));
                fi += 1;
            }
        }
    }
    let frefs: Vec<&AfarsGrasCapsuleWire> = full_caps.iter().map(Box::as_ref).collect();
    let out_full = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls2,
        gras_capsules: &frefs,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .unwrap();
    assert!(
        out_full.recommendations.is_empty(),
        "fully measured 2D space must halt under 0.15 uatt_jnd gate: {:?}",
        out_full.recommendations
    );
}

#[test]
fn test_pafa_oracle2_zero_name_heuristic_heredity_prior() {
    let tids = [
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::Slot31 { ch: 0 }).unwrap(),
    ];
    let b_row = [2.5_f32, 2.5, 0.1];
    let mut caps = Vec::new();
    let mut idx = 0_u16;
    for axis in 0..3 {
        for &k in &CANON_5_KNOTS {
            let mut u = [0.0_f32; 16];
            u[axis] = k as f32;
            let th = [f64::from(u[0]), f64::from(u[1]), f64::from(u[2])];
            caps.push(mk_gras_cap(
                idx,
                3,
                u,
                &tids,
                &th,
                &[20.0, 20.0, 20.0],
                &[&b_row],
            ));
            idx += 1;
        }
    }
    let refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();
    let ctrls = vec![
        mk_range_ctrl("x0", 0, 0.5, 0.5),
        mk_range_ctrl("x1", 1, 0.5, 0.5),
        mk_range_ctrl("drive_gain", 2, 0.5, 0.5),
    ];
    let out = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls,
        gras_capsules: &refs,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .unwrap();
    assert!(!out.recommendations.is_empty());
    let p0 = &out.recommendations[0].control_values;
    assert!(
        (p0[0] - 0.5).abs() > 0.2 && (p0[1] - 0.5).abs() > 0.2,
        "shared Strip 0 nonlinear pair (x0, x1) must beat linear Slot31 trim: {:?}",
        out.recommendations[0]
    );
}

#[test]
fn test_pafa_oracle3_muted_dry_rail_immunity_and_pivot_companion_anchoring() {
    let ctrls = vec![
        mk_range_ctrl("drive", 0, 0.5, 0.5),
        mk_range_ctrl("master", 1, 0.0, 0.7),
        mk_range_ctrl("mix", 2, 0.0, 0.8),
        mk_range_ctrl("tone", 3, 0.5, 0.5),
    ];
    let tids = [
        AfarsTargetId::encode(AfarsTargetKind::StripS {
            strip: 0,
            cell: 0,
            lane: 0,
            param: StripSParam::Log2Drive,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap(),
        AfarsTargetId::encode(AfarsTargetKind::GDi { ch: 0 }).unwrap(),
    ];
    let piv_u = [0.0_f32, 0.4, 0.6, 0.0];
    let mut caps = Vec::new();
    let mut idx = 0_u16;
    for axis in 0..4 {
        for &k in &CANON_5_KNOTS {
            let mut u = [0.0_f32; 16];
            u[..4].copy_from_slice(&piv_u);
            u[axis] = k as f32;
            let is_muted_master = u[1] <= -0.9;
            let is_dry_mix = u[2] <= -0.9;
            let (h_nl, h_di, b_nl) = if is_muted_master {
                (0.0_f64, 0.0_f64, 0.0_f32)
            } else if is_dry_mix {
                (0.0_f64, 16.0_f64, 0.0_f32)
            } else {
                (20.0_f64, 2.0_f64, 2.5_f32)
            };
            let b_row = [b_nl, b_nl, if is_muted_master { 0.0 } else { 0.5 }];
            let th = [f64::from(u[0]), f64::from(u[3]), f64::from(u[2])];
            caps.push(mk_gras_cap(
                idx,
                4,
                u,
                &tids,
                &th,
                &[h_nl, h_nl, h_di],
                &[&b_row],
            ));
            idx += 1;
        }
    }
    let refs: Vec<&AfarsGrasCapsuleWire> = caps.iter().map(Box::as_ref).collect();
    let out = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls,
        gras_capsules: &refs,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .unwrap();
    assert_eq!(out.recommendations.len(), 3);
    for rec in &out.recommendations {
        assert!(
            rec.control_values[1] > 0.15,
            "must avoid muted master: {rec:?}"
        );
        assert!(rec.control_values[2] > 0.15, "must avoid dry mix: {rec:?}");
        assert!(
            rec.prescription.contains("master=") && rec.prescription.contains("mix="),
            "prescription must list active pivot companions departing DefaultOrigin: {}",
            rec.prescription
        );
    }
}

#[test]
fn test_pafa_oracle4_batch_orthogonality_open_loop_and_p16_sub_1_5ms_budget() {
    let ctrls16: Vec<PafaControlDesc> = (0..16)
        .map(|i| mk_range_ctrl(&format!("knob_{i:02}"), i, 0.5, 0.5))
        .collect();
    let mut tids16: Vec<AfarsTargetId> = (0..16_u8)
        .map(|i| {
            AfarsTargetId::encode(AfarsTargetKind::StripS {
                strip: i % 8,
                cell: (i / 8) % 2,
                lane: 0,
                param: StripSParam::Log2Drive,
            })
            .unwrap()
        })
        .collect();
    tids16.sort_by_key(|t| (t.owner_tier(), t.0));
    let b16_row = [1.5_f32; 16];
    let h16 = [12.0_f64; 16];
    let mut caps16 = Vec::new();
    let mut idx16 = 0_u16;
    caps16.push(mk_gras_cap(
        idx16,
        16,
        [0.0; 16],
        &tids16,
        &[0.0; 16],
        &h16,
        &[&b16_row],
    ));
    idx16 += 1;
    for axis in 0..16 {
        for &k in &[-1.0_f32, -0.5, 0.5, 1.0] {
            let mut u = [0.0_f32; 16];
            u[axis] = k;
            let mut th = [0.0_f64; 16];
            th[axis] = f64::from(k);
            caps16.push(mk_gras_cap(idx16, 16, u, &tids16, &th, &h16, &[&b16_row]));
            idx16 += 1;
        }
    }
    assert_eq!(caps16.len(), 65);
    let refs16: Vec<&AfarsGrasCapsuleWire> = caps16.iter().map(Box::as_ref).collect();
    let mut rev_refs16 = refs16.clone();
    rev_refs16.reverse();

    // Warm-up + measured 5-run median for noise-free wall-clock timing.
    let inp = PafaInput {
        view: None,
        controls: &ctrls16,
        gras_capsules: &refs16,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    };
    let out16 = recommend_pafa_probes(&inp).unwrap();
    let mut times_ms = [0.0_f64; 5];
    for slot in &mut times_ms {
        let t0 = Instant::now();
        let _ = recommend_pafa_probes(&inp).unwrap();
        *slot = t0.elapsed().as_secs_f64() * 1.0e3;
    }
    times_ms.sort_by(f64::total_cmp);
    let median_ms = times_ms[2];

    let out16_rev = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls16,
        gras_capsules: &rev_refs16,
        open_loop_poses: &[],
        config: PafaConfig::vault_prescriptions(),
    })
    .unwrap();
    assert_eq!(out16.recommendations.len(), 3);
    assert_eq!(out16.recommendations, out16_rev.recommendations);
    for i in 0..3 {
        for j in (i + 1)..3 {
            let d: f64 = out16.recommendations[i]
                .control_values
                .iter()
                .zip(&out16.recommendations[j].control_values)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(d >= 0.5, "batch picks must stay mutually orthogonal: d={d}");
        }
    }
    #[cfg(not(debug_assertions))]
    assert!(
        median_ms < 1.5,
        "P=16 PAFA exceeded 1.5 ms release budget: median={median_ms:.3} ms ({times_ms:?})"
    );
    #[cfg(debug_assertions)]
    assert!(
        median_ms < 150.0,
        "P=16 PAFA debug runtime unexpectedly slow: median={median_ms:.3} ms"
    );

    // Open-loop isotropic planner mode (`W_gras == 0`, `interior_only = true`).
    let mut ol_poses = vec![PafaObservationPose {
        switch_opts: [0; 16],
        u_norm: [0.0; 16],
        weight: 1.0,
    }];
    for axis in 0..4 {
        for &k in &[-1.0_f64, -0.5, 0.5, 1.0] {
            let mut u = [0.0_f64; 16];
            u[axis] = k;
            ol_poses.push(PafaObservationPose {
                switch_opts: [0; 16],
                u_norm: u,
                weight: 1.0,
            });
        }
    }
    let out_ol = recommend_pafa_probes(&PafaInput {
        view: None,
        controls: &ctrls16[..4],
        gras_capsules: &[],
        open_loop_poses: &ol_poses,
        config: PafaConfig::open_loop_planner(2),
    })
    .unwrap();
    assert_eq!(out_ol.gras_records_used, 0);
    assert_eq!(out_ol.recommendations.len(), 2);
    for rec in &out_ol.recommendations {
        for &v in &rec.control_values {
            assert!(
                (0.1..=0.9).contains(&v),
                "open-loop probe must stay interior: {v}"
            );
        }
    }
}
