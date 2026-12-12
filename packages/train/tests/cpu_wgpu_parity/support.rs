#![forbid(unsafe_code)]
//! Shared test fixtures and validation-guard helpers for `tests/cpu_wgpu_parity.rs`.

use dnam_train::{
    ActiveComputeBackend, InnerOptInput, OzakiGramInput, ShaderVariant, TrainRunner, WgpuRunner,
    abi::{
        INNER_OPT_MODE_LSSBROYDEN, InnerOptUniforms, OZAKI_PAIR_TILE_ROWS_DEFAULT,
        OzakiGramUniforms,
    },
};

pub(crate) fn acquire_variants() -> Vec<(ShaderVariant, WgpuRunner)> {
    let mut out = Vec::new();
    match WgpuRunner::try_new_with_variant(ShaderVariant::Portable) {
        Ok(p) => out.push((ShaderVariant::Portable, p)),
        Err(err) if cfg!(target_os = "macos") => {
            panic!("Metal adapter required on macOS: {err}")
        }
        Err(_) => return out,
    }
    if let Ok(sg) = WgpuRunner::try_new_with_variant(ShaderVariant::Subgroups) {
        out.push((ShaderVariant::Subgroups, sg));
    } else if cfg!(target_os = "macos") {
        panic!("Apple Silicon Metal adapter must support ShaderVariant::Subgroups");
    }
    out
}

pub(crate) fn verify_auto_detect_and_wgpu_validation_guards() {
    let auto = TrainRunner::auto_detect();
    if cfg!(target_os = "macos") {
        assert!(matches!(
            auto.active_backend(),
            ActiveComputeBackend::Wgpu { .. }
        ));
    }
    assert!(!format!("{auto:?}").is_empty());
    let TrainRunner::Wgpu(ref wr) = auto else {
        return;
    };
    assert!(!format!("{:?}", wr.context()).is_empty());
    let _ = wr.context().supports_subgroups();
    assert!(
        auto.inner_opt_step(&InnerOptInput {
            uniforms: InnerOptUniforms {
                num_params: 4,
                history_m: 1,
                step_idx: 0,
                mode_flags: INNER_OPT_MODE_LSSBROYDEN,
                step_size: 0.2,
                damping_lambda: 1.0e-4,
                min_bound_eps: 1.0e-4,
                grad_clip_norm: 0.0,
            },
            num_candidates: 1,
            theta: &[0.2; 4],
            grad: &[0.1; 4],
            param_bounds: &[[-1.0, 1.0, 1.0, 0.0]; 4],
            lbfgs_s_y: &[[0.0; 4]; 8],
            search_dir: &[0.0; 4],
            diag_precond: None,
        })
        .is_ok()
    );
    assert!(
        auto.reconstruct_ozaki_gram_rhs_f64(
            &auto
                .ozaki_gram_rhs_i32(&OzakiGramInput {
                    uniforms: OzakiGramUniforms {
                        num_frames: 4,
                        feature_dim: 1,
                        target_channels: 0,
                        chunk_len: 1024,
                        num_chunks: 1,
                        pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
                        reduce_pass: 0,
                        _pad: 0,
                    },
                    features: &[1.0; 4],
                    targets: &[],
                    col_scales: &[[1.0, 1.0]],
                    seed_buckets: None,
                })
                .unwrap(),
            1,
            0,
            &[[1.0, 1.0]],
        )
        .is_ok()
    );

    assert!(
        wr.ozaki_gram_rhs_i32(&OzakiGramInput {
            uniforms: OzakiGramUniforms {
                num_frames: 0,
                feature_dim: 1,
                target_channels: 0,
                chunk_len: 1024,
                num_chunks: 1,
                pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
                reduce_pass: 0,
                _pad: 0,
            },
            features: &[],
            targets: &[],
            col_scales: &[],
            seed_buckets: None,
        })
        .is_err()
    );
    assert!(
        wr.ozaki_gram_rhs_i32(&OzakiGramInput {
            uniforms: OzakiGramUniforms {
                num_frames: 4,
                feature_dim: 2,
                target_channels: 0,
                chunk_len: 1024,
                num_chunks: 1,
                pair_tile_rows: OZAKI_PAIR_TILE_ROWS_DEFAULT,
                reduce_pass: 0,
                _pad: 0,
            },
            features: &[1.0; 8],
            targets: &[],
            col_scales: &[[1.0, 1.0]; 2],
            seed_buckets: Some(&[0]),
        })
        .is_err()
    );
    assert!(
        wr.inner_opt_step(&InnerOptInput {
            uniforms: InnerOptUniforms {
                num_params: 0,
                history_m: 1,
                step_idx: 0,
                mode_flags: INNER_OPT_MODE_LSSBROYDEN,
                step_size: 0.1,
                damping_lambda: 1.0e-4,
                min_bound_eps: 1.0e-4,
                grad_clip_norm: 0.0,
            },
            num_candidates: 1,
            theta: &[],
            grad: &[],
            param_bounds: &[],
            lbfgs_s_y: &[],
            search_dir: &[],
            diag_precond: None,
        })
        .is_err()
    );
}
