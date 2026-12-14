#![forbid(unsafe_code)]

//! Metal / `wgpu` (`ShaderVariant::Portable` + `ShaderVariant::Subgroups`) forward and 3-pass
//! adjoint parity across unlocked 7-atom reduced-manifold strip parameters (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[train.pipeline.isomorphism-parity]`):
//! Krein–Cayley contractive `4x4` `M_c` + `ms_couple`, causal `L_0` (`W_G = W_K = 0`) vs `L_1..L_3`
//! (`W_G, W_K, W_P != 0`), and staggered `[1.5, 12, 60, 250] ms` bidirectional `D_c` (`slope > 0`
//! compression & `slope < 0` downward noise gate).

use dnam_train::{
    CpuRunner, KREIN_CAYLEY_M4_DIM, STAGGERED_D_DEFAULT_KNEE, STAGGERED_D_DEFAULT_L_SCALE,
    STAGGERED_D_DEFAULT_THETA_LIN, STAGGERED_D_TAU_INV_HZ, StripDsAdjInput, StripDsFwdInput,
    StripLmAdjInput, StripLmFwdInput, WgpuRunner,
    abi::{
        DS_PARAMS_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, STRIP_DS_FLAG_HAS_P_CARRIER,
        STRIP_LM_FLAG_EMIT_ORTHO_TAPS, STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_STAGE_CELL_LM,
        StripDsUniforms, StripLmUniforms, ds_param_slots, lm_param_slots,
    },
    decode_contractive_m4, pullback_contractive_m4, reduce_tile_param_grads, spectral_norm_4x4,
};

use super::strip_v5::{max_vec4_err, sample_ds_params, sample_lm_params};

pub(crate) fn verify_unlocked_7atom_manifold_cpu_gpu_parity(
    cpu: &CpuRunner,
    gpu: &WgpuRunner,
    label: &str,
) {
    let num_frames = 320_usize;
    let num_tiles = 2_usize;
    let num_strips = 2_usize;
    let f_s_core = 96_000.0_f64;

    // 1. Hydrate CELL_LM from non-trivial 16-D Krein-Cayley contractive M_c + causal LTV couplings.
    let cayley_u0: [f64; KREIN_CAYLEY_M4_DIM] = [
        0.42, -0.31, 0.24, -0.36, 0.19, 0.28, 0.22, -0.11, 0.18, 0.09, -0.14, 0.25, -0.08, 0.12,
        -0.10, 0.20,
    ];
    let cayley_u1: [f64; KREIN_CAYLEY_M4_DIM] = [
        -0.35, 0.27, -0.18, 0.33, -0.22, 0.30, 0.16, 0.14, -0.12, 0.21, 0.08, -0.15, 0.19, -0.09,
        0.13, 0.24,
    ];
    let m0 = decode_contractive_m4(&cayley_u0);
    let m1 = decode_contractive_m4(&cayley_u1);
    assert!(spectral_norm_4x4(&m0) <= 1.0 + 1.0e-12);
    assert!(spectral_norm_4x4(&m1) <= 1.0 + 1.0e-12);

    let mut lm_params = Vec::with_capacity(num_strips * LM_PARAMS_VEC4_STRIDE);
    for (s, m_cols) in [(0_usize, m0), (1_usize, m1)] {
        let mut p = sample_lm_params(s, 0.42 - 0.10 * (s as f32));
        p[lm_param_slots::M_COL0] = m_cols[0].map(|v| v as f32);
        p[lm_param_slots::M_COL1] = m_cols[1].map(|v| v as f32);
        p[lm_param_slots::M_COL2] = m_cols[2].map(|v| v as f32);
        p[lm_param_slots::M_COL3] = m_cols[3].map(|v| v as f32);
        if s == 0 {
            // Strip 0 tests L_1..L_3 active causal LTV + PooledBusP modulation.
            p[lm_param_slots::W_G] = [0.65, -0.45, 0.50, -0.35];
            p[lm_param_slots::W_K] = [0.55, 0.30, 0.45, 0.25];
            p[lm_param_slots::W_P] = [0.40, -0.35, 0.28, -0.22];
        } else {
            // Strip 1 tests L_0 causal zero invariant (`env_w_g == 0`, `env_w_k == 0`).
            p[lm_param_slots::W_G] = [0.0; 4];
            p[lm_param_slots::W_K] = [0.0; 4];
            p[lm_param_slots::W_P] = [-0.30, 0.25, -0.20, 0.35];
        }
        lm_params.extend_from_slice(&p);
    }

    let x_lm: Vec<[f32; 4]> = (0..num_strips * num_frames * 2)
        .map(|i| {
            let ph = (i as f32) * 0.077;
            [
                0.62 * ph.sin(),
                -0.48 * (1.3 * ph).cos(),
                0.41 * (0.7 * ph).sin(),
                -0.35 * (1.7 * ph).cos(),
            ]
        })
        .collect();
    let mod_in: Vec<[f32; 4]> = (0..num_strips * num_frames * 4)
        .map(|i| {
            let ph = (i as f32) * 0.059;
            [
                0.30 * ph.sin().abs(),
                0.22 * ph.cos().abs(),
                0.25 * ph.sin(),
                -0.20 * ph.cos(),
            ]
        })
        .collect();
    let u_lm = StripLmUniforms {
        num_frames: num_frames as u32,
        num_tiles: num_tiles as u32,
        num_strips: num_strips as u32,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        stage_mode: STRIP_LM_STAGE_CELL_LM,
        mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS | STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    };
    let lm_fwd_in = StripLmFwdInput {
        uniforms: u_lm,
        inputs: &x_lm,
        mod_inputs: &mod_in,
        stage_params: &lm_params,
        init_checkpoints: None,
    };
    let lm_fc = cpu.strip_lm_fwd_256(&lm_fwd_in).unwrap();
    let lm_fg = gpu.strip_lm_fwd_256(&lm_fwd_in).unwrap();
    let (e_lf, p_lf) = max_vec4_err(&lm_fc.outputs, &lm_fg.outputs);
    assert!(
        e_lf <= 1.0e-4 * p_lf,
        "7-atom CELL_LM fwd parity {e_lf}/{p_lf} ({label})"
    );

    let up_lm: Vec<[f32; 4]> = (0..num_strips * num_frames * 6)
        .map(|i| {
            let ph = (i as f32) * 0.047;
            [
                0.35 * ph.cos(),
                -0.28 * ph.sin(),
                0.22 * (1.4 * ph).sin(),
                -0.18,
            ]
        })
        .collect();
    let lm_ac = cpu
        .strip_lm_adj_256(&StripLmAdjInput {
            uniforms: u_lm,
            inputs: &x_lm,
            mod_inputs: &mod_in,
            stage_params: &lm_params,
            tile_checkpoints: &lm_fc.tile_checkpoints,
            upstream_adjs: &up_lm,
            exit_state_adjs: None,
        })
        .unwrap();
    let lm_ag = gpu
        .strip_lm_adj_256(&StripLmAdjInput {
            uniforms: u_lm,
            inputs: &x_lm,
            mod_inputs: &mod_in,
            stage_params: &lm_params,
            tile_checkpoints: &lm_fg.tile_checkpoints,
            upstream_adjs: &up_lm,
            exit_state_adjs: None,
        })
        .unwrap();
    let gl_c = reduce_tile_param_grads(
        &lm_ac.param_grads,
        num_strips,
        num_tiles,
        LM_PARAMS_VEC4_STRIDE,
    );
    let gl_g = reduce_tile_param_grads(
        &lm_ag.param_grads,
        num_strips,
        num_tiles,
        LM_PARAMS_VEC4_STRIDE,
    );
    let (e_lg, p_lg) = max_vec4_err(&gl_c, &gl_g);
    assert!(
        e_lg <= 2.0e-4 * p_lg,
        "7-atom CELL_LM grad parity {e_lg}/{p_lg} ({label})"
    );
    let g_m_cpu = [
        gl_c[lm_param_slots::M_COL0].map(f64::from),
        gl_c[lm_param_slots::M_COL1].map(f64::from),
        gl_c[lm_param_slots::M_COL2].map(f64::from),
        gl_c[lm_param_slots::M_COL3].map(f64::from),
    ];
    let g_m_gpu = [
        gl_g[lm_param_slots::M_COL0].map(f64::from),
        gl_g[lm_param_slots::M_COL1].map(f64::from),
        gl_g[lm_param_slots::M_COL2].map(f64::from),
        gl_g[lm_param_slots::M_COL3].map(f64::from),
    ];
    let pb_cpu = pullback_contractive_m4(&cayley_u0, &g_m_cpu);
    let pb_gpu = pullback_contractive_m4(&cayley_u0, &g_m_gpu);
    let pb_peak = pb_cpu.iter().fold(1.0_f64, |mx, &v| mx.max(v.abs()));
    for k in 0..KREIN_CAYLEY_M4_DIM {
        assert!(
            (pb_cpu[k] - pb_gpu[k]).abs() <= 2.5e-4 * pb_peak,
            "Krein-Cayley pullback CPU/GPU mismatch at k={k} ({label})"
        );
    }

    // 2. Hydrate CELL_DS from staggered [1.5, 12, 60, 250] ms ballistic poles + bidirectional VCA.
    let staggered_alpha: [f32; 4] =
        STAGGERED_D_TAU_INV_HZ.map(|rate| (-rate / f_s_core).exp() as f32);
    let mut ds_params = Vec::with_capacity(num_strips * DS_PARAMS_VEC4_STRIDE);
    for s in 0..num_strips {
        let mut p = sample_ds_params(s, 0.55 - 0.15 * (s as f32));
        p[ds_param_slots::ALPHA] = staggered_alpha;
        p[ds_param_slots::VCA_THETA_LIN] = STAGGERED_D_DEFAULT_THETA_LIN.map(|v| (v * 3.5) as f32);
        p[ds_param_slots::VCA_C_KNEE] = [STAGGERED_D_DEFAULT_KNEE as f32; 4];
        p[ds_param_slots::VCA_L_SCALE] = [STAGGERED_D_DEFAULT_L_SCALE as f32; 4];
        p[ds_param_slots::VCA_SLOPE] = [0.75, -0.95, 0.50, -0.70];
        p[ds_param_slots::VCA_B_MAKEUP] = [0.15, -2.40, 0.10, -1.80];
        p[ds_param_slots::B_DYN] = [0.14, -0.11, 0.09, -0.07];
        p[ds_param_slots::W_P] = [0.42, -0.36, 0.28, -0.24];
        ds_params.extend_from_slice(&p);
    }
    let p_car: Vec<[f32; 4]> = (0..num_strips * num_frames * 2)
        .map(|i| {
            let ph = (i as f32) * 0.039;
            [0.35 * ph.sin(), -0.30 * ph.cos(), 0.24, -0.20]
        })
        .collect();
    let up_ds: Vec<[f32; 4]> = (0..2 * num_strips * num_frames * 2)
        .map(|i| {
            let ph = (i as f32) * 0.061;
            [0.32 * ph.cos(), -0.27 * ph.sin(), 0.21, -0.17]
        })
        .collect();
    let u_ds = StripDsUniforms {
        num_frames: num_frames as u32,
        num_tiles: num_tiles as u32,
        num_strips: num_strips as u32,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        mode_flags: STRIP_DS_FLAG_HAS_P_CARRIER,
        _pad0: 0,
    };
    let ds_fc = cpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: u_ds,
            inputs: &lm_fc.outputs,
            p_carrier: &p_car,
            cell_params: &ds_params,
            init_checkpoints: None,
        })
        .unwrap();
    let ds_fg = gpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: u_ds,
            inputs: &lm_fg.outputs,
            p_carrier: &p_car,
            cell_params: &ds_params,
            init_checkpoints: None,
        })
        .unwrap();
    let (e_dy, p_dy) = max_vec4_err(&ds_fc.y_s_outputs, &ds_fg.y_s_outputs);
    let (e_de, p_de) = max_vec4_err(&ds_fc.e_outputs, &ds_fg.e_outputs);
    assert!(
        e_dy <= 2.0e-4 * p_dy && e_de <= 2.0e-4 * p_de,
        "7-atom staggered/gate DS fwd ys={e_dy}/{p_dy} e={e_de}/{p_de} ({label})"
    );
    let ds_ac = cpu
        .strip_ds_adj_256(&StripDsAdjInput {
            uniforms: u_ds,
            inputs: &lm_fc.outputs,
            p_carrier: &p_car,
            cell_params: &ds_params,
            tile_checkpoints: &ds_fc.tile_checkpoints,
            upstream_adjs: &up_ds,
            exit_boundary_adjs: None,
        })
        .unwrap();
    let ds_ag = gpu
        .strip_ds_adj_256(&StripDsAdjInput {
            uniforms: u_ds,
            inputs: &lm_fg.outputs,
            p_carrier: &p_car,
            cell_params: &ds_params,
            tile_checkpoints: &ds_fg.tile_checkpoints,
            upstream_adjs: &up_ds,
            exit_boundary_adjs: None,
        })
        .unwrap();
    let gd_c = reduce_tile_param_grads(&ds_ac.param_grads, num_strips, num_tiles, 16);
    let gd_g = reduce_tile_param_grads(&ds_ag.param_grads, num_strips, num_tiles, 16);
    let (e_dg, p_dg) = max_vec4_err(&gd_c, &gd_g);
    let (e_dd, p_dd) = max_vec4_err(&ds_ac.downstream_adjs, &ds_ag.downstream_adjs);
    assert!(
        e_dg <= 2.5e-4 * p_dg && e_dd <= 2.5e-4 * p_dd,
        "7-atom staggered/gate DS adj grad={e_dg}/{p_dg} down={e_dd}/{p_dd} ({label})"
    );
}
