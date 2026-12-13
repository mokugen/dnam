#![forbid(unsafe_code)]

//! Real `wgpu` hardware parity suite verifying `CPU <-> wgpu` (`ShaderVariant::Portable` +
//! `ShaderVariant::Subgroups`) across all five SONA v5.0 strip/readout kernels (`strip_lm_fwd_256`,
//! `strip_lm_adj_256`, `strip_ds_fwd_256`, `strip_ds_adj_256`, `readout_downsample_256`) and
//! Ultra `D = 194` `0-ULP` Ozaki split-64 (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[train.pipeline.isomorphism-parity]`).

use dnam_kernels::{SONA_V5_VARPRO_COLUMNS, pow2_ceil_fp32};
use dnam_train::{
    CpuRunner, ReadoutDownsampleInput, StripDsAdjInput, StripDsFwdInput, StripLmAdjInput,
    StripLmFwdInput, TrainRunner, WgpuRunner,
    abi::{
        DS_PARAMS_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, READOUT_DIR_ASSEMBLE_PHI,
        READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD, READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
        READOUT_FILTER_BYPASS_1X, READOUT_FILTER_HB23_4X_TO_2X, READOUT_FILTER_HB31_LIVE_2X,
        READOUT_FILTER_HB63_2X, READOUT_FLAG_INCLUDE_DRY_G_DI, READOUT_FLAG_MONO_4LANE,
        READOUT_PARAMS_VEC4_STRIDE, ReadoutDownsampleUniforms, STRIP_DS_FLAG_HAS_P_CARRIER,
        STRIP_DS_FLAG_MASTER_4X, STRIP_DS_FLAG_MONO_4LANE, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
        STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD, STRIP_LM_FLAG_MONO_4LANE,
        STRIP_LM_MODAL_BIQUAD_SHIFT, STRIP_LM_STAGE_CELL_LM, STRIP_LM_STAGE_L_MODAL_AP,
        STRIP_LM_STAGE_L0_MS_ENTRY, STRIP_LM_STAGE_L4_TERMINAL, StripDsUniforms, StripLmUniforms,
        ds_param_slots, lm_param_slots,
    },
    reduce_tile_param_grads,
};

pub(super) fn max_vec4_err(a: &[[f32; 4]], b: &[[f32; 4]]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut err = 0.0_f32;
    let mut peak = 1.0_f32;
    for (va, vb) in a.iter().zip(b) {
        for lane in 0..4 {
            err = err.max((va[lane] - vb[lane]).abs());
            peak = peak.max(va[lane].abs()).max(vb[lane].abs());
        }
    }
    (err, peak)
}

fn max_f32_err(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut err = 0.0_f32;
    let mut peak = 1.0_f32;
    for (&va, &vb) in a.iter().zip(b) {
        err = err.max((va - vb).abs());
        peak = peak.max(va.abs()).max(vb.abs());
    }
    (err, peak)
}

pub(super) fn sample_lm_params(strip: usize, ms_couple: f32) -> [[f32; 4]; LM_PARAMS_VEC4_STRIDE] {
    let s = strip as f32;
    let mut out = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    out[lm_param_slots::G_BASE] = [0.12 + 0.03 * s, 0.28, 0.55, 0.95];
    out[lm_param_slots::K_BASE] = [0.85, 1.15, 0.65 + 0.08 * s, 1.4];
    out[lm_param_slots::W_G] = [0.35, -0.25, 0.4, -0.3];
    out[lm_param_slots::W_P] = [-0.2, 0.3, -0.15, 0.25];
    out[lm_param_slots::W_K] = [0.4, 0.6, 0.3, 0.5];
    out[lm_param_slots::C_LP] = [0.55, -0.3, 0.45, 0.35];
    out[lm_param_slots::C_BP] = [0.35, 0.45, -0.25, 0.3];
    out[lm_param_slots::C_U] = [0.25, 0.35, 0.2, 0.4];
    out[lm_param_slots::M_COL0] = [0.95, 0.03, -0.02, 0.01];
    out[lm_param_slots::M_COL1] = [-0.02, 0.96, 0.02, -0.015];
    out[lm_param_slots::M_COL2] = [0.015, -0.02, 0.94, 0.02];
    out[lm_param_slots::M_COL3] = [-0.01, 0.015, -0.02, 0.95];
    out[lm_param_slots::MS_COUPLE] = [ms_couple, 0.0, 0.0, 0.0];
    out[lm_param_slots::W_IN_MID] = [0.8, -0.35, 0.5 + 0.05 * s, 0.4];
    out[lm_param_slots::W_IN_SIDE] = [0.6, 0.25, -0.45, 0.35];
    out
}

pub(super) fn sample_ds_params(strip: usize, link: f32) -> [[f32; 4]; DS_PARAMS_VEC4_STRIDE] {
    let s = strip as f32;
    let mut out = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
    out[ds_param_slots::ALPHA] = [0.94 - 0.01 * s, 0.91, 0.87, 0.96];
    out[ds_param_slots::BETA_SIGNED] = [0.22, -0.18, 0.14, 0.09];
    out[ds_param_slots::BETA_RECT] = [0.82, 0.71, 0.88, 0.64];
    out[ds_param_slots::STEREO_LINK] = [link; 4];
    out[ds_param_slots::VCA_THETA_LIN] = [0.06, 0.08, 0.04, 0.10];
    out[ds_param_slots::VCA_C_KNEE] = [0.22, 0.28, 0.18, 0.25];
    out[ds_param_slots::VCA_L_SCALE] = [-1.8, -1.5, -2.1, -1.6];
    out[ds_param_slots::VCA_SLOPE] = [0.65, 0.45, -0.25, 0.8];
    out[ds_param_slots::VCA_B_MAKEUP] = [0.12, -0.08, 0.18, 0.05];
    out[ds_param_slots::W_P] = [0.3, -0.25, 0.2, -0.15];
    out[ds_param_slots::B_DYN] = [0.09, -0.06, 0.07, 0.05];
    out[ds_param_slots::S_DRIVE] = [2.4, 1.9, 2.8, 1.6];
    out[ds_param_slots::S_G_EVEN] = [0.16, -0.12, 0.10, -0.08];
    out[ds_param_slots::S_WF_MIX] = [0.25, 0.0, 0.35, 0.15];
    out[ds_param_slots::S_LIN_MIX] = [0.18, 0.12, 0.22, 0.08];
    out
}

pub(crate) fn verify_strip_lm_cpu_gpu_parity(cpu: &CpuRunner, gpu: &WgpuRunner, label: &str) {
    let num_frames = 300_usize;
    let num_tiles = 2_usize;
    let num_strips = 2_usize;

    // 1. L0_MS_ENTRY + CELL_LM (LTV + EMIT_ORTHO_TAPS) + L4_TERMINAL forward & 3-pass adjoint.
    let stem_in: Vec<[f32; 4]> = (0..num_frames)
        .map(|t| {
            let ph = (t as f32) * 0.083;
            [0.6 * ph.sin(), -0.45 * (1.27 * ph).cos(), 0.0, 0.0]
        })
        .collect();
    let mut params = Vec::new();
    for s in 0..num_strips {
        params.extend_from_slice(&sample_lm_params(s, 0.35));
    }
    let u_l0 = StripLmUniforms {
        num_frames: num_frames as u32,
        num_tiles: num_tiles as u32,
        num_strips: num_strips as u32,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
        mode_flags: 0,
    };
    let l0_in = StripLmFwdInput {
        uniforms: u_l0,
        inputs: &stem_in,
        mod_inputs: &[],
        stage_params: &params,
        init_checkpoints: None,
    };
    let l0_c = cpu.strip_lm_fwd_256(&l0_in).unwrap();
    let l0_g = gpu.strip_lm_fwd_256(&l0_in).unwrap();
    let (e_l0, p_l0) = max_vec4_err(&l0_c.outputs, &l0_g.outputs);
    assert!(
        e_l0 <= 1.0e-4 * p_l0,
        "L0 fwd parity {e_l0}/{p_l0} ({label})"
    );

    // CELL_LM with audio-rate modulation + EMIT_ORTHO_TAPS
    let mut mod_in = vec![[0.0_f32; 4]; num_strips * num_frames * 4];
    for s in 0..num_strips {
        for t in 0..num_frames {
            let b = (s * num_frames + t) * 4;
            let ph = (t as f32) * 0.071 + s as f32 * 0.4;
            mod_in[b] = [0.25 + 0.15 * ph.sin(), 0.3, 0.2 * ph.cos().abs(), 0.15];
            mod_in[b + 1] = [0.2, 0.35 * ph.sin().abs(), 0.15, 0.25];
            mod_in[b + 2] = [0.3 * ph.cos(), -0.2 * ph.sin(), 0.25, -0.15];
            mod_in[b + 3] = [-0.25 * ph.sin(), 0.2 * ph.cos(), -0.1, 0.3];
        }
    }
    let u_cell = StripLmUniforms {
        stage_mode: STRIP_LM_STAGE_CELL_LM,
        mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS | STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
        ..u_l0
    };
    let cell_in = StripLmFwdInput {
        uniforms: u_cell,
        inputs: &l0_c.outputs,
        mod_inputs: &mod_in,
        stage_params: &params,
        init_checkpoints: None,
    };
    let cell_c = cpu.strip_lm_fwd_256(&cell_in).unwrap();
    let cell_g = gpu.strip_lm_fwd_256(&cell_in).unwrap();
    let (e_cf, p_cf) = max_vec4_err(&cell_c.outputs, &cell_g.outputs);
    let (e_ca, p_ca) = max_vec4_err(&cell_c.aux_outputs, &cell_g.aux_outputs);
    assert!(
        e_cf <= 1.0e-4 * p_cf && e_ca <= 1.0e-4 * p_ca,
        "CELL_LM fwd {e_cf}/{p_cf} aux {e_ca}/{p_ca} ({label})"
    );

    let up_adj: Vec<[f32; 4]> = (0..num_strips * num_frames * (2 + 6))
        .map(|i| {
            let ph = (i as f32) * 0.053;
            [
                0.3 * ph.sin(),
                -0.25 * ph.cos(),
                0.2 * (1.3 * ph).sin(),
                -0.15,
            ]
        })
        .collect();
    let cell_adj_in = StripLmAdjInput {
        uniforms: u_cell,
        inputs: &l0_c.outputs,
        mod_inputs: &mod_in,
        stage_params: &params,
        tile_checkpoints: &cell_g.tile_checkpoints,
        upstream_adjs: &up_adj,
        exit_state_adjs: None,
    };
    let cadj_c = cpu.strip_lm_adj_256(&cell_adj_in).unwrap();
    let cadj_g = gpu.strip_lm_adj_256(&cell_adj_in).unwrap();
    let (e_cd, p_cd) = max_vec4_err(&cadj_c.downstream_adjs, &cadj_g.downstream_adjs);
    let g_c = reduce_tile_param_grads(&cadj_c.param_grads, num_strips, num_tiles, 16);
    let g_g = reduce_tile_param_grads(&cadj_g.param_grads, num_strips, num_tiles, 16);
    let (e_cg, p_cg) = max_vec4_err(&g_c, &g_g);
    let (e_ce, p_ce) = max_vec4_err(&cadj_c.entry_state_adjs, &cadj_g.entry_state_adjs);
    assert!(
        e_cd <= 2.0e-4 * p_cd && e_cg <= 2.0e-4 * p_cg && e_ce <= 2.0e-4 * p_ce,
        "CELL_LM adj down={e_cd}/{p_cd} grad={e_cg}/{p_cg} entry={e_ce}/{p_ce} ({label})"
    );

    // L4_TERMINAL + MONO_4LANE 0-ULP vs centered stereo
    let u_l4 = StripLmUniforms {
        num_strips: 1,
        stage_mode: STRIP_LM_STAGE_L4_TERMINAL,
        mode_flags: 0,
        ..u_l0
    };
    let l4_in = StripLmFwdInput {
        uniforms: u_l4,
        inputs: &l0_c.outputs[..num_frames * 2],
        mod_inputs: &[],
        stage_params: &params[..16],
        init_checkpoints: None,
    };
    let l4_c = cpu.strip_lm_fwd_256(&l4_in).unwrap();
    let l4_g = gpu.strip_lm_fwd_256(&l4_in).unwrap();
    let (e_l4, p_l4) = max_vec4_err(&l4_c.outputs, &l4_g.outputs);
    assert!(e_l4 <= 1.0e-4 * p_l4, "L4 fwd {e_l4}/{p_l4} ({label})");

    let centered: Vec<[f32; 4]> = (0..256)
        .map(|t| {
            let v = 0.55 * ((t as f32) * 0.091).sin();
            [v, v, 0.0, 0.0]
        })
        .collect();
    let pm0 = sample_lm_params(0, 0.0);
    let st_out = gpu
        .strip_lm_fwd_256(&StripLmFwdInput {
            uniforms: StripLmUniforms {
                num_frames: 256,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
                mode_flags: 0,
            },
            inputs: &centered,
            mod_inputs: &[],
            stage_params: &pm0,
            init_checkpoints: None,
        })
        .unwrap();
    let mo_out = gpu
        .strip_lm_fwd_256(&StripLmFwdInput {
            uniforms: StripLmUniforms {
                num_frames: 256,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
                mode_flags: STRIP_LM_FLAG_MONO_4LANE,
            },
            inputs: &centered,
            mod_inputs: &[],
            stage_params: &pm0,
            init_checkpoints: None,
        })
        .unwrap();
    for t in 0..256 {
        for lane in 0..4 {
            assert_eq!(
                mo_out.outputs[t][lane].to_bits(),
                st_out.outputs[t * 2][lane].to_bits(),
                "LM mono 0-ULP mismatch at t={t} lane={lane} ({label})"
            );
        }
    }

    // L_MODAL_AP multi-tile forward + single-biquad adjoint
    let mut p_mod = [[0.0_f32; 4]; 16];
    p_mod[lm_param_slots::G_BASE] = [0.08, 0.22, 0.55, 1.1];
    p_mod[lm_param_slots::K_BASE] = [0.4, 0.55, 0.7, 0.5];
    let u_mod = StripLmUniforms {
        num_frames: num_frames as u32,
        num_tiles: num_tiles as u32,
        num_strips: 1,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        stage_mode: STRIP_LM_STAGE_L_MODAL_AP,
        mode_flags: 0,
    };
    let m_fwd_in = StripLmFwdInput {
        uniforms: u_mod,
        inputs: &stem_in,
        mod_inputs: &[],
        stage_params: &p_mod,
        init_checkpoints: None,
    };
    let mf_c = cpu.strip_lm_fwd_256(&m_fwd_in).unwrap();
    let mf_g = gpu.strip_lm_fwd_256(&m_fwd_in).unwrap();
    let (e_mo, p_mo) = max_vec4_err(&mf_c.outputs, &mf_g.outputs);
    let (e_ma, p_ma) = max_vec4_err(&mf_c.aux_outputs, &mf_g.aux_outputs);
    assert!(
        e_mo <= 1.0e-4 * p_mo && e_ma <= 1.0e-4 * p_ma,
        "L_MODAL_AP fwd {e_mo}/{p_mo} ap={e_ma}/{p_ma} ({label})"
    );
    let up_m: Vec<[f32; 4]> = (0..num_frames * 5)
        .map(|i| [(i as f32 * 0.09).sin() * 0.3, -0.2, 0.15, -0.1])
        .collect();
    let u_mod_bq = StripLmUniforms {
        mode_flags: STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD | (2 << STRIP_LM_MODAL_BIQUAD_SHIFT),
        ..u_mod
    };
    let m_adj_in = StripLmAdjInput {
        uniforms: u_mod_bq,
        inputs: &stem_in,
        mod_inputs: &[],
        stage_params: &p_mod,
        tile_checkpoints: &mf_g.tile_checkpoints,
        upstream_adjs: &up_m,
        exit_state_adjs: None,
    };
    let madj_c = cpu.strip_lm_adj_256(&m_adj_in).unwrap();
    let madj_g = gpu.strip_lm_adj_256(&m_adj_in).unwrap();
    let (e_md, p_md) = max_vec4_err(&madj_c.downstream_adjs, &madj_g.downstream_adjs);
    let (e_mg, p_mg) = max_vec4_err(&madj_c.param_grads, &madj_g.param_grads);
    assert!(
        e_md <= 2.0e-4 * p_md && e_mg <= 2.0e-4 * p_mg,
        "L_MODAL_AP adj down={e_md}/{p_md} grad={e_mg}/{p_mg} ({label})"
    );
}

pub(crate) fn verify_strip_ds_cpu_gpu_parity(cpu: &CpuRunner, gpu: &WgpuRunner, label: &str) {
    let num_frames = 300_usize;
    let num_tiles = 2_usize;
    let num_strips = 2_usize;
    let mut params = Vec::new();
    for s in 0..num_strips {
        params.extend_from_slice(&sample_ds_params(s, 0.45));
    }
    let x_in: Vec<[f32; 4]> = (0..num_strips * num_frames * 2)
        .map(|i| {
            let ph = (i as f32) * 0.067;
            [
                0.55 * ph.sin(),
                -0.42 * (1.2 * ph).cos(),
                0.38 * (0.8 * ph).sin(),
                0.31 * (1.5 * ph).cos(),
            ]
        })
        .collect();
    let p_in: Vec<[f32; 4]> = (0..num_strips * num_frames * 2)
        .map(|i| {
            let ph = (i as f32) * 0.041;
            [0.3 * ph.cos(), -0.25 * ph.sin(), 0.2, -0.18]
        })
        .collect();
    let up_adj: Vec<[f32; 4]> = (0..2 * num_strips * num_frames * 2)
        .map(|i| {
            let ph = (i as f32) * 0.059;
            [0.35 * ph.cos(), -0.28 * ph.sin(), 0.22, -0.19]
        })
        .collect();

    for &extra_flag in &[0_u32, STRIP_DS_FLAG_MASTER_4X] {
        let u = StripDsUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: num_strips as u32,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            mode_flags: STRIP_DS_FLAG_HAS_P_CARRIER | extra_flag,
            _pad0: 0,
        };
        let fwd_in = StripDsFwdInput {
            uniforms: u,
            inputs: &x_in,
            p_carrier: &p_in,
            cell_params: &params,
            init_checkpoints: None,
        };
        let fc = cpu.strip_ds_fwd_256(&fwd_in).unwrap();
        let fg = gpu.strip_ds_fwd_256(&fwd_in).unwrap();
        let (ey, py) = max_vec4_err(&fc.y_s_outputs, &fg.y_s_outputs);
        let (ee, pe) = max_vec4_err(&fc.e_outputs, &fg.e_outputs);
        assert!(
            ey <= 2.0e-4 * py && ee <= 2.0e-4 * pe,
            "DS fwd flag={extra_flag} ys={ey}/{py} e={ee}/{pe} ({label})"
        );

        let adj_in = StripDsAdjInput {
            uniforms: u,
            inputs: &x_in,
            p_carrier: &p_in,
            cell_params: &params,
            tile_checkpoints: &fg.tile_checkpoints,
            upstream_adjs: &up_adj,
            exit_boundary_adjs: None,
        };
        let ac = cpu.strip_ds_adj_256(&adj_in).unwrap();
        let ag = gpu.strip_ds_adj_256(&adj_in).unwrap();
        let (ed, pd) = max_vec4_err(&ac.downstream_adjs, &ag.downstream_adjs);
        let gc = reduce_tile_param_grads(&ac.param_grads, num_strips, num_tiles, 16);
        let gg = reduce_tile_param_grads(&ag.param_grads, num_strips, num_tiles, 16);
        let (eg, pg) = max_vec4_err(&gc, &gg);
        let (eb, pb) = max_vec4_err(&ac.entry_boundary_adjs, &ag.entry_boundary_adjs);
        assert!(
            ed <= 2.5e-4 * pd && eg <= 2.5e-4 * pg && eb <= 2.5e-4 * pb,
            "DS adj flag={extra_flag} down={ed}/{pd} grad={eg}/{pg} bound={eb}/{pb} ({label})"
        );
    }

    // Mono 4-lane 0-ULP parity
    let pm = sample_ds_params(0, 0.0);
    let mut st_in = vec![[0.0_f32; 4]; 256 * 2];
    let mut mo_in = vec![[0.0_f32; 4]; 256];
    for t in 0..256 {
        let v = x_in[t * 2];
        st_in[t * 2] = v;
        st_in[t * 2 + 1] = v;
        mo_in[t] = v;
    }
    let st_ds = gpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: StripDsUniforms {
                num_frames: 256,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                mode_flags: 0,
                _pad0: 0,
            },
            inputs: &st_in,
            p_carrier: &[],
            cell_params: &pm,
            init_checkpoints: None,
        })
        .unwrap();
    let mo_ds = gpu
        .strip_ds_fwd_256(&StripDsFwdInput {
            uniforms: StripDsUniforms {
                num_frames: 256,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                mode_flags: STRIP_DS_FLAG_MONO_4LANE,
                _pad0: 0,
            },
            inputs: &mo_in,
            p_carrier: &[],
            cell_params: &pm,
            init_checkpoints: None,
        })
        .unwrap();
    for t in 0..256 {
        for lane in 0..4 {
            assert_eq!(
                mo_ds.y_s_outputs[t][lane].to_bits(),
                st_ds.y_s_outputs[t * 2][lane].to_bits(),
                "DS mono 0-ULP mismatch at t={t} lane={lane} ({label})"
            );
        }
    }
}

pub(crate) fn verify_readout_and_ultra_ozaki_parity(
    cpu: &CpuRunner,
    gpu: &WgpuRunner,
    label: &str,
) {
    let num_core = 512_usize;
    let num_strips = 2_usize;
    let l2: Vec<[f32; 4]> = (0..num_strips * num_core * 6)
        .map(|i| {
            let t = i as f32 * 0.053;
            [t.sin() * 0.4, t.cos() * 0.3, (0.7 * t).sin() * 0.25, -0.15]
        })
        .collect();
    let l4: Vec<[f32; 4]> = (0..num_strips * num_core * 6)
        .map(|i| {
            let t = i as f32 * 0.071;
            [t.cos() * 0.35, -t.sin() * 0.3, (0.6 * t).cos() * 0.2, 0.18]
        })
        .collect();
    let mut ro_p = vec![[0.0_f32; 4]; num_strips * READOUT_PARAMS_VEC4_STRIDE];
    for s in 0..num_strips {
        let pb = s * READOUT_PARAMS_VEC4_STRIDE;
        for k in 0..12 {
            ro_p[pb + k] = [0.22 - 0.02 * k as f32, -0.14, 0.16, -0.09];
        }
        ro_p[pb + 12] = [0.9 - 0.1 * s as f32, 0.0, 0.0, 0.0];
    }
    let dry: Vec<[f32; 4]> = (0..num_core)
        .map(|t| {
            let ph = t as f32 * 0.09;
            [0.5 * ph.sin(), -0.4 * ph.cos(), 0.0, 0.0]
        })
        .collect();

    for filter in [
        READOUT_FILTER_BYPASS_1X,
        READOUT_FILTER_HB31_LIVE_2X,
        READOUT_FILTER_HB63_2X,
        READOUT_FILTER_HB23_4X_TO_2X,
    ] {
        let num_out = if filter == READOUT_FILTER_BYPASS_1X {
            num_core
        } else {
            num_core / 2
        };
        let u_fwd = ReadoutDownsampleUniforms {
            num_core_frames: num_core as u32,
            num_out_frames: num_out as u32,
            num_strips: num_strips as u32,
            num_stems: 1,
            dir_mode: READOUT_DIR_CONTRACT_DOWNSAMPLE_FWD,
            filter_mode: filter,
            mode_flags: 0,
            feature_dim: 50,
        };
        let fwd_in = ReadoutDownsampleInput {
            uniforms: u_fwd,
            l2_taps: &l2,
            l4_taps: &l4,
            readout_params: &ro_p,
            dry_or_upstream_adj: &[],
        };
        let fc = cpu.readout_downsample_256(&fwd_in).unwrap();
        let fg = gpu.readout_downsample_256(&fwd_in).unwrap();
        let (ef, pf) = max_f32_err(&fc.primary_out, &fg.primary_out);
        assert!(
            ef <= 1.0e-5 * pf,
            "Readout fwd filter={filter} err={ef}/{pf} ({label})"
        );

        let up_adj = &dry[..num_out];
        let adj_in = ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_DOWNSAMPLE_CONTRACT_ADJ,
                ..u_fwd
            },
            l2_taps: &l2,
            l4_taps: &l4,
            readout_params: &ro_p,
            dry_or_upstream_adj: up_adj,
        };
        let ac = cpu.readout_downsample_256(&adj_in).unwrap();
        let ag = gpu.readout_downsample_256(&adj_in).unwrap();
        let (ep, pp) = max_f32_err(&ac.primary_out, &ag.primary_out);
        let (el4, pl4) = max_vec4_err(&ac.l4_adj_out, &ag.l4_adj_out);
        let (ew, pw) = max_vec4_err(&ac.weight_grads, &ag.weight_grads);
        assert!(
            ep <= 1.0e-5 * pp && el4 <= 1.0e-5 * pl4 && ew <= 2.0e-4 * pw,
            "Readout adj filter={filter} p={ep}/{pp} l4={el4}/{pl4} w={ew}/{pw} ({label})"
        );

        let phi_in = ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                mode_flags: READOUT_FLAG_INCLUDE_DRY_G_DI,
                ..u_fwd
            },
            l2_taps: &l2,
            l4_taps: &l4,
            readout_params: &[],
            dry_or_upstream_adj: &dry,
        };
        let pc = cpu.readout_downsample_256(&phi_in).unwrap();
        let pg = gpu.readout_downsample_256(&phi_in).unwrap();
        let (ephi, pphi) = max_f32_err(&pc.primary_out, &pg.primary_out);
        assert!(
            ephi <= 1.0e-5 * pphi,
            "Readout phi filter={filter} err={ephi}/{pphi} ({label})"
        );
    }

    // Mono readout path through TrainRunner::auto_detect
    let l2_m = &l2[..num_core * 3];
    let l4_m = &l4[..num_core * 3];
    let auto = TrainRunner::auto_detect();
    let mo_phi = auto
        .readout_downsample_256(&ReadoutDownsampleInput {
            uniforms: ReadoutDownsampleUniforms {
                num_core_frames: num_core as u32,
                num_out_frames: (num_core / 2) as u32,
                num_strips: 1,
                num_stems: 1,
                dir_mode: READOUT_DIR_ASSEMBLE_PHI,
                filter_mode: READOUT_FILTER_HB31_LIVE_2X,
                mode_flags: READOUT_FLAG_MONO_4LANE | READOUT_FLAG_INCLUDE_DRY_G_DI,
                feature_dim: 25,
            },
            l2_taps: l2_m,
            l4_taps: l4_m,
            readout_params: &[],
            dry_or_upstream_adj: &dry,
        })
        .unwrap();
    assert_eq!(mo_phi.primary_out.len(), 25 * (num_core / 2));

    // Ultra D = 194 (<= 256) Ozaki split-64 0-ULP parity
    let dim_ultra = SONA_V5_VARPRO_COLUMNS[3];
    assert_eq!(dim_ultra, 194);
    let n_oz = 256_usize;
    let tc = 2_usize;
    let mut feats = vec![0.0_f32; dim_ultra * n_oz];
    let mut tgts = vec![0.0_f32; tc * n_oz];
    let mut scales = vec![[0.0_f32; 2]; dim_ultra + tc];
    for c in 0..dim_ultra {
        let mut m = 0.0_f32;
        for t in 0..n_oz {
            let v = ((t as f32) * 0.031 + (c as f32) * 0.17).sin() * (0.8 + 0.005 * c as f32);
            feats[c * n_oz + t] = v;
            m = m.max(v.abs());
        }
        let (s, is) = pow2_ceil_fp32(m);
        scales[c] = [s, is];
    }
    for ch in 0..tc {
        let mut m = 0.0_f32;
        for t in 0..n_oz {
            let v = ((t as f32) * 0.053 + ch as f32).cos() * 1.4;
            tgts[ch * n_oz + t] = v;
            m = m.max(v.abs());
        }
        let (s, is) = pow2_ceil_fp32(m);
        scales[dim_ultra + ch] = [s, is];
    }
    let s64_c = cpu
        .ozaki_gram_rhs_split64(&feats, &tgts, n_oz, dim_ultra, tc, &scales)
        .unwrap();
    let s64_g = gpu
        .ozaki_gram_rhs_split64(&feats, &tgts, n_oz, dim_ultra, tc, &scales)
        .unwrap();
    assert_eq!(
        s64_g.split64_words, s64_c.split64_words,
        "Ultra D=194 Ozaki split-64 0-ULP mismatch ({label})"
    );
}
