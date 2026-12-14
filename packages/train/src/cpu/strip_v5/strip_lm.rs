//! Deterministic CPU reference implementation of `strip_lm_fwd_256` and 3-pass `strip_lm_adj_256`
//! (`L_0` causal 3-source Strip-Highway M/S entry, `CELL_LM` LTV `TPT-SVF` + `MixM`, and `L_5`
//! terminal taps; `ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod adjoint;
mod helpers;

pub use adjoint::run_strip_lm_adj_cpu;
use helpers::{
    LmParams, apply_mix_m_stereo, apply_mix_m_v4, eval_ltv_coeffs, project_highway_ms_entry,
};

use super::{flush_vec4, flush_zero, v4_add, v4_mul};
use crate::error::TrainError;
use crate::gpu::abi::{
    LM_CKPT_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L5_TERMINAL, TILE_FRAMES,
};
use crate::runner::types::{StripLmFwdInput, StripLmFwdOutput};

/// Evaluates `strip_lm_fwd_256` deterministically on CPU matching the WGSL kernel.
pub fn run_strip_lm_fwd_cpu(input: &StripLmFwdInput<'_>) -> Result<StripLmFwdOutput, TrainError> {
    let u = &input.uniforms;
    let num_frames = u.num_frames as usize;
    let num_strips = u.num_strips as usize;
    let num_stems = u.num_stems as usize;
    let num_tiles = (u.num_tiles as usize).max(num_frames.div_ceil(TILE_FRAMES));
    if num_frames == 0 || num_strips == 0 || num_stems == 0 {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256",
            expected: 1,
            actual: 0,
        });
    }
    let stage = u.stage_mode;
    if stage > STRIP_LM_STAGE_L5_TERMINAL {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256(stage_mode)",
            expected: STRIP_LM_STAGE_L5_TERMINAL as usize,
            actual: stage as usize,
        });
    }

    let total_ss = num_stems * num_strips;
    let is_mono = (u.mode_flags & STRIP_LM_FLAG_MONO_4LANE) != 0;
    let emit_ortho = (u.mode_flags & STRIP_LM_FLAG_EMIT_ORTHO_TAPS) != 0;
    let has_mod = (u.mode_flags & STRIP_LM_FLAG_HAS_MOD_INPUTS) != 0;
    let ch_stride = if is_mono { 1 } else { 2 };
    let ortho_taps_stride = if is_mono { 2 } else { 4 };
    let l5_taps_stride = if is_mono { 3 } else { 6 };
    let mod_stride = if is_mono { 2 } else { 4 };

    let need_in = match stage {
        STRIP_LM_STAGE_L0_MS_ENTRY => num_stems * num_frames * ch_stride,
        _ => total_ss * num_frames * ch_stride,
    };
    if input.inputs.len() < need_in || input.stage_params.len() < total_ss * LM_PARAMS_VEC4_STRIDE {
        return Err(TrainError::InvalidDimensions {
            context: "strip_lm_fwd_256(inputs/params)",
            expected: need_in,
            actual: input.inputs.len(),
        });
    }
    if has_mod {
        let need_mod = total_ss * num_frames * mod_stride;
        if input.mod_inputs.len() < need_mod {
            return Err(TrainError::InvalidDimensions {
                context: "strip_lm_fwd_256(mod_inputs)",
                expected: need_mod,
                actual: input.mod_inputs.len(),
            });
        }
    }

    let ckpt_len = total_ss * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE;
    let mut tile_checkpoints = vec![[0.0_f32; 4]; ckpt_len];
    if let Some(init) = input.init_checkpoints {
        let copy_n = init.len().min(ckpt_len);
        tile_checkpoints[..copy_n].copy_from_slice(&init[..copy_n]);
    }
    let out_len = match stage {
        STRIP_LM_STAGE_L5_TERMINAL => total_ss * num_frames * l5_taps_stride,
        _ => total_ss * num_frames * ch_stride,
    };
    let aux_len = if emit_ortho && stage != STRIP_LM_STAGE_L5_TERMINAL {
        total_ss * num_frames * ortho_taps_stride
    } else {
        0
    };
    let mut outputs = vec![[0.0_f32; 4]; out_len];
    let mut aux_outputs = vec![[0.0_f32; 4]; aux_len];

    for stem_idx in 0..num_stems {
        for strip_idx in 0..num_strips {
            let ss_idx = stem_idx * num_strips + strip_idx;
            let params = LmParams::load(input.stage_params, ss_idx * LM_PARAMS_VEC4_STRIDE);
            let ckpt_ss_base = ss_idx * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE;
            let mut s1_l = tile_checkpoints[ckpt_ss_base];
            let mut s2_l = tile_checkpoints[ckpt_ss_base + 1];
            let mut s1_r = tile_checkpoints[ckpt_ss_base + 2];
            let mut s2_r = tile_checkpoints[ckpt_ss_base + 3];

            for tile_idx in 0..num_tiles {
                if tile_idx > 0 {
                    let cb = ckpt_ss_base + tile_idx * LM_CKPT_VEC4_STRIDE;
                    tile_checkpoints[cb] = flush_vec4(s1_l);
                    tile_checkpoints[cb + 1] = flush_vec4(s2_l);
                    if !is_mono {
                        tile_checkpoints[cb + 2] = flush_vec4(s1_r);
                        tile_checkpoints[cb + 3] = flush_vec4(s2_r);
                    }
                }
                let f0 = tile_idx * TILE_FRAMES;
                let f1 = (f0 + TILE_FRAMES).min(num_frames);
                for frame_idx in f0..f1 {
                    let ss_frame = ss_idx * num_frames + frame_idx;
                    let (x_l, x_r) = if stage == STRIP_LM_STAGE_L0_MS_ENTRY {
                        let hb = (stem_idx * num_frames + frame_idx) * ch_stride;
                        let in_v0 = input.inputs[hb];
                        let in_v1 = if is_mono {
                            [0.0; 4]
                        } else {
                            input.inputs[hb + 1]
                        };
                        project_highway_ms_entry(in_v0, in_v1, &params, is_mono)
                    } else {
                        let ib = ss_frame * ch_stride;
                        (
                            flush_vec4(input.inputs[ib]),
                            if is_mono {
                                [0.0; 4]
                            } else {
                                flush_vec4(input.inputs[ib + 1])
                            },
                        )
                    };
                    let (e_l, e_r, p_l, p_r) = if has_mod {
                        let mb = ss_frame * mod_stride;
                        if is_mono {
                            (
                                input.mod_inputs[mb],
                                [0.0; 4],
                                input.mod_inputs[mb + 1],
                                [0.0; 4],
                            )
                        } else {
                            (
                                input.mod_inputs[mb],
                                input.mod_inputs[mb + 1],
                                input.mod_inputs[mb + 2],
                                input.mod_inputs[mb + 3],
                            )
                        }
                    } else {
                        ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4])
                    };

                    let (mut lp_l, mut bp_l, mut hp_l) = ([0.0; 4], [0.0; 4], [0.0; 4]);
                    let (mut lp_r, mut bp_r, mut hp_r) = ([0.0; 4], [0.0; 4], [0.0; 4]);
                    for lane in 0..4 {
                        let lp = params.ltv_lane(lane);
                        let cl = eval_ltv_coeffs(&lp, e_l[lane], p_l[lane]);
                        let v3_l = x_l[lane] - s2_l[lane];
                        let v1_l = cl.a1 * s1_l[lane] + cl.a2 * v3_l;
                        let v2_l = s2_l[lane] + cl.a2 * s1_l[lane] + cl.a3 * v3_l;
                        s1_l[lane] = flush_zero(2.0 * v1_l - s1_l[lane]);
                        s2_l[lane] = flush_zero(2.0 * v2_l - s2_l[lane]);
                        lp_l[lane] = flush_zero(v2_l);
                        bp_l[lane] = flush_zero(v1_l);
                        hp_l[lane] = flush_zero(x_l[lane] - cl.k * v1_l - v2_l);

                        if !is_mono {
                            let cr = eval_ltv_coeffs(&lp, e_r[lane], p_r[lane]);
                            let v3_r = x_r[lane] - s2_r[lane];
                            let v1_r = cr.a1 * s1_r[lane] + cr.a2 * v3_r;
                            let v2_r = s2_r[lane] + cr.a2 * s1_r[lane] + cr.a3 * v3_r;
                            s1_r[lane] = flush_zero(2.0 * v1_r - s1_r[lane]);
                            s2_r[lane] = flush_zero(2.0 * v2_r - s2_r[lane]);
                            lp_r[lane] = flush_zero(v2_r);
                            bp_r[lane] = flush_zero(v1_r);
                            hp_r[lane] = flush_zero(x_r[lane] - cr.k * v1_r - v2_r);
                        }
                    }

                    if stage == STRIP_LM_STAGE_L5_TERMINAL {
                        let ob = ss_frame * l5_taps_stride;
                        outputs[ob] = lp_l;
                        outputs[ob + 1] = bp_l;
                        outputs[ob + 2] = hp_l;
                        if !is_mono {
                            outputs[ob + 3] = lp_r;
                            outputs[ob + 4] = bp_r;
                            outputs[ob + 5] = hp_r;
                        }
                    } else {
                        let yl_l = flush_vec4(v4_add(
                            v4_add(v4_mul(params.c_u, x_l), v4_mul(params.c_lp, lp_l)),
                            v4_mul(params.c_bp, bp_l),
                        ));
                        let ob = ss_frame * ch_stride;
                        if is_mono {
                            outputs[ob] = apply_mix_m_v4(yl_l, &params.m_cols);
                        } else {
                            let yl_r = flush_vec4(v4_add(
                                v4_add(v4_mul(params.c_u, x_r), v4_mul(params.c_lp, lp_r)),
                                v4_mul(params.c_bp, bp_r),
                            ));
                            let (ym_l, ym_r) =
                                apply_mix_m_stereo(yl_l, yl_r, &params.m_cols, params.ms_couple);
                            outputs[ob] = ym_l;
                            outputs[ob + 1] = ym_r;
                        }
                        if emit_ortho {
                            let ab = ss_frame * ortho_taps_stride;
                            outputs_or_aux_store(
                                &mut aux_outputs,
                                ab,
                                lp_l,
                                bp_l,
                                lp_r,
                                bp_r,
                                is_mono,
                            );
                        }
                    }
                }
            }

            let ce = ckpt_ss_base + num_tiles * LM_CKPT_VEC4_STRIDE;
            tile_checkpoints[ce] = flush_vec4(s1_l);
            tile_checkpoints[ce + 1] = flush_vec4(s2_l);
            if !is_mono {
                tile_checkpoints[ce + 2] = flush_vec4(s1_r);
                tile_checkpoints[ce + 3] = flush_vec4(s2_r);
            }
        }
    }

    Ok(StripLmFwdOutput {
        tile_checkpoints,
        outputs,
        aux_outputs,
    })
}

#[inline]
fn outputs_or_aux_store(
    aux_outputs: &mut [[f32; 4]],
    ab: usize,
    lp_l: [f32; 4],
    bp_l: [f32; 4],
    lp_r: [f32; 4],
    bp_r: [f32; 4],
    is_mono: bool,
) {
    aux_outputs[ab] = lp_l;
    aux_outputs[ab + 1] = bp_l;
    if !is_mono {
        aux_outputs[ab + 2] = lp_r;
        aux_outputs[ab + 3] = bp_r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::abi::StripLmUniforms;
    use crate::runner::types::{StripLmAdjInput, reduce_tile_param_grads};

    #[test]
    fn test_strip_lm_cpu_validation_and_mono_parity() {
        use crate::gpu::abi::lm_param_slots;
        let mut p = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
        p[lm_param_slots::G_BASE] = [0.12, 0.28, 0.55, 0.95];
        p[lm_param_slots::K_BASE] = [0.85, 1.15, 0.65, 1.4];
        p[lm_param_slots::C_LP] = [0.55, -0.3, 0.45, 0.35];
        p[lm_param_slots::C_BP] = [0.35, 0.45, -0.25, 0.3];
        p[lm_param_slots::C_U] = [0.25, 0.35, 0.2, 0.4];
        p[lm_param_slots::M_COL0] = [1.0, 0.0, 0.0, 0.0];
        p[lm_param_slots::M_COL1] = [0.0, 1.0, 0.0, 0.0];
        p[lm_param_slots::M_COL2] = [0.0, 0.0, 1.0, 0.0];
        p[lm_param_slots::M_COL3] = [0.0, 0.0, 0.0, 1.0];
        p[lm_param_slots::W_IN_MID] = [0.8, -0.35, 0.5, 0.4];
        p[lm_param_slots::W_IN_SIDE] = [0.6, 0.25, -0.45, 0.35];
        p[lm_param_slots::W_HWY_MID] = [0.3, -0.15, 0.25, 0.1];
        p[lm_param_slots::W_HWY_SIDE] = [0.2, 0.1, -0.15, 0.05];
        p[lm_param_slots::W_VT_MID] = [0.15, 0.2, -0.1, 0.25];
        p[lm_param_slots::W_VT_SIDE] = [0.1, -0.2, 0.05, 0.15];

        let mut inp_st = vec![[0.0_f32; 4]; 600];
        let mut inp_mo = vec![[0.0_f32; 4]; 300];
        for t in 0..300 {
            let u = 0.5 * ((t as f32) * 0.09).sin();
            let s = 0.25 * ((t as f32) * 0.13).cos();
            let v = 0.15 * ((t as f32) * 0.07).sin();
            inp_st[t * 2] = [u, u, s, s];
            inp_st[t * 2 + 1] = [v, v, 0.0, 0.0];
            inp_mo[t] = [u, s, v, 0.0];
        }
        let u_st = StripLmUniforms {
            num_frames: 300,
            num_tiles: 2,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode: 0,
            stage_mode: STRIP_LM_STAGE_L0_MS_ENTRY,
            mode_flags: 0,
        };
        let st = run_strip_lm_fwd_cpu(&StripLmFwdInput {
            uniforms: u_st,
            inputs: &inp_st,
            mod_inputs: &[],
            stage_params: &p,
            init_checkpoints: None,
        })
        .unwrap();
        let mo = run_strip_lm_fwd_cpu(&StripLmFwdInput {
            uniforms: StripLmUniforms {
                mode_flags: STRIP_LM_FLAG_MONO_4LANE,
                ..u_st
            },
            inputs: &inp_mo,
            mod_inputs: &[],
            stage_params: &p,
            init_checkpoints: None,
        })
        .unwrap();
        for t in 0..300 {
            for lane in 0..4 {
                assert_eq!(
                    mo.outputs[t][lane].to_bits(),
                    st.outputs[t * 2][lane].to_bits()
                );
            }
        }
        let up_mo = vec![[0.25, -0.15, 0.3, -0.2]; 300];
        let adj_mo = run_strip_lm_adj_cpu(&StripLmAdjInput {
            uniforms: StripLmUniforms {
                mode_flags: STRIP_LM_FLAG_MONO_4LANE,
                ..u_st
            },
            inputs: &inp_mo,
            mod_inputs: &[],
            stage_params: &p,
            tile_checkpoints: &mo.tile_checkpoints,
            upstream_adjs: &up_mo,
            exit_state_adjs: None,
        })
        .unwrap();
        let reduced = reduce_tile_param_grads(&adj_mo.param_grads, 1, 2, LM_PARAMS_VEC4_STRIDE);
        assert_eq!(reduced.len(), LM_PARAMS_VEC4_STRIDE);
        assert!(reduced[lm_param_slots::G_BASE][0].is_finite());

        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    num_frames: 0,
                    ..u_st
                },
                inputs: &[],
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    stage_mode: STRIP_LM_STAGE_L5_TERMINAL + 1,
                    ..u_st
                },
                inputs: &inp_st,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_st,
                inputs: &inp_st[..4],
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: StripLmUniforms {
                    mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS,
                    ..u_st
                },
                inputs: &inp_st,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: StripLmUniforms {
                    num_frames: 0,
                    ..u_st
                },
                inputs: &[],
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &[],
                upstream_adjs: &[],
                exit_state_adjs: None,
            })
            .is_err()
        );
        assert!(
            run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: StripLmUniforms {
                    stage_mode: STRIP_LM_STAGE_L5_TERMINAL + 1,
                    ..u_st
                },
                inputs: &inp_st,
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &st.tile_checkpoints,
                upstream_adjs: &[[0.0; 4]; 600],
                exit_state_adjs: None,
            })
            .is_err()
        );

        let n_sm = 16_usize;
        let in_st = vec![[0.25_f32, -0.15, 0.3, -0.2]; n_sm * 2];
        let in_mo = vec![[0.25_f32, -0.15, 0.3, -0.2]; n_sm];
        let mod_st = vec![[0.1_f32, -0.05, 0.2, 0.0]; n_sm * 4];
        let mod_mo = vec![[0.1_f32, -0.05, 0.2, 0.0]; n_sm * 2];
        let init_c = [[0.02_f32; 4]; LM_CKPT_VEC4_STRIDE];
        let exit_a = [[0.03_f32; 4]; 4];
        p[lm_param_slots::W_G] = [0.2; 4];
        p[lm_param_slots::W_P] = [0.15; 4];
        p[lm_param_slots::W_K] = [0.1; 4];
        p[lm_param_slots::MS_COUPLE] = [0.2, 0.0, 0.0, 0.0];

        // CELL_LM stereo & mono with modulation + ortho [LP, BP] taps + init/exit state overrides
        for (is_mo, in_s, mod_s, up_len) in [
            (false, &in_st[..], &mod_st[..], n_sm * 6),
            (true, &in_mo[..], &mod_mo[..], n_sm * 3),
        ] {
            let flags = STRIP_LM_FLAG_HAS_MOD_INPUTS
                | STRIP_LM_FLAG_EMIT_ORTHO_TAPS
                | if is_mo { STRIP_LM_FLAG_MONO_4LANE } else { 0 };
            let u_cell = StripLmUniforms {
                num_frames: n_sm as u32,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: crate::gpu::abi::STRIP_LM_STAGE_CELL_LM,
                mode_flags: flags,
            };
            let f = run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_cell,
                inputs: in_s,
                mod_inputs: mod_s,
                stage_params: &p,
                init_checkpoints: Some(&init_c),
            })
            .unwrap();
            let a = run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: u_cell,
                inputs: in_s,
                mod_inputs: mod_s,
                stage_params: &p,
                tile_checkpoints: &f.tile_checkpoints,
                upstream_adjs: &vec![[0.1_f32; 4]; up_len],
                exit_state_adjs: Some(&exit_a),
            })
            .unwrap();
            assert!(!a.downstream_adjs.is_empty());
        }

        // L5 terminal stereo & mono
        for (is_mo, in_s, up_len) in [(false, &in_st[..], n_sm * 6), (true, &in_mo[..], n_sm * 3)] {
            let u_l5 = StripLmUniforms {
                num_frames: n_sm as u32,
                num_tiles: 1,
                num_strips: 1,
                num_stems: 1,
                tile_start: 0,
                pass_mode: 0,
                stage_mode: STRIP_LM_STAGE_L5_TERMINAL,
                mode_flags: if is_mo { STRIP_LM_FLAG_MONO_4LANE } else { 0 },
            };
            let f = run_strip_lm_fwd_cpu(&StripLmFwdInput {
                uniforms: u_l5,
                inputs: in_s,
                mod_inputs: &[],
                stage_params: &p,
                init_checkpoints: None,
            })
            .unwrap();
            let a = run_strip_lm_adj_cpu(&StripLmAdjInput {
                uniforms: u_l5,
                inputs: in_s,
                mod_inputs: &[],
                stage_params: &p,
                tile_checkpoints: &f.tile_checkpoints,
                upstream_adjs: &vec![[0.1_f32; 4]; up_len],
                exit_state_adjs: None,
            })
            .unwrap();
            assert!(!a.downstream_adjs.is_empty());
        }
    }
}
