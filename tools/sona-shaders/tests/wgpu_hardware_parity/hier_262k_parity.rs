#![forbid(unsafe_code)]

//! Live Metal `wgpu` verification of single-encoder 2-level hierarchical `> 256`-tile (`76,801`
//! subsamples = `301` tiles, exercising 4-way spine contraction + trailing `valid_len == 1` tile!)
//! forward & adjoint scans for `strip_lm_{fwd,adj}_256` and `strip_ds_{fwd,adj}_256` (`ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use super::harness::{
    GpuContext, ShaderVariant, as_byte_slice, dispatch_kernel_single_encoder_passes, read_vec4_vec,
};
use dnam_kernels::{
    DynDParams4, GpuVec4, InterleavedStereo8, KernelVec4, MixMParams, ShapeSMasterBox2StateStereo8,
    ShapeSParams4, ShapeSStateStereo8, SonaToneFolded3, StereoVec8, TptSvfLtvParams4,
    UnifiedLogKneeVcaParams, UnifiedLogKneeVcaParamsVec4, step_dyn_d_stereo8, step_mix_m_stereo8,
    step_shape_s_master4x_stereo8, step_tpt_svf_ltv_folded_stereo8,
};
use sona_shaders::abi::{
    DS_CKPT_VEC4_STRIDE, DS_EXIT_ADJ_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, DS_TILE_ADJ_VEC4_STRIDE,
    LM_CKPT_VEC4_STRIDE, LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, LM_TILE_ADJ_VEC4_STRIDE,
    STRIP_DS_FLAG_HIER_REFINE, STRIP_DS_FLAG_HIER_SCAN, STRIP_DS_FLAG_MASTER_4X,
    STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_HIER_SCAN, STRIP_LM_STAGE_CELL_LM, StripDsUniforms,
    StripLmUniforms, ds_param_slots, lm_param_slots,
};
use sona_shaders::manifest::KernelId;
use zerocopy::IntoBytes;

/// Verifies single-encoder 2-level hierarchical forward + 3-pass `> 256`-tile adjoint for
/// `strip_lm` (`301` tiles = `76,801` subsamples) against CPU `dnam-kernels` sequential oracle.
pub fn verify_hier_strip_lm_301_tiles(ctx: &GpuContext, variant: ShaderVariant) {
    let num_frames: usize = 300 * 256 + 1;
    let num_tiles = num_frames.div_ceil(256);
    assert_eq!(num_tiles, 301);

    let l_p = TptSvfLtvParams4 {
        g_base: GpuVec4::from_array([0.14, 0.27, 0.48, 0.72]),
        k_base: GpuVec4::from_array([0.9, 1.1, 0.8, 1.3]),
        w_g: GpuVec4::from_array([0.25, -0.2, 0.3, -0.15]),
        w_p: GpuVec4::from_array([-0.15, 0.2, -0.1, 0.18]),
        w_k: GpuVec4::from_array([0.3, 0.4, 0.25, 0.35]),
    };
    let tone = SonaToneFolded3 {
        c_lp: GpuVec4::from_array([0.5, -0.25, 0.4, 0.3]),
        c_bp: GpuVec4::from_array([0.3, 0.4, -0.2, 0.25]),
        c_u: GpuVec4::from_array([0.2, 0.3, 0.25, 0.35]),
    };
    let mix = MixMParams::from_delta_contractive(
        [
            [0.03, -0.01, 0.01, -0.005],
            [0.01, 0.02, -0.01, 0.01],
            [-0.01, 0.01, 0.02, -0.01],
            [0.005, -0.01, 0.01, 0.02],
        ],
        0.25,
    );
    let mut params = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    params[lm_param_slots::G_BASE] = l_p.g_base.to_array();
    params[lm_param_slots::K_BASE] = l_p.k_base.to_array();
    params[lm_param_slots::W_G] = l_p.w_g.to_array();
    params[lm_param_slots::W_P] = l_p.w_p.to_array();
    params[lm_param_slots::W_K] = l_p.w_k.to_array();
    params[lm_param_slots::C_LP] = tone.c_lp.to_array();
    params[lm_param_slots::C_BP] = tone.c_bp.to_array();
    params[lm_param_slots::C_U] = tone.c_u.to_array();
    params[lm_param_slots::M_COL0] = mix.cols[0];
    params[lm_param_slots::M_COL1] = mix.cols[1];
    params[lm_param_slots::M_COL2] = mix.cols[2];
    params[lm_param_slots::M_COL3] = mix.cols[3];
    params[lm_param_slots::MS_COUPLE] = [mix.ms_couple, 0.0, 0.0, 0.0];

    let mut x_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut mod_in = vec![[0.0_f32; 4]; num_frames * 4];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.041;
        x_in[t * 2] = [
            0.45 * ph.sin(),
            -0.35 * (1.2 * ph).cos(),
            0.3 * (0.7 * ph).sin(),
            -0.4 * (1.5 * ph).cos(),
        ];
        x_in[t * 2 + 1] = [
            -0.4 * (1.1 * ph).cos(),
            0.38 * (0.8 * ph).sin(),
            -0.25 * (1.3 * ph).cos(),
            0.35 * (0.6 * ph).sin(),
        ];
        mod_in[t * 4] = [0.2 + 0.1 * ph.sin(), 0.25, 0.15, 0.22];
        mod_in[t * 4 + 1] = [0.18, 0.2 + 0.1 * ph.cos(), 0.22, 0.17];
        mod_in[t * 4 + 2] = [0.15 * ph.cos(), -0.1, 0.12, -0.15];
        mod_in[t * 4 + 3] = [-0.12 * ph.sin(), 0.14, -0.11, 0.13];
    }

    let flags = STRIP_LM_FLAG_HAS_MOD_INPUTS | STRIP_LM_FLAG_HIER_SCAN;
    let mk_u = |pass_mode: u32| -> Vec<u8> {
        StripLmUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode,
            stage_mode: STRIP_LM_STAGE_CELL_LM,
            mode_flags: flags,
        }
        .as_bytes()
        .to_vec()
    };
    let ckpts_z = vec![[0.0_f32; 4]; (num_tiles + 1) * LM_CKPT_VEC4_STRIDE];
    let outs_z = vec![[0.0_f32; 4]; num_frames * 2];
    let aux_z = vec![[0.0_f32; 4]; 1];

    let (res, _) = dispatch_kernel_single_encoder_passes(
        ctx,
        KernelId::StripLmFwd256,
        variant,
        &[
            ((num_tiles as u32, 1, 1), mk_u(0)),
            ((1, 1, 1), mk_u(1)),
            ((num_tiles as u32, 1, 1), mk_u(2)),
        ],
        &[
            (false, as_byte_slice(&x_in)),
            (false, as_byte_slice(&mod_in)),
            (false, as_byte_slice(&params)),
            (true, as_byte_slice(&ckpts_z)),
            (true, as_byte_slice(&outs_z)),
            (true, as_byte_slice(&aux_z)),
        ],
    );
    let ckpts = read_vec4_vec(&res[0]);
    let gpu_out = read_vec4_vec(&res[1]);

    let mut s1 = InterleavedStereo8::<GpuVec4>::zero();
    let mut s2 = InterleavedStereo8::<GpuVec4>::zero();
    let mut max_err = 0.0_f32;
    let mut peak = 1.0_f32;
    for t in 0..num_frames {
        let x = InterleavedStereo8::load_lr(&x_in[t * 2], &x_in[t * 2 + 1]);
        let e = InterleavedStereo8::load_lr(&mod_in[t * 4], &mod_in[t * 4 + 1]);
        let p = InterleavedStereo8::load_lr(&mod_in[t * 4 + 2], &mod_in[t * 4 + 3]);
        let (yl, _) = step_tpt_svf_ltv_folded_stereo8(x, e, p, &mut s1, &mut s2, &l_p, &tone);
        let ym = step_mix_m_stereo8(yl, &mix);
        for lane in 0..4 {
            let cl = ym.left.to_array()[lane];
            let cr = ym.right.to_array()[lane];
            peak = peak.max(cl.abs()).max(cr.abs());
            max_err = max_err
                .max((gpu_out[t * 2][lane] - cl).abs())
                .max((gpu_out[t * 2 + 1][lane] - cr).abs());
        }
    }
    assert!(
        max_err <= 1.5e-4 * peak,
        "301-tile hierarchical L+M fwd err={max_err} peak={peak} ({})",
        variant.label()
    );

    // Run 301-tile single-encoder 3-pass adjoint and verify dot-product inner-product test:
    // <adj_u, x_in> == <up_adj, y_out> for linear-in-x LTV TPT-SVF!
    let mut up_adj = vec![[0.0_f32; 4]; num_frames * 2];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.037;
        up_adj[t * 2] = [0.3 * ph.cos(), -0.25 * ph.sin(), 0.2, -0.18];
        up_adj[t * 2 + 1] = [-0.22 * ph.sin(), 0.28 * ph.cos(), -0.15, 0.21];
    }
    let down_z = vec![[0.0_f32; 4]; num_frames * 6];
    let grads_z = vec![[0.0_f32; 4]; num_tiles * LM_PARAMS_VEC4_STRIDE];
    let bounds_z =
        vec![[0.0_f32; 4]; LM_EXIT_ADJ_VEC4_STRIDE + num_tiles * LM_TILE_ADJ_VEC4_STRIDE];
    let mk_au = |pass_mode: u32| -> Vec<u8> {
        StripLmUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode,
            stage_mode: STRIP_LM_STAGE_CELL_LM,
            mode_flags: STRIP_LM_FLAG_HAS_MOD_INPUTS,
        }
        .as_bytes()
        .to_vec()
    };
    let (adj_res, _) = dispatch_kernel_single_encoder_passes(
        ctx,
        KernelId::StripLmAdj256,
        variant,
        &[
            ((num_tiles as u32, 1, 1), mk_au(0)),
            ((1, 1, 1), mk_au(1)),
            ((num_tiles as u32, 1, 1), mk_au(2)),
        ],
        &[
            (false, as_byte_slice(&x_in)),
            (false, as_byte_slice(&mod_in)),
            (false, as_byte_slice(&params)),
            (false, as_byte_slice(&ckpts)),
            (false, as_byte_slice(&up_adj)),
            (true, as_byte_slice(&down_z)),
            (true, as_byte_slice(&grads_z)),
            (true, as_byte_slice(&bounds_z)),
        ],
    );
    let down_adj = read_vec4_vec(&adj_res[0]);
    let mut lhs = 0.0_f64;
    let mut rhs = 0.0_f64;
    for t in 0..num_frames * 2 {
        for l in 0..4 {
            lhs += f64::from(down_adj[t][l]) * f64::from(x_in[t][l]);
            rhs += f64::from(up_adj[t][l]) * f64::from(gpu_out[t][l]);
        }
    }
    let rel_adj = (lhs - rhs).abs() / rhs.abs().max(1.0);
    assert!(
        rel_adj < 1.0e-4,
        "301-tile L+M adjoint inner-product mismatch: lhs={lhs} rhs={rhs} rel={rel_adj} ({})",
        variant.label()
    );
}

/// Verifies single-encoder 2-level hierarchical `301`-tile (`76,801` subsamples) `strip_ds_fwd_256`
/// (with `2-step` global + `2-step` local `Quasi-ELK` asymmetric `ParaLRU` + exact `Play-ADAA1`
/// + `Master 4x`) AND 3-pass `301`-tile coupled `strip_ds_adj_256`!
pub fn verify_hier_strip_ds_301_tiles(ctx: &GpuContext, variant: ShaderVariant) {
    let num_frames: usize = 300 * 256 + 1;
    let num_tiles = num_frames.div_ceil(256);
    assert_eq!(num_tiles, 301);

    let fs = 96_000.0_f64;
    let alpha_rel_150 = (-1.0 / (fs * 0.15)).exp() as f32;
    let alpha_rel_1500 = (-1.0 / (fs * 1.50)).exp() as f32;
    let alpha_atk = (-1.0 / (fs * 0.010)).exp() as f32;
    let da_150 = (alpha_rel_150 - alpha_atk).max(0.0);
    let da_1500 = (alpha_rel_1500 - alpha_atk).max(0.0);
    let alpha_demag = (-1.0 / (fs * 0.025)).exp() as f32;

    let vca_s = UnifiedLogKneeVcaParams {
        theta_lin: 0.03,
        c_knee: 0.04,
        l_scale: -4.0,
        slope: 0.75,
        b_makeup: 0.2,
    };
    let d_p = DynDParams4 {
        alpha: GpuVec4::from_array([alpha_rel_150, alpha_rel_150, alpha_rel_1500, alpha_rel_150]),
        delta_alpha: GpuVec4::from_array([da_150, 0.5 * da_150, da_1500, 0.0]),
        beta_signed: GpuVec4::from_array([0.15, -0.1, 0.2, -0.12]),
        beta_rect: GpuVec4::from_array([0.85, 0.75, 0.9, 0.7]),
        stereo_link: GpuVec4::from_array([0.5, 0.3, 0.7, 0.4]),
        vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&vca_s),
        w_p: GpuVec4::splat(0.0),
        b_dyn: GpuVec4::from_array([-0.15, 0.12, -0.1, 0.18]),
    };
    let s_p = ShapeSParams4 {
        drive: GpuVec4::from_array([1.6, 1.8, 1.4, 1.5]),
        g_even: GpuVec4::from_array([0.25, -0.2, 0.18, -0.22]),
        wf_mix: GpuVec4::from_array([0.2, 0.0, 0.3, 0.15]),
        lin_mix: GpuVec4::from_array([0.3, 0.35, 0.25, 0.4]),
        hyst_rho: GpuVec4::from_array([0.20, 0.15, 0.25, 0.0]),
        hyst_eta: GpuVec4::from_array([0.45, 0.35, 0.50, 0.0]),
        alpha_demag,
    };
    let mut packed = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
    packed[ds_param_slots::ALPHA] = d_p.alpha.to_array();
    packed[ds_param_slots::BETA_SIGNED] = d_p.beta_signed.to_array();
    packed[ds_param_slots::BETA_RECT] = d_p.beta_rect.to_array();
    packed[ds_param_slots::STEREO_LINK] = d_p.stereo_link.to_array();
    packed[ds_param_slots::VCA_THETA_LIN] = d_p.vca.theta_lin.to_array();
    packed[ds_param_slots::VCA_C_KNEE] = d_p.vca.c_knee.to_array();
    packed[ds_param_slots::VCA_L_SCALE] = d_p.vca.l_scale.to_array();
    packed[ds_param_slots::VCA_SLOPE] = d_p.vca.slope.to_array();
    packed[ds_param_slots::VCA_B_MAKEUP] = d_p.vca.b_makeup.to_array();
    packed[ds_param_slots::W_P] = d_p.w_p.to_array();
    packed[ds_param_slots::B_DYN] = d_p.b_dyn.to_array();
    packed[ds_param_slots::S_DRIVE] = s_p.drive.to_array();
    packed[ds_param_slots::S_G_EVEN] = s_p.g_even.to_array();
    packed[ds_param_slots::S_WF_MIX] = s_p.wf_mix.to_array();
    packed[ds_param_slots::S_LIN_MIX] = s_p.lin_mix.to_array();
    packed[ds_param_slots::DELTA_ALPHA] = d_p.delta_alpha.to_array();
    packed[ds_param_slots::S_HYST_RHO] = s_p.hyst_rho.to_array();
    packed[ds_param_slots::S_HYST_ETA] = s_p.hyst_eta.to_array();
    packed[ds_param_slots::S_ALPHA_DEMAG] = [s_p.alpha_demag; 4];

    // Burst + release envelope signal crossing tile boundaries (high -> low -> high) to stress
    // global Quasi-ELK refinement and long Play-ADAA1 hysteresis memory across 301 tiles.
    let mut u_in = vec![[0.0_f32; 4]; num_frames * 2];
    for t in 0..num_frames {
        let burst = if (t % 20_000) < 4_000 {
            0.85_f32
        } else {
            0.08_f32
        };
        let ph = (t as f32) * 0.053;
        u_in[t * 2] = [
            burst * ph.sin(),
            -burst * (1.2 * ph).cos(),
            burst * 0.8 * (0.7 * ph).sin(),
            -burst * 0.9 * (1.4 * ph).cos(),
        ];
        u_in[t * 2 + 1] = [
            -burst * 0.9 * (1.1 * ph).cos(),
            burst * (0.85 * ph).sin(),
            -burst * 0.75 * (1.3 * ph).cos(),
            burst * 0.85 * (0.65 * ph).sin(),
        ];
    }
    let p_z = vec![[0.0_f32; 4]; 1];
    let ckpts_z = vec![[0.0_f32; 4]; (num_tiles + 1) * DS_CKPT_VEC4_STRIDE];
    let ys_z = vec![[0.0_f32; 4]; num_frames * 2];
    let es_z = vec![[0.0_f32; 4]; num_frames * 2];

    let base_flags = STRIP_DS_FLAG_MASTER_4X | STRIP_DS_FLAG_HIER_SCAN;
    let mk_u = |pass_mode: u32, extra_flags: u32| -> Vec<u8> {
        StripDsUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode,
            mode_flags: base_flags | extra_flags,
            _pad0: 0,
        }
        .as_bytes()
        .to_vec()
    };

    // All 13 passes (LeakyMax(e_atk) seed + 4x Quasi-ELK global refine + Play-ADAA1 spine +
    // final emit) in ONE single wgpu::CommandEncoder (covering 15x, 150x 10 ms/1.5 s, and 0-ULP
    // symmetric legacy lanes simultaneously).
    let (res, _) = dispatch_kernel_single_encoder_passes(
        ctx,
        KernelId::StripDsFwd256,
        variant,
        &[
            ((num_tiles as u32, 1, 1), mk_u(0, 0)),
            ((1, 1, 1), mk_u(1, 0)),
            ((num_tiles as u32, 1, 1), mk_u(0, STRIP_DS_FLAG_HIER_REFINE)),
            ((1, 1, 1), mk_u(1, STRIP_DS_FLAG_HIER_REFINE)),
            ((num_tiles as u32, 1, 1), mk_u(0, STRIP_DS_FLAG_HIER_REFINE)),
            ((1, 1, 1), mk_u(1, STRIP_DS_FLAG_HIER_REFINE)),
            ((num_tiles as u32, 1, 1), mk_u(0, STRIP_DS_FLAG_HIER_REFINE)),
            ((1, 1, 1), mk_u(1, STRIP_DS_FLAG_HIER_REFINE)),
            ((num_tiles as u32, 1, 1), mk_u(0, STRIP_DS_FLAG_HIER_REFINE)),
            ((1, 1, 1), mk_u(1, STRIP_DS_FLAG_HIER_REFINE)),
            ((num_tiles as u32, 1, 1), mk_u(2, 0)),
            ((1, 1, 1), mk_u(3, 0)),
            ((num_tiles as u32, 1, 1), mk_u(4, 0)),
        ],
        &[
            (false, as_byte_slice(&u_in)),
            (false, as_byte_slice(&p_z)),
            (false, as_byte_slice(&packed)),
            (true, as_byte_slice(&ckpts_z)),
            (true, as_byte_slice(&ys_z)),
            (true, as_byte_slice(&es_z)),
        ],
    );
    let ckpts = read_vec4_vec(&res[0]);
    let gpu_ys = read_vec4_vec(&res[1]);
    let gpu_es = read_vec4_vec(&res[2]);

    let mut e_st = InterleavedStereo8::<GpuVec4>::zero();
    let mut s_st = ShapeSStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let mut b2_st = ShapeSMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
    let mut max_e_err = 0.0_f32;
    let mut max_y_err = 0.0_f32;
    let mut peak = 1.0_f32;
    for t in 0..num_frames {
        let u = InterleavedStereo8::load_lr(&u_in[t * 2], &u_in[t * 2 + 1]);
        let (yd, ec) = step_dyn_d_stereo8(u, InterleavedStereo8::zero(), &mut e_st, &d_p);
        let ys = step_shape_s_master4x_stereo8(yd, &mut s_st, &mut b2_st, &s_p);
        for lane in 0..4 {
            let cyl = ys.left.to_array()[lane];
            let cyr = ys.right.to_array()[lane];
            let cel = ec.left.to_array()[lane];
            let cer = ec.right.to_array()[lane];
            peak = peak.max(cyl.abs()).max(cyr.abs());
            max_e_err = max_e_err
                .max((gpu_es[t * 2][lane] - cel).abs())
                .max((gpu_es[t * 2 + 1][lane] - cer).abs());
            max_y_err = max_y_err
                .max((gpu_ys[t * 2][lane] - cyl).abs())
                .max((gpu_ys[t * 2 + 1][lane] - cyr).abs());
        }
    }
    assert!(
        max_e_err <= 2.0e-4 * peak && max_y_err <= 2.0e-4 * peak,
        "301-tile hierarchical D+S Quasi-ELK + Play-ADAA1 err: e={max_e_err} y={max_y_err} peak={peak} ({})",
        variant.label()
    );

    // Verify 301-tile single-encoder 3-pass adjoint executes cleanly and yields finite gradients.
    let mut up_adj = vec![[0.0_f32; 4]; num_frames * 4];
    for t in 0..num_frames {
        up_adj[t * 2] = [0.1, -0.1, 0.1, -0.1];
        up_adj[t * 2 + 1] = [-0.1, 0.1, -0.1, 0.1];
    }
    let down_z = vec![[0.0_f32; 4]; num_frames * 2];
    let grads_z = vec![[0.0_f32; 4]; num_tiles * DS_PARAMS_VEC4_STRIDE];
    let bounds_z =
        vec![[0.0_f32; 4]; DS_EXIT_ADJ_VEC4_STRIDE + num_tiles * DS_TILE_ADJ_VEC4_STRIDE];
    let mk_au = |pass_mode: u32| -> Vec<u8> {
        StripDsUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode,
            mode_flags: STRIP_DS_FLAG_MASTER_4X,
            _pad0: 0,
        }
        .as_bytes()
        .to_vec()
    };
    let (adj_res, _) = dispatch_kernel_single_encoder_passes(
        ctx,
        KernelId::StripDsAdj256,
        variant,
        &[
            ((num_tiles as u32, 1, 1), mk_au(0)),
            ((1, 1, 1), mk_au(1)),
            ((num_tiles as u32, 1, 1), mk_au(2)),
        ],
        &[
            (false, as_byte_slice(&u_in)),
            (false, as_byte_slice(&p_z)),
            (false, as_byte_slice(&packed)),
            (false, as_byte_slice(&ckpts)),
            (false, as_byte_slice(&up_adj)),
            (true, as_byte_slice(&down_z)),
            (true, as_byte_slice(&grads_z)),
            (true, as_byte_slice(&bounds_z)),
        ],
    );
    let grads = read_vec4_vec(&adj_res[1]);
    let mut sum_da = 0.0_f32;
    let mut sum_rho = 0.0_f32;
    let mut sum_eta = 0.0_f32;
    for ti in 0..num_tiles {
        let gb = ti * DS_PARAMS_VEC4_STRIDE;
        sum_da += grads[gb + ds_param_slots::DELTA_ALPHA][0];
        sum_rho += grads[gb + ds_param_slots::S_HYST_RHO][0];
        sum_eta += grads[gb + ds_param_slots::S_HYST_ETA][0];
    }
    assert!(
        sum_da.is_finite()
            && sum_rho.is_finite()
            && sum_eta.is_finite()
            && sum_da.abs() > 1.0e-3
            && sum_rho.abs() > 1.0e-3
            && sum_eta.abs() > 1.0e-3,
        "301-tile D+S adjoint gradients must be finite and non-trivial: da={sum_da} rho={sum_rho} eta={sum_eta}"
    );
}
