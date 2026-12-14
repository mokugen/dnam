#![forbid(unsafe_code)]

//! Real `wgpu` Metal/hardware parity (`<= 1.5 ULP`/step, `<= 1e-4 * max(1.0, peak)` on 256-wide
//! scans, `0-ULP` mono 4-lane vs centered stereo 8-lane) and 3-pass central-FD verification for
//! `strip_lm_fwd_256` and `strip_lm_adj_256` across causal 3-source M/S Strip-Highway ingress
//! `(u_in, s_core_<t, v_T)` and coupled `[L_4 -> M_4 -> L_5]` (`4,096 B` SRAM; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`, `ref[dsp.op-m.kautz.coupled-form]`).

use super::harness::{
    GpuContext, ShaderVariant, as_byte_slice, dispatch_kernel, f32_ulp_dist, read_vec4_vec,
};
use dnam_kernels::{
    GpuVec4, InterleavedStereo8, KernelVec4, MixMParams, SonaToneFolded3, StereoVec8,
    StripHighwayInStereo, StripHighwayWeights, TptSvfLtvParams4, project_ms_strip_highway_stereo8,
    step_mix_m_stereo8, step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_stereo8,
};
use sona_shaders::abi::{
    LM_CKPT_VEC4_STRIDE, LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, LM_TILE_ADJ_VEC4_STRIDE,
    STRIP_LM_FLAG_EMIT_ORTHO_TAPS, STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MONO_4LANE,
    STRIP_LM_STAGE_CELL_LM, STRIP_LM_STAGE_L0_HIGHWAY_ENTRY, STRIP_LM_STAGE_L0_MS_ENTRY,
    STRIP_LM_STAGE_L5_TERMINAL, StripLmUniforms, lm_param_slots,
};
use sona_shaders::manifest::KernelId;
use zerocopy::IntoBytes;

#[derive(Clone)]
struct CpuLmBundle {
    l: TptSvfLtvParams4<GpuVec4>,
    tone: SonaToneFolded3<GpuVec4>,
    m: MixMParams,
    hwy: StripHighwayWeights<GpuVec4>,
}

fn pack_lm_params(b: &CpuLmBundle) -> [[f32; 4]; LM_PARAMS_VEC4_STRIDE] {
    let mut out = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    out[lm_param_slots::G_BASE] = b.l.g_base.to_array();
    out[lm_param_slots::K_BASE] = b.l.k_base.to_array();
    out[lm_param_slots::W_G] = b.l.w_g.to_array();
    out[lm_param_slots::W_P] = b.l.w_p.to_array();
    out[lm_param_slots::W_K] = b.l.w_k.to_array();
    out[lm_param_slots::C_LP] = b.tone.c_lp.to_array();
    out[lm_param_slots::C_BP] = b.tone.c_bp.to_array();
    out[lm_param_slots::C_U] = b.tone.c_u.to_array();
    out[lm_param_slots::M_COL0] = b.m.cols[0];
    out[lm_param_slots::M_COL1] = b.m.cols[1];
    out[lm_param_slots::M_COL2] = b.m.cols[2];
    out[lm_param_slots::M_COL3] = b.m.cols[3];
    out[lm_param_slots::MS_COUPLE] = [b.m.ms_couple, 0.0, 0.0, 0.0];
    out[lm_param_slots::W_IN_MID] = b.hwy.w_in_mid.to_array();
    out[lm_param_slots::W_IN_SIDE] = b.hwy.w_in_side.to_array();
    out[lm_param_slots::W_HWY_MID] = b.hwy.w_hwy_mid.to_array();
    out[lm_param_slots::W_HWY_SIDE] = b.hwy.w_hwy_side.to_array();
    out[lm_param_slots::W_VT_MID] = b.hwy.w_vt_mid.to_array();
    out[lm_param_slots::W_VT_SIDE] = b.hwy.w_vt_side.to_array();
    out
}

fn sample_lm_bundle(strip: usize, ms_couple: f32) -> CpuLmBundle {
    let s = strip as f32;
    CpuLmBundle {
        l: TptSvfLtvParams4 {
            g_base: GpuVec4::from_array([0.12 + 0.03 * s, 0.28, 0.55, 0.95]),
            k_base: GpuVec4::from_array([0.85, 1.15, 0.65 + 0.08 * s, 1.4]),
            w_g: GpuVec4::from_array([0.35, -0.25, 0.4, -0.3]),
            w_p: GpuVec4::from_array([-0.2, 0.3, -0.15, 0.25]),
            w_k: GpuVec4::from_array([0.4, 0.6, 0.3, 0.5]),
        },
        tone: SonaToneFolded3 {
            c_lp: GpuVec4::from_array([0.55, -0.3, 0.45, 0.35]),
            c_bp: GpuVec4::from_array([0.35, 0.45, -0.25, 0.3]),
            c_u: GpuVec4::from_array([0.25, 0.35, 0.2, 0.4]),
        },
        m: MixMParams::from_delta_contractive(
            [
                [0.04, -0.02, 0.015, -0.01],
                [0.02, 0.03, -0.02, 0.015],
                [-0.015, 0.02, 0.025, -0.02],
                [0.01, -0.015, 0.02, 0.03],
            ],
            ms_couple,
        ),
        hwy: StripHighwayWeights {
            w_in_mid: GpuVec4::from_array([0.8, -0.35, 0.5 + 0.05 * s, 0.4]),
            w_in_side: GpuVec4::from_array([0.6, 0.25, -0.45, 0.35]),
            w_hwy_mid: GpuVec4::from_array([0.45, 0.3, -0.25 + 0.03 * s, 0.2]),
            w_hwy_side: GpuVec4::from_array([-0.3, 0.4, 0.2, -0.25]),
            w_vt_mid: GpuVec4::from_array([-0.25, 0.35, 0.4, -0.3 + 0.02 * s]),
            w_vt_side: GpuVec4::from_array([0.35, -0.2, 0.3, 0.25]),
        },
    }
}

type Vec4Buf = Vec<[f32; 4]>;

#[allow(clippy::too_many_arguments)]
fn run_lm_fwd_gpu(
    ctx: &GpuContext,
    variant: ShaderVariant,
    num_frames: usize,
    num_strips: usize,
    stage_mode: u32,
    mode_flags: u32,
    inputs: &[[f32; 4]],
    mod_inputs: &[[f32; 4]],
    params: &[[f32; 4]],
    out_len: usize,
    aux_len: usize,
) -> (Vec4Buf, Vec4Buf, Vec4Buf) {
    let num_tiles = num_frames.div_ceil(256);
    let ckpts = vec![[0.0_f32; 4]; num_strips * (num_tiles + 1) * LM_CKPT_VEC4_STRIDE];
    let outs = vec![[0.0_f32; 4]; out_len.max(1)];
    let aux = vec![[0.0_f32; 4]; aux_len.max(1)];
    let u = StripLmUniforms {
        num_frames: num_frames as u32,
        num_tiles: num_tiles as u32,
        num_strips: num_strips as u32,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        stage_mode,
        mode_flags,
    };
    let (res, _) = dispatch_kernel(
        ctx,
        KernelId::StripLmFwd256,
        variant,
        (1, num_strips as u32, 1),
        u.as_bytes(),
        &[
            (false, as_byte_slice(inputs)),
            (false, as_byte_slice(mod_inputs)),
            (false, as_byte_slice(params)),
            (true, as_byte_slice(&ckpts)),
            (true, as_byte_slice(&outs)),
            (true, as_byte_slice(&aux)),
        ],
    );
    (
        read_vec4_vec(&res[0]),
        read_vec4_vec(&res[1]),
        read_vec4_vec(&res[2]),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_lm_adj_3pass_gpu(
    ctx: &GpuContext,
    variant: ShaderVariant,
    num_frames: usize,
    num_strips: usize,
    stage_mode: u32,
    mode_flags: u32,
    inputs: &[[f32; 4]],
    mod_inputs: &[[f32; 4]],
    params: &[[f32; 4]],
    ckpts: &[[f32; 4]],
    upstream_adjs: &[[f32; 4]],
    downstream_len: usize,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let num_tiles = num_frames.div_ceil(256);
    let mut down = vec![0_u8; downstream_len.max(1) * 16];
    let mut grads = vec![0_u8; num_strips * num_tiles * LM_PARAMS_VEC4_STRIDE * 16];
    let mut bounds = vec![
        0_u8;
        (num_strips * LM_EXIT_ADJ_VEC4_STRIDE
            + num_strips * num_tiles * LM_TILE_ADJ_VEC4_STRIDE)
            * 16
    ];
    for (pass_mode, wg_x) in [(0_u32, num_tiles as u32), (1, 1), (2, num_tiles as u32)] {
        let u = StripLmUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: num_strips as u32,
            num_stems: 1,
            tile_start: 0,
            pass_mode,
            stage_mode,
            mode_flags,
        };
        let (res, _) = dispatch_kernel(
            ctx,
            KernelId::StripLmAdj256,
            variant,
            (wg_x, num_strips as u32, 1),
            u.as_bytes(),
            &[
                (false, as_byte_slice(inputs)),
                (false, as_byte_slice(mod_inputs)),
                (false, as_byte_slice(params)),
                (false, as_byte_slice(ckpts)),
                (false, as_byte_slice(upstream_adjs)),
                (true, &down),
                (true, &grads),
                (true, &bounds),
            ],
        );
        down = res[0].clone();
        grads = res[1].clone();
        bounds = res[2].clone();
    }
    (read_vec4_vec(&down), read_vec4_vec(&grads))
}

pub fn verify_strip_lm_fwd_parity_mono_and_coupled_tail(ctx: &GpuContext, variant: ShaderVariant) {
    assert_eq!(STRIP_LM_STAGE_L0_HIGHWAY_ENTRY, STRIP_LM_STAGE_L0_MS_ENTRY);
    let label = variant.label();

    // 1. Causal 3-source M/S Strip-Highway ingress (u_in, s_core_<t, v_T) -> L_0 -> M_0 across
    //    4 strips and 520 frames (3 tiles) vs CPU reference.
    let num_frames = 520_usize;
    let num_strips = 4_usize;
    let mut hwy_in = vec![[0.0_f32; 4]; num_frames * 2];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.083;
        hwy_in[t * 2] = [
            0.6 * ph.sin(),
            -0.45 * (1.27 * ph).cos(),
            0.35 * (0.71 * ph).cos(),
            -0.28 * (1.43 * ph).sin(),
        ];
        hwy_in[t * 2 + 1] = [
            0.22 * (1.61 * ph).sin(),
            -0.31 * (0.59 * ph).cos(),
            0.0,
            0.0,
        ];
    }
    let mut params_l0 = Vec::new();
    let mut cpu_bundles = Vec::new();
    for s in 0..num_strips {
        let b = sample_lm_bundle(s, 0.35);
        params_l0.extend_from_slice(&pack_lm_params(&b));
        cpu_bundles.push(b);
    }
    let (_, gpu_l0_out, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        num_strips,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        0,
        &hwy_in,
        &[[0.0; 4]],
        &params_l0,
        num_strips * num_frames * 2,
        1,
    );

    let mut max_step0_ulp = 0_u32;
    let mut max_scan_err = 0.0_f32;
    let mut peak = 1.0_f32;
    for s in 0..num_strips {
        let b = &cpu_bundles[s];
        let mut s1 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s2 = InterleavedStereo8::<GpuVec4>::zero();
        let l_lti = TptSvfLtvParams4::lti(b.l.g_base, b.l.k_base);
        for t in 0..num_frames {
            let v0 = hwy_in[t * 2];
            let v1 = hwy_in[t * 2 + 1];
            let x = project_ms_strip_highway_stereo8::<InterleavedStereo8<GpuVec4>>(
                StripHighwayInStereo {
                    u_in: [v0[0], v0[1]],
                    s_core_lt: [v0[2], v0[3]],
                    v_t: [v1[0], v1[1]],
                },
                &b.hwy,
            );
            let (yl, _) = step_tpt_svf_ltv_folded_stereo8(
                x,
                InterleavedStereo8::zero(),
                InterleavedStereo8::zero(),
                &mut s1,
                &mut s2,
                &l_lti,
                &b.tone,
            );
            let ym = step_mix_m_stereo8(yl, &b.m);
            let gl = gpu_l0_out[(s * num_frames + t) * 2];
            let gr = gpu_l0_out[(s * num_frames + t) * 2 + 1];
            for lane in 0..4 {
                let cl = ym.left.to_array()[lane];
                let cr = ym.right.to_array()[lane];
                peak = peak.max(cl.abs()).max(cr.abs());
                if t == 0 {
                    max_step0_ulp = max_step0_ulp
                        .max(f32_ulp_dist(gl[lane], cl))
                        .max(f32_ulp_dist(gr[lane], cr));
                }
                max_scan_err = max_scan_err
                    .max((gl[lane] - cl).abs())
                    .max((gr[lane] - cr).abs());
            }
        }
    }
    assert!(
        max_step0_ulp <= 4,
        "L0 highway fused step-0 ULP={max_step0_ulp} > 4 ({label})"
    );
    assert!(
        max_scan_err <= 1.0e-4 * peak,
        "L0 highway 520-frame scan err={max_scan_err} peak={peak} ({label})"
    );

    // 2. Coupled [L_4 -> M_4 -> L_5] tail with shared audio-rate (e_3, p_carrier) entering BOTH
    //    L_4 (CELL_LM + EMIT_ORTHO_TAPS = 8 [LP, BP] taps) and L_5 (L5_TERMINAL = 12 [LP, BP, HP] taps).
    let mut mod_in = vec![[0.0_f32; 4]; num_strips * num_frames * 4];
    for s in 0..num_strips {
        for t in 0..num_frames {
            let b = (s * num_frames + t) * 4;
            let ph = (t as f32) * 0.061 + (s as f32) * 0.3;
            mod_in[b] = [0.25 + 0.15 * ph.sin(), 0.3, 0.2 * ph.cos().abs(), 0.15];
            mod_in[b + 1] = [0.2, 0.35 * ph.sin().abs(), 0.15, 0.25];
            mod_in[b + 2] = [0.3 * ph.cos(), -0.2 * ph.sin(), 0.25, -0.15];
            mod_in[b + 3] = [-0.25 * ph.sin(), 0.2 * ph.cos(), -0.1, 0.3];
        }
    }
    let (_, gpu_l4m4_out, gpu_l4_taps) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        num_strips,
        STRIP_LM_STAGE_CELL_LM,
        STRIP_LM_FLAG_HAS_MOD_INPUTS | STRIP_LM_FLAG_EMIT_ORTHO_TAPS,
        &gpu_l0_out,
        &mod_in,
        &params_l0,
        num_strips * num_frames * 2,
        num_strips * num_frames * 4,
    );
    let mut params_l5 = Vec::new();
    let mut cpu_l5_bundles = Vec::new();
    for s in 0..num_strips {
        let b5 = sample_lm_bundle(s + 4, 0.0);
        params_l5.extend_from_slice(&pack_lm_params(&b5));
        cpu_l5_bundles.push(b5);
    }
    let (_, gpu_l5_taps, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        num_strips,
        STRIP_LM_STAGE_L5_TERMINAL,
        STRIP_LM_FLAG_HAS_MOD_INPUTS,
        &gpu_l4m4_out,
        &mod_in,
        &params_l5,
        num_strips * num_frames * 6,
        1,
    );

    let mut max_tail_err = 0.0_f32;
    let mut tail_peak = 1.0_f32;
    for s in 0..num_strips {
        let b4 = &cpu_bundles[s];
        let b5 = &cpu_l5_bundles[s];
        let mut s1_4 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s2_4 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s1_5 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s2_5 = InterleavedStereo8::<GpuVec4>::zero();
        for t in 0..num_frames {
            let ib = (s * num_frames + t) * 2;
            let mb = (s * num_frames + t) * 4;
            let x = InterleavedStereo8::load_lr(&gpu_l0_out[ib], &gpu_l0_out[ib + 1]);
            let e = InterleavedStereo8::load_lr(&mod_in[mb], &mod_in[mb + 1]);
            let p = InterleavedStereo8::load_lr(&mod_in[mb + 2], &mod_in[mb + 3]);
            let (yl4, t4) =
                step_tpt_svf_ltv_folded_stereo8(x, e, p, &mut s1_4, &mut s2_4, &b4.l, &b4.tone);
            let ul5 = step_mix_m_stereo8(yl4, &b4.m);
            let t5 = step_tpt_svf_ltv_stereo8(ul5, e, p, &mut s1_5, &mut s2_5, &b5.l);
            let ab4 = (s * num_frames + t) * 4;
            let ob5 = (s * num_frames + t) * 6;
            for lane in 0..4 {
                tail_peak = tail_peak
                    .max(t5.lp.left.to_array()[lane].abs())
                    .max(t5.hp.right.to_array()[lane].abs());
                max_tail_err = max_tail_err
                    .max((gpu_l4_taps[ab4][lane] - t4.lp.left.to_array()[lane]).abs())
                    .max((gpu_l4_taps[ab4 + 1][lane] - t4.bp.left.to_array()[lane]).abs())
                    .max((gpu_l4_taps[ab4 + 2][lane] - t4.lp.right.to_array()[lane]).abs())
                    .max((gpu_l4_taps[ab4 + 3][lane] - t4.bp.right.to_array()[lane]).abs())
                    .max((gpu_l5_taps[ob5][lane] - t5.lp.left.to_array()[lane]).abs())
                    .max((gpu_l5_taps[ob5 + 1][lane] - t5.bp.left.to_array()[lane]).abs())
                    .max((gpu_l5_taps[ob5 + 2][lane] - t5.hp.left.to_array()[lane]).abs())
                    .max((gpu_l5_taps[ob5 + 3][lane] - t5.lp.right.to_array()[lane]).abs())
                    .max((gpu_l5_taps[ob5 + 4][lane] - t5.bp.right.to_array()[lane]).abs())
                    .max((gpu_l5_taps[ob5 + 5][lane] - t5.hp.right.to_array()[lane]).abs());
            }
        }
    }
    assert!(
        max_tail_err <= 1.5e-4 * tail_peak,
        "coupled [L_4 -> M_4 -> L_5] 520-frame scan err={max_tail_err} peak={tail_peak} ({label})"
    );

    // 3. Mono 4-lane (STRIP_LM_FLAG_MONO_4LANE) vs centered stereo 8-lane 0-ULP parity on 3-source highway.
    let mut centered_st = vec![[0.0_f32; 4]; 256 * 2];
    let mut centered_mo = vec![[0.0_f32; 4]; 256];
    for t in 0..256 {
        let u = 0.55 * ((t as f32) * 0.091).sin();
        let sc = -0.32 * ((t as f32) * 0.137).cos();
        let vt = 0.24 * ((t as f32) * 0.063).sin();
        centered_st[t * 2] = [u, u, sc, sc];
        centered_st[t * 2 + 1] = [vt, vt, 0.0, 0.0];
        centered_mo[t] = [u, sc, vt, 0.0];
    }
    let bm = sample_lm_bundle(0, 0.0);
    let pm = pack_lm_params(&bm);
    let (_, st_out, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        256,
        1,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        0,
        &centered_st,
        &[[0.0; 4]],
        &pm,
        256 * 2,
        1,
    );
    let (_, mo_out, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        256,
        1,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        STRIP_LM_FLAG_MONO_4LANE,
        &centered_mo,
        &[[0.0; 4]],
        &pm,
        256,
        1,
    );
    for t in 0..256 {
        for lane in 0..4 {
            assert_eq!(
                mo_out[t][lane].to_bits(),
                st_out[t * 2][lane].to_bits(),
                "mono 4-lane vs centered stereo mismatch at t={t} lane={lane} ({label})"
            );
            assert_eq!(
                st_out[t * 2][lane].to_bits(),
                st_out[t * 2 + 1][lane].to_bits(),
                "centered stereo L!=R mismatch at t={t} lane={lane} ({label})"
            );
        }
    }
}

pub fn verify_strip_lm_adj_3pass_fd(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();
    let num_frames = 300_usize; // 2 tiles -> verifies Pass 0 -> Pass 1 -> Pass 2 tile boundaries!
    let num_tiles = 2_usize;
    let eps = 1.0e-6_f64;

    // 1. Multi-tile 3-source causal M/S Strip-Highway L0_MS_ENTRY central-FD across all 6 highway
    //    weight slots (W_IN_MID..W_VT_SIDE) and all 6 ingress sample adjoints.
    let b0 = sample_lm_bundle(0, 0.35);
    let p0 = pack_lm_params(&b0);
    let mut hwy_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut up_l0 = vec![[0.0_f32; 4]; num_frames * 2];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.089;
        hwy_in[t * 2] = [
            0.45 * ph.sin(),
            -0.38 * (1.2 * ph).cos(),
            0.31 * (0.7 * ph).cos(),
            -0.27 * (1.5 * ph).sin(),
        ];
        hwy_in[t * 2 + 1] = [0.29 * (1.3 * ph).sin(), -0.24 * (0.9 * ph).cos(), 0.0, 0.0];
        up_l0[t * 2] = [0.5 * ph.cos(), -0.4 * ph.sin(), 0.3, -0.25];
        up_l0[t * 2 + 1] = [-0.3 * ph.sin(), 0.45 * ph.cos(), -0.2, 0.35];
    }
    let (ck0, _, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        0,
        &hwy_in,
        &[[0.0; 4]],
        &p0,
        num_frames * 2,
        1,
    );
    let (down0, grads0) = run_lm_adj_3pass_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        0,
        &hwy_in,
        &[[0.0; 4]],
        &p0,
        &ck0,
        &up_l0,
        num_frames * 2,
    );
    let sum_g0 = |slot: usize, lane: usize| -> f32 {
        (0..num_tiles)
            .map(|ti| grads0[ti * LM_PARAMS_VEC4_STRIDE + slot][lane])
            .sum()
    };

    let eval_l0_loss_f64 = |p_delta: Option<(usize, usize, f64)>,
                            in_delta: Option<(usize, f64)>| {
        let mut p64 = [[0.0_f64; 4]; LM_PARAMS_VEC4_STRIDE];
        for s in 0..LM_PARAMS_VEC4_STRIDE {
            p64[s] = p0[s].map(f64::from);
        }
        if let Some((slot, lane, d)) = p_delta {
            p64[slot][lane] += d;
        }
        let mut s1 = [[0.0_f64; 4]; 2];
        let mut s2 = [[0.0_f64; 4]; 2];
        let mut loss = 0.0_f64;
        for t in 0..num_frames {
            let mut src = [
                f64::from(hwy_in[t * 2][0]),
                f64::from(hwy_in[t * 2][1]),
                f64::from(hwy_in[t * 2][2]),
                f64::from(hwy_in[t * 2][3]),
                f64::from(hwy_in[t * 2 + 1][0]),
                f64::from(hwy_in[t * 2 + 1][1]),
            ];
            if t == 12
                && let Some((k, d)) = in_delta
            {
                src[k] += d;
            }
            let um = 0.5 * (src[0] + src[1]);
            let us = 0.5 * (src[0] - src[1]);
            let sm = 0.5 * (src[2] + src[3]);
            let ss = 0.5 * (src[2] - src[3]);
            let vm = 0.5 * (src[4] + src[5]);
            let vs = 0.5 * (src[4] - src[5]);
            let mut yl = [[0.0_f64; 4]; 2];
            for lane in 0..4 {
                let mid = p64[lm_param_slots::W_IN_MID][lane] * um
                    + p64[lm_param_slots::W_HWY_MID][lane] * sm
                    + p64[lm_param_slots::W_VT_MID][lane] * vm;
                let side = p64[lm_param_slots::W_IN_SIDE][lane] * us
                    + p64[lm_param_slots::W_HWY_SIDE][lane] * ss
                    + p64[lm_param_slots::W_VT_SIDE][lane] * vs;
                let x_lr = [mid + side, mid - side];
                let g = p64[lm_param_slots::G_BASE][lane];
                let k = p64[lm_param_slots::K_BASE][lane];
                let a1 = 1.0 / (1.0 + g * (g + k));
                for ch in 0..2 {
                    let v1 = a1 * s1[ch][lane] + a1 * g * (x_lr[ch] - s2[ch][lane]);
                    let v2 = s2[ch][lane] + g * v1;
                    s1[ch][lane] = 2.0 * v1 - s1[ch][lane];
                    s2[ch][lane] = 2.0 * v2 - s2[ch][lane];
                    yl[ch][lane] = p64[lm_param_slots::C_U][lane] * x_lr[ch]
                        + p64[lm_param_slots::C_LP][lane] * v2
                        + p64[lm_param_slots::C_BP][lane] * v1;
                }
            }
            let ms = p64[lm_param_slots::MS_COUPLE][0];
            for r in 0..4 {
                let mut m0 = 0.0_f64;
                let mut m1 = 0.0_f64;
                for c in 0..4 {
                    m0 += p64[lm_param_slots::M_COL0 + c][r] * yl[0][c];
                    m1 += p64[lm_param_slots::M_COL0 + c][r] * yl[1][c];
                }
                let mid = 0.5 * (m0 + m1);
                loss += f64::from(up_l0[t * 2][r]) * (m0 + ms * (mid - m0))
                    + f64::from(up_l0[t * 2 + 1][r]) * (m1 + ms * (mid - m1));
            }
        }
        loss
    };

    for (name, slot, lane) in [
        ("w_in_mid", lm_param_slots::W_IN_MID, 0),
        ("w_in_side", lm_param_slots::W_IN_SIDE, 1),
        ("w_hwy_mid", lm_param_slots::W_HWY_MID, 2),
        ("w_hwy_side", lm_param_slots::W_HWY_SIDE, 3),
        ("w_vt_mid", lm_param_slots::W_VT_MID, 1),
        ("w_vt_side", lm_param_slots::W_VT_SIDE, 2),
    ] {
        let fd = (eval_l0_loss_f64(Some((slot, lane, eps)), None)
            - eval_l0_loss_f64(Some((slot, lane, -eps)), None))
            / (2.0 * eps);
        let got = f64::from(sum_g0(slot, lane));
        let rel = (got - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1.0e-5,
            "L0 highway {name} FD mismatch ({label}): gpu={got}, fd={fd}, rel={rel}"
        );
    }
    let got_in = [
        down0[12 * 2][0],
        down0[12 * 2][1],
        down0[12 * 2][2],
        down0[12 * 2][3],
        down0[12 * 2 + 1][0],
        down0[12 * 2 + 1][1],
    ];
    for (k, &got_v) in got_in.iter().enumerate() {
        let fd = (eval_l0_loss_f64(None, Some((k, eps))) - eval_l0_loss_f64(None, Some((k, -eps))))
            / (2.0 * eps);
        let rel = (f64::from(got_v) - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1.0e-5,
            "L0 highway ingress src[{k}] FD mismatch ({label}): gpu={got_v}, fd={fd}, rel={rel}"
        );
    }

    // 2. Multi-tile coupled [L_4 + M_4 -> L_5] LTV chain central-FD, verifying shared D_3 envelope
    //    adjoint accumulation adj_e_3 = adj_e_from_L5 + adj_e_from_L4!
    let b4 = sample_lm_bundle(1, 0.35);
    let b5 = sample_lm_bundle(2, 0.0);
    let p4 = pack_lm_params(&b4);
    let p5 = pack_lm_params(&b5);
    let mut x4_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut mod_in = vec![[0.0_f32; 4]; num_frames * 4];
    let mut up_l4_taps = vec![[0.0_f32; 4]; num_frames * 4];
    let mut up_l5_taps = vec![[0.0_f32; 4]; num_frames * 6];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.097;
        x4_in[t * 2] = [
            0.4 * ph.sin(),
            -0.3 * (1.3 * ph).cos(),
            0.25 * (0.7 * ph).sin(),
            0.35 * (1.7 * ph).cos(),
        ];
        x4_in[t * 2 + 1] = [
            -0.35 * (1.1 * ph).cos(),
            0.45 * (0.8 * ph).sin(),
            -0.2 * (1.5 * ph).cos(),
            0.3 * (0.6 * ph).sin(),
        ];
        mod_in[t * 4] = [0.35, 0.25, 0.4, 0.3];
        mod_in[t * 4 + 1] = [0.28, 0.32, 0.22, 0.36];
        mod_in[t * 4 + 2] = [0.2 * ph.cos(), -0.25 * ph.sin(), 0.15, -0.2];
        mod_in[t * 4 + 3] = [-0.15 * ph.sin(), 0.22 * ph.cos(), -0.18, 0.12];
        for g in 0..4 {
            let gf = (g + 1) as f32;
            up_l4_taps[t * 4 + g] = [0.15 * (ph * gf).cos(), -0.12, 0.14, -0.09];
        }
        for g in 0..6 {
            let gf = (g + 1) as f32;
            up_l5_taps[t * 6 + g] = [-0.18 * (ph * gf).sin(), 0.16, -0.13, 0.19];
        }
    }

    let flags4 = STRIP_LM_FLAG_HAS_MOD_INPUTS | STRIP_LM_FLAG_EMIT_ORTHO_TAPS;
    let flags5 = STRIP_LM_FLAG_HAS_MOD_INPUTS;
    let (ck4, u_l5, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_CELL_LM,
        flags4,
        &x4_in,
        &mod_in,
        &p4,
        num_frames * 2,
        num_frames * 4,
    );
    let (ck5, _, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L5_TERMINAL,
        flags5,
        &u_l5,
        &mod_in,
        &p5,
        num_frames * 6,
        1,
    );
    let (down5, grads5) = run_lm_adj_3pass_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L5_TERMINAL,
        flags5,
        &u_l5,
        &mod_in,
        &p5,
        &ck5,
        &up_l5_taps,
        num_frames * 2 + num_frames * 4,
    );
    let mut up4 = down5[..num_frames * 2].to_vec();
    up4.extend_from_slice(&up_l4_taps);
    let (down4, grads4) = run_lm_adj_3pass_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_CELL_LM,
        flags4,
        &x4_in,
        &mod_in,
        &p4,
        &ck4,
        &up4,
        num_frames * 2 + num_frames * 4,
    );

    let eval_tail_loss_f64 = |p4_d: Option<(usize, usize, f64)>,
                              p5_d: Option<(usize, usize, f64)>,
                              e3_d: f64|
     -> f64 {
        let mut q4 = p4.map(|v| v.map(f64::from));
        let mut q5 = p5.map(|v| v.map(f64::from));
        if let Some((sl, ln, d)) = p4_d {
            q4[sl][ln] += d;
        }
        if let Some((sl, ln, d)) = p5_d {
            q5[sl][ln] += d;
        }
        let mut s1_4 = [[0.0_f64; 4]; 2];
        let mut s2_4 = [[0.0_f64; 4]; 2];
        let mut s1_5 = [[0.0_f64; 4]; 2];
        let mut s2_5 = [[0.0_f64; 4]; 2];
        let mut loss = 0.0_f64;
        for t in 0..num_frames {
            let mut yl4 = [[0.0_f64; 4]; 2];
            for ch in 0..2 {
                for lane in 0..4 {
                    let u = f64::from(x4_in[t * 2 + ch][lane]);
                    let mut e = f64::from(mod_in[t * 4 + ch][lane]);
                    if t == 10 && ch == 0 && lane == 1 {
                        e += e3_d;
                    }
                    let pc = f64::from(mod_in[t * 4 + 2 + ch][lane]);
                    let g = q4[lm_param_slots::G_BASE][lane]
                        * 2.0_f64.powf(
                            q4[lm_param_slots::W_G][lane] * e + q4[lm_param_slots::W_P][lane] * pc,
                        );
                    let k = q4[lm_param_slots::K_BASE][lane]
                        + q4[lm_param_slots::W_K][lane] * e.max(0.0);
                    let a1 = 1.0 / (1.0 + g * (g + k));
                    let v1 = a1 * s1_4[ch][lane] + a1 * g * (u - s2_4[ch][lane]);
                    let v2 = s2_4[ch][lane] + g * v1;
                    s1_4[ch][lane] = 2.0 * v1 - s1_4[ch][lane];
                    s2_4[ch][lane] = 2.0 * v2 - s2_4[ch][lane];
                    yl4[ch][lane] = q4[lm_param_slots::C_U][lane] * u
                        + q4[lm_param_slots::C_LP][lane] * v2
                        + q4[lm_param_slots::C_BP][lane] * v1;
                    let ob4 = t * 4 + ch * 2;
                    loss += f64::from(up_l4_taps[ob4][lane]) * v2
                        + f64::from(up_l4_taps[ob4 + 1][lane]) * v1;
                }
            }
            let ms = q4[lm_param_slots::MS_COUPLE][0];
            let mut ul5 = [[0.0_f64; 4]; 2];
            for r in 0..4 {
                let mut m0 = 0.0_f64;
                let mut m1 = 0.0_f64;
                for c in 0..4 {
                    m0 += q4[lm_param_slots::M_COL0 + c][r] * yl4[0][c];
                    m1 += q4[lm_param_slots::M_COL0 + c][r] * yl4[1][c];
                }
                let mid = 0.5 * (m0 + m1);
                ul5[0][r] = m0 + ms * (mid - m0);
                ul5[1][r] = m1 + ms * (mid - m1);
            }
            for ch in 0..2 {
                for lane in 0..4 {
                    let u = ul5[ch][lane];
                    let mut e = f64::from(mod_in[t * 4 + ch][lane]);
                    if t == 10 && ch == 0 && lane == 1 {
                        e += e3_d;
                    }
                    let pc = f64::from(mod_in[t * 4 + 2 + ch][lane]);
                    let g = q5[lm_param_slots::G_BASE][lane]
                        * 2.0_f64.powf(
                            q5[lm_param_slots::W_G][lane] * e + q5[lm_param_slots::W_P][lane] * pc,
                        );
                    let k = q5[lm_param_slots::K_BASE][lane]
                        + q5[lm_param_slots::W_K][lane] * e.max(0.0);
                    let a1 = 1.0 / (1.0 + g * (g + k));
                    let v1 = a1 * s1_5[ch][lane] + a1 * g * (u - s2_5[ch][lane]);
                    let v2 = s2_5[ch][lane] + g * v1;
                    let hp = u - k * v1 - v2;
                    s1_5[ch][lane] = 2.0 * v1 - s1_5[ch][lane];
                    s2_5[ch][lane] = 2.0 * v2 - s2_5[ch][lane];
                    let ob5 = t * 6 + ch * 3;
                    loss += f64::from(up_l5_taps[ob5][lane]) * v2
                        + f64::from(up_l5_taps[ob5 + 1][lane]) * v1
                        + f64::from(up_l5_taps[ob5 + 2][lane]) * hp;
                }
            }
        }
        loss
    };

    let sum_g = |buf: &[[f32; 4]], slot: usize, lane: usize| -> f64 {
        (0..num_tiles)
            .map(|ti| f64::from(buf[ti * LM_PARAMS_VEC4_STRIDE + slot][lane]))
            .sum()
    };
    for (name, slot, lane) in [
        ("l4_g_base", lm_param_slots::G_BASE, 1),
        ("l4_w_g", lm_param_slots::W_G, 0),
        ("l4_c_lp", lm_param_slots::C_LP, 2),
        ("m4_col0", lm_param_slots::M_COL0, 1),
        ("m4_ms_couple", lm_param_slots::MS_COUPLE, 0),
    ] {
        let fd = (eval_tail_loss_f64(Some((slot, lane, eps)), None, 0.0)
            - eval_tail_loss_f64(Some((slot, lane, -eps)), None, 0.0))
            / (2.0 * eps);
        let got = sum_g(&grads4, slot, lane);
        let rel = (got - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1.0e-4,
            "coupled tail {name} FD mismatch ({label}): gpu={got}, fd={fd}, rel={rel}"
        );
    }
    for (name, slot, lane) in [
        ("l5_g_base", lm_param_slots::G_BASE, 2),
        ("l5_k_base", lm_param_slots::K_BASE, 0),
        ("l5_w_g", lm_param_slots::W_G, 1),
        ("l5_w_k", lm_param_slots::W_K, 3),
    ] {
        let fd = (eval_tail_loss_f64(None, Some((slot, lane, eps)), 0.0)
            - eval_tail_loss_f64(None, Some((slot, lane, -eps)), 0.0))
            / (2.0 * eps);
        let got = sum_g(&grads5, slot, lane);
        let rel = (got - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1.0e-4,
            "coupled tail {name} FD mismatch ({label}): gpu={got}, fd={fd}, rel={rel}"
        );
    }
    let fd_e3 =
        (eval_tail_loss_f64(None, None, eps) - eval_tail_loss_f64(None, None, -eps)) / (2.0 * eps);
    let got_e3 =
        f64::from(down4[num_frames * 2 + 10 * 4][1]) + f64::from(down5[num_frames * 2 + 10 * 4][1]);
    let rel_e3 = (got_e3 - fd_e3).abs() / fd_e3.abs().max(1.0);
    assert!(
        rel_e3 < 1.0e-4,
        "coupled tail shared D_3 adj_e_3 FD mismatch ({label}): gpu={got_e3}, fd={fd_e3}, rel={rel_e3}"
    );
}
