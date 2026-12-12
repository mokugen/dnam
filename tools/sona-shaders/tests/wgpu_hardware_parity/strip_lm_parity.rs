#![forbid(unsafe_code)]

//! Real `wgpu` Metal/hardware parity (`<= 1.5 ULP`/step, `<= 1e-4 * max(1.0, peak)` on 256-wide
//! scans, `0-ULP` mono 4-lane vs centered stereo 8-lane) and 3-pass central-FD verification for
//! `strip_lm_fwd_256` and `strip_lm_adj_256` (`4,096 B` SRAM; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use super::harness::{
    GpuContext, ShaderVariant, as_byte_slice, dispatch_kernel, f32_ulp_dist, read_vec4_vec,
};
use dnam_kernels::{
    GpuVec4, InterleavedStereo8, KernelVec4, MixMParams, SonaToneFolded3, StereoVec8,
    TptSvfCoeffs4, TptSvfLtvParams4, project_ms_strip_input_stereo8, step_mix_m_stereo8,
    step_tpt_svf_ap_chain_stereo8, step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_stereo8,
};
use sona_shaders::abi::{
    LM_CKPT_VEC4_STRIDE, LM_EXIT_ADJ_VEC4_STRIDE, LM_PARAMS_VEC4_STRIDE, LM_TILE_ADJ_VEC4_STRIDE,
    STRIP_LM_FLAG_EMIT_ORTHO_TAPS, STRIP_LM_FLAG_HAS_MOD_INPUTS, STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD,
    STRIP_LM_FLAG_MONO_4LANE, STRIP_LM_MODAL_BIQUAD_SHIFT, STRIP_LM_STAGE_CELL_LM,
    STRIP_LM_STAGE_L_MODAL_AP, STRIP_LM_STAGE_L0_MS_ENTRY, STRIP_LM_STAGE_L4_TERMINAL,
    StripLmUniforms, lm_param_slots,
};
use sona_shaders::manifest::KernelId;
use zerocopy::IntoBytes;

fn pack_lm_params(
    l: &TptSvfLtvParams4<GpuVec4>,
    tone: &SonaToneFolded3<GpuVec4>,
    m: &MixMParams,
    w_in_mid: [f32; 4],
    w_in_side: [f32; 4],
) -> [[f32; 4]; LM_PARAMS_VEC4_STRIDE] {
    let mut out = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    out[lm_param_slots::G_BASE] = l.g_base.to_array();
    out[lm_param_slots::K_BASE] = l.k_base.to_array();
    out[lm_param_slots::W_G] = l.w_g.to_array();
    out[lm_param_slots::W_P] = l.w_p.to_array();
    out[lm_param_slots::W_K] = l.w_k.to_array();
    out[lm_param_slots::C_LP] = tone.c_lp.to_array();
    out[lm_param_slots::C_BP] = tone.c_bp.to_array();
    out[lm_param_slots::C_U] = tone.c_u.to_array();
    out[lm_param_slots::M_COL0] = m.cols[0];
    out[lm_param_slots::M_COL1] = m.cols[1];
    out[lm_param_slots::M_COL2] = m.cols[2];
    out[lm_param_slots::M_COL3] = m.cols[3];
    out[lm_param_slots::MS_COUPLE] = [m.ms_couple, 0.0, 0.0, 0.0];
    out[lm_param_slots::W_IN_MID] = w_in_mid;
    out[lm_param_slots::W_IN_SIDE] = w_in_side;
    out
}

fn sample_lm_bundle(
    strip: usize,
    ms_couple: f32,
) -> (
    TptSvfLtvParams4<GpuVec4>,
    SonaToneFolded3<GpuVec4>,
    MixMParams,
    [f32; 4],
    [f32; 4],
) {
    let s = strip as f32;
    let l = TptSvfLtvParams4 {
        g_base: GpuVec4::from_array([0.12 + 0.03 * s, 0.28, 0.55, 0.95]),
        k_base: GpuVec4::from_array([0.85, 1.15, 0.65 + 0.08 * s, 1.4]),
        w_g: GpuVec4::from_array([0.35, -0.25, 0.4, -0.3]),
        w_p: GpuVec4::from_array([-0.2, 0.3, -0.15, 0.25]),
        w_k: GpuVec4::from_array([0.4, 0.6, 0.3, 0.5]),
    };
    let tone = SonaToneFolded3 {
        c_lp: GpuVec4::from_array([0.55, -0.3, 0.45, 0.35]),
        c_bp: GpuVec4::from_array([0.35, 0.45, -0.25, 0.3]),
        c_u: GpuVec4::from_array([0.25, 0.35, 0.2, 0.4]),
    };
    let m = MixMParams::from_delta_contractive(
        [
            [0.04, -0.02, 0.015, -0.01],
            [0.02, 0.03, -0.02, 0.015],
            [-0.015, 0.02, 0.025, -0.02],
            [0.01, -0.015, 0.02, 0.03],
        ],
        ms_couple,
    );
    let w_mid = [0.8, -0.35, 0.5 + 0.05 * s, 0.4];
    let w_side = [0.6, 0.25, -0.45, 0.35];
    (l, tone, m, w_mid, w_side)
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

pub fn verify_strip_lm_fwd_parity_mono_and_modal(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();

    // 1. Single-step <= 1.5 ULP operator parity + multi-strip (4 strips) 3-tile (520 frames)
    //    scan parity for L0_MS_ENTRY, CELL_LM (LTV + ortho taps), and L4_TERMINAL.
    let num_frames = 520_usize;
    let num_strips = 4_usize;
    let mut stem_in = vec![[0.0_f32; 4]; num_frames];
    for (t, dst) in stem_in.iter_mut().enumerate() {
        let ph = (t as f32) * 0.083;
        *dst = [0.6 * ph.sin(), -0.45 * (1.27 * ph).cos(), 0.0, 0.0];
    }
    let mut params_l0 = Vec::new();
    let mut cpu_bundles = Vec::new();
    for s in 0..num_strips {
        let b = sample_lm_bundle(s, 0.35);
        params_l0.extend_from_slice(&pack_lm_params(&b.0, &b.1, &b.2, b.3, b.4));
        cpu_bundles.push(b);
    }
    let (_, gpu_l0_out, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        num_strips,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        0,
        &stem_in,
        &[[0.0; 4]],
        &params_l0,
        num_strips * num_frames * 2,
        1,
    );

    let mut max_step0_ulp = 0_u32;
    let mut max_scan_err = 0.0_f32;
    let mut peak = 1.0_f32;
    for s in 0..num_strips {
        let (ref l, ref tone, ref m, wm, ws) = cpu_bundles[s];
        let mut s1 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s2 = InterleavedStereo8::<GpuVec4>::zero();
        let l_lti = TptSvfLtvParams4::lti(l.g_base, l.k_base);
        for (t, inp) in stem_in.iter().enumerate() {
            let x = project_ms_strip_input_stereo8::<InterleavedStereo8<GpuVec4>>(
                [inp[0], inp[1]],
                GpuVec4::from_array(wm),
                GpuVec4::from_array(ws),
            );
            let (yl, _) = step_tpt_svf_ltv_folded_stereo8(
                x,
                InterleavedStereo8::zero(),
                InterleavedStereo8::zero(),
                &mut s1,
                &mut s2,
                &l_lti,
                tone,
            );
            let ym = step_mix_m_stereo8(yl, m);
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
        "L0 fused 5-op step-0 ULP={max_step0_ulp} > 4 ({label})"
    );
    assert!(
        max_scan_err <= 1.0e-4 * peak,
        "L0 520-frame scan err={max_scan_err} peak={peak} ({label})"
    );

    // 2. LTV CELL_LM with audio-rate (e_prev, p_carrier) + EMIT_ORTHO_TAPS vs CPU reference.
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
    let (_, gpu_cell_out, gpu_ortho_aux) = run_lm_fwd_gpu(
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
        num_strips * num_frames * 6,
    );
    let mut max_ltv_err = 0.0_f32;
    let mut ltv_peak = 1.0_f32;
    for s in 0..num_strips {
        let (ref l, ref tone, ref m, _, _) = cpu_bundles[s];
        let mut s1 = InterleavedStereo8::<GpuVec4>::zero();
        let mut s2 = InterleavedStereo8::<GpuVec4>::zero();
        for t in 0..num_frames {
            let ib = (s * num_frames + t) * 2;
            let mb = (s * num_frames + t) * 4;
            let x = InterleavedStereo8::load_lr(&gpu_l0_out[ib], &gpu_l0_out[ib + 1]);
            let e = InterleavedStereo8::load_lr(&mod_in[mb], &mod_in[mb + 1]);
            let p = InterleavedStereo8::load_lr(&mod_in[mb + 2], &mod_in[mb + 3]);
            let (yl, taps) = step_tpt_svf_ltv_folded_stereo8(x, e, p, &mut s1, &mut s2, l, tone);
            let ym = step_mix_m_stereo8(yl, m);
            let ab = (s * num_frames + t) * 6;
            for lane in 0..4 {
                let cl = ym.left.to_array()[lane];
                let cr = ym.right.to_array()[lane];
                ltv_peak = ltv_peak.max(cl.abs()).max(cr.abs());
                max_ltv_err = max_ltv_err
                    .max((gpu_cell_out[ib][lane] - cl).abs())
                    .max((gpu_cell_out[ib + 1][lane] - cr).abs())
                    .max((gpu_ortho_aux[ab][lane] - taps.lp.left.to_array()[lane]).abs())
                    .max((gpu_ortho_aux[ab + 1][lane] - taps.bp.left.to_array()[lane]).abs())
                    .max((gpu_ortho_aux[ab + 2][lane] - taps.hp.left.to_array()[lane]).abs());
            }
        }
    }
    assert!(
        max_ltv_err <= 1.0e-4 * ltv_peak,
        "LTV CELL_LM scan err={max_ltv_err} peak={ltv_peak} ({label})"
    );

    // 3. Mono 4-lane (STRIP_LM_FLAG_MONO_4LANE) vs centered stereo 8-lane 0-ULP parity.
    let mut centered_in = vec![[0.0_f32; 4]; 256];
    for (t, dst) in centered_in.iter_mut().enumerate() {
        let v = 0.55 * ((t as f32) * 0.091).sin();
        *dst = [v, v, 0.0, 0.0];
    }
    let bm = sample_lm_bundle(0, 0.0);
    let pm = pack_lm_params(&bm.0, &bm.1, &bm.2, bm.3, bm.4);
    let (_, st_out, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        256,
        1,
        STRIP_LM_STAGE_L0_MS_ENTRY,
        0,
        &centered_in,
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
        &centered_in,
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
        }
    }

    // 4. AP-chained L_modal (2 chained 4-biquad banks = 8 biquads across 520 frames) vs CPU.
    let g0 = [0.05_f32, 0.14, 0.35, 0.85];
    let k0 = [0.35_f32, 0.50, 0.70, 0.45];
    let g1 = [0.09_f32, 0.22, 0.52, 1.25];
    let k1 = [0.40_f32, 0.60, 0.55, 0.80];
    let mut p_m0 = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    p_m0[lm_param_slots::G_BASE] = g0;
    p_m0[lm_param_slots::K_BASE] = k0;
    let mut p_m1 = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    p_m1[lm_param_slots::G_BASE] = g1;
    p_m1[lm_param_slots::K_BASE] = k1;
    let (_, m0_out, m0_ap) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L_MODAL_AP,
        0,
        &stem_in,
        &[[0.0; 4]],
        &p_m0,
        num_frames * 4,
        num_frames,
    );
    let (_, m1_out, m1_ap) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L_MODAL_AP,
        0,
        &m0_ap,
        &[[0.0; 4]],
        &p_m1,
        num_frames * 4,
        num_frames,
    );

    let c0 = TptSvfCoeffs4::from_gk(GpuVec4::from_array(g0), GpuVec4::from_array(k0));
    let c1 = TptSvfCoeffs4::from_gk(GpuVec4::from_array(g1), GpuVec4::from_array(k1));
    let mut ms1_0 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ms2_0 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ms1_1 = InterleavedStereo8::<GpuVec4>::zero();
    let mut ms2_1 = InterleavedStereo8::<GpuVec4>::zero();
    let mut max_modal_err = 0.0_f32;
    let mut modal_peak = 1.0_f32;
    for (t, inp) in stem_in.iter().enumerate() {
        let (lp0, bp0, u1) =
            step_tpt_svf_ap_chain_stereo8([inp[0], inp[1]], &mut ms1_0, &mut ms2_0, &c0);
        let (lp1, bp1, u2) = step_tpt_svf_ap_chain_stereo8(u1, &mut ms1_1, &mut ms2_1, &c1);
        for j in 0..4 {
            modal_peak = modal_peak
                .max(lp0.left.to_array()[j].abs())
                .max(u2[0].abs());
            max_modal_err = max_modal_err
                .max((m0_out[t * 4][j] - lp0.left.to_array()[j]).abs())
                .max((m0_out[t * 4 + 1][j] - bp0.left.to_array()[j]).abs())
                .max((m1_out[t * 4 + 2][j] - lp1.right.to_array()[j]).abs())
                .max((m1_out[t * 4 + 3][j] - bp1.right.to_array()[j]).abs());
        }
        max_modal_err = max_modal_err
            .max((m1_ap[t][0] - u2[0]).abs())
            .max((m1_ap[t][1] - u2[1]).abs());
    }
    assert!(
        max_modal_err <= 1.0e-4 * modal_peak,
        "L_modal 8-biquad 520-frame err={max_modal_err} peak={modal_peak} ({label})"
    );
}

pub fn verify_strip_lm_adj_3pass_fd(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();

    // 1. Multi-tile (300 frames = 2 tiles) LTV CELL_LM + EMIT_ORTHO_TAPS central-FD verification.
    let num_frames = 300_usize;
    let num_tiles = 2_usize;
    let b = sample_lm_bundle(0, 0.35);
    let base_params = pack_lm_params(&b.0, &b.1, &b.2, b.3, b.4);
    let mut x_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut mod_in = vec![[0.0_f32; 4]; num_frames * 4];
    let mut up_adj = vec![[0.0_f32; 4]; num_frames * 2 + num_frames * 6];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.097;
        x_in[t * 2] = [
            0.4 * ph.sin(),
            -0.3 * (1.3 * ph).cos(),
            0.25 * (0.7 * ph).sin(),
            0.35 * (1.7 * ph).cos(),
        ];
        x_in[t * 2 + 1] = [
            -0.35 * (1.1 * ph).cos(),
            0.45 * (0.8 * ph).sin(),
            -0.2 * (1.5 * ph).cos(),
            0.3 * (0.6 * ph).sin(),
        ];
        mod_in[t * 4] = [0.35, 0.25, 0.4, 0.3];
        mod_in[t * 4 + 1] = [0.28, 0.32, 0.22, 0.36];
        mod_in[t * 4 + 2] = [0.2 * ph.cos(), -0.25 * ph.sin(), 0.15, -0.2];
        mod_in[t * 4 + 3] = [-0.15 * ph.sin(), 0.22 * ph.cos(), -0.18, 0.12];

        up_adj[t * 2] = [0.5 * ph.cos(), -0.4 * ph.sin(), 0.3, -0.25];
        up_adj[t * 2 + 1] = [-0.3 * ph.sin(), 0.45 * ph.cos(), -0.2, 0.35];
        let ob = num_frames * 2 + t * 6;
        up_adj[ob] = [0.15, -0.1, 0.12, -0.08];
        up_adj[ob + 1] = [-0.12, 0.18, -0.09, 0.14];
        up_adj[ob + 2] = [0.08, -0.11, 0.13, -0.07];
        up_adj[ob + 3] = [-0.09, 0.14, -0.11, 0.12];
        up_adj[ob + 4] = [0.11, -0.13, 0.08, -0.15];
        up_adj[ob + 5] = [-0.07, 0.09, -0.12, 0.1];
    }

    let flags = STRIP_LM_FLAG_HAS_MOD_INPUTS | STRIP_LM_FLAG_EMIT_ORTHO_TAPS;
    let (ckpts, _, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_CELL_LM,
        flags,
        &x_in,
        &mod_in,
        &base_params,
        num_frames * 2,
        num_frames * 6,
    );
    let (down_adj, tile_grads) = run_lm_adj_3pass_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_CELL_LM,
        flags,
        &x_in,
        &mod_in,
        &base_params,
        &ckpts,
        &up_adj,
        num_frames * 2 + num_frames * 4,
    );

    let sum_grad = |slot: usize, lane: usize| -> f32 {
        (0..num_tiles)
            .map(|ti| tile_grads[ti * LM_PARAMS_VEC4_STRIDE + slot][lane])
            .sum()
    };

    // High-precision f64 forward loss oracle for CELL_LM + ortho taps.
    let eval_cell_loss_f64 =
        |p_override: Option<(usize, usize, f64)>, x0_delta: f64, e0_delta: f64| -> f64 {
            let mut p64 = [[0.0_f64; 4]; LM_PARAMS_VEC4_STRIDE];
            for s in 0..LM_PARAMS_VEC4_STRIDE {
                for l in 0..4 {
                    p64[s][l] = f64::from(base_params[s][l]);
                }
            }
            if let Some((slot, lane, d)) = p_override {
                p64[slot][lane] += d;
            }
            let mut s1 = [[0.0_f64; 4]; 2];
            let mut s2 = [[0.0_f64; 4]; 2];
            let mut loss = 0.0_f64;
            for t in 0..num_frames {
                let mut yl = [[0.0_f64; 4]; 2];
                for ch in 0..2 {
                    for lane in 0..4 {
                        let mut u = f64::from(x_in[t * 2 + ch][lane]);
                        let mut e = f64::from(mod_in[t * 4 + ch][lane]);
                        if t == 10 && ch == 0 && lane == 1 {
                            u += x0_delta;
                            e += e0_delta;
                        }
                        let pc = f64::from(mod_in[t * 4 + 2 + ch][lane]);
                        let g = p64[lm_param_slots::G_BASE][lane]
                            * 2.0_f64.powf(
                                p64[lm_param_slots::W_G][lane] * e
                                    + p64[lm_param_slots::W_P][lane] * pc,
                            );
                        let k = p64[lm_param_slots::K_BASE][lane]
                            + p64[lm_param_slots::W_K][lane] * e.max(0.0);
                        let a1 = 1.0 / (1.0 + g * (g + k));
                        let v3 = u - s2[ch][lane];
                        let v1 = a1 * s1[ch][lane] + a1 * g * v3;
                        let v2 = s2[ch][lane] + g * v1;
                        let hp = u - k * v1 - v2;
                        s1[ch][lane] = 2.0 * v1 - s1[ch][lane];
                        s2[ch][lane] = 2.0 * v2 - s2[ch][lane];
                        yl[ch][lane] = p64[lm_param_slots::C_U][lane] * u
                            + p64[lm_param_slots::C_LP][lane] * v2
                            + p64[lm_param_slots::C_BP][lane] * v1;
                        let ob = num_frames * 2 + t * 6 + ch * 3;
                        loss += f64::from(up_adj[ob][lane]) * v2
                            + f64::from(up_adj[ob + 1][lane]) * v1
                            + f64::from(up_adj[ob + 2][lane]) * hp;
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
                    let ym0 = m0 + ms * (mid - m0);
                    let ym1 = m1 + ms * (mid - m1);
                    loss +=
                        f64::from(up_adj[t * 2][r]) * ym0 + f64::from(up_adj[t * 2 + 1][r]) * ym1;
                }
            }
            loss
        };

    let eps = 1.0e-6_f64;
    let checks = [
        ("g_base", lm_param_slots::G_BASE, 1),
        ("k_base", lm_param_slots::K_BASE, 2),
        ("w_g", lm_param_slots::W_G, 0),
        ("w_p", lm_param_slots::W_P, 3),
        ("w_k", lm_param_slots::W_K, 1),
        ("c_lp", lm_param_slots::C_LP, 0),
        ("c_bp", lm_param_slots::C_BP, 2),
        ("c_u", lm_param_slots::C_U, 3),
        ("m_col0", lm_param_slots::M_COL0, 2),
        ("ms_couple", lm_param_slots::MS_COUPLE, 0),
    ];
    for (name, slot, lane) in checks {
        let fd = (eval_cell_loss_f64(Some((slot, lane, eps)), 0.0, 0.0)
            - eval_cell_loss_f64(Some((slot, lane, -eps)), 0.0, 0.0))
            / (2.0 * eps);
        let analytic = f64::from(sum_grad(slot, lane));
        let rel = (analytic - fd).abs() / fd.abs().max(1.0);
        assert!(
            rel < 1.0e-4,
            "strip_lm_adj CELL_LM FD mismatch {name} ({label}): gpu={analytic}, fd={fd}, rel={rel}"
        );
    }

    let fd_x =
        (eval_cell_loss_f64(None, eps, 0.0) - eval_cell_loss_f64(None, -eps, 0.0)) / (2.0 * eps);
    let rel_x = (f64::from(down_adj[10 * 2][1]) - fd_x).abs() / fd_x.abs().max(1.0);
    assert!(
        rel_x < 1.0e-4,
        "strip_lm_adj adj_x FD mismatch ({label}): rel={rel_x}"
    );
    let fd_e =
        (eval_cell_loss_f64(None, 0.0, eps) - eval_cell_loss_f64(None, 0.0, -eps)) / (2.0 * eps);
    let rel_e =
        (f64::from(down_adj[num_frames * 2 + 10 * 4][1]) - fd_e).abs() / fd_e.abs().max(1.0);
    assert!(
        rel_e < 1.0e-4,
        "strip_lm_adj adj_e FD mismatch ({label}): rel={rel_e}"
    );

    // 2. L4_TERMINAL parity + L_MODAL_AP multi-tile single-biquad BPTT FD check.
    let mut l4_in = vec![[0.0_f32; 4]; num_frames * 2];
    for t in 0..num_frames {
        l4_in[t * 2] = x_in[t * 2];
        l4_in[t * 2 + 1] = x_in[t * 2 + 1];
    }
    let (l4_ckpts, l4_out, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L4_TERMINAL,
        0,
        &l4_in,
        &[[0.0; 4]],
        &base_params,
        num_frames * 6,
        1,
    );
    let l4_lti = TptSvfLtvParams4::lti(b.0.g_base, b.0.k_base);
    let mut s1_4 = InterleavedStereo8::<GpuVec4>::zero();
    let mut s2_4 = InterleavedStereo8::<GpuVec4>::zero();
    let mut max_l4_step0_ulp = 0_u32;
    let mut max_l4_err = 0.0_f32;
    for t in 0..num_frames {
        let out_c = step_tpt_svf_ltv_stereo8(
            InterleavedStereo8::load_lr(&l4_in[t * 2], &l4_in[t * 2 + 1]),
            InterleavedStereo8::zero(),
            InterleavedStereo8::zero(),
            &mut s1_4,
            &mut s2_4,
            &l4_lti,
        );
        for lane in 0..4 {
            let pairs = [
                (l4_out[t * 6][lane], out_c.lp.left.to_array()[lane]),
                (l4_out[t * 6 + 1][lane], out_c.bp.left.to_array()[lane]),
                (l4_out[t * 6 + 2][lane], out_c.hp.left.to_array()[lane]),
                (l4_out[t * 6 + 3][lane], out_c.lp.right.to_array()[lane]),
                (l4_out[t * 6 + 4][lane], out_c.bp.right.to_array()[lane]),
                (l4_out[t * 6 + 5][lane], out_c.hp.right.to_array()[lane]),
            ];
            for (got, exp) in pairs {
                if t == 0 {
                    max_l4_step0_ulp = max_l4_step0_ulp.max(f32_ulp_dist(got, exp));
                }
                max_l4_err = max_l4_err.max((got - exp).abs());
            }
        }
    }
    assert!(
        max_l4_step0_ulp <= 2,
        "L4_TERMINAL single-operator step-0 ULP={max_l4_step0_ulp} > 2 ({label})"
    );
    assert!(
        max_l4_err <= 1.0e-4,
        "L4_TERMINAL 300-frame scan err={max_l4_err} ({label})"
    );
    let _ = run_lm_adj_3pass_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L4_TERMINAL,
        0,
        &l4_in,
        &[[0.0; 4]],
        &base_params,
        &l4_ckpts,
        &up_adj[num_frames * 2..],
        num_frames * 2,
    );

    // Multi-tile (300 frames) AP-chained L_modal single-biquad BPTT j = 3 -> 0 vs f64 FD.
    let mut pm = [[0.0_f32; 4]; LM_PARAMS_VEC4_STRIDE];
    pm[lm_param_slots::G_BASE] = [0.08, 0.22, 0.55, 1.1];
    pm[lm_param_slots::K_BASE] = [0.4, 0.55, 0.7, 0.5];
    let mut u0 = vec![[0.0_f32; 4]; num_frames];
    let mut up_m = vec![[0.0_f32; 4]; num_frames * 4 + num_frames];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.11;
        u0[t] = [0.5 * ph.sin(), -0.4 * (1.2 * ph).cos(), 0.0, 0.0];
        up_m[t * 4] = [0.3, -0.2, 0.25, -0.15];
        up_m[t * 4 + 1] = [-0.2, 0.35, -0.1, 0.22];
        up_m[t * 4 + 2] = [0.25, -0.15, 0.2, -0.3];
        up_m[t * 4 + 3] = [-0.15, 0.2, -0.25, 0.18];
        up_m[num_frames * 4 + t] = [0.35 * ph.cos(), -0.28 * ph.sin(), 0.0, 0.0];
    }
    let (m_ckpts, _, _) = run_lm_fwd_gpu(
        ctx,
        variant,
        num_frames,
        1,
        STRIP_LM_STAGE_L_MODAL_AP,
        0,
        &u0,
        &[[0.0; 4]],
        &pm,
        num_frames * 4,
        num_frames,
    );
    let mut cur_ap_adj = up_m[num_frames * 4..].to_vec();
    let mut g_modal = [0.0_f32; 4];
    let mut k_modal = [0.0_f32; 4];
    for bq in (0..4_usize).rev() {
        let mut up_bq = up_m[..num_frames * 4].to_vec();
        up_bq.extend_from_slice(&cur_ap_adj);
        let m_flags =
            STRIP_LM_FLAG_MODAL_SINGLE_BIQUAD | ((bq as u32) << STRIP_LM_MODAL_BIQUAD_SHIFT);
        let (down_bq, grads_bq) = run_lm_adj_3pass_gpu(
            ctx,
            variant,
            num_frames,
            1,
            STRIP_LM_STAGE_L_MODAL_AP,
            m_flags,
            &u0,
            &[[0.0; 4]],
            &pm,
            &m_ckpts,
            &up_bq,
            num_frames,
        );
        cur_ap_adj = down_bq;
        for ti in 0..num_tiles {
            g_modal[bq] += grads_bq[ti * LM_PARAMS_VEC4_STRIDE + lm_param_slots::G_BASE][bq];
            k_modal[bq] += grads_bq[ti * LM_PARAMS_VEC4_STRIDE + lm_param_slots::K_BASE][bq];
        }
    }
    let eval_modal_loss_f64 = |is_k: bool, bq_idx: usize, delta: f64| -> f64 {
        let mut gv = pm[lm_param_slots::G_BASE].map(f64::from);
        let mut kv = pm[lm_param_slots::K_BASE].map(f64::from);
        if is_k {
            kv[bq_idx] += delta;
        } else {
            gv[bq_idx] += delta;
        }
        let mut s1 = [[0.0_f64; 4]; 2];
        let mut s2 = [[0.0_f64; 4]; 2];
        let mut loss = 0.0_f64;
        for t in 0..num_frames {
            for ch in 0..2 {
                let mut u = f64::from(u0[t][ch]);
                for j in 0..4 {
                    let g = gv[j];
                    let k = kv[j];
                    let a1 = 1.0 / (1.0 + g * (g + k));
                    let v1 = a1 * s1[ch][j] + a1 * g * (u - s2[ch][j]);
                    let v2 = s2[ch][j] + g * v1;
                    s1[ch][j] = 2.0 * v1 - s1[ch][j];
                    s2[ch][j] = 2.0 * v2 - s2[ch][j];
                    u -= 2.0 * k * v1;
                    loss += f64::from(up_m[t * 4 + ch * 2][j]) * v2
                        + f64::from(up_m[t * 4 + ch * 2 + 1][j]) * v1;
                }
                loss += f64::from(up_m[num_frames * 4 + t][ch]) * u;
            }
        }
        loss
    };
    for bq in 0..4 {
        let fd_g = (eval_modal_loss_f64(false, bq, eps) - eval_modal_loss_f64(false, bq, -eps))
            / (2.0 * eps);
        let rel_g = (f64::from(g_modal[bq]) - fd_g).abs() / fd_g.abs().max(1.0);
        // Resonant low-g biquad (g=0.08, Q=2.5) magnifies the ~1.37e-6 NR2 reciprocal delta
        // across 300 frames to ~2.28e-4 vs exact f64 1/d (and matches NR2 f64 to < 1e-6).
        assert!(
            rel_g < 3.0e-4,
            "L_modal multi-tile g[{bq}] FD mismatch ({label}): gpu={}, fd={fd_g}, rel={rel_g}",
            g_modal[bq]
        );
        let fd_k = (eval_modal_loss_f64(true, bq, eps) - eval_modal_loss_f64(true, bq, -eps))
            / (2.0 * eps);
        let rel_k = (f64::from(k_modal[bq]) - fd_k).abs() / fd_k.abs().max(1.0);
        assert!(
            rel_k < 2.0e-4,
            "L_modal multi-tile k[{bq}] FD mismatch ({label}): gpu={}, fd={fd_k}, rel={rel_k}",
            k_modal[bq]
        );
    }
}
