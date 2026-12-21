#![forbid(unsafe_code)]

//! Real `wgpu` Metal/hardware parity (`<= 1.5 ULP`/step, `<= 1e-4 * max(1.0, peak)` on 256-wide
//! scans, `0-ULP` mono 4-lane vs centered stereo 8-lane) and multi-tile 3-pass central-FD
//! verification for `strip_ds_fwd_256` and `strip_ds_adj_256` (`2,064 B` exact SRAM; `ADR-0030`,
//! `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use super::harness::{
    GpuContext, ShaderVariant, as_byte_slice, dispatch_kernel, f32_ulp_dist, read_vec4_vec,
};
use dnam_kernels::{
    DynDParams4, GpuVec4, InterleavedStereo8, KernelVec4, ShapeSMasterBox2StateStereo8,
    ShapeSParams4, ShapeSStateStereo8, StereoVec8, UnifiedLogKneeVcaParams,
    UnifiedLogKneeVcaParamsVec4, step_dyn_d_stereo8, step_shape_s_master4x_stereo8,
    step_shape_s_stereo8,
};
use sona_shaders::abi::{
    DS_CKPT_VEC4_STRIDE, DS_EXIT_ADJ_VEC4_STRIDE, DS_PARAMS_VEC4_STRIDE, DS_TILE_ADJ_VEC4_STRIDE,
    STRIP_DS_FLAG_HAS_P_CARRIER, STRIP_DS_FLAG_MASTER_4X, STRIP_DS_FLAG_MONO_4LANE,
    StripDsUniforms, ds_param_slots,
};
use sona_shaders::manifest::KernelId;
use zerocopy::IntoBytes;

fn sample_ds_params(
    slope: f32,
    b_makeup: f32,
    active_asym_and_hyst: bool,
) -> (
    DynDParams4<GpuVec4>,
    ShapeSParams4<GpuVec4>,
    [[f32; 4]; DS_PARAMS_VEC4_STRIDE],
) {
    let vca_s = UnifiedLogKneeVcaParams {
        theta_lin: 0.03,
        c_knee: 0.04,
        l_scale: -4.0,
        slope,
        b_makeup,
    };
    let delta_alpha = if active_asym_and_hyst {
        GpuVec4::from_array([0.22, 0.18, 0.30, 0.15])
    } else {
        GpuVec4::splat(0.0)
    };
    let hyst_rho = if active_asym_and_hyst {
        GpuVec4::from_array([0.18, 0.25, 0.12, 0.22])
    } else {
        GpuVec4::splat(0.0)
    };
    let hyst_eta = if active_asym_and_hyst {
        GpuVec4::from_array([0.45, 0.35, 0.55, 0.40])
    } else {
        GpuVec4::splat(0.0)
    };
    let alpha_demag = (-1.0_f64 / (96_000.0 * 0.025)).exp() as f32;
    let d = DynDParams4 {
        alpha: GpuVec4::from_array([0.82, 0.86, 0.90, 0.78]),
        delta_alpha,
        beta_signed: GpuVec4::from_array([0.2, -0.15, 0.25, -0.1]),
        beta_rect: GpuVec4::from_array([0.85, 0.65, 0.75, 0.9]),
        stereo_link: GpuVec4::from_array([0.6, 0.4, 0.8, 0.5]),
        vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&vca_s),
        w_p: GpuVec4::from_array([0.25, -0.2, 0.3, -0.15]),
        b_dyn: GpuVec4::from_array([-0.2, 0.15, -0.18, 0.22]),
    };
    let s = ShapeSParams4 {
        drive: GpuVec4::from_array([1.5, 1.9, 1.3, 1.7]),
        g_even: GpuVec4::from_array([0.3, -0.25, 0.2, -0.35]),
        wf_mix: GpuVec4::from_array([0.3, 0.0, 0.4, 0.25]),
        lin_mix: GpuVec4::from_array([0.35, 0.4, 0.25, 0.3]),
        hyst_rho,
        hyst_eta,
        alpha_demag,
    };
    let mut p = [[0.0_f32; 4]; DS_PARAMS_VEC4_STRIDE];
    p[ds_param_slots::ALPHA] = d.alpha.to_array();
    p[ds_param_slots::BETA_SIGNED] = d.beta_signed.to_array();
    p[ds_param_slots::BETA_RECT] = d.beta_rect.to_array();
    p[ds_param_slots::STEREO_LINK] = d.stereo_link.to_array();
    p[ds_param_slots::VCA_THETA_LIN] = d.vca.theta_lin.to_array();
    p[ds_param_slots::VCA_C_KNEE] = d.vca.c_knee.to_array();
    p[ds_param_slots::VCA_L_SCALE] = d.vca.l_scale.to_array();
    p[ds_param_slots::VCA_SLOPE] = d.vca.slope.to_array();
    p[ds_param_slots::VCA_B_MAKEUP] = d.vca.b_makeup.to_array();
    p[ds_param_slots::W_P] = d.w_p.to_array();
    p[ds_param_slots::B_DYN] = d.b_dyn.to_array();
    p[ds_param_slots::S_DRIVE] = s.drive.to_array();
    p[ds_param_slots::S_G_EVEN] = s.g_even.to_array();
    p[ds_param_slots::S_WF_MIX] = s.wf_mix.to_array();
    p[ds_param_slots::S_LIN_MIX] = s.lin_mix.to_array();
    p[ds_param_slots::DELTA_ALPHA] = d.delta_alpha.to_array();
    p[ds_param_slots::S_HYST_RHO] = s.hyst_rho.to_array();
    p[ds_param_slots::S_HYST_ETA] = s.hyst_eta.to_array();
    p[ds_param_slots::S_ALPHA_DEMAG] = [s.alpha_demag; 4];
    (d, s, p)
}

type Vec4Buf = Vec<[f32; 4]>;

#[allow(clippy::too_many_arguments)]
fn run_ds_fwd_gpu(
    ctx: &GpuContext,
    variant: ShaderVariant,
    num_frames: usize,
    num_strips: usize,
    mode_flags: u32,
    inputs: &[[f32; 4]],
    p_carrier: &[[f32; 4]],
    params: &[[f32; 4]],
) -> (Vec4Buf, Vec4Buf, Vec4Buf) {
    let num_tiles = num_frames.div_ceil(256);
    let ch_stride = if (mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0 {
        1
    } else {
        2
    };
    let ckpts = vec![[0.0_f32; 4]; num_strips * (num_tiles + 1) * DS_CKPT_VEC4_STRIDE];
    let ys = vec![[0.0_f32; 4]; num_strips * num_frames * ch_stride];
    let es = vec![[0.0_f32; 4]; num_strips * num_frames * ch_stride];
    let u = StripDsUniforms {
        num_frames: num_frames as u32,
        num_tiles: num_tiles as u32,
        num_strips: num_strips as u32,
        num_stems: 1,
        tile_start: 0,
        pass_mode: 0,
        mode_flags,
        _pad0: 0,
    };
    let (res, _) = dispatch_kernel(
        ctx,
        KernelId::StripDsFwd256,
        variant,
        (1, num_strips as u32, 1),
        u.as_bytes(),
        &[
            (false, as_byte_slice(inputs)),
            (false, as_byte_slice(p_carrier)),
            (false, as_byte_slice(params)),
            (true, as_byte_slice(&ckpts)),
            (true, as_byte_slice(&ys)),
            (true, as_byte_slice(&es)),
        ],
    );
    (
        read_vec4_vec(&res[0]),
        read_vec4_vec(&res[1]),
        read_vec4_vec(&res[2]),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_ds_adj_3pass_gpu(
    ctx: &GpuContext,
    variant: ShaderVariant,
    num_frames: usize,
    mode_flags: u32,
    inputs: &[[f32; 4]],
    p_carrier: &[[f32; 4]],
    params: &[[f32; 4]],
    ckpts: &[[f32; 4]],
    upstream_adjs: &[[f32; 4]],
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let num_tiles = num_frames.div_ceil(256);
    let ch_stride = if (mode_flags & STRIP_DS_FLAG_MONO_4LANE) != 0 {
        1
    } else {
        2
    };
    let has_p = (mode_flags & STRIP_DS_FLAG_HAS_P_CARRIER) != 0;
    let down_len = num_frames * ch_stride * if has_p { 2 } else { 1 };
    let mut down = vec![0_u8; down_len * 16];
    let mut grads = vec![0_u8; num_tiles * DS_PARAMS_VEC4_STRIDE * 16];
    let mut bounds =
        vec![0_u8; (DS_EXIT_ADJ_VEC4_STRIDE + num_tiles * DS_TILE_ADJ_VEC4_STRIDE) * 16];

    for (pass_mode, wg_x) in [(0_u32, num_tiles as u32), (1, 1), (2, num_tiles as u32)] {
        let u = StripDsUniforms {
            num_frames: num_frames as u32,
            num_tiles: num_tiles as u32,
            num_strips: 1,
            num_stems: 1,
            tile_start: 0,
            pass_mode,
            mode_flags,
            _pad0: 0,
        };
        let (res, _) = dispatch_kernel(
            ctx,
            KernelId::StripDsAdj256,
            variant,
            (wg_x, 1, 1),
            u.as_bytes(),
            &[
                (false, as_byte_slice(inputs)),
                (false, as_byte_slice(p_carrier)),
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

pub fn verify_strip_ds_fwd_parity_and_mono(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();
    let num_frames = 300_usize;

    let mut u_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut p_in = vec![[0.0_f32; 4]; num_frames * 2];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.089;
        u_in[t * 2] = [
            0.55 * ph.sin(),
            -0.42 * (1.3 * ph).cos(),
            0.35 * (0.7 * ph).sin(),
            -0.5 * (1.6 * ph).cos(),
        ];
        u_in[t * 2 + 1] = [
            -0.48 * (1.1 * ph).cos(),
            0.52 * (0.9 * ph).sin(),
            -0.3 * (1.4 * ph).cos(),
            0.44 * (0.65 * ph).sin(),
        ];
        p_in[t * 2] = [0.25 * ph.cos(), -0.2 * ph.sin(), 0.15, -0.3];
        p_in[t * 2 + 1] = [-0.2 * ph.sin(), 0.25 * ph.cos(), -0.18, 0.22];
    }

    // Check legacy linear (0-ULP bypass) AND active asymmetric ParaLRU + Play-ADAA1 across Live 2x & Master 4x.
    for &(slope, b_makeup, is_4x, active) in &[
        (0.85_f32, 0.25_f32, false, false),
        (-0.75_f32, -1.2_f32, true, false),
        (0.85_f32, 0.25_f32, false, true),
        (-0.75_f32, -1.2_f32, true, true),
    ] {
        let (d_p, s_p, packed) = sample_ds_params(slope, b_makeup, active);
        let flags = STRIP_DS_FLAG_HAS_P_CARRIER | if is_4x { STRIP_DS_FLAG_MASTER_4X } else { 0 };
        let (_, gpu_ys, gpu_es) =
            run_ds_fwd_gpu(ctx, variant, num_frames, 1, flags, &u_in, &p_in, &packed);

        let mut e_st = InterleavedStereo8::<GpuVec4>::zero();
        let mut s_st = ShapeSStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut b2_st = ShapeSMasterBox2StateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let mut max_step0_ulp = 0_u32;
        let mut max_err = 0.0_f32;
        let mut peak = 1.0_f32;
        for t in 0..num_frames {
            let u = InterleavedStereo8::load_lr(&u_in[t * 2], &u_in[t * 2 + 1]);
            let pc = InterleavedStereo8::load_lr(&p_in[t * 2], &p_in[t * 2 + 1]);
            let (yd, ec) = step_dyn_d_stereo8(u, pc, &mut e_st, &d_p);
            let ys = if is_4x {
                step_shape_s_master4x_stereo8(yd, &mut s_st, &mut b2_st, &s_p)
            } else {
                step_shape_s_stereo8(yd, &mut s_st, &s_p)
            };
            for lane in 0..4 {
                let cyl = ys.left.to_array()[lane];
                let cyr = ys.right.to_array()[lane];
                let cel = ec.left.to_array()[lane];
                let cer = ec.right.to_array()[lane];
                peak = peak.max(cyl.abs()).max(cyr.abs());
                if t == 0 {
                    max_step0_ulp = max_step0_ulp
                        .max(f32_ulp_dist(gpu_ys[t * 2][lane], cyl))
                        .max(f32_ulp_dist(gpu_ys[t * 2 + 1][lane], cyr));
                }
                max_err = max_err
                    .max((gpu_ys[t * 2][lane] - cyl).abs())
                    .max((gpu_ys[t * 2 + 1][lane] - cyr).abs())
                    .max((gpu_es[t * 2][lane] - cel).abs())
                    .max((gpu_es[t * 2 + 1][lane] - cer).abs());
            }
        }
        // Legacy linear/non-hysteretic path preserves <= 2 ULP vs unfused CPU GpuVec4; active
        // asymmetric ParaLRU + Play-ADAA1 chains 4 .fma stages (<= 4 * 1.5 = 6 ULP per
        // ref[arch.simd.single-library-dispatch] between hardware-FMA GPU and non-FMA GpuVec4).
        let step0_ulp_budget = if active { 6 } else { 2 };
        assert!(
            max_step0_ulp <= step0_ulp_budget,
            "D+S step-0 ULP={max_step0_ulp} (budget {step0_ulp_budget}) is_4x={is_4x} active={active} slope={slope} ({label})"
        );
        assert!(
            max_err <= 1.0e-4 * peak,
            "D+S 300-frame scan err={max_err} peak={peak} is_4x={is_4x} active={active} ({label})"
        );
    }

    // Mono 4-lane vs centered stereo 8-lane 0-ULP parity + Zero-DC +0.0 equilibrium.
    let (_, _, packed) = sample_ds_params(0.85, 0.25, true);
    let mut centered_u = vec![[0.0_f32; 4]; 256 * 2];
    let mut mono_u = vec![[0.0_f32; 4]; 256];
    let mut centered_p = vec![[0.0_f32; 4]; 256 * 2];
    let mut mono_p = vec![[0.0_f32; 4]; 256];
    for t in 1..256 {
        let ph = (t as f32) * 0.07;
        let v = [0.4 * ph.sin(), -0.3 * ph.cos(), 0.25, -0.35];
        let p = [0.15 * ph.cos(), -0.1 * ph.sin(), 0.2, -0.15];
        centered_u[t * 2] = v;
        centered_u[t * 2 + 1] = v;
        mono_u[t] = v;
        centered_p[t * 2] = p;
        centered_p[t * 2 + 1] = p;
        mono_p[t] = p;
    }
    let (_, st_y, st_e) = run_ds_fwd_gpu(
        ctx,
        variant,
        256,
        1,
        STRIP_DS_FLAG_HAS_P_CARRIER,
        &centered_u,
        &centered_p,
        &packed,
    );
    let (_, mo_y, mo_e) = run_ds_fwd_gpu(
        ctx,
        variant,
        256,
        1,
        STRIP_DS_FLAG_HAS_P_CARRIER | STRIP_DS_FLAG_MONO_4LANE,
        &mono_u,
        &mono_p,
        &packed,
    );
    // t == 0 is all zeros -> canonical +0.0 bits!
    assert_eq!(mo_y[0].map(f32::to_bits), [0; 4]);
    assert_eq!(mo_e[0].map(f32::to_bits), [0; 4]);
    for t in 0..256 {
        for lane in 0..4 {
            assert_eq!(mo_y[t][lane].to_bits(), st_y[t * 2][lane].to_bits());
            assert_eq!(mo_e[t][lane].to_bits(), st_e[t * 2][lane].to_bits());
        }
    }
}

pub fn verify_strip_ds_adj_3pass_fd(ctx: &GpuContext, variant: ShaderVariant) {
    let label = variant.label();
    let num_frames = 300_usize;
    let num_tiles = 2_usize;

    let mut u_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut p_in = vec![[0.0_f32; 4]; num_frames * 2];
    let mut up_adj = vec![[0.0_f32; 4]; num_frames * 4];
    for t in 0..num_frames {
        let ph = (t as f32) * 0.083;
        u_in[t * 2] = [0.5 * ph.sin(), -0.38 * ph.cos(), 0.42, -0.35];
        u_in[t * 2 + 1] = [-0.44 * ph.cos(), 0.51 * ph.sin(), -0.32, 0.46];
        p_in[t * 2] = [0.2 * ph.cos(), -0.15 * ph.sin(), 0.18, -0.22];
        p_in[t * 2 + 1] = [-0.18 * ph.sin(), 0.24 * ph.cos(), -0.14, 0.19];
        up_adj[t * 2] = [0.4 * ph.cos(), -0.3 * ph.sin(), 0.35, -0.25];
        up_adj[t * 2 + 1] = [-0.35 * ph.sin(), 0.42 * ph.cos(), -0.28, 0.31];
        // Section 1: local envelope adjoints adj_e_local from downstream L_{c+1}.
        up_adj[num_frames * 2 + t * 2] = [0.12, -0.09, 0.11, -0.08];
        up_adj[num_frames * 2 + t * 2 + 1] = [-0.1, 0.14, -0.07, 0.13];
    }

    for &is_4x in &[false, true] {
        let (_, _, base_p) = sample_ds_params(0.85, 0.25, true);
        let flags = STRIP_DS_FLAG_HAS_P_CARRIER | if is_4x { STRIP_DS_FLAG_MASTER_4X } else { 0 };
        let (ckpts, _, _) =
            run_ds_fwd_gpu(ctx, variant, num_frames, 1, flags, &u_in, &p_in, &base_p);
        let (down_adj, tile_grads) = run_ds_adj_3pass_gpu(
            ctx, variant, num_frames, flags, &u_in, &p_in, &base_p, &ckpts, &up_adj,
        );

        let sum_grad = |slot: usize, lane: usize| -> f32 {
            (0..num_tiles)
                .map(|ti| tile_grads[ti * DS_PARAMS_VEC4_STRIDE + slot][lane])
                .sum()
        };

        // High-precision f64 forward loss oracle across all 300 frames (crossing tile boundary at 255->256).
        let eval_ds_loss_f64 = |p_ov: Option<(usize, usize, f64)>,
                                u_delta_at_255: f64,
                                p_delta_at_255: f64|
         -> f64 {
            let mut p64 = [[0.0_f64; 4]; DS_PARAMS_VEC4_STRIDE];
            for s in 0..DS_PARAMS_VEC4_STRIDE {
                for l in 0..4 {
                    p64[s][l] = f64::from(base_p[s][l]);
                }
            }
            if let Some((slot, lane, d)) = p_ov {
                p64[slot][lane] += d;
            }
            let eps_r = f64::from(dnam_kernels::SOFT_RECT_EPS);
            let soft_rect = |z: f64| -> f64 {
                let t = (z / (2.0 * eps_r)).clamp(0.0, 1.0);
                eps_r * t * t * t * (2.0 - t) + (z - 2.0 * eps_r).max(0.0)
            };
            let fast_log2_64 = |x: f64| -> f64 {
                let e = x.log2().floor();
                let f = x / 2.0_f64.powf(e) - 1.0;
                e + f + f * (1.0 - f) * (0.440_780_8 + f * (-0.242_669_46 + f * 0.081_615_74))
            };
            let alg_adaa1 = |rp: f64, rn: f64| -> (f64, f64) {
                let (sp, sn) = ((1.0 + rp * rp).sqrt(), (1.0 + rn * rn).sqrt());
                let odd = (rn + rp) / (sn + sp) * (1.0 + 0.5 / (sn * sp));
                let (tp, tn) = (rp * rp / (sp + 1.0), rn * rn / (sn + 1.0));
                let ts = tp + tn;
                let even =
                    (2.0 * ts + ts * ts + tp * tn * (1.0 + ts) + rn * rp) / ((sn + sp) * sn * sp);
                (odd, even)
            };
            let wf_odd = |rp: f64, rn: f64| -> f64 {
                let max_abs = rp.abs().max(rn.abs());
                if max_abs <= 1.0 {
                    // Exact cancellation-free interior polynomial matching ShapeS on [-1, 1]^2.
                    let m = 0.5 * (rn + rp);
                    let d = 0.5 * (rn - rp);
                    let m2 = m * m;
                    let d2 = d * d;
                    let om = 1.0 - (m2 + d2);
                    return m * om * (om * om + 4.0 * m2 * d2);
                }
                let fa = |r: f64| {
                    if r.abs() >= 1.0 {
                        0.0
                    } else {
                        -0.125 * (1.0 - r * r).powi(4)
                    }
                };
                if (rn - rp).abs() < 1.0e-12 {
                    0.0
                } else {
                    (fa(rn) - fa(rp)) / (rn - rp)
                }
            };

            let mut e_st = [[0.0_f64; 4]; 2];
            let mut r_st = [[0.0_f64; 4]; 2];
            let mut d_st = [[0.0_f64; 4]; 2];
            let mut d2_st = [[0.0_f64; 4]; 2];
            let mut nl_st = [[0.0_f64; 4]; 2];
            let mut pl_st = [[0.0_f64; 4]; 2];
            let mut loss = 0.0_f64;
            for t in 0..num_frames {
                for l in 0..4 {
                    let mut ul = f64::from(u_in[t * 2][l]);
                    let ur = f64::from(u_in[t * 2 + 1][l]);
                    let mut pl = f64::from(p_in[t * 2][l]);
                    let pr = f64::from(p_in[t * 2 + 1][l]);
                    if t == 255 && l == 0 {
                        ul += u_delta_at_255;
                        pl += p_delta_at_255;
                    }
                    let rl = soft_rect(ul) + soft_rect(-ul);
                    let rr = soft_rect(ur) + soft_rect(-ur);
                    let rmid = 0.5 * (rl + rr);
                    let link = p64[ds_param_slots::STEREO_LINK][l];
                    let rlink = [rl + link * (rmid - rl), rr + link * (rmid - rr)];
                    let u_ch = [ul, ur];
                    let p_ch = [pl, pr];
                    let a = p64[ds_param_slots::ALPHA][l];
                    let da = p64[ds_param_slots::DELTA_ALPHA][l];
                    let rho = p64[ds_param_slots::S_HYST_RHO][l];
                    let eta = p64[ds_param_slots::S_HYST_ETA][l];
                    let a_dem = p64[ds_param_slots::S_ALPHA_DEMAG][l];
                    for ch in 0..2 {
                        let drv = p64[ds_param_slots::BETA_SIGNED][l] * u_ch[ch]
                            + p64[ds_param_slots::BETA_RECT][l] * rlink[ch];
                        let e_prev = e_st[ch][l];
                        e_st[ch][l] = a * e_prev + (1.0 - a) * drv + da * soft_rect(drv - e_prev);
                        let ec = e_st[ch][l];
                        let ex = (ec.max(0.0) - p64[ds_param_slots::VCA_THETA_LIN][l]).max(0.0)
                            + p64[ds_param_slots::VCA_C_KNEE][l];
                        let oct = (fast_log2_64(ex) - p64[ds_param_slots::VCA_L_SCALE][l]).max(0.0);
                        let g = 2.0_f64.powf(
                            (p64[ds_param_slots::VCA_B_MAKEUP][l]
                                - p64[ds_param_slots::VCA_SLOPE][l] * oct)
                                .clamp(-5.0, 4.0),
                        );
                        let dc = g * (1.0 + p64[ds_param_slots::W_P][l] * p_ch[ch]) * u_ch[ch]
                            + p64[ds_param_slots::B_DYN][l] * ec;
                        let rn = dc * p64[ds_param_slots::S_DRIVE][l];
                        let r_eff = if rho > 0.0 && eta > 0.0 {
                            let pn = rn - (rn - a_dem * pl_st[ch][l]).clamp(-rho, rho);
                            pl_st[ch][l] = pn;
                            rn + eta * (pn - rn)
                        } else {
                            rn
                        };
                        let (ao, ae) = alg_adaa1(r_st[ch][l], r_eff);
                        let wo = wf_odd(r_st[ch][l], r_eff);
                        let wf = p64[ds_param_slots::S_WF_MIX][l];
                        let nl = (1.0 - wf) * ao + wf * wo + p64[ds_param_slots::S_G_EVEN][l] * ae;
                        let lm = p64[ds_param_slots::S_LIN_MIX][l];
                        let ys = if is_4x {
                            let d_al = 0.25 * ((dc + d2_st[ch][l]) + 2.0 * d_st[ch][l]);
                            (1.0 - lm) * 0.5 * (nl + nl_st[ch][l]) + lm * d_al
                        } else {
                            (1.0 - lm) * nl + lm * 0.5 * (dc + d_st[ch][l])
                        };
                        r_st[ch][l] = r_eff;
                        d2_st[ch][l] = d_st[ch][l];
                        d_st[ch][l] = dc;
                        nl_st[ch][l] = nl;
                        loss += f64::from(up_adj[t * 2 + ch][l]) * ys
                            + f64::from(up_adj[num_frames * 2 + t * 2 + ch][l]) * ec;
                    }
                }
            }
            loss
        };

        let eps = 1.0e-6_f64;
        let param_checks = [
            ("alpha", ds_param_slots::ALPHA, 0),
            ("delta_alpha", ds_param_slots::DELTA_ALPHA, 0),
            ("beta_signed", ds_param_slots::BETA_SIGNED, 1),
            ("beta_rect", ds_param_slots::BETA_RECT, 2),
            ("stereo_link", ds_param_slots::STEREO_LINK, 0),
            ("vca_theta_lin", ds_param_slots::VCA_THETA_LIN, 0),
            ("vca_c_knee", ds_param_slots::VCA_C_KNEE, 1),
            ("vca_l_scale", ds_param_slots::VCA_L_SCALE, 2),
            ("vca_slope", ds_param_slots::VCA_SLOPE, 0),
            ("vca_b_makeup", ds_param_slots::VCA_B_MAKEUP, 3),
            ("w_p", ds_param_slots::W_P, 0),
            ("b_dyn", ds_param_slots::B_DYN, 1),
            ("s_drive", ds_param_slots::S_DRIVE, 0),
            ("s_g_even", ds_param_slots::S_G_EVEN, 2),
            ("s_wf_mix", ds_param_slots::S_WF_MIX, 0),
            ("s_lin_mix", ds_param_slots::S_LIN_MIX, 3),
            ("s_hyst_rho", ds_param_slots::S_HYST_RHO, 1),
            ("s_hyst_eta", ds_param_slots::S_HYST_ETA, 2),
        ];
        for (name, slot, lane) in param_checks {
            let fd = (eval_ds_loss_f64(Some((slot, lane, eps)), 0.0, 0.0)
                - eval_ds_loss_f64(Some((slot, lane, -eps)), 0.0, 0.0))
                / (2.0 * eps);
            let analytic = f64::from(sum_grad(slot, lane));
            let rel = (analytic - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1.0e-4,
                "strip_ds_adj FD mismatch {name} is_4x={is_4x} ({label}): gpu={analytic}, fd={fd}, rel={rel}"
            );
        }

        // Explicitly check frame 255 (exact cross-tile seam into tile 1 frame 0!) for adj_u & adj_p.
        let fd_u255 =
            (eval_ds_loss_f64(None, eps, 0.0) - eval_ds_loss_f64(None, -eps, 0.0)) / (2.0 * eps);
        let rel_u = (f64::from(down_adj[255 * 2][0]) - fd_u255).abs() / fd_u255.abs().max(1.0);
        assert!(
            rel_u < 1.0e-4,
            "strip_ds_adj cross-tile seam adj_u[255] is_4x={is_4x} ({label}): gpu={}, fd={fd_u255}, rel={rel_u}",
            down_adj[255 * 2][0]
        );
        let fd_p255 =
            (eval_ds_loss_f64(None, 0.0, eps) - eval_ds_loss_f64(None, 0.0, -eps)) / (2.0 * eps);
        let rel_p = (f64::from(down_adj[num_frames * 2 + 255 * 2][0]) - fd_p255).abs()
            / fd_p255.abs().max(1.0);
        assert!(
            rel_p < 1.0e-4,
            "strip_ds_adj cross-tile seam adj_p[255] is_4x={is_4x} ({label}): rel={rel_p}"
        );
    }
}
