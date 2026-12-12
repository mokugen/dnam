//! Single-subsample reverse-mode adjoint across the complete `SONA v5.0` homogeneous
//! `[L -> M -> D -> S] x 4 + L_4` stereo strip (`ADR-0030`, `ref[arch.operators.differentiability]`,
//! `ref[dsp.op-n.core.interblock-tiles]`).
//!
//! Composes the exact atom pullbacks (`eval_tpt_svf_ltv_step_adjoint`, `eval_mix_m_adjoint_stereo8`,
//! `run_dyn_d_adjoint_scan_tile::<1>`, and `eval_shape_s_step_adjoint`) with zero `FDIV`, zero
//! `FSQRT`, zero `libm`, and zero dynamic allocations.

mod cell;

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, StereoVec8, canonicalize_zero_f32_bits,
};
use crate::sona_core::tpt_svf::{
    TptSvfLtvOutAdjoint, TptSvfLtvStepContext, eval_tpt_svf_ltv_step_adjoint,
    step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_stereo8,
};

use super::dyn_d::step_dyn_d_stereo8;
use super::mix_m::step_mix_m_stereo8;
use super::runner::{StripHotStateStereo8, StripParamsV5, project_ms_strip_input_stereo8};
use super::shape_s::{ShapeSStateStereo8, step_shape_s_stereo8};
use cell::{CellTapeStereo8, backprop_cell_stereo8};

/// Reverse-mode sensitivities of one `1x`/`2x` `[L -> M -> D -> S] x 4 + L_4` stereo strip step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripV5StepGrads {
    pub adj_u_lr: [f32; 2],
    pub adj_w_in_mid: [f32; 4],
    pub adj_w_in_side: [f32; 4],
    pub adj_g_strip: f32,
    pub adj_w_ro_l4: [[f32; 12]; 2],
    pub adj_l_g_base: [[f32; 4]; 5],
    pub adj_l_k_base: [[f32; 4]; 5],
    pub adj_l_w_g: [[f32; 4]; 5],
    pub adj_m_cols: [[[f32; 4]; 4]; 4],
    pub adj_m_ms_couple: [f32; 4],
    pub adj_d_alpha: [[f32; 4]; 4],
    pub adj_d_beta_rect: [[f32; 4]; 4],
    pub adj_d_b_dyn: [[f32; 4]; 4],
    pub adj_s_drive: [[f32; 4]; 4],
    pub adj_s_g_even: [[f32; 4]; 4],
    pub adj_s_wf_mix: [[f32; 4]; 4],
    pub adj_s_lin_mix: [[f32; 4]; 4],
}

/// Evaluates the exact reverse-mode pullback of one `1x`/`2x` `[L -> M -> D -> S] x 4 + L_4`
/// stereo strip step with respect to scalar output adjoints `adj_out_lr`
/// (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn eval_strip_v5_step_adjoint_stereo8(
    u_lr: [f32; 2],
    p_carrier: InterleavedStereo8<GpuVec4>,
    node1_inject: InterleavedStereo8<GpuVec4>,
    state_in: &StripHotStateStereo8<InterleavedStereo8<GpuVec4>>,
    params: &StripParamsV5<GpuVec4>,
    adj_out_lr: [f32; 2],
) -> StripV5StepGrads {
    type S8 = InterleavedStereo8<GpuVec4>;

    // 1. Forward tape across the 4 cells + terminal L_4 (stack-allocated, zero heap).
    let mut x_in = [S8::zero(); 5];
    let mut e_in = [S8::zero(); 5];
    let mut y_l_arr = [S8::zero(); 4];
    let mut y_m_arr = [S8::zero(); 4];
    let mut y_d_arr = [S8::zero(); 4];

    let mut st = *state_in;
    let mut x_curr = project_ms_strip_input_stereo8::<S8>(u_lr, params.w_in_mid, params.w_in_side);
    let mut e_curr = S8::zero();

    let mut l2_ro_curr = [0.0_f32; 2];
    let mut c = 0_usize;
    while c < 4 {
        if c == 2 {
            x_curr = x_curr.add(node1_inject);
        }
        x_in[c] = x_curr;
        e_in[c] = e_curr;
        let cell_p = &params.cells[c];
        let (y_l, l_out) = step_tpt_svf_ltv_folded_stereo8(
            x_curr,
            e_curr,
            p_carrier,
            &mut st.l_s1[c],
            &mut st.l_s2[c],
            &cell_p.l,
            &cell_p.l_tone,
        );
        if c == 2 {
            let lp2_l = l_out.lp.left.to_array();
            let lp2_r = l_out.lp.right.to_array();
            let bp2_l = l_out.bp.left.to_array();
            let bp2_r = l_out.bp.right.to_array();
            let hp2_l = l_out.hp.left.to_array();
            let hp2_r = l_out.hp.right.to_array();
            let mut k2 = 0_usize;
            while k2 < 4 {
                l2_ro_curr[0] += lp2_l[k2] * params.w_ro[0][k2]
                    + bp2_l[k2] * params.w_ro[0][4 + k2]
                    + hp2_l[k2] * params.w_ro[0][8 + k2];
                l2_ro_curr[1] += lp2_r[k2] * params.w_ro[1][k2]
                    + bp2_r[k2] * params.w_ro[1][4 + k2]
                    + hp2_r[k2] * params.w_ro[1][8 + k2];
                k2 += 1;
            }
        }
        y_l_arr[c] = y_l;
        let y_m = step_mix_m_stereo8(y_l, &cell_p.m);
        y_m_arr[c] = y_m;
        let (y_d, e_next) = step_dyn_d_stereo8(y_m, p_carrier, &mut st.d_env[c], &cell_p.d);
        y_d_arr[c] = y_d;
        let mut s_st = ShapeSStateStereo8 {
            adaa_prev: st.s_adaa_prev[c],
            d_prev: st.s_d_prev[c],
        };
        let y_s = step_shape_s_stereo8(y_d, &mut s_st, &cell_p.s);
        st.s_adaa_prev[c] = s_st.adaa_prev;
        st.s_d_prev[c] = s_st.d_prev;
        x_curr = y_s;
        e_curr = e_next;
        c += 1;
    }
    x_in[4] = x_curr;
    e_in[4] = e_curr;
    let l4_out = step_tpt_svf_ltv_stereo8(
        x_curr,
        e_curr,
        p_carrier,
        &mut st.l_s1[4],
        &mut st.l_s2[4],
        &params.l4,
    );

    let lp4_l = l4_out.lp.left.to_array();
    let lp4_r = l4_out.lp.right.to_array();
    let bp4_l = l4_out.bp.left.to_array();
    let bp4_r = l4_out.bp.right.to_array();
    let hp4_l = l4_out.hp.left.to_array();
    let hp4_r = l4_out.hp.right.to_array();
    let mut l4_ro_l = 0.0_f32;
    let mut l4_ro_r = 0.0_f32;
    let mut k = 0_usize;
    while k < 4 {
        l4_ro_l += lp4_l[k] * params.w_ro[0][12 + k]
            + bp4_l[k] * params.w_ro[0][16 + k]
            + hp4_l[k] * params.w_ro[0][20 + k];
        l4_ro_r += lp4_r[k] * params.w_ro[1][12 + k]
            + bp4_r[k] * params.w_ro[1][16 + k]
            + hp4_r[k] * params.w_ro[1][20 + k];
        k += 1;
    }
    let l2_del = [
        0.25 * ((l2_ro_curr[0] + state_in.l2_ro_delay[1][0]) + 2.0 * state_in.l2_ro_delay[0][0]),
        0.25 * ((l2_ro_curr[1] + state_in.l2_ro_delay[1][1]) + 2.0 * state_in.l2_ro_delay[0][1]),
    ];
    let g_strip = canonicalize_zero_f32_bits(params.g_strip);
    let adj_g_strip = adj_out_lr[0] * (l2_del[0] + l4_ro_l) + adj_out_lr[1] * (l2_del[1] + l4_ro_r);
    let adj_ro_l = adj_out_lr[0] * g_strip;
    let adj_ro_r = adj_out_lr[1] * g_strip;
    let mut adj_l2_extra_lr = [[0.0_f32; 12]; 2];
    let mut j2 = 0_usize;
    while j2 < 12 {
        adj_l2_extra_lr[0][j2] = 0.25 * adj_ro_l * params.w_ro[0][j2];
        adj_l2_extra_lr[1][j2] = 0.25 * adj_ro_r * params.w_ro[1][j2];
        j2 += 1;
    }

    let mut adj_w_ro_l4 = [[0.0_f32; 12]; 2];
    let mut adj_l_g_base = [[0.0_f32; 4]; 5];
    let mut adj_l_k_base = [[0.0_f32; 4]; 5];
    let mut adj_l_w_g = [[0.0_f32; 4]; 5];
    let mut adj_m_cols = [[[0.0_f32; 4]; 4]; 4];
    let mut adj_m_ms_couple = [0.0_f32; 4];
    let mut adj_d_alpha = [[0.0_f32; 4]; 4];
    let mut adj_d_beta_rect = [[0.0_f32; 4]; 4];
    let mut adj_d_b_dyn = [[0.0_f32; 4]; 4];
    let mut adj_s_drive = [[0.0_f32; 4]; 4];
    let mut adj_s_g_even = [[0.0_f32; 4]; 4];
    let mut adj_s_wf_mix = [[0.0_f32; 4]; 4];
    let mut adj_s_lin_mix = [[0.0_f32; 4]; 4];

    // 2. Backprop through terminal L_4 into (adj_x_l/r, adj_e_l/r).
    let mut adj_x_l = [0.0_f32; 4];
    let mut adj_x_r = [0.0_f32; 4];
    let mut adj_e_l = [0.0_f32; 4];
    let mut adj_e_r = [0.0_f32; 4];
    let l4_g = params.l4.g_base.to_array();
    let l4_k = params.l4.k_base.to_array();
    let l4_wg = params.l4.w_g.to_array();
    let l4_wp = params.l4.w_p.to_array();
    let l4_wk = params.l4.w_k.to_array();
    let p_l = p_carrier.left.to_array();
    let p_r = p_carrier.right.to_array();
    let mut lane = 0_usize;
    while lane < 4 {
        adj_w_ro_l4[0][lane] = adj_ro_l * lp4_l[lane];
        adj_w_ro_l4[0][4 + lane] = adj_ro_l * bp4_l[lane];
        adj_w_ro_l4[0][8 + lane] = adj_ro_l * hp4_l[lane];
        adj_w_ro_l4[1][lane] = adj_ro_r * lp4_r[lane];
        adj_w_ro_l4[1][4 + lane] = adj_ro_r * bp4_r[lane];
        adj_w_ro_l4[1][8 + lane] = adj_ro_r * hp4_r[lane];

        let out_l = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro_l * params.w_ro[0][12 + lane],
            adj_bp: adj_ro_l * params.w_ro[0][16 + lane],
            adj_hp: adj_ro_l * params.w_ro[0][20 + lane],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx_l = TptSvfLtvStepContext {
            u: x_in[4].left.to_array()[lane],
            s1_prev: state_in.l_s1[4].left.to_array()[lane],
            s2_prev: state_in.l_s2[4].left.to_array()[lane],
            e_prev: e_in[4].left.to_array()[lane],
            p_carrier: p_l[lane],
            g_base: l4_g[lane],
            k_base: l4_k[lane],
            w_g: l4_wg[lane],
            w_p: l4_wp[lane],
            w_k: l4_wk[lane],
        };
        let gl = eval_tpt_svf_ltv_step_adjoint(&ctx_l, &out_l);

        let out_r = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro_r * params.w_ro[1][12 + lane],
            adj_bp: adj_ro_r * params.w_ro[1][16 + lane],
            adj_hp: adj_ro_r * params.w_ro[1][20 + lane],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx_r = TptSvfLtvStepContext {
            u: x_in[4].right.to_array()[lane],
            s1_prev: state_in.l_s1[4].right.to_array()[lane],
            s2_prev: state_in.l_s2[4].right.to_array()[lane],
            e_prev: e_in[4].right.to_array()[lane],
            p_carrier: p_r[lane],
            g_base: l4_g[lane],
            k_base: l4_k[lane],
            w_g: l4_wg[lane],
            w_p: l4_wp[lane],
            w_k: l4_wk[lane],
        };
        let gr = eval_tpt_svf_ltv_step_adjoint(&ctx_r, &out_r);

        adj_x_l[lane] = gl.adj_u;
        adj_x_r[lane] = gr.adj_u;
        adj_e_l[lane] = gl.adj_e_prev;
        adj_e_r[lane] = gr.adj_e_prev;
        adj_l_g_base[4][lane] = gl.adj_g_base + gr.adj_g_base;
        adj_l_k_base[4][lane] = gl.adj_k_base + gr.adj_k_base;
        adj_l_w_g[4][lane] = gl.adj_w_g + gr.adj_w_g;
        lane += 1;
    }

    // 3. Reverse through cells c = 3, 2, 1, 0: S_c -> D_c -> M_c -> L_c.
    let mut rev_c = 0_usize;
    while rev_c < 4 {
        let c_idx = 3 - rev_c;
        let tape = CellTapeStereo8 {
            x_in: x_in[c_idx],
            e_in: e_in[c_idx],
            l_s1_prev: state_in.l_s1[c_idx],
            l_s2_prev: state_in.l_s2[c_idx],
            d_env_prev: state_in.d_env[c_idx],
            s_adaa_prev: state_in.s_adaa_prev[c_idx],
            s_d_prev: state_in.s_d_prev[c_idx],
            y_l: y_l_arr[c_idx],
            y_m: y_m_arr[c_idx],
            y_d: y_d_arr[c_idx],
            p_carrier,
        };
        let ex_lr = if c_idx == 2 {
            Some(&adj_l2_extra_lr)
        } else {
            None
        };
        let pb = backprop_cell_stereo8(
            &tape,
            &params.cells[c_idx],
            adj_x_l,
            adj_x_r,
            adj_e_l,
            adj_e_r,
            ex_lr,
        );
        adj_x_l = pb.adj_x_l;
        adj_x_r = pb.adj_x_r;
        adj_e_l = pb.adj_e_l;
        adj_e_r = pb.adj_e_r;
        adj_l_g_base[c_idx] = pb.adj_l_g_base;
        adj_l_k_base[c_idx] = pb.adj_l_k_base;
        adj_l_w_g[c_idx] = pb.adj_l_w_g;
        adj_m_cols[c_idx] = pb.adj_m_cols;
        adj_m_ms_couple[c_idx] = pb.adj_m_ms_couple;
        adj_d_alpha[c_idx] = pb.adj_d_alpha;
        adj_d_beta_rect[c_idx] = pb.adj_d_beta_rect;
        adj_d_b_dyn[c_idx] = pb.adj_d_b_dyn;
        adj_s_drive[c_idx] = pb.adj_s_drive;
        adj_s_g_even[c_idx] = pb.adj_s_g_even;
        adj_s_wf_mix[c_idx] = pb.adj_s_wf_mix;
        adj_s_lin_mix[c_idx] = pb.adj_s_lin_mix;
        rev_c += 1;
    }

    // 4. Backprop through Mid/Side input projection into (u_lr, w_in_mid, w_in_side).
    let u_l = canonicalize_zero_f32_bits(u_lr[0]);
    let u_r = canonicalize_zero_f32_bits(u_lr[1]);
    let u_mid = 0.5 * (u_l + u_r);
    let u_side = 0.5 * (u_l - u_r);
    let wm = params.w_in_mid.to_array();
    let ws = params.w_in_side.to_array();
    let mut adj_w_in_mid = [0.0_f32; 4];
    let mut adj_w_in_side = [0.0_f32; 4];
    let mut adj_umid = 0.0_f32;
    let mut adj_uside = 0.0_f32;
    let mut l = 0_usize;
    while l < 4 {
        adj_w_in_mid[l] = (adj_x_l[l] + adj_x_r[l]) * u_mid;
        adj_w_in_side[l] = (adj_x_l[l] - adj_x_r[l]) * u_side;
        adj_umid += (adj_x_l[l] + adj_x_r[l]) * wm[l];
        adj_uside += (adj_x_l[l] - adj_x_r[l]) * ws[l];
        l += 1;
    }
    let adj_u_lr = [0.5 * (adj_umid + adj_uside), 0.5 * (adj_umid - adj_uside)];

    StripV5StepGrads {
        adj_u_lr,
        adj_w_in_mid,
        adj_w_in_side,
        adj_g_strip,
        adj_w_ro_l4,
        adj_l_g_base,
        adj_l_k_base,
        adj_l_w_g,
        adj_m_cols,
        adj_m_ms_couple,
        adj_d_alpha,
        adj_d_beta_rect,
        adj_d_b_dyn,
        adj_s_drive,
        adj_s_g_even,
        adj_s_wf_mix,
        adj_s_lin_mix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::UnifiedLogKneeVcaParams;
    use crate::sona_core::strip::dyn_d::{DynDParams4, UnifiedLogKneeVcaParamsVec4};
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::runner::{StripCellParams4, StripCoreMode, step_strip_v5_stereo8};
    use crate::sona_core::strip::shape_s::ShapeSParams4;
    use crate::sona_core::tpt_svf::{SonaToneFolded3, TptSvfLtvParams4};

    #[derive(Clone)]
    struct StripF64Oracle {
        w_in_mid: [f64; 4],
        w_in_side: [f64; 4],
        l_g: [[f64; 4]; 5],
        l_k: [[f64; 4]; 5],
        l_wg: [[f64; 4]; 5],
        l_wp: [[f64; 4]; 5],
        l_wk: [[f64; 4]; 5],
        c_lp: [[f64; 4]; 4],
        c_bp: [[f64; 4]; 4],
        c_u: [[f64; 4]; 4],
        m_cols: [[[f64; 4]; 4]; 4],
        m_ms: [f64; 4],
        d_alpha: [[f64; 4]; 4],
        d_bs: [[f64; 4]; 4],
        d_br: [[f64; 4]; 4],
        d_link: [[f64; 4]; 4],
        d_vca: [[[f64; 5]; 4]; 4],
        d_wp: [[f64; 4]; 4],
        d_bdyn: [[f64; 4]; 4],
        s_drive: [[f64; 4]; 4],
        s_geven: [[f64; 4]; 4],
        s_wf: [[f64; 4]; 4],
        s_lin: [[f64; 4]; 4],
        w_ro: [[f64; 24]; 2],
        g_strip: f64,
    }

    impl StripF64Oracle {
        fn from_params(p: &StripParamsV5<GpuVec4>) -> Self {
            let mut o = Self {
                w_in_mid: p.w_in_mid.to_array().map(f64::from),
                w_in_side: p.w_in_side.to_array().map(f64::from),
                l_g: [[0.0; 4]; 5],
                l_k: [[0.0; 4]; 5],
                l_wg: [[0.0; 4]; 5],
                l_wp: [[0.0; 4]; 5],
                l_wk: [[0.0; 4]; 5],
                c_lp: [[0.0; 4]; 4],
                c_bp: [[0.0; 4]; 4],
                c_u: [[0.0; 4]; 4],
                m_cols: [[[0.0; 4]; 4]; 4],
                m_ms: [0.0; 4],
                d_alpha: [[0.0; 4]; 4],
                d_bs: [[0.0; 4]; 4],
                d_br: [[0.0; 4]; 4],
                d_link: [[0.0; 4]; 4],
                d_vca: [[[0.0; 5]; 4]; 4],
                d_wp: [[0.0; 4]; 4],
                d_bdyn: [[0.0; 4]; 4],
                s_drive: [[0.0; 4]; 4],
                s_geven: [[0.0; 4]; 4],
                s_wf: [[0.0; 4]; 4],
                s_lin: [[0.0; 4]; 4],
                w_ro: [p.w_ro[0].map(f64::from), p.w_ro[1].map(f64::from)],
                g_strip: f64::from(p.g_strip),
            };
            for c in 0..4 {
                o.l_g[c] = p.cells[c].l.g_base.to_array().map(f64::from);
                o.l_k[c] = p.cells[c].l.k_base.to_array().map(f64::from);
                o.l_wg[c] = p.cells[c].l.w_g.to_array().map(f64::from);
                o.l_wp[c] = p.cells[c].l.w_p.to_array().map(f64::from);
                o.l_wk[c] = p.cells[c].l.w_k.to_array().map(f64::from);
                o.c_lp[c] = p.cells[c].l_tone.c_lp.to_array().map(f64::from);
                o.c_bp[c] = p.cells[c].l_tone.c_bp.to_array().map(f64::from);
                o.c_u[c] = p.cells[c].l_tone.c_u.to_array().map(f64::from);
                for col in 0..4 {
                    for r in 0..4 {
                        o.m_cols[c][col][r] = f64::from(p.cells[c].m.cols[col][r]);
                    }
                }
                o.m_ms[c] = f64::from(p.cells[c].m.ms_couple);
                o.d_alpha[c] = p.cells[c].d.alpha.to_array().map(f64::from);
                o.d_bs[c] = p.cells[c].d.beta_signed.to_array().map(f64::from);
                o.d_br[c] = p.cells[c].d.beta_rect.to_array().map(f64::from);
                o.d_link[c] = p.cells[c].d.stereo_link.to_array().map(f64::from);
                for l in 0..4 {
                    o.d_vca[c][l] = [
                        f64::from(p.cells[c].d.vca.theta_lin.to_array()[l]),
                        f64::from(p.cells[c].d.vca.c_knee.to_array()[l]),
                        f64::from(p.cells[c].d.vca.l_scale.to_array()[l]),
                        f64::from(p.cells[c].d.vca.slope.to_array()[l]),
                        f64::from(p.cells[c].d.vca.b_makeup.to_array()[l]),
                    ];
                }
                o.d_wp[c] = p.cells[c].d.w_p.to_array().map(f64::from);
                o.d_bdyn[c] = p.cells[c].d.b_dyn.to_array().map(f64::from);
                o.s_drive[c] = p.cells[c].s.drive.to_array().map(f64::from);
                o.s_geven[c] = p.cells[c].s.g_even.to_array().map(f64::from);
                o.s_wf[c] = p.cells[c].s.wf_mix.to_array().map(f64::from);
                o.s_lin[c] = p.cells[c].s.lin_mix.to_array().map(f64::from);
            }
            o.l_g[4] = p.l4.g_base.to_array().map(f64::from);
            o.l_k[4] = p.l4.k_base.to_array().map(f64::from);
            o.l_wg[4] = p.l4.w_g.to_array().map(f64::from);
            o.l_wp[4] = p.l4.w_p.to_array().map(f64::from);
            o.l_wk[4] = p.l4.w_k.to_array().map(f64::from);
            o
        }

        fn eval_loss(
            &self,
            u_lr: [f64; 2],
            p_lr: [[f64; 4]; 2],
            n1_lr: [[f64; 4]; 2],
            st: &StripHotStateStereo8<InterleavedStereo8<GpuVec4>>,
            adj_out: [f64; 2],
        ) -> f64 {
            let eps_r = f64::from(crate::sona_core::SOFT_RECT_EPS);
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
                let fa = |r: f64| {
                    if r.abs() >= 1.0 {
                        0.0
                    } else {
                        -0.125 * (1.0 - r * r).powi(4)
                    }
                };
                if (rn - rp).abs() < 1.0e-12 {
                    let m = 0.5 * (rp + rn);
                    if m.abs() >= 1.0 {
                        0.0
                    } else {
                        m * (1.0 - m * m).powi(3)
                    }
                } else {
                    (fa(rn) - fa(rp)) / (rn - rp)
                }
            };

            let (um, us) = (0.5 * (u_lr[0] + u_lr[1]), 0.5 * (u_lr[0] - u_lr[1]));
            let mut x = [[0.0_f64; 4]; 2];
            for i in 0..4 {
                x[0][i] = self.w_in_mid[i] * um + self.w_in_side[i] * us;
                x[1][i] = self.w_in_mid[i] * um - self.w_in_side[i] * us;
            }
            let mut e = [[0.0_f64; 4]; 2];

            let mut l2_ro_curr = [0.0_f64; 2];
            for c in 0..4 {
                if c == 2 {
                    for ch in 0..2 {
                        for i in 0..4 {
                            x[ch][i] += n1_lr[ch][i];
                        }
                    }
                }
                let mut yl = [[0.0_f64; 4]; 2];
                for ch in 0..2 {
                    let s1a = if ch == 0 {
                        st.l_s1[c].left
                    } else {
                        st.l_s1[c].right
                    }
                    .to_array();
                    let s2a = if ch == 0 {
                        st.l_s2[c].left
                    } else {
                        st.l_s2[c].right
                    }
                    .to_array();
                    for i in 0..4 {
                        let g = self.l_g[c][i]
                            * 2.0_f64
                                .powf(self.l_wg[c][i] * e[ch][i] + self.l_wp[c][i] * p_lr[ch][i]);
                        let k = self.l_k[c][i] + self.l_wk[c][i] * e[ch][i].max(0.0);
                        let a1 = 1.0 / (1.0 + g * (g + k));
                        let v1 = a1 * f64::from(s1a[i]) + a1 * g * (x[ch][i] - f64::from(s2a[i]));
                        let v2 = f64::from(s2a[i]) + g * v1;
                        if c == 2 {
                            let hp = x[ch][i] - k * v1 - v2;
                            l2_ro_curr[ch] += self.w_ro[ch][i] * v2
                                + self.w_ro[ch][4 + i] * v1
                                + self.w_ro[ch][8 + i] * hp;
                        }
                        yl[ch][i] =
                            self.c_lp[c][i] * v2 + self.c_bp[c][i] * v1 + self.c_u[c][i] * x[ch][i];
                    }
                }
                let mut ym = [[0.0_f64; 4]; 2];
                for r in 0..4 {
                    let mut s = [0.0_f64; 2];
                    for col in 0..4 {
                        s[0] += self.m_cols[c][col][r] * yl[0][col];
                        s[1] += self.m_cols[c][col][r] * yl[1][col];
                    }
                    let mid = 0.5 * (s[0] + s[1]);
                    ym[0][r] = s[0] + self.m_ms[c] * (mid - s[0]);
                    ym[1][r] = s[1] + self.m_ms[c] * (mid - s[1]);
                }
                let mut yd = [[0.0_f64; 4]; 2];
                let mut en = [[0.0_f64; 4]; 2];
                let ep_l = st.d_env[c].left.to_array();
                let ep_r = st.d_env[c].right.to_array();
                for i in 0..4 {
                    let rl = soft_rect(ym[0][i]) + soft_rect(-ym[0][i]);
                    let rr = soft_rect(ym[1][i]) + soft_rect(-ym[1][i]);
                    let rm = 0.5 * (rl + rr);
                    let r_l = [
                        rl + self.d_link[c][i] * (rm - rl),
                        rr + self.d_link[c][i] * (rm - rr),
                    ];
                    let a = self.d_alpha[c][i];
                    let ep = [f64::from(ep_l[i]), f64::from(ep_r[i])];
                    let v = self.d_vca[c][i];
                    for ch in 0..2 {
                        en[ch][i] = a * ep[ch]
                            + (1.0 - a) * (self.d_bs[c][i] * ym[ch][i] + self.d_br[c][i] * r_l[ch]);
                        let ex = (en[ch][i].max(0.0) - v[0]).max(0.0) + v[1];
                        let oct = (fast_log2_64(ex) - v[2]).max(0.0);
                        let g = 2.0_f64.powf((v[4] - v[3] * oct).clamp(-5.0, 4.0));
                        yd[ch][i] = g * (1.0 + self.d_wp[c][i] * p_lr[ch][i]) * ym[ch][i]
                            + self.d_bdyn[c][i] * en[ch][i];
                    }
                }
                for ch in 0..2 {
                    let rp_a = if ch == 0 {
                        st.s_adaa_prev[c].left
                    } else {
                        st.s_adaa_prev[c].right
                    }
                    .to_array();
                    let dp_a = if ch == 0 {
                        st.s_d_prev[c].left
                    } else {
                        st.s_d_prev[c].right
                    }
                    .to_array();
                    for i in 0..4 {
                        let (rp, dp, dc) = (f64::from(rp_a[i]), f64::from(dp_a[i]), yd[ch][i]);
                        let (ao, ae) = alg_adaa1(rp, dc * self.s_drive[c][i]);
                        let wo = wf_odd(rp, dc * self.s_drive[c][i]);
                        let nl = (1.0 - self.s_wf[c][i]) * ao
                            + self.s_wf[c][i] * wo
                            + self.s_geven[c][i] * ae;
                        x[ch][i] =
                            (1.0 - self.s_lin[c][i]) * nl + self.s_lin[c][i] * 0.5 * (dc + dp);
                    }
                }
                e = en;
            }

            let mut ro = [
                0.25 * ((l2_ro_curr[0] + f64::from(st.l2_ro_delay[1][0]))
                    + 2.0 * f64::from(st.l2_ro_delay[0][0])),
                0.25 * ((l2_ro_curr[1] + f64::from(st.l2_ro_delay[1][1]))
                    + 2.0 * f64::from(st.l2_ro_delay[0][1])),
            ];
            for ch in 0..2 {
                let s1a = if ch == 0 {
                    st.l_s1[4].left
                } else {
                    st.l_s1[4].right
                }
                .to_array();
                let s2a = if ch == 0 {
                    st.l_s2[4].left
                } else {
                    st.l_s2[4].right
                }
                .to_array();
                for i in 0..4 {
                    let g = self.l_g[4][i]
                        * 2.0_f64.powf(self.l_wg[4][i] * e[ch][i] + self.l_wp[4][i] * p_lr[ch][i]);
                    let k = self.l_k[4][i] + self.l_wk[4][i] * e[ch][i].max(0.0);
                    let a1 = 1.0 / (1.0 + g * (g + k));
                    let v1 = a1 * f64::from(s1a[i]) + a1 * g * (x[ch][i] - f64::from(s2a[i]));
                    let v2 = f64::from(s2a[i]) + g * v1;
                    let hp = x[ch][i] - k * v1 - v2;
                    ro[ch] += self.w_ro[ch][12 + i] * v2
                        + self.w_ro[ch][16 + i] * v1
                        + self.w_ro[ch][20 + i] * hp;
                }
            }
            adj_out[0] * (self.g_strip * ro[0]) + adj_out[1] * (self.g_strip * ro[1])
        }
    }

    /// verify[arch.operators.differentiability]
    /// verify[dsp.op-n.core.interblock-tiles]
    #[test]
    fn test_full_strip_v5_central_fd_under_1e6_across_all_atoms() {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.85, -0.4, 0.55, 0.35]);
        p.w_in_side = GpuVec4::from_array([0.65, 0.3, -0.5, 0.45]);
        for c in 0..4 {
            let cf = c as f32;
            p.cells[c] = StripCellParams4 {
                l: TptSvfLtvParams4 {
                    g_base: GpuVec4::from_array([0.2 + 0.05 * cf, 0.35, 0.5, 0.18]),
                    k_base: GpuVec4::from_array([0.9, 1.2, 0.75, 1.5]),
                    w_g: GpuVec4::from_array([0.35, -0.25, 0.4, -0.3]),
                    w_p: GpuVec4::from_array([-0.2, 0.3, -0.15, 0.25]),
                    w_k: GpuVec4::from_array([0.4, 0.6, 0.3, 0.5]),
                },
                l_tone: SonaToneFolded3 {
                    c_lp: GpuVec4::from_array([0.6, -0.3, 0.5, 0.4]),
                    c_bp: GpuVec4::from_array([0.4, 0.5, -0.35, 0.3]),
                    c_u: GpuVec4::from_array([0.3, 0.4, 0.25, 0.5]),
                },
                m: MixMParams::from_delta_contractive(
                    [
                        [0.04, -0.02, 0.015, -0.01],
                        [0.02, 0.03, -0.02, 0.015],
                        [-0.015, 0.02, 0.025, -0.02],
                        [0.01, -0.015, 0.02, 0.03],
                    ],
                    0.35,
                ),
                d: DynDParams4 {
                    alpha: GpuVec4::from_array([0.7, 0.75, 0.8, 0.65]),
                    beta_signed: GpuVec4::from_array([0.2, -0.15, 0.25, -0.1]),
                    beta_rect: GpuVec4::from_array([0.8, 0.6, 0.7, 0.9]),
                    stereo_link: GpuVec4::from_array([0.6, 0.4, 0.8, 0.5]),
                    vca: UnifiedLogKneeVcaParamsVec4::from_scalar(&UnifiedLogKneeVcaParams {
                        theta_lin: 0.03,
                        c_knee: 0.04,
                        l_scale: -4.0,
                        slope: 0.85,
                        b_makeup: 0.25,
                    }),
                    w_p: GpuVec4::from_array([0.25, -0.2, 0.3, -0.15]),
                    b_dyn: GpuVec4::from_array([-0.2, 0.15, -0.18, 0.22]),
                },
                s: ShapeSParams4 {
                    drive: GpuVec4::from_array([1.4, 1.8, 1.2, 1.6]),
                    g_even: GpuVec4::from_array([0.3, -0.25, 0.2, -0.35]),
                    wf_mix: GpuVec4::from_array([0.3, 0.25, 0.4, 0.2]),
                    lin_mix: GpuVec4::from_array([0.35, 0.4, 0.25, 0.3]),
                },
            };
        }
        p.l4 = TptSvfLtvParams4 {
            g_base: GpuVec4::from_array([0.3, 0.45, 0.25, 0.55]),
            k_base: GpuVec4::from_array([1.1, 0.85, 1.3, 0.95]),
            w_g: GpuVec4::from_array([0.3, -0.2, 0.25, -0.35]),
            w_p: GpuVec4::from_array([0.15, -0.25, 0.2, -0.1]),
            w_k: GpuVec4::from_array([0.35, 0.5, 0.25, 0.45]),
        };
        for i in 0..24 {
            p.w_ro[0][i] = 0.25 * (i as f32 * 0.7).sin();
            p.w_ro[1][i] = 0.25 * (i as f32 * 1.1).cos();
        }
        p.g_strip = 0.9;

        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let pc = InterleavedStereo8::from_lr(
            GpuVec4::from_array([0.2, -0.3, 0.15, -0.25]),
            GpuVec4::from_array([-0.15, 0.25, -0.2, 0.3]),
        );
        let n1 = InterleavedStereo8::from_lr(
            GpuVec4::from_array([0.05, -0.04, 0.03, -0.02]),
            GpuVec4::from_array([-0.03, 0.06, -0.05, 0.04]),
        );
        let _ = step_strip_v5_stereo8(
            [0.45, -0.32],
            pc,
            n1,
            StripCoreMode::Live2x,
            &mut st,
            None,
            &p,
        );
        let _ = step_strip_v5_stereo8(
            [-0.38, 0.52],
            pc,
            n1,
            StripCoreMode::Live2x,
            &mut st,
            None,
            &p,
        );

        let u_lr = [0.62_f32, -0.48_f32];
        let adj_out = [0.75_f32, -0.55_f32];
        let grads = eval_strip_v5_step_adjoint_stereo8(u_lr, pc, n1, &st, &p, adj_out);
        let oracle = StripF64Oracle::from_params(&p);

        let u64 = u_lr.map(f64::from);
        let p_lr64 = [
            pc.left.to_array().map(f64::from),
            pc.right.to_array().map(f64::from),
        ];
        let n1_lr64 = [
            n1.left.to_array().map(f64::from),
            n1.right.to_array().map(f64::from),
        ];
        let a64 = adj_out.map(f64::from);
        let eps = 1.0e-6_f64;

        let check = |name: &str,
                     analytic: f32,
                     hi: &StripF64Oracle,
                     lo: &StripF64Oracle,
                     uh: [f64; 2],
                     ul: [f64; 2]| {
            let fd = (hi.eval_loss(uh, p_lr64, n1_lr64, &st, a64)
                - lo.eval_loss(ul, p_lr64, n1_lr64, &st, a64))
                / (2.0 * eps);
            let rel = (f64::from(analytic) - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1.0e-6,
                "Full-strip FD mismatch {name}: analytic={analytic}, fd={fd}, rel={rel}"
            );
        };

        check(
            "u_L",
            grads.adj_u_lr[0],
            &oracle,
            &oracle,
            [u64[0] + eps, u64[1]],
            [u64[0] - eps, u64[1]],
        );
        check(
            "u_R",
            grads.adj_u_lr[1],
            &oracle,
            &oracle,
            [u64[0], u64[1] + eps],
            [u64[0], u64[1] - eps],
        );

        let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
        hi.g_strip += eps;
        lo.g_strip -= eps;
        check("g_strip", grads.adj_g_strip, &hi, &lo, u64, u64);

        for i in 0..4 {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_in_mid[i] += eps;
            lo.w_in_mid[i] -= eps;
            check("w_in_mid", grads.adj_w_in_mid[i], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_in_side[i] += eps;
            lo.w_in_side[i] -= eps;
            check("w_in_side", grads.adj_w_in_side[i], &hi, &lo, u64, u64);
        }

        for c in 0..5 {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.l_g[c][0] += eps;
            lo.l_g[c][0] -= eps;
            check("l_g_base", grads.adj_l_g_base[c][0], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.l_k[c][1] += eps;
            lo.l_k[c][1] -= eps;
            check("l_k_base", grads.adj_l_k_base[c][1], &hi, &lo, u64, u64);

            if c > 0 {
                let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
                hi.l_wg[c][2] += eps;
                lo.l_wg[c][2] -= eps;
                check("l_w_g", grads.adj_l_w_g[c][2], &hi, &lo, u64, u64);
            }
        }

        for c in 0..4 {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.m_cols[c][0][1] += eps;
            lo.m_cols[c][0][1] -= eps;
            check("m_cols", grads.adj_m_cols[c][0][1], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.m_ms[c] += eps;
            lo.m_ms[c] -= eps;
            check("m_ms_couple", grads.adj_m_ms_couple[c], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_alpha[c][0] += eps;
            lo.d_alpha[c][0] -= eps;
            check("d_alpha", grads.adj_d_alpha[c][0], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_br[c][1] += eps;
            lo.d_br[c][1] -= eps;
            check(
                "d_beta_rect",
                grads.adj_d_beta_rect[c][1],
                &hi,
                &lo,
                u64,
                u64,
            );

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_bdyn[c][2] += eps;
            lo.d_bdyn[c][2] -= eps;
            check("d_b_dyn", grads.adj_d_b_dyn[c][2], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_drive[c][0] += eps;
            lo.s_drive[c][0] -= eps;
            check("s_drive", grads.adj_s_drive[c][0], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_geven[c][1] += eps;
            lo.s_geven[c][1] -= eps;
            check("s_g_even", grads.adj_s_g_even[c][1], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_wf[c][2] += eps;
            lo.s_wf[c][2] -= eps;
            check("s_wf_mix", grads.adj_s_wf_mix[c][2], &hi, &lo, u64, u64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_lin[c][3] += eps;
            lo.s_lin[c][3] -= eps;
            check("s_lin_mix", grads.adj_s_lin_mix[c][3], &hi, &lo, u64, u64);
        }
    }
}
