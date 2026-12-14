//! Post-cell terminal `L` tail and Mid/Side input-projection reverse-mode pullback helpers for
//! `SONA v5.0` homogeneous strips (`ADR-0030`, `ref[arch.operators.differentiability]`).

use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4, canonicalize_zero_f32_bits};
use crate::sona_core::tpt_svf::{
    TptSvfLtvOutAdjoint, TptSvfLtvParams4, TptSvfLtvStepContext, TptSvfOutputs,
    eval_tpt_svf_ltv_step_adjoint,
};

type S8 = InterleavedStereo8<GpuVec4>;

/// Forward-saved inputs and states for the terminal `L_4` tail stage.
#[derive(Copy, Clone, Debug)]
pub(super) struct TerminalL4TapeStereo8 {
    pub x_in: S8,
    pub e_in: S8,
    pub l_s1_prev: S8,
    pub l_s2_prev: S8,
    pub p_carrier: S8,
    pub l4_out: TptSvfOutputs<S8>,
}

/// Reverse-mode sensitivities produced by the terminal `L_4` tail pullback.
#[derive(Copy, Clone, Debug)]
pub(super) struct TerminalL4PullbackOut {
    pub adj_x_l: [f32; 4],
    pub adj_x_r: [f32; 4],
    pub adj_e_l: [f32; 4],
    pub adj_e_r: [f32; 4],
    pub adj_w_ro_l4: [[f32; 12]; 2],
    pub adj_g_base: [f32; 4],
    pub adj_k_base: [f32; 4],
    pub adj_w_g: [f32; 4],
}

/// Evaluates reverse-mode pullback through the terminal `L_4` stage and its `12` `[LP, BP, HP]`
/// readout weights (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub(super) fn backprop_terminal_l4_stereo8(
    tape: &TerminalL4TapeStereo8,
    l4: &TptSvfLtvParams4<GpuVec4>,
    w_ro: &[[f32; 24]; 2],
    adj_ro_l: f32,
    adj_ro_r: f32,
) -> TerminalL4PullbackOut {
    let lp4_l = tape.l4_out.lp.left.to_array();
    let lp4_r = tape.l4_out.lp.right.to_array();
    let bp4_l = tape.l4_out.bp.left.to_array();
    let bp4_r = tape.l4_out.bp.right.to_array();
    let hp4_l = tape.l4_out.hp.left.to_array();
    let hp4_r = tape.l4_out.hp.right.to_array();

    let l4_g = l4.g_base.to_array();
    let l4_k = l4.k_base.to_array();
    let l4_wg = l4.w_g.to_array();
    let l4_wp = l4.w_p.to_array();
    let l4_wk = l4.w_k.to_array();
    let p_l = tape.p_carrier.left.to_array();
    let p_r = tape.p_carrier.right.to_array();

    let mut adj_w_ro_l4 = [[0.0_f32; 12]; 2];
    let mut adj_x_l = [0.0_f32; 4];
    let mut adj_x_r = [0.0_f32; 4];
    let mut adj_e_l = [0.0_f32; 4];
    let mut adj_e_r = [0.0_f32; 4];
    let mut adj_g_base = [0.0_f32; 4];
    let mut adj_k_base = [0.0_f32; 4];
    let mut adj_w_g = [0.0_f32; 4];

    let mut lane = 0_usize;
    while lane < 4 {
        adj_w_ro_l4[0][lane] = adj_ro_l * lp4_l[lane];
        adj_w_ro_l4[0][4 + lane] = adj_ro_l * bp4_l[lane];
        adj_w_ro_l4[0][8 + lane] = adj_ro_l * hp4_l[lane];
        adj_w_ro_l4[1][lane] = adj_ro_r * lp4_r[lane];
        adj_w_ro_l4[1][4 + lane] = adj_ro_r * bp4_r[lane];
        adj_w_ro_l4[1][8 + lane] = adj_ro_r * hp4_r[lane];

        let out_l = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro_l * w_ro[0][12 + lane],
            adj_bp: adj_ro_l * w_ro[0][16 + lane],
            adj_hp: adj_ro_l * w_ro[0][20 + lane],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx_l = TptSvfLtvStepContext {
            u: tape.x_in.left.to_array()[lane],
            s1_prev: tape.l_s1_prev.left.to_array()[lane],
            s2_prev: tape.l_s2_prev.left.to_array()[lane],
            e_prev: tape.e_in.left.to_array()[lane],
            p_carrier: p_l[lane],
            g_base: l4_g[lane],
            k_base: l4_k[lane],
            w_g: l4_wg[lane],
            w_p: l4_wp[lane],
            w_k: l4_wk[lane],
        };
        let gl = eval_tpt_svf_ltv_step_adjoint(&ctx_l, &out_l);

        let out_r = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro_r * w_ro[1][12 + lane],
            adj_bp: adj_ro_r * w_ro[1][16 + lane],
            adj_hp: adj_ro_r * w_ro[1][20 + lane],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx_r = TptSvfLtvStepContext {
            u: tape.x_in.right.to_array()[lane],
            s1_prev: tape.l_s1_prev.right.to_array()[lane],
            s2_prev: tape.l_s2_prev.right.to_array()[lane],
            e_prev: tape.e_in.right.to_array()[lane],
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
        adj_g_base[lane] = gl.adj_g_base + gr.adj_g_base;
        adj_k_base[lane] = gl.adj_k_base + gr.adj_k_base;
        adj_w_g[lane] = gl.adj_w_g + gr.adj_w_g;
        lane += 1;
    }

    TerminalL4PullbackOut {
        adj_x_l,
        adj_x_r,
        adj_e_l,
        adj_e_r,
        adj_w_ro_l4,
        adj_g_base,
        adj_k_base,
        adj_w_g,
    }
}

/// Evaluates reverse-mode pullback through voltage-normalized Mid/Side strip input projection.
#[inline]
#[must_use]
pub(super) fn backprop_ms_input_projection(
    u_lr: [f32; 2],
    w_in_mid: GpuVec4,
    w_in_side: GpuVec4,
    adj_x_l: [f32; 4],
    adj_x_r: [f32; 4],
) -> ([f32; 2], [f32; 4], [f32; 4]) {
    let u_l = canonicalize_zero_f32_bits(u_lr[0]);
    let u_r = canonicalize_zero_f32_bits(u_lr[1]);
    let u_mid = 0.5 * (u_l + u_r);
    let u_side = 0.5 * (u_l - u_r);
    let wm = w_in_mid.to_array();
    let ws = w_in_side.to_array();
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
    (adj_u_lr, adj_w_in_mid, adj_w_in_side)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ms_input_projection_pullback_exact() {
        let wm = GpuVec4::from_array([0.8, -0.4, 0.5, 0.2]);
        let ws = GpuVec4::from_array([0.6, 0.3, -0.7, 0.1]);
        let (adj_u, adj_wm, adj_ws) = backprop_ms_input_projection(
            [1.0, -0.5],
            wm,
            ws,
            [0.5, -0.25, 0.75, 0.1],
            [-0.25, 0.5, 0.25, -0.3],
        );
        assert!(adj_u[0].is_finite() && adj_u[1].is_finite());
        assert!((adj_wm[0] - (0.5 - 0.25) * 0.25).abs() < 1.0e-7);
        assert!((adj_ws[0] - (0.5 + 0.25) * 0.75).abs() < 1.0e-7);
    }
}
