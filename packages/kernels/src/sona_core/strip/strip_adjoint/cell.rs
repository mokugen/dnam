//! Per-cell `[L -> M -> D -> S]` reverse-mode pullback helper for `SONA v5.0` homogeneous
//! strips (`ADR-0030`, `ref[arch.operators.differentiability]`).

use crate::simd::{GpuVec4, InterleavedStereo8, KernelVec4, UnifiedLogKneeVcaParams};
use crate::sona_core::strip::dyn_d_adjoint::{
    DynDAdjointTileInput, DynDScalarParams, run_dyn_d_adjoint_scan_tile,
};
use crate::sona_core::strip::mix_m::eval_mix_m_adjoint_stereo8;
use crate::sona_core::strip::runner::StripCellParams4;
use crate::sona_core::strip::shape_s::{
    ShapeSOutAdjoint, ShapeSScalarParams, ShapeSStepIn, eval_shape_s_step_adjoint,
};
use crate::sona_core::tpt_svf::{
    TptSvfLtvOutAdjoint, TptSvfLtvStepContext, eval_tpt_svf_ltv_step_adjoint,
};

type S8 = InterleavedStereo8<GpuVec4>;

/// Forward-saved inputs and states for one cell `c` during reverse-mode strip differentiation.
#[derive(Copy, Clone, Debug)]
pub(super) struct CellTapeStereo8 {
    pub x_in: S8,
    pub e_in: S8,
    pub l_s1_prev: S8,
    pub l_s2_prev: S8,
    pub d_env_prev: S8,
    pub s_adaa_prev: S8,
    pub s_d_prev: S8,
    pub s_play_prev: S8,
    pub y_l: S8,
    pub y_m: S8,
    pub y_d: S8,
    pub p_carrier: S8,
}

/// Reverse-mode sensitivities produced by one `[L -> M -> D -> S]` cell pullback.
#[derive(Copy, Clone, Debug)]
pub(super) struct CellPullbackOut {
    pub adj_x_l: [f32; 4],
    pub adj_x_r: [f32; 4],
    pub adj_e_l: [f32; 4],
    pub adj_e_r: [f32; 4],
    pub adj_l_g_base: [f32; 4],
    pub adj_l_k_base: [f32; 4],
    pub adj_l_w_g: [f32; 4],
    pub adj_m_cols: [[f32; 4]; 4],
    pub adj_m_ms_couple: f32,
    pub adj_d_alpha: [f32; 4],
    pub adj_d_delta_alpha: [f32; 4],
    pub adj_d_beta_rect: [f32; 4],
    pub adj_d_b_dyn: [f32; 4],
    pub adj_s_drive: [f32; 4],
    pub adj_s_g_even: [f32; 4],
    pub adj_s_wf_mix: [f32; 4],
    pub adj_s_lin_mix: [f32; 4],
    pub adj_s_hyst_rho: [f32; 4],
    pub adj_s_hyst_eta: [f32; 4],
}

/// Evaluates reverse-mode pullback `S_c -> D_c -> M_c -> L_c` for one homogeneous stereo cell.
#[inline]
#[must_use]
pub(super) fn backprop_cell_stereo8(
    tape: &CellTapeStereo8,
    cell: &StripCellParams4<GpuVec4>,
    adj_ys_l: [f32; 4],
    adj_ys_r: [f32; 4],
    adj_e_out_l: [f32; 4],
    adj_e_out_r: [f32; 4],
    adj_l_extra_lr: Option<&[[f32; 8]; 2]>,
) -> CellPullbackOut {
    let p_l = tape.p_carrier.left.to_array();
    let p_r = tape.p_carrier.right.to_array();

    // 1. Atom S pullback (per lane, L & R).
    let mut adj_yd_l = [0.0_f32; 4];
    let mut adj_yd_r = [0.0_f32; 4];
    let mut adj_s_drive = [0.0_f32; 4];
    let mut adj_s_g_even = [0.0_f32; 4];
    let mut adj_s_wf_mix = [0.0_f32; 4];
    let mut adj_s_lin_mix = [0.0_f32; 4];
    let mut adj_s_hyst_rho = [0.0_f32; 4];
    let mut adj_s_hyst_eta = [0.0_f32; 4];
    let dr = cell.s.drive.to_array();
    let ge = cell.s.g_even.to_array();
    let wf = cell.s.wf_mix.to_array();
    let lm = cell.s.lin_mix.to_array();
    let h_rho = cell.s.hyst_rho.to_array();
    let h_eta = cell.s.hyst_eta.to_array();
    let mut l = 0_usize;
    while l < 4 {
        let sp = ShapeSScalarParams {
            drive: dr[l],
            g_even: ge[l],
            wf_mix: wf[l],
            lin_mix: lm[l],
            hyst_rho: h_rho[l],
            hyst_eta: h_eta[l],
            alpha_demag: cell.s.alpha_demag,
        };
        let gsl = eval_shape_s_step_adjoint(
            &ShapeSStepIn {
                r_prev: tape.s_adaa_prev.left.to_array()[l],
                play_prev: tape.s_play_prev.left.to_array()[l],
                d_prev: tape.s_d_prev.left.to_array()[l],
                d_curr: tape.y_d.left.to_array()[l],
            },
            &sp,
            &ShapeSOutAdjoint {
                adj_y: adj_ys_l[l],
                adj_r_curr: 0.0,
                adj_play_curr: 0.0,
            },
        );
        let gsr = eval_shape_s_step_adjoint(
            &ShapeSStepIn {
                r_prev: tape.s_adaa_prev.right.to_array()[l],
                play_prev: tape.s_play_prev.right.to_array()[l],
                d_prev: tape.s_d_prev.right.to_array()[l],
                d_curr: tape.y_d.right.to_array()[l],
            },
            &sp,
            &ShapeSOutAdjoint {
                adj_y: adj_ys_r[l],
                adj_r_curr: 0.0,
                adj_play_curr: 0.0,
            },
        );
        adj_yd_l[l] = gsl.adj_d_curr;
        adj_yd_r[l] = gsr.adj_d_curr;
        adj_s_drive[l] = gsl.adj_drive + gsr.adj_drive;
        adj_s_g_even[l] = gsl.adj_g_even + gsr.adj_g_even;
        adj_s_wf_mix[l] = gsl.adj_wf_mix + gsr.adj_wf_mix;
        adj_s_lin_mix[l] = gsl.adj_lin_mix + gsr.adj_lin_mix;
        adj_s_hyst_rho[l] = gsl.adj_hyst_rho + gsr.adj_hyst_rho;
        adj_s_hyst_eta[l] = gsl.adj_hyst_eta + gsr.adj_hyst_eta;
        l += 1;
    }

    // 2. Atom D pullback via single-step run_dyn_d_adjoint_scan_tile::<1>.
    let mut adj_ym_l = [0.0_f32; 4];
    let mut adj_ym_r = [0.0_f32; 4];
    let mut adj_d_alpha = [0.0_f32; 4];
    let mut adj_d_delta_alpha = [0.0_f32; 4];
    let mut adj_d_beta_rect = [0.0_f32; 4];
    let mut adj_d_b_dyn = [0.0_f32; 4];
    let d_a = cell.d.alpha.to_array();
    let d_da = cell.d.delta_alpha.to_array();
    let d_bs = cell.d.beta_signed.to_array();
    let d_br = cell.d.beta_rect.to_array();
    let d_lk = cell.d.stereo_link.to_array();
    let d_th = cell.d.vca.theta_lin.to_array();
    let d_ck = cell.d.vca.c_knee.to_array();
    let d_ls = cell.d.vca.l_scale.to_array();
    let d_sl = cell.d.vca.slope.to_array();
    let d_bm = cell.d.vca.b_makeup.to_array();
    let d_wp = cell.d.w_p.to_array();
    let d_bd = cell.d.b_dyn.to_array();
    let mut l = 0_usize;
    while l < 4 {
        let dp = DynDScalarParams {
            alpha: d_a[l],
            delta_alpha: d_da[l],
            beta_signed: d_bs[l],
            beta_rect: d_br[l],
            stereo_link: d_lk[l],
            vca: UnifiedLogKneeVcaParams {
                theta_lin: d_th[l],
                c_knee: d_ck[l],
                l_scale: d_ls[l],
                slope: d_sl[l],
                b_makeup: d_bm[l],
            },
            w_p: d_wp[l],
            b_dyn: d_bd[l],
        };
        let ul_1 = [tape.y_m.left.to_array()[l]];
        let ur_1 = [tape.y_m.right.to_array()[l]];
        let pl_1 = [p_l[l]];
        let pr_1 = [p_r[l]];
        let adl_1 = [adj_yd_l[l]];
        let adr_1 = [adj_yd_r[l]];
        let ael_1 = [adj_e_out_l[l]];
        let aer_1 = [adj_e_out_r[l]];
        let tile = DynDAdjointTileInput {
            u_l: &ul_1,
            u_r: &ur_1,
            p_l: &pl_1,
            p_r: &pr_1,
            e_init_l: tape.d_env_prev.left.to_array()[l],
            e_init_r: tape.d_env_prev.right.to_array()[l],
            adj_d_l: &adl_1,
            adj_d_r: &adr_1,
            adj_e_local_l: &ael_1,
            adj_e_local_r: &aer_1,
            adj_e_out_l: 0.0,
            adj_e_out_r: 0.0,
        };
        let gd = run_dyn_d_adjoint_scan_tile(&tile, &dp);
        adj_ym_l[l] = gd.adj_u_l[0];
        adj_ym_r[l] = gd.adj_u_r[0];
        adj_d_alpha[l] = gd.adj_alpha;
        adj_d_delta_alpha[l] = gd.adj_delta_alpha;
        adj_d_beta_rect[l] = gd.adj_beta_rect;
        adj_d_b_dyn[l] = gd.adj_b_dyn;
        l += 1;
    }

    // 3. Atom M pullback.
    let gm = eval_mix_m_adjoint_stereo8(
        tape.y_l.left.to_array(),
        tape.y_l.right.to_array(),
        adj_ym_l,
        adj_ym_r,
        &cell.m,
    );

    // 4. Atom L_c (folded 3-tap: y_l = c_lp * lp + c_bp * bp + c_u * x) pullback.
    let c_lp = cell.l_tone.c_lp.to_array();
    let c_bp = cell.l_tone.c_bp.to_array();
    let c_u = cell.l_tone.c_u.to_array();
    let lg = cell.l.g_base.to_array();
    let lk = cell.l.k_base.to_array();
    let lwg = cell.l.w_g.to_array();
    let lwp = cell.l.w_p.to_array();
    let lwk = cell.l.w_k.to_array();
    let mut adj_x_l = [0.0_f32; 4];
    let mut adj_x_r = [0.0_f32; 4];
    let mut adj_e_l = [0.0_f32; 4];
    let mut adj_e_r = [0.0_f32; 4];
    let mut adj_l_g_base = [0.0_f32; 4];
    let mut adj_l_k_base = [0.0_f32; 4];
    let mut adj_l_w_g = [0.0_f32; 4];
    let mut l = 0_usize;
    while l < 4 {
        let (ex_lp_l, ex_bp_l, ex_lp_r, ex_bp_r) = match adj_l_extra_lr {
            Some(ex) => (ex[0][l], ex[0][4 + l], ex[1][l], ex[1][4 + l]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let out_l = TptSvfLtvOutAdjoint {
            adj_lp: gm.adj_x_l[l] * c_lp[l] + ex_lp_l,
            adj_bp: gm.adj_x_l[l] * c_bp[l] + ex_bp_l,
            adj_hp: 0.0,
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx_l = TptSvfLtvStepContext {
            u: tape.x_in.left.to_array()[l],
            s1_prev: tape.l_s1_prev.left.to_array()[l],
            s2_prev: tape.l_s2_prev.left.to_array()[l],
            e_prev: tape.e_in.left.to_array()[l],
            p_carrier: p_l[l],
            g_base: lg[l],
            k_base: lk[l],
            w_g: lwg[l],
            w_p: lwp[l],
            w_k: lwk[l],
        };
        let gl = eval_tpt_svf_ltv_step_adjoint(&ctx_l, &out_l);

        let out_r = TptSvfLtvOutAdjoint {
            adj_lp: gm.adj_x_r[l] * c_lp[l] + ex_lp_r,
            adj_bp: gm.adj_x_r[l] * c_bp[l] + ex_bp_r,
            adj_hp: 0.0,
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx_r = TptSvfLtvStepContext {
            u: tape.x_in.right.to_array()[l],
            s1_prev: tape.l_s1_prev.right.to_array()[l],
            s2_prev: tape.l_s2_prev.right.to_array()[l],
            e_prev: tape.e_in.right.to_array()[l],
            p_carrier: p_r[l],
            g_base: lg[l],
            k_base: lk[l],
            w_g: lwg[l],
            w_p: lwp[l],
            w_k: lwk[l],
        };
        let gr = eval_tpt_svf_ltv_step_adjoint(&ctx_r, &out_r);

        adj_x_l[l] = gl.adj_u + gm.adj_x_l[l] * c_u[l];
        adj_x_r[l] = gr.adj_u + gm.adj_x_r[l] * c_u[l];
        adj_e_l[l] = gl.adj_e_prev;
        adj_e_r[l] = gr.adj_e_prev;
        adj_l_g_base[l] = gl.adj_g_base + gr.adj_g_base;
        adj_l_k_base[l] = gl.adj_k_base + gr.adj_k_base;
        adj_l_w_g[l] = gl.adj_w_g + gr.adj_w_g;
        l += 1;
    }

    CellPullbackOut {
        adj_x_l,
        adj_x_r,
        adj_e_l,
        adj_e_r,
        adj_l_g_base,
        adj_l_k_base,
        adj_l_w_g,
        adj_m_cols: gm.adj_cols,
        adj_m_ms_couple: gm.adj_ms_couple,
        adj_d_alpha,
        adj_d_delta_alpha,
        adj_d_beta_rect,
        adj_d_b_dyn,
        adj_s_drive,
        adj_s_g_even,
        adj_s_wf_mix,
        adj_s_lin_mix,
        adj_s_hyst_rho,
        adj_s_hyst_eta,
    }
}
