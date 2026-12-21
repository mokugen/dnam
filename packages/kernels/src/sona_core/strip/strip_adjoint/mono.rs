//! Single-subsample `1 -> 1` mono (`KernelVec4`) reverse-mode adjoint across the `SONA v5.0`
//! `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strip (`ADR-0030`, `REQ-7.4`,
//! `ref[arch.operators.differentiability]`).

use crate::simd::{
    GpuVec4, KernelVec4, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L2_READOUT_OFFSET, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
    SONA_V5_STAGES_L, SONA_V5_STAGES_M, UnifiedLogKneeVcaParams, canonicalize_zero_f32_bits,
};
use crate::sona_core::strip::dyn_d::step_dyn_d_vec4;
use crate::sona_core::strip::dyn_d_adjoint::{
    DynDAdjointTileInput, DynDScalarParams, run_dyn_d_adjoint_scan_tile,
};
use crate::sona_core::strip::mix_m::step_mix_m_vec4;
use crate::sona_core::strip::runner::{
    StripHighwayInMono, StripHotStateMono4, StripParamsV5, project_mono_strip_highway_vec4,
};
use crate::sona_core::strip::shape_s::{
    ShapeSOutAdjoint, ShapeSScalarParams, ShapeSStateMono4, ShapeSStepIn,
    eval_shape_s_step_adjoint, step_shape_s_vec4,
};
use crate::sona_core::tpt_svf::{
    TptSvfLtvOutAdjoint, TptSvfLtvStepContext, eval_tpt_svf_ltv_step_adjoint,
    step_tpt_svf_ltv_folded_vec4, step_tpt_svf_ltv_vec4,
};

/// Reverse-mode sensitivities of one `1x`/`2x` `1 -> 1` mono `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
/// strip step (`0-ULP` centered-stereo equivalence when `adj_out_lr = [0.5 * adj_out, 0.5 * adj_out]`, `REQ-7.4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripV5StepGradsMono {
    pub adj_u_in: f32,
    pub adj_s_core_lt: f32,
    pub adj_v_t: f32,
    pub adj_w_in_mid: [f32; 4],
    pub adj_w_hwy_mid: [f32; 4],
    pub adj_w_vt_mid: [f32; 4],
    pub adj_g_strip: f32,
    pub adj_w_ro: [f32; SONA_V5_FEATURES_PER_STRIP],
    pub adj_l_g_base: [[f32; 4]; SONA_V5_STAGES_L],
    pub adj_l_k_base: [[f32; 4]; SONA_V5_STAGES_L],
    pub adj_l_w_g: [[f32; 4]; SONA_V5_STAGES_L],
    pub adj_l4_c_lp: [f32; 4],
    pub adj_l4_c_bp: [f32; 4],
    pub adj_l4_c_u: [f32; 4],
    pub adj_m_cols: [[[f32; 4]; 4]; SONA_V5_STAGES_M],
    pub adj_d_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_d_delta_alpha: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_d_beta_rect: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_d_b_dyn: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_s_drive: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_s_g_even: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_s_wf_mix: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_s_lin_mix: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_s_hyst_rho: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
    pub adj_s_hyst_eta: [[f32; 4]; SONA_V5_CELLS_PER_STRIP],
}

#[inline(always)]
fn backprop_mix_m_mono4(
    x: [f32; 4],
    adj_y: [f32; 4],
    cols: &[[f32; 4]; 4],
) -> ([f32; 4], [[f32; 4]; 4]) {
    let mut adj_x = [0.0_f32; 4];
    let mut adj_cols = [[0.0_f32; 4]; 4];
    let mut cj = 0_usize;
    while cj < 4 {
        let mut s = 0.0_f32;
        let mut rj = 0_usize;
        while rj < 4 {
            s += cols[cj][rj] * adj_y[rj];
            adj_cols[cj][rj] = adj_y[rj] * x[cj];
            rj += 1;
        }
        adj_x[cj] = s;
        cj += 1;
    }
    (adj_x, adj_cols)
}

/// Evaluates the exact reverse-mode pullback of one `1x`/`2x` `1 -> 1` mono strip step with
/// respect to scalar `s_core_out` adjoint `adj_s_core_out` (`REQ-7.4`, `ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn eval_strip_v5_step_adjoint_mono4(
    highway: StripHighwayInMono,
    p_carrier: GpuVec4,
    state_in: &StripHotStateMono4<GpuVec4>,
    params: &StripParamsV5<GpuVec4>,
    adj_s_core_out: f32,
) -> StripV5StepGradsMono {
    let hwy_w = params.highway_weights();
    let mut st = *state_in;
    let mut x_in = [GpuVec4::zero(); 5];
    let mut e_in = [GpuVec4::zero(); 5];
    let mut y_l_arr = [GpuVec4::zero(); 4];
    let mut y_m_arr = [GpuVec4::zero(); 4];
    let mut y_d_arr = [GpuVec4::zero(); 4];
    let mut lp2_tap = [0.0_f32; 4];
    let mut bp2_tap = [0.0_f32; 4];

    let mut x_curr = project_mono_strip_highway_vec4(highway, &hwy_w);
    let mut e_curr = GpuVec4::zero();
    let mut l2_ro_curr = 0.0_f32;

    let mut c = 0_usize;
    while c < SONA_V5_CELLS_PER_STRIP {
        x_in[c] = x_curr;
        e_in[c] = e_curr;
        let cell_p = &params.cells[c];
        let (y_l, l_out) = step_tpt_svf_ltv_folded_vec4(
            x_curr,
            e_curr,
            p_carrier,
            &mut st.l_s1[c],
            &mut st.l_s2[c],
            &cell_p.l,
            &cell_p.l_tone,
        );
        if c == 2 {
            lp2_tap = l_out.lp.to_array();
            bp2_tap = l_out.bp.to_array();
            let acc = l_out
                .lp
                .mul(GpuVec4::from_array([
                    params.w_ro[0][0],
                    params.w_ro[0][1],
                    params.w_ro[0][2],
                    params.w_ro[0][3],
                ]))
                .fma(
                    l_out.bp,
                    GpuVec4::from_array([
                        params.w_ro[0][4],
                        params.w_ro[0][5],
                        params.w_ro[0][6],
                        params.w_ro[0][7],
                    ]),
                )
                .to_array();
            l2_ro_curr = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
        y_l_arr[c] = y_l;
        let y_m = step_mix_m_vec4(y_l, &cell_p.m.cols);
        y_m_arr[c] = y_m;
        let (y_d, e_next) = step_dyn_d_vec4(y_m, p_carrier, &mut st.d_env[c], &cell_p.d);
        y_d_arr[c] = y_d;
        let mut s_st = ShapeSStateMono4 {
            adaa_prev: st.s_adaa_prev[c],
            d_prev: st.s_d_prev[c],
            play_prev: st.s_play_prev[c],
        };
        let y_s = step_shape_s_vec4(y_d, &mut s_st, &cell_p.s);
        st.s_adaa_prev[c] = s_st.adaa_prev;
        st.s_d_prev[c] = s_st.d_prev;
        st.s_play_prev[c] = s_st.play_prev;
        x_curr = y_s;
        e_curr = e_next;
        c += 1;
    }

    x_in[4] = x_curr;
    e_in[4] = e_curr;
    let (y_l4, l4_out) = step_tpt_svf_ltv_folded_vec4(
        x_curr,
        e_curr,
        p_carrier,
        &mut st.l_s1[4],
        &mut st.l_s2[4],
        &params.l4,
        &params.l4_tone,
    );
    let u_l5 = step_mix_m_vec4(y_l4, &params.m4.cols);
    let l5_out = step_tpt_svf_ltv_vec4(
        u_l5,
        e_curr,
        p_carrier,
        &mut st.l_s1[5],
        &mut st.l_s2[5],
        &params.l5,
    );

    let lp4 = l4_out.lp.to_array();
    let bp4 = l4_out.bp.to_array();
    let lp5 = l5_out.lp.to_array();
    let bp5 = l5_out.bp.to_array();
    let hp5 = l5_out.hp.to_array();

    let b4 = SONA_V5_L4_READOUT_OFFSET;
    let b5 = SONA_V5_L5_READOUT_OFFSET;
    let acc4 = l4_out
        .lp
        .mul(GpuVec4::from_array([
            params.w_ro[0][b4],
            params.w_ro[0][b4 + 1],
            params.w_ro[0][b4 + 2],
            params.w_ro[0][b4 + 3],
        ]))
        .fma(
            l4_out.bp,
            GpuVec4::from_array([
                params.w_ro[0][b4 + 4],
                params.w_ro[0][b4 + 5],
                params.w_ro[0][b4 + 6],
                params.w_ro[0][b4 + 7],
            ]),
        )
        .to_array();
    let l4_ro = (acc4[0] + acc4[1]) + (acc4[2] + acc4[3]);

    let acc5 = l5_out
        .lp
        .mul(GpuVec4::from_array([
            params.w_ro[0][b5],
            params.w_ro[0][b5 + 1],
            params.w_ro[0][b5 + 2],
            params.w_ro[0][b5 + 3],
        ]))
        .fma(
            l5_out.bp,
            GpuVec4::from_array([
                params.w_ro[0][b5 + 4],
                params.w_ro[0][b5 + 5],
                params.w_ro[0][b5 + 6],
                params.w_ro[0][b5 + 7],
            ]),
        )
        .fma(
            l5_out.hp,
            GpuVec4::from_array([
                params.w_ro[0][b5 + 8],
                params.w_ro[0][b5 + 9],
                params.w_ro[0][b5 + 10],
                params.w_ro[0][b5 + 11],
            ]),
        )
        .to_array();
    let l5_ro = (acc5[0] + acc5[1]) + (acc5[2] + acc5[3]);

    let l2_del = 0.25 * ((l2_ro_curr + state_in.l2_ro_delay[1]) + 2.0 * state_in.l2_ro_delay[0]);
    let g_strip = canonicalize_zero_f32_bits(params.g_strip);
    let adj_g_strip = adj_s_core_out * ((l2_del + l4_ro) + l5_ro);
    let adj_ro = adj_s_core_out * g_strip;

    let mut adj_w_ro = [0.0_f32; SONA_V5_FEATURES_PER_STRIP];
    let mut adj_l_g_base = [[0.0_f32; 4]; SONA_V5_STAGES_L];
    let mut adj_l_k_base = [[0.0_f32; 4]; SONA_V5_STAGES_L];
    let mut adj_l_w_g = [[0.0_f32; 4]; SONA_V5_STAGES_L];
    let mut adj_m_cols = [[[0.0_f32; 4]; 4]; SONA_V5_STAGES_M];
    let mut adj_d_alpha = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_d_delta_alpha = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_d_beta_rect = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_d_b_dyn = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_s_drive = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_s_g_even = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_s_wf_mix = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_s_lin_mix = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_s_hyst_rho = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];
    let mut adj_s_hyst_eta = [[0.0_f32; 4]; SONA_V5_CELLS_PER_STRIP];

    let p_a = p_carrier.to_array();
    let e3_a = e_in[4].to_array();

    // 1. Pullback through L_5.
    let mut adj_u_l5 = [0.0_f32; 4];
    let mut adj_e = [0.0_f32; 4];
    let l5_g = params.l5.g_base.to_array();
    let l5_k = params.l5.k_base.to_array();
    let l5_wg = params.l5.w_g.to_array();
    let l5_wp = params.l5.w_p.to_array();
    let l5_wk = params.l5.w_k.to_array();
    let mut l = 0_usize;
    while l < 4 {
        adj_w_ro[SONA_V5_L2_READOUT_OFFSET + l] = 0.25 * adj_ro * lp2_tap[l];
        adj_w_ro[SONA_V5_L2_READOUT_OFFSET + 4 + l] = 0.25 * adj_ro * bp2_tap[l];
        adj_w_ro[b4 + l] = adj_ro * lp4[l];
        adj_w_ro[b4 + 4 + l] = adj_ro * bp4[l];
        adj_w_ro[b5 + l] = adj_ro * lp5[l];
        adj_w_ro[b5 + 4 + l] = adj_ro * bp5[l];
        adj_w_ro[b5 + 8 + l] = adj_ro * hp5[l];

        let out5 = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro * params.w_ro[0][b5 + l],
            adj_bp: adj_ro * params.w_ro[0][b5 + 4 + l],
            adj_hp: adj_ro * params.w_ro[0][b5 + 8 + l],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx5 = TptSvfLtvStepContext {
            u: u_l5.to_array()[l],
            s1_prev: state_in.l_s1[5].to_array()[l],
            s2_prev: state_in.l_s2[5].to_array()[l],
            e_prev: e3_a[l],
            p_carrier: p_a[l],
            g_base: l5_g[l],
            k_base: l5_k[l],
            w_g: l5_wg[l],
            w_p: l5_wp[l],
            w_k: l5_wk[l],
        };
        let g5 = eval_tpt_svf_ltv_step_adjoint(&ctx5, &out5);
        adj_u_l5[l] = g5.adj_u;
        adj_e[l] = g5.adj_e_prev;
        adj_l_g_base[5][l] = g5.adj_g_base;
        adj_l_k_base[5][l] = g5.adj_k_base;
        adj_l_w_g[5][l] = g5.adj_w_g;
        l += 1;
    }

    // 2. Pullback through M_4 -> L_4.
    let (adj_y_l4, cols4) = backprop_mix_m_mono4(y_l4.to_array(), adj_u_l5, &params.m4.cols);
    adj_m_cols[4] = cols4;

    let mut adj_x = [0.0_f32; 4];
    let mut adj_l4_c_lp = [0.0_f32; 4];
    let mut adj_l4_c_bp = [0.0_f32; 4];
    let mut adj_l4_c_u = [0.0_f32; 4];
    let l4_clp = params.l4_tone.c_lp.to_array();
    let l4_cbp = params.l4_tone.c_bp.to_array();
    let l4_cu = params.l4_tone.c_u.to_array();
    let l4_g = params.l4.g_base.to_array();
    let l4_k = params.l4.k_base.to_array();
    let l4_wg = params.l4.w_g.to_array();
    let l4_wp = params.l4.w_p.to_array();
    let l4_wk = params.l4.w_k.to_array();
    let x4_a = x_in[4].to_array();
    let mut l = 0_usize;
    while l < 4 {
        adj_l4_c_lp[l] = adj_y_l4[l] * lp4[l];
        adj_l4_c_bp[l] = adj_y_l4[l] * bp4[l];
        adj_l4_c_u[l] = adj_y_l4[l] * x4_a[l];
        let out4 = TptSvfLtvOutAdjoint {
            adj_lp: adj_y_l4[l] * l4_clp[l] + adj_ro * params.w_ro[0][b4 + l],
            adj_bp: adj_y_l4[l] * l4_cbp[l] + adj_ro * params.w_ro[0][b4 + 4 + l],
            adj_hp: 0.0,
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx4 = TptSvfLtvStepContext {
            u: x4_a[l],
            s1_prev: state_in.l_s1[4].to_array()[l],
            s2_prev: state_in.l_s2[4].to_array()[l],
            e_prev: e3_a[l],
            p_carrier: p_a[l],
            g_base: l4_g[l],
            k_base: l4_k[l],
            w_g: l4_wg[l],
            w_p: l4_wp[l],
            w_k: l4_wk[l],
        };
        let g4 = eval_tpt_svf_ltv_step_adjoint(&ctx4, &out4);
        adj_x[l] = g4.adj_u + adj_y_l4[l] * l4_cu[l];
        adj_e[l] += g4.adj_e_prev;
        adj_l_g_base[4][l] = g4.adj_g_base;
        adj_l_k_base[4][l] = g4.adj_k_base;
        adj_l_w_g[4][l] = g4.adj_w_g;
        l += 1;
    }

    // 3. Reverse through cells 3, 2, 1, 0.
    let mut rev_c = 0_usize;
    while rev_c < SONA_V5_CELLS_PER_STRIP {
        let ci = 3 - rev_c;
        let cell = &params.cells[ci];
        let dr = cell.s.drive.to_array();
        let ge = cell.s.g_even.to_array();
        let wf = cell.s.wf_mix.to_array();
        let lm = cell.s.lin_mix.to_array();
        let h_rho = cell.s.hyst_rho.to_array();
        let h_eta = cell.s.hyst_eta.to_array();
        let mut adj_yd = [0.0_f32; 4];
        let mut l = 0_usize;
        while l < 4 {
            let gs = eval_shape_s_step_adjoint(
                &ShapeSStepIn {
                    r_prev: state_in.s_adaa_prev[ci].to_array()[l],
                    play_prev: state_in.s_play_prev[ci].to_array()[l],
                    d_prev: state_in.s_d_prev[ci].to_array()[l],
                    d_curr: y_d_arr[ci].to_array()[l],
                },
                &ShapeSScalarParams {
                    drive: dr[l],
                    g_even: ge[l],
                    wf_mix: wf[l],
                    lin_mix: lm[l],
                    hyst_rho: h_rho[l],
                    hyst_eta: h_eta[l],
                    alpha_demag: cell.s.alpha_demag,
                },
                &ShapeSOutAdjoint {
                    adj_y: adj_x[l],
                    adj_r_curr: 0.0,
                    adj_play_curr: 0.0,
                },
            );
            adj_yd[l] = gs.adj_d_curr;
            adj_s_drive[ci][l] = gs.adj_drive;
            adj_s_g_even[ci][l] = gs.adj_g_even;
            adj_s_wf_mix[ci][l] = gs.adj_wf_mix;
            adj_s_lin_mix[ci][l] = gs.adj_lin_mix;
            adj_s_hyst_rho[ci][l] = gs.adj_hyst_rho;
            adj_s_hyst_eta[ci][l] = gs.adj_hyst_eta;
            l += 1;
        }

        let mut adj_ym = [0.0_f32; 4];
        let mut l = 0_usize;
        while l < 4 {
            let dp = DynDScalarParams {
                alpha: cell.d.alpha.to_array()[l],
                delta_alpha: cell.d.delta_alpha.to_array()[l],
                beta_signed: cell.d.beta_signed.to_array()[l],
                beta_rect: cell.d.beta_rect.to_array()[l],
                stereo_link: 0.0,
                vca: UnifiedLogKneeVcaParams {
                    theta_lin: cell.d.vca.theta_lin.to_array()[l],
                    c_knee: cell.d.vca.c_knee.to_array()[l],
                    l_scale: cell.d.vca.l_scale.to_array()[l],
                    slope: cell.d.vca.slope.to_array()[l],
                    b_makeup: cell.d.vca.b_makeup.to_array()[l],
                },
                w_p: cell.d.w_p.to_array()[l],
                b_dyn: cell.d.b_dyn.to_array()[l],
            };
            let u1 = [y_m_arr[ci].to_array()[l]];
            let z1 = [0.0_f32];
            let p1 = [p_a[l]];
            let ad1 = [adj_yd[l]];
            let ae1 = [adj_e[l]];
            let gd = run_dyn_d_adjoint_scan_tile(
                &DynDAdjointTileInput {
                    u_l: &u1,
                    u_r: &u1,
                    p_l: &p1,
                    p_r: &p1,
                    e_init_l: state_in.d_env[ci].to_array()[l],
                    e_init_r: state_in.d_env[ci].to_array()[l],
                    adj_d_l: &ad1,
                    adj_d_r: &z1,
                    adj_e_local_l: &ae1,
                    adj_e_local_r: &z1,
                    adj_e_out_l: 0.0,
                    adj_e_out_r: 0.0,
                },
                &dp,
            );
            adj_ym[l] = gd.adj_u_l[0];
            adj_d_alpha[ci][l] = gd.adj_alpha;
            adj_d_delta_alpha[ci][l] = gd.adj_delta_alpha;
            adj_d_beta_rect[ci][l] = gd.adj_beta_rect;
            adj_d_b_dyn[ci][l] = gd.adj_b_dyn;
            l += 1;
        }

        let (adj_yl, mcols) = backprop_mix_m_mono4(y_l_arr[ci].to_array(), adj_ym, &cell.m.cols);
        adj_m_cols[ci] = mcols;

        let clp = cell.l_tone.c_lp.to_array();
        let cbp = cell.l_tone.c_bp.to_array();
        let cu = cell.l_tone.c_u.to_array();
        let mut next_adj_x = [0.0_f32; 4];
        let mut next_adj_e = [0.0_f32; 4];
        let mut l = 0_usize;
        while l < 4 {
            let (ex_lp, ex_bp) = if ci == 2 {
                (
                    0.25 * adj_ro * params.w_ro[0][l],
                    0.25 * adj_ro * params.w_ro[0][4 + l],
                )
            } else {
                (0.0, 0.0)
            };
            let gl = eval_tpt_svf_ltv_step_adjoint(
                &TptSvfLtvStepContext {
                    u: x_in[ci].to_array()[l],
                    s1_prev: state_in.l_s1[ci].to_array()[l],
                    s2_prev: state_in.l_s2[ci].to_array()[l],
                    e_prev: e_in[ci].to_array()[l],
                    p_carrier: p_a[l],
                    g_base: cell.l.g_base.to_array()[l],
                    k_base: cell.l.k_base.to_array()[l],
                    w_g: cell.l.w_g.to_array()[l],
                    w_p: cell.l.w_p.to_array()[l],
                    w_k: cell.l.w_k.to_array()[l],
                },
                &TptSvfLtvOutAdjoint {
                    adj_lp: adj_yl[l] * clp[l] + ex_lp,
                    adj_bp: adj_yl[l] * cbp[l] + ex_bp,
                    adj_hp: 0.0,
                    adj_s1_next: 0.0,
                    adj_s2_next: 0.0,
                },
            );
            next_adj_x[l] = gl.adj_u + adj_yl[l] * cu[l];
            next_adj_e[l] = gl.adj_e_prev;
            adj_l_g_base[ci][l] = gl.adj_g_base;
            adj_l_k_base[ci][l] = gl.adj_k_base;
            adj_l_w_g[ci][l] = gl.adj_w_g;
            l += 1;
        }
        adj_x = next_adj_x;
        adj_e = next_adj_e;
        rev_c += 1;
    }

    // 4. Pullback through 3-source mono Strip-Highway ingress.
    let u = canonicalize_zero_f32_bits(highway.u_in);
    let s = canonicalize_zero_f32_bits(highway.s_core_lt);
    let v = canonicalize_zero_f32_bits(highway.v_t);
    let wm = params.w_in_mid.to_array();
    let hm = params.w_hwy_mid.to_array();
    let vm = params.w_vt_mid.to_array();
    let mut adj_w_in_mid = [0.0_f32; 4];
    let mut adj_w_hwy_mid = [0.0_f32; 4];
    let mut adj_w_vt_mid = [0.0_f32; 4];
    let mut adj_u_in = 0.0_f32;
    let mut adj_s_core_lt = 0.0_f32;
    let mut adj_v_t = 0.0_f32;
    let mut l = 0_usize;
    while l < 4 {
        adj_w_in_mid[l] = adj_x[l] * u;
        adj_w_hwy_mid[l] = adj_x[l] * s;
        adj_w_vt_mid[l] = adj_x[l] * v;
        adj_u_in += adj_x[l] * wm[l];
        adj_s_core_lt += adj_x[l] * hm[l];
        adj_v_t += adj_x[l] * vm[l];
        l += 1;
    }

    StripV5StepGradsMono {
        adj_u_in,
        adj_s_core_lt,
        adj_v_t,
        adj_w_in_mid,
        adj_w_hwy_mid,
        adj_w_vt_mid,
        adj_g_strip,
        adj_w_ro,
        adj_l_g_base,
        adj_l_k_base,
        adj_l_w_g,
        adj_l4_c_lp,
        adj_l4_c_bp,
        adj_l4_c_u,
        adj_m_cols,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{InterleavedStereo8, StereoVec8};
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::runner::{StripHighwayInStereo, StripHotStateStereo8};
    use crate::sona_core::strip::strip_adjoint::eval_strip_v5_step_adjoint_stereo8;
    use crate::sona_core::tpt_svf::SonaToneFolded3;

    /// verify[arch.operators.differentiability]
    #[test]
    fn test_mono_strip_adjoint_0ulp_centered_stereo_equivalence() {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.8, -0.4, 0.5, 0.3]);
        p.w_in_side = GpuVec4::from_array([0.6, -0.3, 0.4, -0.5]);
        p.w_hwy_mid = GpuVec4::from_array([-0.35, 0.45, -0.25, 0.3]);
        p.w_hwy_side = GpuVec4::from_array([0.5, -0.4, 0.3, -0.2]);
        p.w_vt_mid = GpuVec4::from_array([0.25, 0.35, -0.4, 0.2]);
        p.w_vt_side = GpuVec4::from_array([-0.3, 0.25, 0.45, -0.35]);
        for c in 0..4 {
            p.cells[c].m = MixMParams::from_delta_contractive(
                [
                    [0.04, -0.02, 0.015, -0.01],
                    [0.02, 0.03, -0.02, 0.015],
                    [-0.015, 0.02, 0.025, -0.02],
                    [0.01, -0.015, 0.02, 0.03],
                ],
                0.0,
            );
            p.cells[c].d.stereo_link = GpuVec4::zero();
            p.cells[c].s.drive = GpuVec4::splat(1.5);
            p.cells[c].s.lin_mix = GpuVec4::splat(0.3);
        }
        p.l4_tone = SonaToneFolded3::allpass_from_k(p.l4.k_base);
        p.m4 = MixMParams::from_delta_contractive(
            [
                [-0.05, 0.02, -0.01, 0.01],
                [0.02, -0.04, 0.01, -0.01],
                [-0.01, 0.01, -0.03, 0.02],
                [0.01, -0.01, 0.02, -0.04],
            ],
            0.0,
        );
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            let v = 0.2 * ((f as f32) * 0.5).sin();
            p.w_ro[0][f] = v;
            p.w_ro[1][f] = v;
        }
        p.g_strip = 0.75;

        let stm = StripHotStateMono4::<GpuVec4>::zero();
        let sts = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let pc_m = GpuVec4::from_array([0.2, -0.15, 0.1, -0.25]);
        let pc_s = InterleavedStereo8::from_lr(pc_m, pc_m);

        let gm = eval_strip_v5_step_adjoint_mono4(
            StripHighwayInMono {
                u_in: 0.5,
                s_core_lt: -0.25,
                v_t: 0.125,
            },
            pc_m,
            &stm,
            &p,
            1.0,
        );
        let gs = eval_strip_v5_step_adjoint_stereo8(
            StripHighwayInStereo {
                u_in: [0.5, 0.5],
                s_core_lt: [-0.25, -0.25],
                v_t: [0.125, 0.125],
            },
            pc_s,
            &sts,
            &p,
            [0.5, 0.5],
        );

        assert_eq!(
            gm.adj_u_in.to_bits(),
            (gs.adj_u_in[0] + gs.adj_u_in[1]).to_bits()
        );
        assert_eq!(
            gm.adj_s_core_lt.to_bits(),
            (gs.adj_s_core_lt[0] + gs.adj_s_core_lt[1]).to_bits()
        );
        assert_eq!(
            gm.adj_v_t.to_bits(),
            (gs.adj_v_t[0] + gs.adj_v_t[1]).to_bits()
        );
        assert_eq!(gm.adj_g_strip.to_bits(), gs.adj_g_strip.to_bits());
        assert_eq!(
            gm.adj_w_in_mid.map(f32::to_bits),
            gs.adj_w_in_mid.map(f32::to_bits)
        );
        assert_eq!(
            gm.adj_w_hwy_mid.map(f32::to_bits),
            gs.adj_w_hwy_mid.map(f32::to_bits)
        );
        assert_eq!(
            gm.adj_w_vt_mid.map(f32::to_bits),
            gs.adj_w_vt_mid.map(f32::to_bits)
        );
        for s in 0..SONA_V5_STAGES_L {
            assert_eq!(
                gm.adj_l_g_base[s].map(f32::to_bits),
                gs.adj_l_g_base[s].map(f32::to_bits)
            );
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            assert_eq!(
                gm.adj_w_ro[f].to_bits(),
                (gs.adj_w_ro[0][f] + gs.adj_w_ro[1][f]).to_bits()
            );
        }
    }
}
