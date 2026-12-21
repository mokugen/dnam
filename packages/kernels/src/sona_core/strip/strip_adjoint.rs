//! Single-subsample reverse-mode adjoint across the complete `SONA v5.0` homogeneous
//! `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` 28-feature stereo and `1 -> 1` mono strips
//! with causal 3-source M/S Strip-Highway ingress `(u_in, s_core_<t, v_T)` (`ADR-0030`,
//! `ref[arch.operators.differentiability]`, `ref[dsp.op-n.core.interblock-tiles]`,
//! `ref[dsp.op-m.kautz.coupled-form]`).
//!
//! Composes the exact atom pullbacks (`eval_tpt_svf_ltv_step_adjoint`, `eval_mix_m_adjoint_stereo8`,
//! `run_dyn_d_adjoint_scan_tile::<1>`, and `eval_shape_s_step_adjoint`) with zero `FDIV`, zero
//! `FSQRT`, zero `libm`, and zero dynamic allocations.

mod cell;
pub mod mono;
mod tail_and_ingress;

pub use mono::{StripV5StepGradsMono, eval_strip_v5_step_adjoint_mono4};

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L2_READOUT_OFFSET, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
    SONA_V5_STAGES_L, SONA_V5_STAGES_M, StereoVec8, canonicalize_zero_f32_bits,
};
use crate::sona_core::tpt_svf::{step_tpt_svf_ltv_folded_stereo8, step_tpt_svf_ltv_stereo8};

use super::dyn_d::step_dyn_d_stereo8;
use super::mix_m::step_mix_m_stereo8;
use super::runner::{
    StripHighwayInStereo, StripHotStateStereo8, StripParamsV5, project_ms_strip_highway_stereo8,
};
use super::shape_s::{ShapeSStateStereo8, step_shape_s_stereo8};
use cell::{CellTapeStereo8, backprop_cell_stereo8};
use tail_and_ingress::{
    CoupledTailTapeStereo8, backprop_coupled_tail_stereo8, backprop_highway_ms_ingress,
};

/// Reverse-mode sensitivities of one `1x`/`2x` `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
/// 28-feature stereo strip step with causal 3-source M/S Strip-Highway ingress.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StripV5StepGrads {
    pub adj_u_in: [f32; 2],
    pub adj_s_core_lt: [f32; 2],
    pub adj_v_t: [f32; 2],
    pub adj_w_in_mid: [f32; 4],
    pub adj_w_in_side: [f32; 4],
    pub adj_w_hwy_mid: [f32; 4],
    pub adj_w_hwy_side: [f32; 4],
    pub adj_w_vt_mid: [f32; 4],
    pub adj_w_vt_side: [f32; 4],
    pub adj_g_strip: f32,
    pub adj_w_ro: [[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    pub adj_l_g_base: [[f32; 4]; SONA_V5_STAGES_L],
    pub adj_l_k_base: [[f32; 4]; SONA_V5_STAGES_L],
    pub adj_l_w_g: [[f32; 4]; SONA_V5_STAGES_L],
    pub adj_l4_c_lp: [f32; 4],
    pub adj_l4_c_bp: [f32; 4],
    pub adj_l4_c_u: [f32; 4],
    pub adj_m_cols: [[[f32; 4]; 4]; SONA_V5_STAGES_M],
    pub adj_m_ms_couple: [f32; SONA_V5_STAGES_M],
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

/// Evaluates the exact reverse-mode pullback of one `1x`/`2x`
/// `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` stereo strip step with respect to scalar
/// `s_core_out` adjoints `adj_s_core_out_lr` (`ref[arch.operators.differentiability]`).
#[inline]
#[must_use]
pub fn eval_strip_v5_step_adjoint_stereo8(
    highway: StripHighwayInStereo,
    p_carrier: InterleavedStereo8<GpuVec4>,
    state_in: &StripHotStateStereo8<InterleavedStereo8<GpuVec4>>,
    params: &StripParamsV5<GpuVec4>,
    adj_s_core_out_lr: [f32; 2],
) -> StripV5StepGrads {
    type S8 = InterleavedStereo8<GpuVec4>;

    // 1. Forward tape across the 4 cells + coupled [L_4 -> M_4 -> L_5] (stack-allocated, zero heap).
    let mut x_in = [S8::zero(); 5];
    let mut e_in = [S8::zero(); 5];
    let mut y_l_arr = [S8::zero(); 4];
    let mut y_m_arr = [S8::zero(); 4];
    let mut y_d_arr = [S8::zero(); 4];
    let mut lp2_lr = [[0.0_f32; 4]; 2];
    let mut bp2_lr = [[0.0_f32; 4]; 2];

    let hwy_w = params.highway_weights();
    let mut st = *state_in;
    let mut x_curr = project_ms_strip_highway_stereo8::<S8>(highway, &hwy_w);
    let mut e_curr = S8::zero();

    let mut l2_ro_curr = [0.0_f32; 2];
    let mut c = 0_usize;
    while c < SONA_V5_CELLS_PER_STRIP {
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
            lp2_lr = [l_out.lp.left.to_array(), l_out.lp.right.to_array()];
            bp2_lr = [l_out.bp.left.to_array(), l_out.bp.right.to_array()];
            let mut ch = 0_usize;
            while ch < 2 {
                let acc = GpuVec4::from_array(lp2_lr[ch])
                    .mul(GpuVec4::from_array([
                        params.w_ro[ch][0],
                        params.w_ro[ch][1],
                        params.w_ro[ch][2],
                        params.w_ro[ch][3],
                    ]))
                    .fma(
                        GpuVec4::from_array(bp2_lr[ch]),
                        GpuVec4::from_array([
                            params.w_ro[ch][4],
                            params.w_ro[ch][5],
                            params.w_ro[ch][6],
                            params.w_ro[ch][7],
                        ]),
                    )
                    .to_array();
                l2_ro_curr[ch] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                ch += 1;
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
            play_prev: st.s_play_prev[c],
        };
        let y_s = step_shape_s_stereo8(y_d, &mut s_st, &cell_p.s);
        st.s_adaa_prev[c] = s_st.adaa_prev;
        st.s_d_prev[c] = s_st.d_prev;
        st.s_play_prev[c] = s_st.play_prev;
        x_curr = y_s;
        e_curr = e_next;
        c += 1;
    }

    x_in[4] = x_curr;
    e_in[4] = e_curr;
    let (y_l4, l4_out) = step_tpt_svf_ltv_folded_stereo8(
        x_curr,
        e_curr,
        p_carrier,
        &mut st.l_s1[4],
        &mut st.l_s2[4],
        &params.l4,
        &params.l4_tone,
    );
    let u_l5 = step_mix_m_stereo8(y_l4, &params.m4);
    let l5_out = step_tpt_svf_ltv_stereo8(
        u_l5,
        e_curr,
        p_carrier,
        &mut st.l_s1[5],
        &mut st.l_s2[5],
        &params.l5,
    );

    let b4 = SONA_V5_L4_READOUT_OFFSET;
    let b5 = SONA_V5_L5_READOUT_OFFSET;
    let mut l4_ro = [0.0_f32; 2];
    let mut l5_ro = [0.0_f32; 2];
    let lp4_lr = [l4_out.lp.left, l4_out.lp.right];
    let bp4_lr = [l4_out.bp.left, l4_out.bp.right];
    let lp5_lr = [l5_out.lp.left, l5_out.lp.right];
    let bp5_lr = [l5_out.bp.left, l5_out.bp.right];
    let hp5_lr = [l5_out.hp.left, l5_out.hp.right];
    let mut ch = 0_usize;
    while ch < 2 {
        let a4 = lp4_lr[ch]
            .mul(GpuVec4::from_array([
                params.w_ro[ch][b4],
                params.w_ro[ch][b4 + 1],
                params.w_ro[ch][b4 + 2],
                params.w_ro[ch][b4 + 3],
            ]))
            .fma(
                bp4_lr[ch],
                GpuVec4::from_array([
                    params.w_ro[ch][b4 + 4],
                    params.w_ro[ch][b4 + 5],
                    params.w_ro[ch][b4 + 6],
                    params.w_ro[ch][b4 + 7],
                ]),
            )
            .to_array();
        l4_ro[ch] = (a4[0] + a4[1]) + (a4[2] + a4[3]);

        let a5 = lp5_lr[ch]
            .mul(GpuVec4::from_array([
                params.w_ro[ch][b5],
                params.w_ro[ch][b5 + 1],
                params.w_ro[ch][b5 + 2],
                params.w_ro[ch][b5 + 3],
            ]))
            .fma(
                bp5_lr[ch],
                GpuVec4::from_array([
                    params.w_ro[ch][b5 + 4],
                    params.w_ro[ch][b5 + 5],
                    params.w_ro[ch][b5 + 6],
                    params.w_ro[ch][b5 + 7],
                ]),
            )
            .fma(
                hp5_lr[ch],
                GpuVec4::from_array([
                    params.w_ro[ch][b5 + 8],
                    params.w_ro[ch][b5 + 9],
                    params.w_ro[ch][b5 + 10],
                    params.w_ro[ch][b5 + 11],
                ]),
            )
            .to_array();
        l5_ro[ch] = (a5[0] + a5[1]) + (a5[2] + a5[3]);
        ch += 1;
    }

    let l2_del = [
        0.25 * ((l2_ro_curr[0] + state_in.l2_ro_delay[1][0]) + 2.0 * state_in.l2_ro_delay[0][0]),
        0.25 * ((l2_ro_curr[1] + state_in.l2_ro_delay[1][1]) + 2.0 * state_in.l2_ro_delay[0][1]),
    ];
    let g_strip = canonicalize_zero_f32_bits(params.g_strip);
    let adj_g_strip = adj_s_core_out_lr[0] * ((l2_del[0] + l4_ro[0]) + l5_ro[0])
        + adj_s_core_out_lr[1] * ((l2_del[1] + l4_ro[1]) + l5_ro[1]);
    let adj_ro_l = adj_s_core_out_lr[0] * g_strip;
    let adj_ro_r = adj_s_core_out_lr[1] * g_strip;
    let mut adj_l2_extra_lr = [[0.0_f32; 8]; 2];
    let mut j2 = 0_usize;
    while j2 < 8 {
        adj_l2_extra_lr[0][j2] = 0.25 * adj_ro_l * params.w_ro[0][SONA_V5_L2_READOUT_OFFSET + j2];
        adj_l2_extra_lr[1][j2] = 0.25 * adj_ro_r * params.w_ro[1][SONA_V5_L2_READOUT_OFFSET + j2];
        j2 += 1;
    }

    let mut adj_w_ro = [[0.0_f32; SONA_V5_FEATURES_PER_STRIP]; 2];
    let mut lane2 = 0_usize;
    while lane2 < 4 {
        adj_w_ro[0][SONA_V5_L2_READOUT_OFFSET + lane2] = 0.25 * adj_ro_l * lp2_lr[0][lane2];
        adj_w_ro[0][SONA_V5_L2_READOUT_OFFSET + 4 + lane2] = 0.25 * adj_ro_l * bp2_lr[0][lane2];
        adj_w_ro[1][SONA_V5_L2_READOUT_OFFSET + lane2] = 0.25 * adj_ro_r * lp2_lr[1][lane2];
        adj_w_ro[1][SONA_V5_L2_READOUT_OFFSET + 4 + lane2] = 0.25 * adj_ro_r * bp2_lr[1][lane2];
        lane2 += 1;
    }

    let mut adj_l_g_base = [[0.0_f32; 4]; SONA_V5_STAGES_L];
    let mut adj_l_k_base = [[0.0_f32; 4]; SONA_V5_STAGES_L];
    let mut adj_l_w_g = [[0.0_f32; 4]; SONA_V5_STAGES_L];
    let mut adj_m_cols = [[[0.0_f32; 4]; 4]; SONA_V5_STAGES_M];
    let mut adj_m_ms_couple = [0.0_f32; SONA_V5_STAGES_M];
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

    // 2. Backprop through coupled post-S_3 [L_5 -> M_4 -> L_4].
    let tail_pb = backprop_coupled_tail_stereo8(
        &CoupledTailTapeStereo8 {
            x_l4_in: x_in[4],
            e_d3: e_in[4],
            l4_s1_prev: state_in.l_s1[4],
            l4_s2_prev: state_in.l_s2[4],
            y_l4,
            l4_out,
            u_l5,
            l5_s1_prev: state_in.l_s1[5],
            l5_s2_prev: state_in.l_s2[5],
            l5_out,
            p_carrier,
        },
        (&params.l4, &params.l4_tone),
        &params.m4,
        &params.l5,
        &params.w_ro,
        adj_ro_l,
        adj_ro_r,
    );
    let mut adj_x_l = tail_pb.adj_x_l;
    let mut adj_x_r = tail_pb.adj_x_r;
    let mut adj_e_l = tail_pb.adj_e_l;
    let mut adj_e_r = tail_pb.adj_e_r;
    let mut f4 = 0_usize;
    while f4 < 8 {
        adj_w_ro[0][b4 + f4] = tail_pb.adj_w_ro_l4[0][f4];
        adj_w_ro[1][b4 + f4] = tail_pb.adj_w_ro_l4[1][f4];
        f4 += 1;
    }
    let mut f5 = 0_usize;
    while f5 < 12 {
        adj_w_ro[0][b5 + f5] = tail_pb.adj_w_ro_l5[0][f5];
        adj_w_ro[1][b5 + f5] = tail_pb.adj_w_ro_l5[1][f5];
        f5 += 1;
    }
    adj_l_g_base[4] = tail_pb.adj_l4_g_base;
    adj_l_k_base[4] = tail_pb.adj_l4_k_base;
    adj_l_w_g[4] = tail_pb.adj_l4_w_g;
    adj_l_g_base[5] = tail_pb.adj_l5_g_base;
    adj_l_k_base[5] = tail_pb.adj_l5_k_base;
    adj_l_w_g[5] = tail_pb.adj_l5_w_g;
    adj_m_cols[4] = tail_pb.adj_m4_cols;
    adj_m_ms_couple[4] = tail_pb.adj_m4_ms_couple;

    // 3. Reverse through cells c = 3, 2, 1, 0: S_c -> D_c -> M_c -> L_c.
    let mut rev_c = 0_usize;
    while rev_c < SONA_V5_CELLS_PER_STRIP {
        let c_idx = 3 - rev_c;
        let tape = CellTapeStereo8 {
            x_in: x_in[c_idx],
            e_in: e_in[c_idx],
            l_s1_prev: state_in.l_s1[c_idx],
            l_s2_prev: state_in.l_s2[c_idx],
            d_env_prev: state_in.d_env[c_idx],
            s_adaa_prev: state_in.s_adaa_prev[c_idx],
            s_d_prev: state_in.s_d_prev[c_idx],
            s_play_prev: state_in.s_play_prev[c_idx],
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
        adj_d_delta_alpha[c_idx] = pb.adj_d_delta_alpha;
        adj_d_beta_rect[c_idx] = pb.adj_d_beta_rect;
        adj_d_b_dyn[c_idx] = pb.adj_d_b_dyn;
        adj_s_drive[c_idx] = pb.adj_s_drive;
        adj_s_g_even[c_idx] = pb.adj_s_g_even;
        adj_s_wf_mix[c_idx] = pb.adj_s_wf_mix;
        adj_s_lin_mix[c_idx] = pb.adj_s_lin_mix;
        adj_s_hyst_rho[c_idx] = pb.adj_s_hyst_rho;
        adj_s_hyst_eta[c_idx] = pb.adj_s_hyst_eta;
        rev_c += 1;
    }

    // 4. Backprop through causal 3-source M/S Strip-Highway ingress (u_in, s_core_<t, v_T).
    let in_pb = backprop_highway_ms_ingress(highway, &hwy_w, adj_x_l, adj_x_r);

    StripV5StepGrads {
        adj_u_in: in_pb.adj_u_in,
        adj_s_core_lt: in_pb.adj_s_core_lt,
        adj_v_t: in_pb.adj_v_t,
        adj_w_in_mid: in_pb.adj_w_in_mid,
        adj_w_in_side: in_pb.adj_w_in_side,
        adj_w_hwy_mid: in_pb.adj_w_hwy_mid,
        adj_w_hwy_side: in_pb.adj_w_hwy_side,
        adj_w_vt_mid: in_pb.adj_w_vt_mid,
        adj_w_vt_side: in_pb.adj_w_vt_side,
        adj_g_strip,
        adj_w_ro,
        adj_l_g_base,
        adj_l_k_base,
        adj_l_w_g,
        adj_l4_c_lp: tail_pb.adj_l4_c_lp,
        adj_l4_c_bp: tail_pb.adj_l4_c_bp,
        adj_l4_c_u: tail_pb.adj_l4_c_u,
        adj_m_cols,
        adj_m_ms_couple,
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
mod test_support;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::UnifiedLogKneeVcaParams;
    use crate::sona_core::strip::dyn_d::{DynDParams4, UnifiedLogKneeVcaParamsVec4};
    use crate::sona_core::strip::mix_m::MixMParams;
    use crate::sona_core::strip::runner::{StripCellParams4, StripCoreMode, step_strip_v5_stereo8};
    use crate::sona_core::strip::shape_s::ShapeSParams4;
    use crate::sona_core::tpt_svf::{SonaToneFolded3, TptSvfLtvParams4};
    use test_support::StripF64Oracle;

    /// verify[arch.operators.differentiability]
    /// verify[dsp.op-n.core.interblock-tiles]
    #[test]
    fn test_full_strip_v5_28feat_highway_and_coupled_tail_central_fd_under_1e6() {
        let mut p = StripParamsV5::<GpuVec4>::identity_bypass();
        p.w_in_mid = GpuVec4::from_array([0.85, -0.4, 0.55, 0.35]);
        p.w_in_side = GpuVec4::from_array([0.65, 0.3, -0.5, 0.45]);
        p.w_hwy_mid = GpuVec4::from_array([-0.45, 0.5, -0.3, 0.4]);
        p.w_hwy_side = GpuVec4::from_array([0.35, -0.55, 0.25, -0.4]);
        p.w_vt_mid = GpuVec4::from_array([0.3, -0.35, 0.45, -0.25]);
        p.w_vt_side = GpuVec4::from_array([-0.4, 0.25, -0.3, 0.5]);
        for c in 0..SONA_V5_CELLS_PER_STRIP {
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
                    delta_alpha: GpuVec4::from_array([0.28, 0.32, 0.25, 0.22]),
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
                    hyst_rho: GpuVec4::from_array([0.15, 0.18, 0.12, 0.2]),
                    hyst_eta: GpuVec4::from_array([0.45, 0.5, 0.35, 0.4]),
                    alpha_demag: 0.995,
                },
            };
        }
        p.l4 = TptSvfLtvParams4 {
            g_base: GpuVec4::from_array([0.28, 0.42, 0.24, 0.52]),
            k_base: GpuVec4::from_array([0.95, 0.8, 1.2, 0.9]),
            w_g: GpuVec4::from_array([0.3, -0.2, 0.25, -0.35]),
            w_p: GpuVec4::from_array([0.15, -0.25, 0.2, -0.1]),
            w_k: GpuVec4::from_array([0.35, 0.5, 0.25, 0.45]),
        };
        p.l4_tone = SonaToneFolded3 {
            c_lp: GpuVec4::from_array([0.2, -0.15, 0.3, -0.1]),
            c_bp: GpuVec4::from_array([-1.4, -1.1, -1.6, -1.2]),
            c_u: GpuVec4::from_array([0.9, 1.0, 0.85, 0.95]),
        };
        p.m4 = MixMParams::from_delta_contractive(
            [
                [-0.08, 0.04, -0.03, 0.02],
                [0.03, -0.06, 0.02, -0.02],
                [-0.02, 0.03, -0.07, 0.04],
                [0.02, -0.02, 0.03, -0.05],
            ],
            0.25,
        );
        p.l5 = TptSvfLtvParams4 {
            g_base: GpuVec4::from_array([0.34, 0.48, 0.29, 0.58]),
            k_base: GpuVec4::from_array([1.1, 0.85, 1.3, 0.95]),
            w_g: GpuVec4::from_array([-0.25, 0.3, -0.2, 0.35]),
            w_p: GpuVec4::from_array([-0.15, 0.2, -0.25, 0.1]),
            w_k: GpuVec4::from_array([0.3, 0.45, 0.35, 0.4]),
        };
        for i in 0..SONA_V5_FEATURES_PER_STRIP {
            p.w_ro[0][i] = 0.25 * (i as f32 * 0.7).sin();
            p.w_ro[1][i] = 0.25 * (i as f32 * 1.1).cos();
        }
        p.g_strip = 0.9;

        let mut st = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();
        let pc = InterleavedStereo8::from_lr(
            GpuVec4::from_array([0.2, -0.3, 0.15, -0.25]),
            GpuVec4::from_array([-0.15, 0.25, -0.2, 0.3]),
        );
        for &(u0, u1) in &[(0.45_f32, -0.32_f32), (-0.38, 0.52)] {
            let _ = step_strip_v5_stereo8(
                StripHighwayInStereo {
                    u_in: [u0, u1],
                    s_core_lt: [-0.21, 0.17],
                    v_t: [0.13, -0.09],
                },
                pc,
                StripCoreMode::Live2x,
                &mut st,
                None,
                &p,
            );
        }

        let hwy = StripHighwayInStereo {
            u_in: [0.62, -0.48],
            s_core_lt: [-0.34, 0.29],
            v_t: [0.18, -0.23],
        };
        let adj_out = [0.75_f32, -0.55_f32];
        let grads = eval_strip_v5_step_adjoint_stereo8(hwy, pc, &st, &p, adj_out);
        let oracle = StripF64Oracle::from_params(&p);

        let hwy64 = [
            hwy.u_in.map(f64::from),
            hwy.s_core_lt.map(f64::from),
            hwy.v_t.map(f64::from),
        ];
        let p_lr64 = [
            pc.left.to_array().map(f64::from),
            pc.right.to_array().map(f64::from),
        ];
        let a64 = adj_out.map(f64::from);
        let eps = 1.0e-6_f64;

        let check = |name: &str,
                     analytic: f32,
                     hi: &StripF64Oracle,
                     lo: &StripF64Oracle,
                     hh: [[f64; 2]; 3],
                     hl: [[f64; 2]; 3]| {
            let fd = (hi.eval_loss(hh, p_lr64, &st, a64) - lo.eval_loss(hl, p_lr64, &st, a64))
                / (2.0 * eps);
            let rel = (f64::from(analytic) - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1.0e-6,
                "Full-strip FD mismatch {name}: analytic={analytic}, fd={fd}, rel={rel}"
            );
        };

        for (src_idx, (name, g_pair)) in [
            ("u_in", grads.adj_u_in),
            ("s_core_lt", grads.adj_s_core_lt),
            ("v_t", grads.adj_v_t),
        ]
        .into_iter()
        .enumerate()
        {
            for ch in 0..2 {
                let (mut hh, mut hl) = (hwy64, hwy64);
                hh[src_idx][ch] += eps;
                hl[src_idx][ch] -= eps;
                check(name, g_pair[ch], &oracle, &oracle, hh, hl);
            }
        }

        let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
        hi.g_strip += eps;
        lo.g_strip -= eps;
        check("g_strip", grads.adj_g_strip, &hi, &lo, hwy64, hwy64);

        for i in 0..4 {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_in_mid[i] += eps;
            lo.w_in_mid[i] -= eps;
            check("w_in_mid", grads.adj_w_in_mid[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_in_side[i] += eps;
            lo.w_in_side[i] -= eps;
            check("w_in_side", grads.adj_w_in_side[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_hwy_mid[i] += eps;
            lo.w_hwy_mid[i] -= eps;
            check("w_hwy_mid", grads.adj_w_hwy_mid[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_hwy_side[i] += eps;
            lo.w_hwy_side[i] -= eps;
            check(
                "w_hwy_side",
                grads.adj_w_hwy_side[i],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_vt_mid[i] += eps;
            lo.w_vt_mid[i] -= eps;
            check("w_vt_mid", grads.adj_w_vt_mid[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.w_vt_side[i] += eps;
            lo.w_vt_side[i] -= eps;
            check("w_vt_side", grads.adj_w_vt_side[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.c_lp[4][i] += eps;
            lo.c_lp[4][i] -= eps;
            check("l4_c_lp", grads.adj_l4_c_lp[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.c_bp[4][i] += eps;
            lo.c_bp[4][i] -= eps;
            check("l4_c_bp", grads.adj_l4_c_bp[i], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.c_u[4][i] += eps;
            lo.c_u[4][i] -= eps;
            check("l4_c_u", grads.adj_l4_c_u[i], &hi, &lo, hwy64, hwy64);
        }

        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
                hi.w_ro[ch][f] += eps;
                lo.w_ro[ch][f] -= eps;
                check("w_ro", grads.adj_w_ro[ch][f], &hi, &lo, hwy64, hwy64);
            }
        }

        for s in 0..SONA_V5_STAGES_L {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.l_g[s][0] += eps;
            lo.l_g[s][0] -= eps;
            check("l_g_base", grads.adj_l_g_base[s][0], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.l_k[s][1] += eps;
            lo.l_k[s][1] -= eps;
            check("l_k_base", grads.adj_l_k_base[s][1], &hi, &lo, hwy64, hwy64);

            if s > 0 {
                let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
                hi.l_wg[s][2] += eps;
                lo.l_wg[s][2] -= eps;
                check("l_w_g", grads.adj_l_w_g[s][2], &hi, &lo, hwy64, hwy64);
            }
        }

        for m in 0..SONA_V5_STAGES_M {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.m_cols[m][0][1] += eps;
            lo.m_cols[m][0][1] -= eps;
            check("m_cols", grads.adj_m_cols[m][0][1], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.m_ms[m] += eps;
            lo.m_ms[m] -= eps;
            check(
                "m_ms_couple",
                grads.adj_m_ms_couple[m],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );
        }

        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_alpha[c][0] += eps;
            lo.d_alpha[c][0] -= eps;
            check("d_alpha", grads.adj_d_alpha[c][0], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_delta_alpha[c][0] += eps;
            lo.d_delta_alpha[c][0] -= eps;
            check(
                "d_delta_alpha",
                grads.adj_d_delta_alpha[c][0],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_br[c][1] += eps;
            lo.d_br[c][1] -= eps;
            check(
                "d_beta_rect",
                grads.adj_d_beta_rect[c][1],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.d_bdyn[c][2] += eps;
            lo.d_bdyn[c][2] -= eps;
            check("d_b_dyn", grads.adj_d_b_dyn[c][2], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_drive[c][0] += eps;
            lo.s_drive[c][0] -= eps;
            check("s_drive", grads.adj_s_drive[c][0], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_geven[c][1] += eps;
            lo.s_geven[c][1] -= eps;
            check("s_g_even", grads.adj_s_g_even[c][1], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_wf[c][2] += eps;
            lo.s_wf[c][2] -= eps;
            check("s_wf_mix", grads.adj_s_wf_mix[c][2], &hi, &lo, hwy64, hwy64);

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_lin[c][3] += eps;
            lo.s_lin[c][3] -= eps;
            check(
                "s_lin_mix",
                grads.adj_s_lin_mix[c][3],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_hyst_rho[c][0] += eps;
            lo.s_hyst_rho[c][0] -= eps;
            check(
                "s_hyst_rho",
                grads.adj_s_hyst_rho[c][0],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );

            let (mut hi, mut lo) = (oracle.clone(), oracle.clone());
            hi.s_hyst_eta[c][1] += eps;
            lo.s_hyst_eta[c][1] -= eps;
            check(
                "s_hyst_eta",
                grads.adj_s_hyst_eta[c][1],
                &hi,
                &lo,
                hwy64,
                hwy64,
            );
        }
    }
}
