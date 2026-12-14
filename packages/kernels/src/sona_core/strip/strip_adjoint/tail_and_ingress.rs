//! Post-`S_3` coupled `[L_4 -> M_4 -> L_5]` modal tail and causal 3-source Mid/Side
//! Strip-Highway ingress reverse-mode pullback helpers for `SONA v5.0` homogeneous strips
//! (`ADR-0030`, `ref[arch.operators.differentiability]`, `ref[dsp.op-m.kautz.coupled-form]`,
//! `ref[arch.topology.io-router]`).

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET,
    SONA_V5_L5_READOUT_OFFSET, canonicalize_zero_f32_bits,
};
use crate::sona_core::strip::mix_m::{MixMParams, eval_mix_m_adjoint_stereo8};
use crate::sona_core::strip::runner::{StripHighwayInStereo, StripHighwayWeights};
use crate::sona_core::tpt_svf::{
    SonaToneFolded3, TptSvfLtvOutAdjoint, TptSvfLtvParams4, TptSvfLtvStepContext, TptSvfOutputs,
    eval_tpt_svf_ltv_step_adjoint,
};

type S8 = InterleavedStereo8<GpuVec4>;

/// Forward-saved inputs and states for the coupled post-`S_3` `[L_4 -> M_4 -> L_5]` modal tail.
#[derive(Copy, Clone, Debug)]
pub(super) struct CoupledTailTapeStereo8 {
    pub x_l4_in: S8,
    pub e_d3: S8,
    pub l4_s1_prev: S8,
    pub l4_s2_prev: S8,
    pub y_l4: S8,
    pub l4_out: TptSvfOutputs<S8>,
    pub u_l5: S8,
    pub l5_s1_prev: S8,
    pub l5_s2_prev: S8,
    pub l5_out: TptSvfOutputs<S8>,
    pub p_carrier: S8,
}

/// Reverse-mode sensitivities produced by the coupled `[L_4 -> M_4 -> L_5]` modal tail pullback.
#[derive(Copy, Clone, Debug)]
pub(super) struct CoupledTailPullbackOut {
    pub adj_x_l: [f32; 4],
    pub adj_x_r: [f32; 4],
    /// Combined `dL/de_3` accumulated from both `L_5` and `L_4` LTV modulation paths.
    pub adj_e_l: [f32; 4],
    pub adj_e_r: [f32; 4],
    pub adj_w_ro_l4: [[f32; 8]; 2],
    pub adj_w_ro_l5: [[f32; 12]; 2],
    pub adj_l4_g_base: [f32; 4],
    pub adj_l4_k_base: [f32; 4],
    pub adj_l4_w_g: [f32; 4],
    pub adj_l4_c_lp: [f32; 4],
    pub adj_l4_c_bp: [f32; 4],
    pub adj_l4_c_u: [f32; 4],
    pub adj_m4_cols: [[f32; 4]; 4],
    pub adj_m4_ms_couple: f32,
    pub adj_l5_g_base: [f32; 4],
    pub adj_l5_k_base: [f32; 4],
    pub adj_l5_w_g: [f32; 4],
}

/// Evaluates reverse-mode pullback `L_5 -> M_4 -> L_4` across the coupled post-`S_3` modal tail
/// and its `20` readout taps (`8` `L_4` `[LP, BP]` + `12` `L_5` `[LP, BP, HP]`;
/// `ref[arch.operators.differentiability]`, `ref[dsp.op-m.kautz.coupled-form]`).
#[inline]
#[must_use]
pub(super) fn backprop_coupled_tail_stereo8(
    tape: &CoupledTailTapeStereo8,
    (l4, l4_tone): (&TptSvfLtvParams4<GpuVec4>, &SonaToneFolded3<GpuVec4>),
    m4: &MixMParams,
    l5: &TptSvfLtvParams4<GpuVec4>,
    w_ro: &[[f32; SONA_V5_FEATURES_PER_STRIP]; 2],
    adj_ro_l: f32,
    adj_ro_r: f32,
) -> CoupledTailPullbackOut {
    let p_l = tape.p_carrier.left.to_array();
    let p_r = tape.p_carrier.right.to_array();
    let e_l = tape.e_d3.left.to_array();
    let e_r = tape.e_d3.right.to_array();

    // 1. Terminal L_5 pullback (12 [LP, BP, HP] taps at w_ro[ch][16..28]).
    let lp5_l = tape.l5_out.lp.left.to_array();
    let lp5_r = tape.l5_out.lp.right.to_array();
    let bp5_l = tape.l5_out.bp.left.to_array();
    let bp5_r = tape.l5_out.bp.right.to_array();
    let hp5_l = tape.l5_out.hp.left.to_array();
    let hp5_r = tape.l5_out.hp.right.to_array();

    let l5_g = l5.g_base.to_array();
    let l5_k = l5.k_base.to_array();
    let l5_wg = l5.w_g.to_array();
    let l5_wp = l5.w_p.to_array();
    let l5_wk = l5.w_k.to_array();

    let mut adj_w_ro_l5 = [[0.0_f32; 12]; 2];
    let mut adj_u_l5_l = [0.0_f32; 4];
    let mut adj_u_l5_r = [0.0_f32; 4];
    let mut adj_e_l = [0.0_f32; 4];
    let mut adj_e_r = [0.0_f32; 4];
    let mut adj_l5_g_base = [0.0_f32; 4];
    let mut adj_l5_k_base = [0.0_f32; 4];
    let mut adj_l5_w_g = [0.0_f32; 4];

    let mut lane = 0_usize;
    while lane < 4 {
        adj_w_ro_l5[0][lane] = adj_ro_l * lp5_l[lane];
        adj_w_ro_l5[0][4 + lane] = adj_ro_l * bp5_l[lane];
        adj_w_ro_l5[0][8 + lane] = adj_ro_l * hp5_l[lane];
        adj_w_ro_l5[1][lane] = adj_ro_r * lp5_r[lane];
        adj_w_ro_l5[1][4 + lane] = adj_ro_r * bp5_r[lane];
        adj_w_ro_l5[1][8 + lane] = adj_ro_r * hp5_r[lane];

        let b5 = SONA_V5_L5_READOUT_OFFSET;
        let out5_l = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro_l * w_ro[0][b5 + lane],
            adj_bp: adj_ro_l * w_ro[0][b5 + 4 + lane],
            adj_hp: adj_ro_l * w_ro[0][b5 + 8 + lane],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx5_l = TptSvfLtvStepContext {
            u: tape.u_l5.left.to_array()[lane],
            s1_prev: tape.l5_s1_prev.left.to_array()[lane],
            s2_prev: tape.l5_s2_prev.left.to_array()[lane],
            e_prev: e_l[lane],
            p_carrier: p_l[lane],
            g_base: l5_g[lane],
            k_base: l5_k[lane],
            w_g: l5_wg[lane],
            w_p: l5_wp[lane],
            w_k: l5_wk[lane],
        };
        let gl5 = eval_tpt_svf_ltv_step_adjoint(&ctx5_l, &out5_l);

        let out5_r = TptSvfLtvOutAdjoint {
            adj_lp: adj_ro_r * w_ro[1][b5 + lane],
            adj_bp: adj_ro_r * w_ro[1][b5 + 4 + lane],
            adj_hp: adj_ro_r * w_ro[1][b5 + 8 + lane],
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx5_r = TptSvfLtvStepContext {
            u: tape.u_l5.right.to_array()[lane],
            s1_prev: tape.l5_s1_prev.right.to_array()[lane],
            s2_prev: tape.l5_s2_prev.right.to_array()[lane],
            e_prev: e_r[lane],
            p_carrier: p_r[lane],
            g_base: l5_g[lane],
            k_base: l5_k[lane],
            w_g: l5_wg[lane],
            w_p: l5_wp[lane],
            w_k: l5_wk[lane],
        };
        let gr5 = eval_tpt_svf_ltv_step_adjoint(&ctx5_r, &out5_r);

        adj_u_l5_l[lane] = gl5.adj_u;
        adj_u_l5_r[lane] = gr5.adj_u;
        adj_e_l[lane] = gl5.adj_e_prev;
        adj_e_r[lane] = gr5.adj_e_prev;
        adj_l5_g_base[lane] = gl5.adj_g_base + gr5.adj_g_base;
        adj_l5_k_base[lane] = gl5.adj_k_base + gr5.adj_k_base;
        adj_l5_w_g[lane] = gl5.adj_w_g + gr5.adj_w_g;
        lane += 1;
    }

    // 2. Coupling mixer M_4 pullback (u_l5 = M_4 * y_l4).
    let gm4 = eval_mix_m_adjoint_stereo8(
        tape.y_l4.left.to_array(),
        tape.y_l4.right.to_array(),
        adj_u_l5_l,
        adj_u_l5_r,
        m4,
    );

    // 3. Coupled L_4 pullback (folded y_l4 -> M_4 + 8 direct [LP, BP] taps at w_ro[ch][8..16]).
    let lp4_l = tape.l4_out.lp.left.to_array();
    let lp4_r = tape.l4_out.lp.right.to_array();
    let bp4_l = tape.l4_out.bp.left.to_array();
    let bp4_r = tape.l4_out.bp.right.to_array();
    let x4_l = tape.x_l4_in.left.to_array();
    let x4_r = tape.x_l4_in.right.to_array();

    let c_lp = l4_tone.c_lp.to_array();
    let c_bp = l4_tone.c_bp.to_array();
    let c_u = l4_tone.c_u.to_array();
    let l4_g = l4.g_base.to_array();
    let l4_k = l4.k_base.to_array();
    let l4_wg = l4.w_g.to_array();
    let l4_wp = l4.w_p.to_array();
    let l4_wk = l4.w_k.to_array();

    let mut adj_w_ro_l4 = [[0.0_f32; 8]; 2];
    let mut adj_x_l = [0.0_f32; 4];
    let mut adj_x_r = [0.0_f32; 4];
    let mut adj_l4_g_base = [0.0_f32; 4];
    let mut adj_l4_k_base = [0.0_f32; 4];
    let mut adj_l4_w_g = [0.0_f32; 4];
    let mut adj_l4_c_lp = [0.0_f32; 4];
    let mut adj_l4_c_bp = [0.0_f32; 4];
    let mut adj_l4_c_u = [0.0_f32; 4];

    let mut l = 0_usize;
    while l < 4 {
        adj_w_ro_l4[0][l] = adj_ro_l * lp4_l[l];
        adj_w_ro_l4[0][4 + l] = adj_ro_l * bp4_l[l];
        adj_w_ro_l4[1][l] = adj_ro_r * lp4_r[l];
        adj_w_ro_l4[1][4 + l] = adj_ro_r * bp4_r[l];

        adj_l4_c_lp[l] = gm4.adj_x_l[l] * lp4_l[l] + gm4.adj_x_r[l] * lp4_r[l];
        adj_l4_c_bp[l] = gm4.adj_x_l[l] * bp4_l[l] + gm4.adj_x_r[l] * bp4_r[l];
        adj_l4_c_u[l] = gm4.adj_x_l[l] * x4_l[l] + gm4.adj_x_r[l] * x4_r[l];

        let b4 = SONA_V5_L4_READOUT_OFFSET;
        let out4_l = TptSvfLtvOutAdjoint {
            adj_lp: gm4.adj_x_l[l] * c_lp[l] + adj_ro_l * w_ro[0][b4 + l],
            adj_bp: gm4.adj_x_l[l] * c_bp[l] + adj_ro_l * w_ro[0][b4 + 4 + l],
            adj_hp: 0.0,
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx4_l = TptSvfLtvStepContext {
            u: x4_l[l],
            s1_prev: tape.l4_s1_prev.left.to_array()[l],
            s2_prev: tape.l4_s2_prev.left.to_array()[l],
            e_prev: e_l[l],
            p_carrier: p_l[l],
            g_base: l4_g[l],
            k_base: l4_k[l],
            w_g: l4_wg[l],
            w_p: l4_wp[l],
            w_k: l4_wk[l],
        };
        let gl4 = eval_tpt_svf_ltv_step_adjoint(&ctx4_l, &out4_l);

        let out4_r = TptSvfLtvOutAdjoint {
            adj_lp: gm4.adj_x_r[l] * c_lp[l] + adj_ro_r * w_ro[1][b4 + l],
            adj_bp: gm4.adj_x_r[l] * c_bp[l] + adj_ro_r * w_ro[1][b4 + 4 + l],
            adj_hp: 0.0,
            adj_s1_next: 0.0,
            adj_s2_next: 0.0,
        };
        let ctx4_r = TptSvfLtvStepContext {
            u: x4_r[l],
            s1_prev: tape.l4_s1_prev.right.to_array()[l],
            s2_prev: tape.l4_s2_prev.right.to_array()[l],
            e_prev: e_r[l],
            p_carrier: p_r[l],
            g_base: l4_g[l],
            k_base: l4_k[l],
            w_g: l4_wg[l],
            w_p: l4_wp[l],
            w_k: l4_wk[l],
        };
        let gr4 = eval_tpt_svf_ltv_step_adjoint(&ctx4_r, &out4_r);

        adj_x_l[l] = gl4.adj_u + gm4.adj_x_l[l] * c_u[l];
        adj_x_r[l] = gr4.adj_u + gm4.adj_x_r[l] * c_u[l];
        // Accumulate dL/de_3 from BOTH L_5 and L_4!
        adj_e_l[l] += gl4.adj_e_prev;
        adj_e_r[l] += gr4.adj_e_prev;
        adj_l4_g_base[l] = gl4.adj_g_base + gr4.adj_g_base;
        adj_l4_k_base[l] = gl4.adj_k_base + gr4.adj_k_base;
        adj_l4_w_g[l] = gl4.adj_w_g + gr4.adj_w_g;
        l += 1;
    }

    CoupledTailPullbackOut {
        adj_x_l,
        adj_x_r,
        adj_e_l,
        adj_e_r,
        adj_w_ro_l4,
        adj_w_ro_l5,
        adj_l4_g_base,
        adj_l4_k_base,
        adj_l4_w_g,
        adj_l4_c_lp,
        adj_l4_c_bp,
        adj_l4_c_u,
        adj_m4_cols: gm4.adj_cols,
        adj_m4_ms_couple: gm4.adj_ms_couple,
        adj_l5_g_base,
        adj_l5_k_base,
        adj_l5_w_g,
    }
}

/// Reverse-mode sensitivities produced by the causal 3-source M/S Strip-Highway ingress pullback.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct HighwayIngressPullbackOut {
    pub adj_u_in: [f32; 2],
    pub adj_s_core_lt: [f32; 2],
    pub adj_v_t: [f32; 2],
    pub adj_w_in_mid: [f32; 4],
    pub adj_w_in_side: [f32; 4],
    pub adj_w_hwy_mid: [f32; 4],
    pub adj_w_hwy_side: [f32; 4],
    pub adj_w_vt_mid: [f32; 4],
    pub adj_w_vt_side: [f32; 4],
}

#[inline(always)]
fn backprop_single_ms_source(
    src_lr: [f32; 2],
    w_mid: GpuVec4,
    w_side: GpuVec4,
    adj_x_l: [f32; 4],
    adj_x_r: [f32; 4],
) -> ([f32; 2], [f32; 4], [f32; 4]) {
    let sl = canonicalize_zero_f32_bits(src_lr[0]);
    let sr = canonicalize_zero_f32_bits(src_lr[1]);
    let s_mid = 0.5 * (sl + sr);
    let s_side = 0.5 * (sl - sr);
    let wm = w_mid.to_array();
    let ws = w_side.to_array();
    let mut adj_wm = [0.0_f32; 4];
    let mut adj_ws = [0.0_f32; 4];
    let mut adj_smid = 0.0_f32;
    let mut adj_sside = 0.0_f32;
    let mut l = 0_usize;
    while l < 4 {
        let sum_lr = adj_x_l[l] + adj_x_r[l];
        let diff_lr = adj_x_l[l] - adj_x_r[l];
        adj_wm[l] = sum_lr * s_mid;
        adj_ws[l] = diff_lr * s_side;
        adj_smid += sum_lr * wm[l];
        adj_sside += diff_lr * ws[l];
        l += 1;
    }
    let adj_src = [0.5 * (adj_smid + adj_sside), 0.5 * (adj_smid - adj_sside)];
    (adj_src, adj_wm, adj_ws)
}

/// Evaluates reverse-mode pullback through causal 3-source M/S Strip-Highway ingress
/// `(u_in, s_core_<t, v_T)` and all 6 Mid/Side weight vectors (`ref[arch.topology.io-router]`).
#[inline]
#[must_use]
pub(super) fn backprop_highway_ms_ingress(
    hwy: StripHighwayInStereo,
    weights: &StripHighwayWeights<GpuVec4>,
    adj_x_l: [f32; 4],
    adj_x_r: [f32; 4],
) -> HighwayIngressPullbackOut {
    let (adj_u_in, adj_w_in_mid, adj_w_in_side) = backprop_single_ms_source(
        hwy.u_in,
        weights.w_in_mid,
        weights.w_in_side,
        adj_x_l,
        adj_x_r,
    );
    let (adj_s_core_lt, adj_w_hwy_mid, adj_w_hwy_side) = backprop_single_ms_source(
        hwy.s_core_lt,
        weights.w_hwy_mid,
        weights.w_hwy_side,
        adj_x_l,
        adj_x_r,
    );
    let (adj_v_t, adj_w_vt_mid, adj_w_vt_side) = backprop_single_ms_source(
        hwy.v_t,
        weights.w_vt_mid,
        weights.w_vt_side,
        adj_x_l,
        adj_x_r,
    );

    HighwayIngressPullbackOut {
        adj_u_in,
        adj_s_core_lt,
        adj_v_t,
        adj_w_in_mid,
        adj_w_in_side,
        adj_w_hwy_mid,
        adj_w_hwy_side,
        adj_w_vt_mid,
        adj_w_vt_side,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_highway_ms_ingress_pullback_exact() {
        let w = StripHighwayWeights {
            w_in_mid: GpuVec4::from_array([0.8, -0.4, 0.5, 0.2]),
            w_in_side: GpuVec4::from_array([0.6, 0.3, -0.7, 0.1]),
            w_hwy_mid: GpuVec4::from_array([-0.5, 0.3, 0.2, -0.4]),
            w_hwy_side: GpuVec4::from_array([0.4, -0.6, 0.1, 0.3]),
            w_vt_mid: GpuVec4::from_array([0.25, -0.35, 0.45, -0.15]),
            w_vt_side: GpuVec4::from_array([-0.2, 0.5, -0.3, 0.4]),
        };
        let pb = backprop_highway_ms_ingress(
            StripHighwayInStereo {
                u_in: [1.0, -0.5],
                s_core_lt: [-0.4, 0.8],
                v_t: [0.3, 0.1],
            },
            &w,
            [0.5, -0.25, 0.75, 0.1],
            [-0.25, 0.5, 0.25, -0.3],
        );
        assert!(
            pb.adj_u_in[0].is_finite()
                && pb.adj_s_core_lt[0].is_finite()
                && pb.adj_v_t[0].is_finite()
        );
        assert!((pb.adj_w_in_mid[0] - (0.5 - 0.25) * 0.25).abs() < 1.0e-7);
        assert!((pb.adj_w_hwy_mid[0] - (0.5 - 0.25) * 0.2).abs() < 1.0e-7);
        assert!((pb.adj_w_vt_side[0] - (0.5 + 0.25) * 0.1).abs() < 1.0e-7);
    }
}
