//! Double-precision (`f64`) homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]`
//! Strip-Highway forward step and exact reverse-mode BPTT adjoint (`28` features per strip:
//! `8` binomial-aligned `L_2 [LP, BP]` + `8` `L_4 [LP, BP]` + `12` `L_5 [LP, BP, HP]`, causal
//! 3-source `(u_in, s_core_<t, v_T)` M/S ingress, `StereoVec8` + `1 -> 1` 4-lane mono fast path;
//! `ADR-0030`, `ref[dsp.op-n.core.interblock-tiles]`, `ref[dsp.op-m.kautz.coupled-form]`,
//! `ref[arch.operators.differentiability]`).

mod adjoint;
pub(in crate::solver::eval) mod cell_math;
mod forward;
mod prepared;
pub mod simd_f64x4;

pub use adjoint::step_strip_reverse_f64;
#[cfg(test)]
pub(crate) use adjoint::step_strip_reverse_with_s3_adj_f64;
pub(crate) use adjoint::{
    StripRevTapCtx, step_strip_reverse_from_tap_adjs_f64,
    step_strip_reverse_prepared_with_s3_adj_f64,
};
pub(in crate::solver::eval) use adjoint::{backprop_ltv_lane, backprop_mix_m_f64};
pub(in crate::solver::eval) use forward::step_mix_m_f64;
pub use forward::step_strip_forward_f64;
pub(crate) use forward::step_strip_forward_prepared_f64;
#[cfg(test)]
pub(crate) use forward::step_strip_forward_with_mode_f64;
pub(crate) use prepared::{PreparedStripF64, StripFwdTapSink, StripReadoutTapsF64};
pub use simd_f64x4::SimdF64x4;

use dnam_kernels::{
    MAX_LTV_TPT_G, MAX_PARALRU_R_F32, MIN_TPT_G, SHAPE_S_DEMAG_TAU_SEC, SONA_V5_CELLS_PER_STRIP,
    SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET,
    SONA_V5_STAGES_L, SONA_V5_STAGES_M,
};
use dnam_vm::bin::STRIP_POST_S3_MODAL_BIQUADS;

use crate::solver::model::{
    SonaV5StripF64, StripDStageF64, StripLStageF64, StripMStageF64, StripSStageF64,
};
use cell_math::{VcaDerivsF64, eval_vca_f64};

#[inline]
pub(super) fn eval_vca_for_front_d0_f64(
    e: f64,
    theta_lin: f64,
    c_knee: f64,
    l_scale: f64,
    slope: f64,
    b_makeup: f64,
) -> VcaDerivsF64 {
    eval_vca_f64(e, theta_lin, c_knee, l_scale, slope, b_makeup)
}

/// Three-source core-rate Strip-Highway stereo input `(u_in, s_core_<t, v_T)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StripHighwayInF64 {
    /// Core-rate primary input `u_in` (`[L, R]`).
    pub u_in: [f64; 2],
    /// Cumulative lower-tier core-rate highway sum `s_core_<t` (`[0, 0]` for `Strip 0`).
    pub s_core_lt: [f64; 2],
    /// Tier-causal upsampled temporal return `v_T^(<= t(s))` (`[0, 0]` when inactive).
    pub v_t: [f64; 2],
}

impl StripHighwayInF64 {
    /// Convenience constructor with only `u_in` active (`s_core_lt = 0`, `v_t = 0`).
    #[inline]
    #[must_use]
    pub const fn from_u_in(u_in: [f64; 2]) -> Self {
        Self {
            u_in,
            s_core_lt: [0.0; 2],
            v_t: [0.0; 2],
        }
    }
}

/// Reverse-mode input adjoints returned by [`step_strip_reverse_f64`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StripRevStepOutF64 {
    /// Adjoint wrt `hwy.u_in` (`[L, R]`).
    pub adj_u_in: [f64; 2],
    /// Adjoint wrt `hwy.s_core_lt` (`[L, R]`).
    pub adj_s_core_lt: [f64; 2],
    /// Adjoint wrt `hwy.v_t` (`[L, R]`).
    pub adj_v_t: [f64; 2],
    /// Adjoint wrt `p_car` (`[ch][lane]`).
    pub adj_p_car: [[f64; 4]; 2],
}

/// Recursive state of one homogeneous `SONA v5.0` strip across chunk boundaries (`f64`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StripStateF64 {
    /// `L_0..L_5` integrator `s1` state `[stage][ch][lane]`.
    pub l_s1: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    /// `L_0..L_5` integrator `s2` state `[stage][ch][lane]`.
    pub l_s2: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    /// `D_0..D_3` 1-pole envelope state `[cell][ch][lane]`.
    pub d_env: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous ADAA endpoint `r_eff_prev` `[cell][ch][lane]`.
    pub s_r_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous linear input `d_prev` `[cell][ch][lane]`.
    pub s_d_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous demagnetized `Play-ADAA1` magnetic play state `p_prev` `[cell][ch][lane]`.
    pub s_play_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// Pre-contracted `L_2` readout history `[l2[m-1], l2[m-2]]` for binomial `[1, 2, 1] / 4` alignment.
    pub l2_ro_delay: [[f64; 2]; 2],
}

/// Cold `Master 4x` per-strip `Box2`, binomial `d_prev2`, and extended `L_2` delay history.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct StripMasterBox2F64 {
    /// Previous `nonlin` value for `Box2` averaging `[cell][ch][lane]`.
    pub nonlin_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// Two-step-delayed `d_prev2` for Master 4x binomial `[1, 2, 1] / 4` `d_aligned` `[cell][ch][lane]`.
    pub d_prev2: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// Extended `L_2` readout history `[l2[m-3], l2[m-4]]` for binomial `[1, 4, 6, 4, 1] / 16` alignment.
    pub l2_ro_delay_ext: [[f64; 2]; 2],
}

/// Exact parameter gradients matching every trainable field of [`SonaV5StripF64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonaV5StripGradsF64 {
    /// Gradients for `w_in_mid[4]`.
    pub w_in_mid: [f64; 4],
    /// Gradients for `w_in_side[4]`.
    pub w_in_side: [f64; 4],
    /// Gradients for `w_hwy_mid[4]`.
    pub w_hwy_mid: [f64; 4],
    /// Gradients for `w_hwy_side[4]`.
    pub w_hwy_side: [f64; 4],
    /// Gradients for `w_vt_mid[4]`.
    pub w_vt_mid: [f64; 4],
    /// Gradients for `w_vt_side[4]`.
    pub w_vt_side: [f64; 4],
    /// Gradients for `stages_l[6]` (`L_0..L_5`).
    pub stages_l: [StripLStageF64; SONA_V5_STAGES_L],
    /// Gradients for `stages_m[5]` (`M_0..M_4`).
    pub stages_m: [StripMStageF64; SONA_V5_STAGES_M],
    /// Gradients for `stages_d[4]` (`D_0..D_3`).
    pub stages_d: [StripDStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Gradients for `stages_s[4]` (`S_0..S_3`).
    pub stages_s: [StripSStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Gradients for `w_ro_lr[2][28]`.
    pub w_ro_lr: [[f64; SONA_V5_FEATURES_PER_STRIP]; 2],
    /// Gradient for `g_strip`.
    pub g_strip: f64,
}

impl Default for SonaV5StripGradsF64 {
    fn default() -> Self {
        Self::zero()
    }
}

impl SonaV5StripGradsF64 {
    /// All-zero strip gradients.
    #[must_use]
    pub const fn zero() -> Self {
        let zero_l = StripLStageF64 {
            log2_fc_hz: [0.0; 4],
            k: [0.0; 4],
            env_w_g: [0.0; 4],
            p_w_g: [0.0; 4],
            env_w_k: [0.0; 4],
            c_lp: [0.0; 4],
            c_bp: [0.0; 4],
            c_u: [0.0; 4],
        };
        let zero_m = StripMStageF64 {
            cols: [[0.0; 4]; 4],
            ms_couple: 0.0,
        };
        let zero_d = StripDStageF64 {
            tau_atk_inv_hz: [0.0; 4],
            tau_rel_inv_hz: [0.0; 4],
            beta_signed: [0.0; 4],
            beta_rect: [0.0; 4],
            stereo_link: [0.0; 4],
            vca_theta_lin: [0.0; 4],
            vca_c_knee: [0.0; 4],
            vca_l_scale: [0.0; 4],
            vca_slope: [0.0; 4],
            vca_b_makeup: [0.0; 4],
            w_p: [0.0; 4],
            b_dyn: [0.0; 4],
        };
        let zero_s = StripSStageF64 {
            drive: [0.0; 4],
            g_even: [0.0; 4],
            wf_mix: [0.0; 4],
            lin_mix: [0.0; 4],
            hyst_rho: [0.0; 4],
            hyst_eta: [0.0; 4],
            rect_sign_mask: 0,
        };
        Self {
            w_in_mid: [0.0; 4],
            w_in_side: [0.0; 4],
            w_hwy_mid: [0.0; 4],
            w_hwy_side: [0.0; 4],
            w_vt_mid: [0.0; 4],
            w_vt_side: [0.0; 4],
            stages_l: [zero_l; SONA_V5_STAGES_L],
            stages_m: [zero_m; SONA_V5_STAGES_M],
            stages_d: [zero_d; SONA_V5_CELLS_PER_STRIP],
            stages_s: [zero_s; SONA_V5_CELLS_PER_STRIP],
            w_ro_lr: [[0.0; SONA_V5_FEATURES_PER_STRIP]; 2],
            g_strip: 0.0,
        }
    }

    /// Accumulates `rhs` into `self` in canonical field order.
    pub fn add_assign(&mut self, rhs: &Self) {
        for l in 0..4 {
            self.w_in_mid[l] += rhs.w_in_mid[l];
            self.w_in_side[l] += rhs.w_in_side[l];
            self.w_hwy_mid[l] += rhs.w_hwy_mid[l];
            self.w_hwy_side[l] += rhs.w_hwy_side[l];
            self.w_vt_mid[l] += rhs.w_vt_mid[l];
            self.w_vt_side[l] += rhs.w_vt_side[l];
        }
        for s in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                self.stages_l[s].log2_fc_hz[l] += rhs.stages_l[s].log2_fc_hz[l];
                self.stages_l[s].k[l] += rhs.stages_l[s].k[l];
                self.stages_l[s].env_w_g[l] += rhs.stages_l[s].env_w_g[l];
                self.stages_l[s].p_w_g[l] += rhs.stages_l[s].p_w_g[l];
                self.stages_l[s].env_w_k[l] += rhs.stages_l[s].env_w_k[l];
                self.stages_l[s].c_lp[l] += rhs.stages_l[s].c_lp[l];
                self.stages_l[s].c_bp[l] += rhs.stages_l[s].c_bp[l];
                self.stages_l[s].c_u[l] += rhs.stages_l[s].c_u[l];
            }
        }
        for m in 0..SONA_V5_STAGES_M {
            for col in 0..4 {
                for row in 0..4 {
                    self.stages_m[m].cols[col][row] += rhs.stages_m[m].cols[col][row];
                }
            }
            self.stages_m[m].ms_couple += rhs.stages_m[m].ms_couple;
        }
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                self.stages_d[c].tau_atk_inv_hz[l] += rhs.stages_d[c].tau_atk_inv_hz[l];
                self.stages_d[c].tau_rel_inv_hz[l] += rhs.stages_d[c].tau_rel_inv_hz[l];
                self.stages_d[c].beta_signed[l] += rhs.stages_d[c].beta_signed[l];
                self.stages_d[c].beta_rect[l] += rhs.stages_d[c].beta_rect[l];
                self.stages_d[c].stereo_link[l] += rhs.stages_d[c].stereo_link[l];
                self.stages_d[c].vca_theta_lin[l] += rhs.stages_d[c].vca_theta_lin[l];
                self.stages_d[c].vca_c_knee[l] += rhs.stages_d[c].vca_c_knee[l];
                self.stages_d[c].vca_l_scale[l] += rhs.stages_d[c].vca_l_scale[l];
                self.stages_d[c].vca_slope[l] += rhs.stages_d[c].vca_slope[l];
                self.stages_d[c].vca_b_makeup[l] += rhs.stages_d[c].vca_b_makeup[l];
                self.stages_d[c].w_p[l] += rhs.stages_d[c].w_p[l];
                self.stages_d[c].b_dyn[l] += rhs.stages_d[c].b_dyn[l];
                self.stages_s[c].drive[l] += rhs.stages_s[c].drive[l];
                self.stages_s[c].g_even[l] += rhs.stages_s[c].g_even[l];
                self.stages_s[c].wf_mix[l] += rhs.stages_s[c].wf_mix[l];
                self.stages_s[c].lin_mix[l] += rhs.stages_s[c].lin_mix[l];
                self.stages_s[c].hyst_rho[l] += rhs.stages_s[c].hyst_rho[l];
                self.stages_s[c].hyst_eta[l] += rhs.stages_s[c].hyst_eta[l];
            }
        }
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                self.w_ro_lr[ch][f] += rhs.w_ro_lr[ch][f];
            }
        }
        self.g_strip += rhs.g_strip;
    }
}

/// Per-subsample forward activation tape for one strip (consumed by exact reverse BPTT).
#[derive(Clone, Copy, Debug)]
pub struct StripStepTapeF64 {
    pub(in crate::solver::eval) hwy_in: StripHighwayInF64,
    pub(in crate::solver::eval) p_car: [[f64; 4]; 2],
    pub(in crate::solver::eval) l_in: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(in crate::solver::eval) l_s1_prev: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(in crate::solver::eval) l_s2_prev: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(in crate::solver::eval) l_e_prev: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(in crate::solver::eval) l_lp: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(in crate::solver::eval) l_bp: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(in crate::solver::eval) l5_hp: [[f64; 4]; 2],
    pub(in crate::solver::eval) y_l: [[[f64; 4]; 2]; SONA_V5_STAGES_M],
    pub(in crate::solver::eval) y_m: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) d_e_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) d_e_cur: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) d_out: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) s_r_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) s_d_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) s_play_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) s_play_cur: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(in crate::solver::eval) l2_ro_delayed: [f64; 2],
    pub(in crate::solver::eval) l4_ro: [f64; 2],
    pub(in crate::solver::eval) l5_ro: [f64; 2],
}

impl Default for StripStepTapeF64 {
    fn default() -> Self {
        Self {
            hwy_in: StripHighwayInF64::default(),
            p_car: [[0.0; 4]; 2],
            l_in: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_s1_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_s2_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_e_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_lp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_bp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l5_hp: [[0.0; 4]; 2],
            y_l: [[[0.0; 4]; 2]; SONA_V5_STAGES_M],
            y_m: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            d_e_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            d_e_cur: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            d_out: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_r_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_d_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_play_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_play_cur: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            l2_ro_delayed: [0.0; 2],
            l4_ro: [0.0; 2],
            l5_ro: [0.0; 2],
        }
    }
}

impl StripStepTapeF64 {
    /// Returns the exact 4-lane stereo core-rate `S_3` output (`l_in[4][ch][lane]`).
    #[inline]
    #[must_use]
    pub(crate) const fn s3_output_lr(&self) -> [[f64; 4]; 2] {
        self.l_in[4]
    }

    /// Extracts the `8`-D `L_2 [LP, BP]`, `8`-D `L_4 [LP, BP]`, and `12`-D `L_5 [LP, BP, HP]`
    /// readout taps per stereo channel, with `post_s3_b_modal` applied to `L_4` and `L_5` taps so
    /// basis inner products match `dnam-vm` `W_ro_eff` identically.
    #[cfg(test)]
    #[inline]
    pub(crate) fn readout_28_taps_with_modal_gauge(
        &self,
        b_modal: &[f64; STRIP_POST_S3_MODAL_BIQUADS],
    ) -> ([[f64; 8]; 2], [[f64; 20]; 2]) {
        let mut l2 = [[0.0_f64; 8]; 2];
        let mut post = [[0.0_f64; 20]; 2];
        for ch in 0..2 {
            for l in 0..4 {
                l2[ch][l] = self.l_lp[2][ch][l];
                l2[ch][4 + l] = self.l_bp[2][ch][l];
                let bm4 = b_modal[l];
                let bm5 = b_modal[4 + l];
                post[ch][l] = self.l_lp[4][ch][l] * bm4;
                post[ch][4 + l] = self.l_bp[4][ch][l] * bm4;
                post[ch][8 + l] = self.l_lp[5][ch][l] * bm5;
                post[ch][12 + l] = self.l_bp[5][ch][l] * bm5;
                post[ch][16 + l] = self.l5_hp[ch][l] * bm5;
            }
        }
        (l2, post)
    }
}

/// Output of one strip subsample forward step.
#[derive(Clone, Copy, Debug)]
pub struct StripFwdStepOutF64 {
    /// Pre-downsample contracted stereo output `[L, R]` (`g_strip * ((l2_delayed + l4_ro) + l5_ro)`).
    pub out_lr: [f64; 2],
}

#[inline(always)]
pub(super) fn post_s3_modal_scale_f64(
    b_modal: &[f64; STRIP_POST_S3_MODAL_BIQUADS],
    feat: usize,
) -> f64 {
    if feat < SONA_V5_L4_READOUT_OFFSET {
        1.0
    } else if feat < SONA_V5_L5_READOUT_OFFSET {
        b_modal[(feat - SONA_V5_L4_READOUT_OFFSET) & 3]
    } else {
        b_modal[4 + ((feat - SONA_V5_L5_READOUT_OFFSET) & 3)]
    }
}

#[inline]
pub(in crate::solver::eval) fn effective_w_ro_and_scale(
    strip: &SonaV5StripF64,
    ch: usize,
    feat: usize,
) -> (f64, f64) {
    let base = strip.w_ro_lr[ch][feat];
    let scale = post_s3_modal_scale_f64(&strip.post_s3_b_modal, feat);
    if scale == 1.0 {
        (base, 1.0)
    } else {
        let raw = base * scale;
        let eff = raw.clamp(-64.0, 64.0);
        let d_eff = if raw > -64.0 && raw < 64.0 {
            scale
        } else {
            0.0
        };
        (eff, d_eff)
    }
}

#[inline]
pub(in crate::solver::eval) fn prewarp_g_and_dlog2(
    log2_fc_hz: f64,
    f_s_core_hz: f64,
) -> (f64, f64) {
    let max_fc = (0.48 * f_s_core_hz).max(10.0);
    let raw_fc = 2.0_f64.powf(log2_fc_hz);
    let fc_open = raw_fc > 10.0 && raw_fc < max_fc;
    let fc = raw_fc.clamp(10.0, max_fc);
    let theta = core::f64::consts::PI * fc / f_s_core_hz;
    let g_raw = theta.tan();
    let min_g = f64::from(MIN_TPT_G);
    let max_g = f64::from(MAX_LTV_TPT_G);
    let g = g_raw.clamp(min_g, max_g);
    let dg = if fc_open && g_raw > min_g && g_raw < max_g {
        (1.0 + g * g) * theta * core::f64::consts::LN_2
    } else {
        0.0
    };
    (g, dg)
}

/// Continuous-time hydrated asymmetric `ParaLRU` poles and exact derivatives wrt
/// `(tau_atk_inv_hz, tau_rel_inv_hz)` matching `dnam-vm` `hydrate_d_asym_poles`.
#[derive(Clone, Copy, Debug)]
pub(in crate::solver::eval) struct DAsymPolesF64 {
    pub alpha: f64,
    pub delta_alpha: f64,
    pub d_alpha_dtatk: f64,
    pub d_alpha_dtrel: f64,
    pub d_delta_dtatk: f64,
    pub d_delta_dtrel: f64,
}

#[inline]
fn pole_and_drate_f64(rate: f64, f_s_core_hz: f64) -> (f64, f64) {
    let r_c = rate.clamp(0.0, 1.0e6);
    if r_c <= 0.0 {
        return (0.0, 0.0);
    }
    let raw = (-r_c / f_s_core_hz).exp();
    let max_r = f64::from(MAX_PARALRU_R_F32);
    let alpha = raw.clamp(0.0, max_r);
    let d_alpha = if raw > 0.0 && raw < max_r && rate > 0.0 && rate < 1.0e6 {
        -alpha / f_s_core_hz
    } else {
        0.0
    };
    (alpha, d_alpha)
}

#[inline]
pub(in crate::solver::eval) fn hydrate_d_asym_poles_and_derivs(
    tau_atk: f64,
    tau_rel: f64,
    f_s_core_hz: f64,
) -> DAsymPolesF64 {
    if tau_atk > 0.0 && tau_rel > 0.0 {
        let (a_rel, da_rel) = pole_and_drate_f64(tau_rel, f_s_core_hz);
        let (a_atk, da_atk) = pole_and_drate_f64(tau_atk, f_s_core_hz);
        if a_rel > a_atk {
            DAsymPolesF64 {
                alpha: a_rel,
                delta_alpha: a_rel - a_atk,
                d_alpha_dtatk: 0.0,
                d_alpha_dtrel: da_rel,
                d_delta_dtatk: -da_atk,
                d_delta_dtrel: da_rel,
            }
        } else {
            DAsymPolesF64 {
                alpha: a_rel,
                delta_alpha: 0.0,
                d_alpha_dtatk: 0.0,
                d_alpha_dtrel: da_rel,
                d_delta_dtatk: 0.0,
                d_delta_dtrel: 0.0,
            }
        }
    } else if tau_rel > 0.0 {
        let (a_rel, da_rel) = pole_and_drate_f64(tau_rel, f_s_core_hz);
        DAsymPolesF64 {
            alpha: a_rel,
            delta_alpha: 0.0,
            d_alpha_dtatk: 0.0,
            d_alpha_dtrel: da_rel,
            d_delta_dtatk: 0.0,
            d_delta_dtrel: 0.0,
        }
    } else if tau_atk > 0.0 {
        let (a_atk, da_atk) = pole_and_drate_f64(tau_atk, f_s_core_hz);
        DAsymPolesF64 {
            alpha: a_atk,
            delta_alpha: 0.0,
            d_alpha_dtatk: da_atk,
            d_alpha_dtrel: 0.0,
            d_delta_dtatk: 0.0,
            d_delta_dtrel: 0.0,
        }
    } else {
        DAsymPolesF64 {
            alpha: 0.0,
            delta_alpha: 0.0,
            d_alpha_dtatk: 0.0,
            d_alpha_dtrel: 0.0,
            d_delta_dtatk: 0.0,
            d_delta_dtrel: 0.0,
        }
    }
}

#[inline]
pub(in crate::solver::eval) fn demag_alpha_f64(f_s_core_hz: f64) -> f64 {
    let raw = (-1.0 / (f64::from(SHAPE_S_DEMAG_TAU_SEC) * f_s_core_hz)).exp();
    raw.clamp(0.0, f64::from(MAX_PARALRU_R_F32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_bptt_isolated_central_fd_all_atoms_and_highway_sources() {
        let mut s = SonaV5StripF64::identity();
        s.w_in_mid = [0.45, -0.30, 0.22, 0.35];
        s.w_in_side = [0.15, 0.25, -0.20, 0.12];
        s.w_hwy_mid = [0.28, -0.18, 0.31, -0.14];
        s.w_hwy_side = [-0.11, 0.19, -0.09, 0.16];
        s.w_vt_mid = [0.17, 0.12, -0.21, 0.09];
        s.w_vt_side = [0.08, -0.14, 0.11, -0.07];
        s.post_s3_b_modal = [1.1, 0.9, 1.2, 0.85, 0.95, 1.15, 0.8, 1.05];
        for i in 0..SONA_V5_STAGES_L {
            s.stages_l[i].log2_fc_hz = [9.0, 9.8, 10.8, 12.1];
            s.stages_l[i].k = [0.55, 0.80, 1.15, 0.65];
            s.stages_l[i].env_w_g = [0.35, -0.25, 0.20, -0.15];
            s.stages_l[i].p_w_g = [0.22, -0.18, 0.14, 0.25];
            s.stages_l[i].env_w_k = [0.40, 0.25, 0.30, 0.15];
            s.stages_l[i].c_lp = [0.55, 0.45, 0.35, 0.50];
            s.stages_l[i].c_bp = [0.25, -0.20, 0.30, -0.15];
            s.stages_l[i].c_u = [0.20, 0.30, 0.15, 0.25];
        }
        for m in 0..SONA_V5_STAGES_M {
            s.stages_m[m].cols = [
                [0.75, 0.08, -0.05, 0.04],
                [-0.06, 0.72, 0.09, -0.04],
                [0.05, -0.07, 0.74, 0.06],
                [-0.04, 0.05, -0.08, 0.78],
            ];
            s.stages_m[m].ms_couple = 0.25;
        }
        for c in 0..4 {
            s.stages_d[c].tau_atk_inv_hz = [18_000.0, 15_000.0, 20_000.0, 24_000.0];
            s.stages_d[c].tau_rel_inv_hz = [6_000.0, 5_000.0, 7_000.0, 8_000.0];
            s.stages_d[c].beta_signed = [0.25, -0.20, 0.15, -0.10];
            s.stages_d[c].beta_rect = [0.65, 0.50, 0.75, 0.40];
            s.stages_d[c].stereo_link = [0.35, 0.50, 0.25, 0.60];
            s.stages_d[c].vca_theta_lin = [0.0; 4];
            s.stages_d[c].vca_c_knee = [0.15, 0.20, 0.12, 0.25];
            s.stages_d[c].vca_l_scale = [-3.5, -3.5, -3.5, -3.5];
            s.stages_d[c].vca_slope = [-0.55, -0.40, 0.30, -0.65];
            s.stages_d[c].vca_b_makeup = [0.10, -0.08, 0.15, 0.05];
            s.stages_d[c].w_p = [0.30, -0.25, 0.20, -0.15];
            s.stages_d[c].b_dyn = [0.06, -0.04, 0.05, -0.03];
            s.stages_s[c].drive = [1.8, 2.4, 1.2, 1.6];
            s.stages_s[c].g_even = [0.18, -0.14, 0.22, -0.12];
            s.stages_s[c].wf_mix = [0.35, 0.25, 0.45, 0.15];
            s.stages_s[c].lin_mix = [0.20, 0.30, 0.15, 0.25];
            s.stages_s[c].hyst_rho = [0.18, 0.22, 0.15, 0.0];
            s.stages_s[c].hyst_eta = [0.42, 0.35, 0.48, 0.0];
        }
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            s.w_ro_lr[0][f] = 0.25 * ((f as f64) * 0.37 + 1.0).sin();
            s.w_ro_lr[1][f] = 0.25 * ((f as f64) * 0.53 - 1.0).cos();
        }
        let n = 64_usize;
        let hwy: Vec<StripHighwayInF64> = (0..n)
            .map(|t| StripHighwayInF64 {
                u_in: [
                    0.5 * ((t as f64) * 0.17).sin(),
                    0.45 * ((t as f64) * 0.23).cos(),
                ],
                s_core_lt: [
                    0.3 * ((t as f64) * 0.29 + 0.4).cos(),
                    -0.25 * ((t as f64) * 0.31 + 0.1).sin(),
                ],
                v_t: [
                    0.2 * ((t as f64) * 0.13 - 0.3).sin(),
                    0.18 * ((t as f64) * 0.19 + 0.2).cos(),
                ],
            })
            .collect();
        let p: Vec<[[f64; 4]; 2]> = (0..n)
            .map(|t| {
                core::array::from_fn(|ch| {
                    core::array::from_fn(|l| 0.3 * ((t as f64) * 0.13 + (ch * 4 + l) as f64).sin())
                })
            })
            .collect();
        let w: Vec<[f64; 2]> = (0..n)
            .map(|t| [((t as f64) * 0.19).cos(), -0.9 * ((t as f64) * 0.11).sin()])
            .collect();
        let fs = 96_000.0;
        let g_st = 0.9;

        let eval = |st: &SonaV5StripF64, hwy_seq: &[StripHighwayInF64]| -> f64 {
            let mut state = StripStateF64::default();
            let mut acc = 0.0;
            for t in 0..n {
                let o =
                    step_strip_forward_f64(st, g_st, hwy_seq[t], p[t], fs, false, &mut state, None);
                acc += o.out_lr[0] * w[t][0] + o.out_lr[1] * w[t][1];
            }
            acc
        };

        let mut state = StripStateF64::default();
        let mut tapes = vec![StripStepTapeF64::default(); n];
        for t in 0..n {
            let _ = step_strip_forward_f64(
                &s,
                g_st,
                hwy[t],
                p[t],
                fs,
                false,
                &mut state,
                Some(&mut tapes[t]),
            );
        }
        let mut adj_st = StripStateF64::default();
        let mut grads = SonaV5StripGradsF64::zero();
        let mut rev_in = vec![StripRevStepOutF64::default(); n];
        for t in (0..n).rev() {
            rev_in[t] = step_strip_reverse_f64(
                &s,
                g_st,
                &tapes[t],
                w[t],
                fs,
                false,
                &mut adj_st,
                &mut grads,
            );
        }

        let eps = 2.5e-5;
        let eps_tau = 1.0e-1;
        type MutFn = fn(&mut SonaV5StripF64, f64);
        let probes: [(&str, f64, f64, MutFn); 19] = [
            ("w_hwy_mid[1]", grads.w_hwy_mid[1], eps, |x, d| {
                x.w_hwy_mid[1] += d
            }),
            ("w_hwy_side[2]", grads.w_hwy_side[2], eps, |x, d| {
                x.w_hwy_side[2] += d
            }),
            ("w_vt_mid[0]", grads.w_vt_mid[0], eps, |x, d| {
                x.w_vt_mid[0] += d
            }),
            ("w_vt_side[3]", grads.w_vt_side[3], eps, |x, d| {
                x.w_vt_side[3] += d
            }),
            (
                "L1.env_w_g[0]",
                grads.stages_l[1].env_w_g[0],
                eps,
                |x, d| x.stages_l[1].env_w_g[0] += d,
            ),
            (
                "L4.log2_fc[1]",
                grads.stages_l[4].log2_fc_hz[1],
                eps,
                |x, d| x.stages_l[4].log2_fc_hz[1] += d,
            ),
            ("L4.c_bp[2]", grads.stages_l[4].c_bp[2], eps, |x, d| {
                x.stages_l[4].c_bp[2] += d
            }),
            (
                "M4.cols[1][2]",
                grads.stages_m[4].cols[1][2],
                eps,
                |x, d| x.stages_m[4].cols[1][2] += d,
            ),
            ("M4.ms_couple", grads.stages_m[4].ms_couple, eps, |x, d| {
                x.stages_m[4].ms_couple += d
            }),
            (
                "L5.log2_fc[0]",
                grads.stages_l[5].log2_fc_hz[0],
                eps,
                |x, d| x.stages_l[5].log2_fc_hz[0] += d,
            ),
            (
                "L5.env_w_g[2]",
                grads.stages_l[5].env_w_g[2],
                eps,
                |x, d| x.stages_l[5].env_w_g[2] += d,
            ),
            (
                "D0.tau_atk[0]",
                grads.stages_d[0].tau_atk_inv_hz[0],
                eps_tau,
                |x, d| x.stages_d[0].tau_atk_inv_hz[0] += d,
            ),
            (
                "D0.tau_rel[0]",
                grads.stages_d[0].tau_rel_inv_hz[0],
                eps_tau,
                |x, d| x.stages_d[0].tau_rel_inv_hz[0] += d,
            ),
            (
                "D3.beta_rect[2]",
                grads.stages_d[3].beta_rect[2],
                eps,
                |x, d| x.stages_d[3].beta_rect[2] += d,
            ),
            ("S0.drive[0]", grads.stages_s[0].drive[0], eps, |x, d| {
                x.stages_s[0].drive[0] += d
            }),
            (
                "S0.hyst_rho[0]",
                grads.stages_s[0].hyst_rho[0],
                eps,
                |x, d| x.stages_s[0].hyst_rho[0] += d,
            ),
            (
                "S0.hyst_eta[0]",
                grads.stages_s[0].hyst_eta[0],
                eps,
                |x, d| x.stages_s[0].hyst_eta[0] += d,
            ),
            ("w_ro_lr[0][10]", grads.w_ro_lr[0][10], eps, |x, d| {
                x.w_ro_lr[0][10] += d
            }),
            ("w_ro_lr[1][25]", grads.w_ro_lr[1][25], eps, |x, d| {
                x.w_ro_lr[1][25] += d
            }),
        ];
        for (name, ana, h, mutate) in probes {
            let (mut sp1, mut sm1, mut sp2, mut sm2) = (s, s, s, s);
            mutate(&mut sp1, h);
            mutate(&mut sm1, -h);
            mutate(&mut sp2, 2.0 * h);
            mutate(&mut sm2, -2.0 * h);
            let fd = (8.0 * (eval(&sp1, &hwy) - eval(&sm1, &hwy))
                - (eval(&sp2, &hwy) - eval(&sm2, &hwy)))
                / (12.0 * h);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-6);
            assert!(
                rel < 1.0e-6,
                "isolated {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
            );
        }
        // Verify input adjoints wrt s_core_lt and v_t!
        let (mut hp, mut hm) = (hwy.clone(), hwy.clone());
        hp[17].s_core_lt[0] += eps;
        hm[17].s_core_lt[0] -= eps;
        let fd_hwy = (eval(&s, &hp) - eval(&s, &hm)) / (2.0 * eps);
        assert!((rev_in[17].adj_s_core_lt[0] - fd_hwy).abs() < 1.0e-6 * fd_hwy.abs().max(1.0));

        let (mut vp, mut vm) = (hwy.clone(), hwy.clone());
        vp[23].v_t[1] += eps;
        vm[23].v_t[1] -= eps;
        let fd_vt = (eval(&s, &vp) - eval(&s, &vm)) / (2.0 * eps);
        assert!((rev_in[23].adj_v_t[1] - fd_vt).abs() < 1.0e-6 * fd_vt.abs().max(1.0));
    }
}
