//! Double-precision (`f64`) homogeneous `[L -> M -> D -> S] x 4 + L_4` strip forward step and
//! exact reverse-mode BPTT adjoint (supporting both 8-lane stereo `StereoVec8` and `1 -> 1` 4-lane
//! mono fast path, `Node 1` mid-strip `S_1` tap / `L_2` injection, and `L_2` 1-subsample
//! pre-downsample readout delay; `ADR-0030`, `ref[dsp.op-n.core.interblock-tiles]`,
//! `ref[arch.operators.differentiability]`).

mod adjoint;
mod cell_math;

pub use adjoint::step_strip_reverse_f64;

use dnam_kernels::{
    DYN_D_SAFETY_RAIL, MAX_ALG_R, MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_CARRIER,
    MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_G, MAX_LTV_TPT_K_BASE, MAX_LTV_TPT_W_K,
    MAX_MIX_M_MS_COUPLE, MAX_PARALRU_R_F32, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN, MIN_TPT_G,
    SHAPE_S_SAFETY_RAIL, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L,
};

use crate::solver::model::{
    SonaV5StripF64, StripDStageF64, StripLStageF64, StripMStageF64, StripSStageF64,
};
use cell_math::{
    eval_alg_adaa1_f64_val_and_derivs, eval_c2_wf_odd_f64_val_and_derivs, eval_ltv_coeffs_f64,
    eval_vca_f64, smooth_full_wave_f64,
};

/// Recursive state of one homogeneous `SONA v5.0` strip across chunk boundaries (`f64`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StripStateF64 {
    /// `L_0..L_4` integrator `s1` state `[stage][ch][lane]`.
    pub l_s1: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    /// `L_0..L_4` integrator `s2` state `[stage][ch][lane]`.
    pub l_s2: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    /// `D_0..D_3` 1-pole envelope state `[cell][ch][lane]`.
    pub d_env: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous ADAA endpoint `r_prev` `[cell][ch][lane]`.
    pub s_r_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    /// `S_0..S_3` previous linear input `d_prev` `[cell][ch][lane]`.
    pub s_d_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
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

/// Exact parameter gradients matching every field of [`SonaV5StripF64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SonaV5StripGradsF64 {
    /// Gradients for `w_in_mid[4]`.
    pub w_in_mid: [f64; 4],
    /// Gradients for `w_in_side[4]`.
    pub w_in_side: [f64; 4],
    /// Gradients for `stages_l[5]`.
    pub stages_l: [StripLStageF64; SONA_V5_STAGES_L],
    /// Gradients for `stages_m[4]`.
    pub stages_m: [StripMStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Gradients for `stages_d[4]`.
    pub stages_d: [StripDStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Gradients for `stages_s[4]`.
    pub stages_s: [StripSStageF64; SONA_V5_CELLS_PER_STRIP],
    /// Gradients for `w_ro_lr[2][24]`.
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
            rect_sign_mask: 0,
        };
        Self {
            w_in_mid: [0.0; 4],
            w_in_side: [0.0; 4],
            stages_l: [zero_l; SONA_V5_STAGES_L],
            stages_m: [zero_m; SONA_V5_CELLS_PER_STRIP],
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
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for col in 0..4 {
                for row in 0..4 {
                    self.stages_m[c].cols[col][row] += rhs.stages_m[c].cols[col][row];
                }
            }
            self.stages_m[c].ms_couple += rhs.stages_m[c].ms_couple;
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
    pub(super) u_lr: [f64; 2],
    pub(super) p_car: [[f64; 4]; 2],
    pub(super) l_in: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) l_s1_prev: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) l_s2_prev: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) l_e_prev: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) l_lp: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) l_bp: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) l_hp: [[[f64; 4]; 2]; SONA_V5_STAGES_L],
    pub(super) y_l: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) y_m: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_e_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_e_cur: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_out: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_r_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_d_prev: [[[f64; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
    pub(super) l2_ro_delayed: [f64; 2],
    pub(super) l4_ro: [f64; 2],
}

impl Default for StripStepTapeF64 {
    fn default() -> Self {
        Self {
            u_lr: [0.0; 2],
            p_car: [[0.0; 4]; 2],
            l_in: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_s1_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_s2_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_e_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_lp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_bp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            l_hp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
            y_l: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            y_m: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            d_e_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            d_e_cur: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            d_out: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_r_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            s_d_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
            l2_ro_delayed: [0.0; 2],
            l4_ro: [0.0; 2],
        }
    }
}

impl StripStepTapeF64 {
    /// Extracts the `12`-D `L_2` and `12`-D `L_4` readout taps `[lp(0..4), bp(0..4), hp(0..4)]`
    /// per stereo channel matching [`dot12_f64`].
    #[inline]
    pub(crate) fn l2_and_l4_taps(&self) -> ([[f64; 12]; 2], [[f64; 12]; 2]) {
        let mut l2 = [[0.0_f64; 12]; 2];
        let mut l4 = [[0.0_f64; 12]; 2];
        for ch in 0..2 {
            for l in 0..4 {
                l2[ch][l] = self.l_lp[2][ch][l];
                l2[ch][4 + l] = self.l_bp[2][ch][l];
                l2[ch][8 + l] = self.l_hp[2][ch][l];
                l4[ch][l] = self.l_lp[4][ch][l];
                l4[ch][4 + l] = self.l_bp[4][ch][l];
                l4[ch][8 + l] = self.l_hp[4][ch][l];
            }
        }
        (l2, l4)
    }
}

/// Output of one strip subsample forward step.
#[derive(Clone, Copy, Debug)]
pub struct StripFwdStepOutF64 {
    /// Pre-downsample contracted stereo output `[L, R]` (`g_strip * (l2_delayed + l4_ro)`).
    pub out_lr: [f64; 2],
    /// Mean of `S_1` lanes `[L, R]` feeding `Node 1` mid-strip bridge when active.
    pub s1_mean_lr: [f64; 2],
}

#[inline]
pub(super) fn prewarp_g_and_dlog2(log2_fc_hz: f64, f_s_core_hz: f64) -> (f64, f64) {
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

#[inline]
pub(super) fn hydrate_d_alpha_and_dtau(
    tau_atk: f64,
    tau_rel: f64,
    f_s_core_hz: f64,
) -> (f64, f64, bool) {
    let use_rel = tau_rel > 0.0;
    let rate = (if use_rel { tau_rel } else { tau_atk }).clamp(0.0, 1.0e6);
    if rate <= 0.0 {
        return (0.0, 0.0, use_rel);
    }
    let raw = (-rate / f_s_core_hz).exp();
    let max_r = f64::from(MAX_PARALRU_R_F32);
    let alpha = raw.clamp(0.0, max_r);
    let d_alpha = if raw > 0.0 && raw < max_r && rate < 1.0e6 {
        -alpha / f_s_core_hz
    } else {
        0.0
    };
    (alpha, d_alpha, use_rel)
}

#[inline]
fn dot12_f64(lp: [f64; 4], bp: [f64; 4], hp: [f64; 4], w: &[f64; 24], base: usize) -> f64 {
    let mut sum = 0.0;
    for l in 0..4 {
        sum += lp[l] * w[base + l] + bp[l] * w[base + 4 + l] + hp[l] * w[base + 8 + l];
    }
    sum
}

/// Steps one `SONA v5.0` strip forward by one core subsample in `f64`, optionally recording a
/// [`StripStepTapeF64`] for exact reverse BPTT (`mono_4lane` evaluates only Left and mirrors Right
/// with `0-ULP` parity when `u_lr[0] == u_lr[1]` and `strip.is_mono_4lane_eligible()`).
#[allow(clippy::too_many_arguments)]
pub fn step_strip_forward_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    u_lr: [f64; 2],
    p_car: [[f64; 4]; 2],
    node1_inj: [f64; 2],
    f_s_core_hz: f64,
    mono_4lane: bool,
    state: &mut StripStateF64,
    tape_out: Option<&mut StripStepTapeF64>,
) -> StripFwdStepOutF64 {
    step_strip_forward_with_mode_f64(
        strip,
        g_strip,
        u_lr,
        p_car,
        node1_inj,
        f_s_core_hz,
        mono_4lane,
        state,
        None,
        tape_out,
    )
}

/// Mode-aware strip forward step supporting both `Live 2x` (`master_box2 = None`) and `Master 4x`
/// (`master_box2 = Some(...)`, applying `Box2(nonlin)`, binomial `[1, 2, 1]/4` `d_aligned`, and
/// binomial `[1, 4, 6, 4, 1]/16` `L_2` readout matching `dnam_kernels::step_strip_v5_stereo8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_strip_forward_with_mode_f64(
    strip: &SonaV5StripF64,
    g_strip: f64,
    u_lr: [f64; 2],
    p_car: [[f64; 4]; 2],
    node1_inj: [f64; 2],
    f_s_core_hz: f64,
    mono_4lane: bool,
    state: &mut StripStateF64,
    mut master_box2: Option<&mut StripMasterBox2F64>,
    tape_out: Option<&mut StripStepTapeF64>,
) -> StripFwdStepOutF64 {
    let num_ch = if mono_4lane { 1 } else { 2 };
    let mut x = [[0.0_f64; 4]; 2];
    if mono_4lane {
        for l in 0..4 {
            x[0][l] = strip.w_in_mid[l] * u_lr[0];
        }
    } else {
        let u_mid = 0.5 * (u_lr[0] + u_lr[1]);
        let u_side = 0.5 * (u_lr[0] - u_lr[1]);
        for l in 0..4 {
            let base = strip.w_in_mid[l] * u_mid;
            let side = strip.w_in_side[l] * u_side;
            x[0][l] = base + side;
            x[1][l] = base - side;
        }
    }

    let mut tape = StripStepTapeF64 {
        u_lr,
        p_car,
        l_in: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
        l_s1_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
        l_s2_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
        l_e_prev: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
        l_lp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
        l_bp: [[[f64::default(); 4]; 2]; SONA_V5_STAGES_L],
        l_hp: [[[0.0; 4]; 2]; SONA_V5_STAGES_L],
        y_l: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        y_m: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        d_e_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        d_e_cur: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        d_out: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        s_r_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        s_d_prev: [[[0.0; 4]; 2]; SONA_V5_CELLS_PER_STRIP],
        l2_ro_delayed: [0.0; 2],
        l4_ro: [0.0; 2],
    };

    let mut e_prev = [[0.0_f64; 4]; 2];
    let mut s1_mean_lr = [0.0_f64; 2];
    let mut l2_ro_curr = [0.0_f64; 2];

    for c in 0..SONA_V5_CELLS_PER_STRIP {
        if c == 2 {
            for ch in 0..num_ch {
                for l in 0..4 {
                    x[ch][l] += node1_inj[ch];
                }
            }
        }
        tape.l_in[c] = x;
        tape.l_s1_prev[c] = state.l_s1[c];
        tape.l_s2_prev[c] = state.l_s2[c];
        tape.l_e_prev[c] = e_prev;

        let ls = &strip.stages_l[c];
        let mut yl = [[0.0_f64; 4]; 2];
        for l in 0..4 {
            let (g_base, _) = prewarp_g_and_dlog2(ls.log2_fc_hz[l], f_s_core_hz);
            let k_base = ls.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
            let w_g = if c == 0 {
                0.0
            } else {
                ls.env_w_g[l].clamp(
                    -f64::from(MAX_LTV_OCT_WEIGHT),
                    f64::from(MAX_LTV_OCT_WEIGHT),
                )
            };
            let w_p = ls.p_w_g[l].clamp(
                -f64::from(MAX_LTV_OCT_WEIGHT),
                f64::from(MAX_LTV_OCT_WEIGHT),
            );
            let w_k = if c == 0 {
                0.0
            } else {
                ls.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K))
            };
            for ch in 0..num_ch {
                let cc =
                    eval_ltv_coeffs_f64(g_base, k_base, w_g, w_p, w_k, e_prev[ch][l], p_car[ch][l]);
                let u = x[ch][l];
                let s1 = state.l_s1[c][ch][l];
                let s2 = state.l_s2[c][ch][l];
                let v3 = u - s2;
                let v1 = cc.a1 * s1 + cc.a2 * v3;
                let v2 = s2 + cc.a2 * s1 + cc.a3 * v3;
                let hp = u - cc.k * v1 - v2;
                state.l_s1[c][ch][l] = 2.0 * v1 - s1;
                state.l_s2[c][ch][l] = 2.0 * v2 - s2;
                tape.l_lp[c][ch][l] = v2;
                tape.l_bp[c][ch][l] = v1;
                tape.l_hp[c][ch][l] = hp;
                yl[ch][l] = ls.c_u[l] * u + ls.c_lp[l] * v2 + ls.c_bp[l] * v1;
            }
        }
        tape.y_l[c] = yl;
        if c == 2 {
            for ch in 0..num_ch {
                l2_ro_curr[ch] = dot12_f64(
                    tape.l_lp[2][ch],
                    tape.l_bp[2][ch],
                    tape.l_hp[2][ch],
                    &strip.w_ro_lr[ch],
                    0,
                );
            }
            if mono_4lane {
                l2_ro_curr[1] = l2_ro_curr[0];
            }
        }

        // Atom M
        let ms = &strip.stages_m[c];
        let mut ym_raw = [[0.0_f64; 4]; 2];
        for ch in 0..num_ch {
            for row in 0..4 {
                ym_raw[ch][row] = ms.cols[0][row] * yl[ch][0]
                    + ms.cols[1][row] * yl[ch][1]
                    + ms.cols[2][row] * yl[ch][2]
                    + ms.cols[3][row] * yl[ch][3];
            }
        }
        let mut ym = ym_raw;
        if !mono_4lane {
            let coup = ms.ms_couple.clamp(0.0, f64::from(MAX_MIX_M_MS_COUPLE));
            if coup > 0.0 {
                for l in 0..4 {
                    let mid = 0.5 * (ym_raw[0][l] + ym_raw[1][l]);
                    ym[0][l] = ym_raw[0][l] + coup * (mid - ym_raw[0][l]);
                    ym[1][l] = ym_raw[1][l] + coup * (mid - ym_raw[1][l]);
                }
            }
        }
        tape.y_m[c] = ym;

        // Atom D + Atom S
        let ds = &strip.stages_d[c];
        let ss = &strip.stages_s[c];
        tape.d_e_prev[c] = state.d_env[c];
        tape.s_r_prev[c] = state.s_r_prev[c];
        tape.s_d_prev[c] = state.s_d_prev[c];

        let mut e_cur = [[0.0_f64; 4]; 2];
        let mut d_out = [[0.0_f64; 4]; 2];
        let mut ys = [[0.0_f64; 4]; 2];
        let d_rail = f64::from(DYN_D_SAFETY_RAIL);
        let s_rail = f64::from(SHAPE_S_SAFETY_RAIL);
        let r_lim = f64::from(MAX_ALG_R);

        for l in 0..4 {
            let (alpha, _, _) =
                hydrate_d_alpha_and_dtau(ds.tau_atk_inv_hz[l], ds.tau_rel_inv_hz[l], f_s_core_hz);
            let beta_s =
                ds.beta_signed[l].clamp(-f64::from(MAX_DYN_D_BETA), f64::from(MAX_DYN_D_BETA));
            let beta_r = ds.beta_rect[l].clamp(0.0, f64::from(MAX_DYN_D_BETA));
            let link = ds.stereo_link[l].clamp(0.0, 1.0);
            let wp = ds.w_p[l].clamp(-f64::from(MAX_DYN_D_W_P), f64::from(MAX_DYN_D_W_P));
            let b_dyn = ds.b_dyn[l].clamp(-f64::from(MAX_DYN_D_B_DYN), f64::from(MAX_DYN_D_B_DYN));
            let drv = ss.drive[l].clamp(0.0, f64::from(MAX_SHAPE_S_DRIVE));
            let g_ev = ss.g_even[l].clamp(
                -f64::from(MAX_SHAPE_S_G_EVEN),
                f64::from(MAX_SHAPE_S_G_EVEN),
            );
            let wf_m = ss.wf_mix[l].clamp(0.0, 1.0);
            let lin_m = ss.lin_mix[l].clamp(0.0, 1.0);

            let ul_c = ym[0][l].clamp(-d_rail, d_rail);
            let ur_c = if mono_4lane {
                0.0
            } else {
                ym[1][l].clamp(-d_rail, d_rail)
            };
            let (rl, _) = smooth_full_wave_f64(ul_c);
            let r_link = if mono_4lane {
                [rl, 0.0]
            } else {
                let (rr, _) = smooth_full_wave_f64(ur_c);
                let rm = 0.5 * (rl + rr);
                [rl + link * (rm - rl), rr + link * (rm - rr)]
            };
            let u_ch = [ul_c, ur_c];

            for ch in 0..num_ch {
                let drive_e = beta_s * u_ch[ch] + beta_r * r_link[ch];
                let e_new = (alpha * state.d_env[c][ch][l] + (1.0 - alpha) * drive_e)
                    .clamp(-d_rail, d_rail);
                state.d_env[c][ch][l] = e_new;
                e_cur[ch][l] = e_new;

                let p_c =
                    p_car[ch][l].clamp(-f64::from(MAX_DYN_D_CARRIER), f64::from(MAX_DYN_D_CARRIER));
                let g_vca = eval_vca_f64(
                    e_new,
                    ds.vca_theta_lin[l],
                    ds.vca_c_knee[l],
                    ds.vca_l_scale[l],
                    ds.vca_slope[l],
                    ds.vca_b_makeup[l],
                )
                .g;
                let dv =
                    (g_vca * (1.0 + wp * p_c) * u_ch[ch] + b_dyn * e_new).clamp(-d_rail, d_rail);
                d_out[ch][l] = dv;

                let dc = dv.clamp(-s_rail, s_rail);
                let rc = (dc * drv).clamp(-r_lim, r_lim);
                let rp = state.s_r_prev[c][ch][l];
                let dp = state.s_d_prev[c][ch][l];
                let (ao, ae, _, _, _, _) = eval_alg_adaa1_f64_val_and_derivs(rp, rc);
                let odd_wf = if wf_m > 0.0 {
                    let (wo, _, _) = eval_c2_wf_odd_f64_val_and_derivs(rp, rc);
                    (1.0 - wf_m) * ao + wf_m * wo
                } else {
                    ao
                };
                let nonlin = odd_wf + g_ev * ae;
                let (nonlin_eff, d_al) = if let Some(b2) = master_box2.as_deref_mut() {
                    let prev = b2.nonlin_prev[c][ch][l];
                    let dp2 = b2.d_prev2[c][ch][l];
                    b2.nonlin_prev[c][ch][l] = nonlin;
                    b2.d_prev2[c][ch][l] = dp;
                    (0.5 * (nonlin + prev), 0.25 * ((dc + dp2) + 2.0 * dp))
                } else {
                    (nonlin, 0.5 * (dc + dp))
                };
                ys[ch][l] = (1.0 - lin_m) * nonlin_eff + lin_m * d_al;
                state.s_r_prev[c][ch][l] = rc;
                state.s_d_prev[c][ch][l] = dc;
            }
        }
        tape.d_e_cur[c] = e_cur;
        tape.d_out[c] = d_out;

        if c == 1 {
            for ch in 0..num_ch {
                s1_mean_lr[ch] = 0.25 * ((ys[ch][0] + ys[ch][1]) + (ys[ch][2] + ys[ch][3]));
            }
            if mono_4lane {
                s1_mean_lr[1] = s1_mean_lr[0];
            }
        }
        x = ys;
        e_prev = e_cur;
    }

    // Terminal L_4
    tape.l_in[4] = x;
    tape.l_s1_prev[4] = state.l_s1[4];
    tape.l_s2_prev[4] = state.l_s2[4];
    tape.l_e_prev[4] = e_prev;
    let l4 = &strip.stages_l[4];
    for l in 0..4 {
        let (g_base, _) = prewarp_g_and_dlog2(l4.log2_fc_hz[l], f_s_core_hz);
        let k_base = l4.k[l].clamp(0.01, f64::from(MAX_LTV_TPT_K_BASE));
        let w_g = l4.env_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_p = l4.p_w_g[l].clamp(
            -f64::from(MAX_LTV_OCT_WEIGHT),
            f64::from(MAX_LTV_OCT_WEIGHT),
        );
        let w_k = l4.env_w_k[l].clamp(0.0, f64::from(MAX_LTV_TPT_W_K));
        for ch in 0..num_ch {
            let cc =
                eval_ltv_coeffs_f64(g_base, k_base, w_g, w_p, w_k, e_prev[ch][l], p_car[ch][l]);
            let u = x[ch][l];
            let s1 = state.l_s1[4][ch][l];
            let s2 = state.l_s2[4][ch][l];
            let v3 = u - s2;
            let v1 = cc.a1 * s1 + cc.a2 * v3;
            let v2 = s2 + cc.a2 * s1 + cc.a3 * v3;
            let hp = u - cc.k * v1 - v2;
            state.l_s1[4][ch][l] = 2.0 * v1 - s1;
            state.l_s2[4][ch][l] = 2.0 * v2 - s2;
            tape.l_lp[4][ch][l] = v2;
            tape.l_bp[4][ch][l] = v1;
            tape.l_hp[4][ch][l] = hp;
        }
    }

    let mut l4_ro = [0.0_f64; 2];
    for ch in 0..num_ch {
        l4_ro[ch] = dot12_f64(
            tape.l_lp[4][ch],
            tape.l_bp[4][ch],
            tape.l_hp[4][ch],
            &strip.w_ro_lr[ch],
            12,
        );
    }
    if mono_4lane {
        l4_ro[1] = l4_ro[0];
    }
    tape.l4_ro = l4_ro;

    let d0 = state.l2_ro_delay[0];
    let d1 = state.l2_ro_delay[1];
    let l2_delayed = if let Some(b2) = master_box2 {
        let d2 = b2.l2_ro_delay_ext[0];
        let d3 = b2.l2_ro_delay_ext[1];
        b2.l2_ro_delay_ext[1] = d2;
        b2.l2_ro_delay_ext[0] = d1;
        [
            0.0625 * ((l2_ro_curr[0] + d3[0]) + 4.0 * (d0[0] + d2[0]) + 6.0 * d1[0]),
            0.0625 * ((l2_ro_curr[1] + d3[1]) + 4.0 * (d0[1] + d2[1]) + 6.0 * d1[1]),
        ]
    } else {
        [
            0.25 * ((l2_ro_curr[0] + d1[0]) + 2.0 * d0[0]),
            0.25 * ((l2_ro_curr[1] + d1[1]) + 2.0 * d0[1]),
        ]
    };
    state.l2_ro_delay[1] = d0;
    state.l2_ro_delay[0] = l2_ro_curr;
    tape.l2_ro_delayed = l2_delayed;
    let g = g_strip.clamp(0.0, 4.0);
    let out_lr = if mono_4lane {
        let y = g * (l2_delayed[0] + l4_ro[0]);
        [y, y]
    } else {
        [
            g * (l2_delayed[0] + l4_ro[0]),
            g * (l2_delayed[1] + l4_ro[1]),
        ]
    };
    if let Some(dst) = tape_out {
        *dst = tape;
    }
    StripFwdStepOutF64 { out_lr, s1_mean_lr }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_bptt_isolated_central_fd_all_atoms() {
        let mut s = SonaV5StripF64::identity();
        s.w_in_mid = [0.45, -0.30, 0.22, 0.35];
        s.w_in_side = [0.15, 0.25, -0.20, 0.12];
        for i in 0..5 {
            s.stages_l[i].log2_fc_hz = [7.5, 9.2, 10.8, 12.1];
            s.stages_l[i].k = [0.55, 0.80, 1.15, 0.65];
            s.stages_l[i].env_w_g = [0.35, -0.25, 0.20, -0.15];
            s.stages_l[i].p_w_g = [0.22, -0.18, 0.14, 0.25];
            s.stages_l[i].env_w_k = [0.40, 0.25, 0.30, 0.15];
            s.stages_l[i].c_lp = [0.55, 0.45, 0.35, 0.50];
            s.stages_l[i].c_bp = [0.25, -0.20, 0.30, -0.15];
            s.stages_l[i].c_u = [0.20, 0.30, 0.15, 0.25];
        }
        for c in 0..4 {
            s.stages_m[c].cols = [
                [0.75, 0.08, -0.05, 0.04],
                [-0.06, 0.72, 0.09, -0.04],
                [0.05, -0.07, 0.74, 0.06],
                [-0.04, 0.05, -0.08, 0.78],
            ];
            s.stages_m[c].ms_couple = 0.25;
            s.stages_d[c].tau_rel_inv_hz = [4_000.0, 5_000.0, 6_000.0, 8_000.0];
            s.stages_d[c].beta_signed = [0.25, -0.20, 0.15, -0.10];
            s.stages_d[c].beta_rect = [0.65, 0.50, 0.75, 0.40];
            s.stages_d[c].stereo_link = [0.35, 0.50, 0.25, 0.60];
            s.stages_d[c].vca_theta_lin = [0.05, 0.08, 0.04, 0.10];
            s.stages_d[c].vca_c_knee = [0.15, 0.20, 0.12, 0.25];
            s.stages_d[c].vca_l_scale = [-2.5, -2.5, -2.5, -2.5];
            s.stages_d[c].vca_slope = [-0.55, -0.40, 0.30, -0.65];
            s.stages_d[c].vca_b_makeup = [0.10, -0.08, 0.15, 0.05];
            s.stages_d[c].w_p = [0.30, -0.25, 0.20, -0.15];
            s.stages_d[c].b_dyn = [0.06, -0.04, 0.05, -0.03];
            s.stages_s[c].drive = [1.8, 2.4, 1.2, 1.6];
            s.stages_s[c].g_even = [0.18, -0.14, 0.22, -0.12];
            s.stages_s[c].wf_mix = [0.35, 0.25, 0.45, 0.15];
            s.stages_s[c].lin_mix = [0.20, 0.30, 0.15, 0.25];
        }
        for f in 0..24 {
            s.w_ro_lr[0][f] = 0.25 * ((f as f64) * 0.37 + 1.0).sin();
            s.w_ro_lr[1][f] = 0.25 * ((f as f64) * 0.53 - 1.0).cos();
        }
        let n = 64_usize;
        let u: Vec<[f64; 2]> = (0..n)
            .map(|t| {
                [
                    0.5 * ((t as f64) * 0.17).sin(),
                    0.45 * ((t as f64) * 0.23).cos(),
                ]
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

        let eval = |st: &SonaV5StripF64| -> f64 {
            let mut state = StripStateF64::default();
            let mut acc = 0.0;
            for t in 0..n {
                let o = step_strip_forward_f64(
                    st, g_st, u[t], p[t], [0.0; 2], fs, false, &mut state, None,
                );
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
                u[t],
                p[t],
                [0.0; 2],
                fs,
                false,
                &mut state,
                Some(&mut tapes[t]),
            );
        }
        let mut adj_st = StripStateF64::default();
        let mut grads = SonaV5StripGradsF64::zero();
        for t in (0..n).rev() {
            let _ = step_strip_reverse_f64(
                &s,
                g_st,
                &tapes[t],
                w[t],
                [0.0; 2],
                fs,
                false,
                &mut adj_st,
                &mut grads,
            );
        }

        let eps = 1.0e-5;
        for (name, ana, mutate) in [
            (
                "L1.env_w_g[0]",
                grads.stages_l[1].env_w_g[0],
                (|x: &mut SonaV5StripF64, d: f64| x.stages_l[1].env_w_g[0] += d)
                    as fn(&mut SonaV5StripF64, f64),
            ),
            ("L1.env_w_k[0]", grads.stages_l[1].env_w_k[0], |x, d| {
                x.stages_l[1].env_w_k[0] += d
            }),
            ("L1.p_w_g[0]", grads.stages_l[1].p_w_g[0], |x, d| {
                x.stages_l[1].p_w_g[0] += d
            }),
            ("L1.log2_fc[0]", grads.stages_l[1].log2_fc_hz[0], |x, d| {
                x.stages_l[1].log2_fc_hz[0] += d
            }),
            ("D0.vca_slope[0]", grads.stages_d[0].vca_slope[0], |x, d| {
                x.stages_d[0].vca_slope[0] += d
            }),
            (
                "D0.vca_theta[0]",
                grads.stages_d[0].vca_theta_lin[0],
                |x, d| x.stages_d[0].vca_theta_lin[0] += d,
            ),
            ("S0.drive[0]", grads.stages_s[0].drive[0], |x, d| {
                x.stages_s[0].drive[0] += d
            }),
            ("S0.wf_mix[0]", grads.stages_s[0].wf_mix[0], |x, d| {
                x.stages_s[0].wf_mix[0] += d
            }),
        ] {
            let mut sp = s;
            let mut sm = s;
            mutate(&mut sp, eps);
            mutate(&mut sm, -eps);
            let fd = (eval(&sp) - eval(&sm)) / (2.0 * eps);
            let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(1.0e-3);
            assert!(
                rel < 1.0e-6,
                "isolated {name}: ana={ana:.12e} fd={fd:.12e} rel={rel:.3e}"
            );
        }
    }
}
