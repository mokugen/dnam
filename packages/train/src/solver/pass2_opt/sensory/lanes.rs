//! Per-lane `SensoryQuad` ZOH rescaling, smooth rectification, and gradient accumulator types
//! (`ref[dsp.router.ballistic-envelope-bank]`, `ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::{FRAC_1_PI, PI};

use dnam_kernels::{MAX_PARALRU_R_F32, MIN_TPT_G, SOFT_RECT_EPS};

use super::super::super::model::SonaModelF64;

/// Maximum `TPT-SVF` tangent gain allowed in `SensoryQuad` (`dnam-vm/src/graph/sensory.rs`).
const SENSE_SVF_G_MAX: f64 = 64.0;
/// Maximum `TPT-SVF` damping allowed in `SensoryQuad`.
const SENSE_SVF_K_MAX: f64 = 8.0;
/// Maximum `SensoryQuad` stereo key input weight magnitude.
const SENSE_IN_LIMIT: f64 = 4.0;
/// Maximum `SensoryQuad` tone tap weight magnitude.
const SENSE_TONE_LIMIT: f64 = 16.0;
/// Maximum `SensoryQuad` VCA projection weight magnitude.
const SENSE_VCA_LIMIT: f64 = 512.0;

/// Exact `51`-parameter gradients for `SensoryQuad` matching [`SonaModelF64`]'s `sense_*` fields
/// plus runtime slot-30 `sense_vca_bias`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SensoryQuadGrads {
    pub d_in_l: [f64; 4],
    pub d_in_r: [f64; 4],
    pub d_svf_g: [f64; 4],
    pub d_svf_k: [f64; 4],
    pub d_tone_lp: [f64; 4],
    pub d_tone_bp: [f64; 4],
    pub d_tone_hp: [f64; 4],
    pub d_lru_rel: [f64; 4],
    pub d_lru_atk: [f64; 4],
    pub d_lru_kappa: [f64; 4],
    pub d_vca_w: [f64; 4],
    pub d_vca_bias: f64,
    pub d_vca_theta_lin: f64,
    pub d_vca_c_knee: f64,
    pub d_vca_b_makeup: f64,
    pub d_vca_s_slope: f64,
    pub d_vca_l_scale: f64,
    pub d_peak_rms_mix: f64,
}

impl SensoryQuadGrads {
    pub(crate) fn add_assign(&mut self, rhs: &Self) {
        for l in 0..4 {
            self.d_in_l[l] += rhs.d_in_l[l];
            self.d_in_r[l] += rhs.d_in_r[l];
            self.d_svf_g[l] += rhs.d_svf_g[l];
            self.d_svf_k[l] += rhs.d_svf_k[l];
            self.d_tone_lp[l] += rhs.d_tone_lp[l];
            self.d_tone_bp[l] += rhs.d_tone_bp[l];
            self.d_tone_hp[l] += rhs.d_tone_hp[l];
            self.d_lru_rel[l] += rhs.d_lru_rel[l];
            self.d_lru_atk[l] += rhs.d_lru_atk[l];
            self.d_lru_kappa[l] += rhs.d_lru_kappa[l];
            self.d_vca_w[l] += rhs.d_vca_w[l];
        }
        self.d_vca_bias += rhs.d_vca_bias;
        self.d_vca_theta_lin += rhs.d_vca_theta_lin;
        self.d_vca_c_knee += rhs.d_vca_c_knee;
        self.d_vca_b_makeup += rhs.d_vca_b_makeup;
        self.d_vca_s_slope += rhs.d_vca_s_slope;
        self.d_vca_l_scale += rhs.d_vca_l_scale;
        self.d_peak_rms_mix += rhs.d_peak_rms_mix;
    }
}

#[inline(always)]
pub(super) fn clamp_finite(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Exact `f64` analogue of `dnam_kernels::soft_rect_zero_dc_vec4` and its analytic derivative.
#[inline(always)]
pub(super) fn soft_rect_zero_dc_f64(z: f64) -> (f64, f64) {
    if z == 0.0 {
        return (0.0, 0.5);
    }
    let eps = f64::from(SOFT_RECT_EPS);
    let eps2 = eps * eps;
    let z_abs = z.abs();
    let rad = (z * z + eps2).sqrt();
    let phi = if z > 0.0 {
        0.5 * (z_abs + (z_abs * z_abs) / (rad + eps))
    } else {
        -0.5 * eps * (z_abs / (rad + z_abs)) * (1.0 + z_abs / (rad + eps))
    };
    let phi_prime = 0.5 * (1.0 + z / rad);
    (phi, phi_prime)
}

#[inline]
fn zoh_rescale_svf_g(g_ref: f64, rho: f64) -> (f64, f64) {
    let g_min = f64::from(MIN_TPT_G);
    let g = clamp_finite(g_ref, g_min, SENSE_SVF_G_MAX, 0.25);
    if (rho - 1.0).abs() <= 1.0e-12 {
        let deriv = if g_ref.is_finite() && g_ref > g_min && g_ref < SENSE_SVF_G_MAX {
            1.0
        } else {
            0.0
        };
        return (g, deriv);
    }
    let r_raw = g.atan() * FRAC_1_PI * rho;
    let r_eff = r_raw.clamp(1.0e-5, 0.495);
    let g_eff = (PI * r_eff).tan();
    let deriv = if g_ref.is_finite()
        && g_ref > g_min
        && g_ref < SENSE_SVF_G_MAX
        && r_raw > 1.0e-5
        && r_raw < 0.495
    {
        rho * (1.0 + g_eff * g_eff) / (1.0 + g * g)
    } else {
        0.0
    };
    (g_eff, deriv)
}

#[inline]
fn zoh_rescale_pow_pole(p_ref: f64, max_pole: f64, rho: f64) -> (f64, f64) {
    let p = clamp_finite(p_ref, 0.0, max_pole, 0.0);
    if p <= 0.0 {
        return (0.0, 0.0);
    }
    if (rho - 1.0).abs() <= 1.0e-12 {
        let deriv = if p_ref.is_finite() && p_ref > 0.0 && p_ref < max_pole {
            1.0
        } else {
            0.0
        };
        return (p, deriv);
    }
    let p_eff = p.powf(rho).clamp(0.0, max_pole);
    let deriv = if p_ref.is_finite() && p_ref > 0.0 && p_ref < max_pole && p_eff < max_pole {
        rho * p.powf(rho - 1.0)
    } else {
        0.0
    };
    (p_eff, deriv)
}

#[derive(Clone, Copy)]
pub(super) struct LaneCoeff {
    pub in_l: f64,
    pub in_r: f64,
    pub g_eff: f64,
    pub dg_eff_dg_ref: f64,
    pub k: f64,
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub tone_lp: f64,
    pub tone_bp: f64,
    pub tone_hp: f64,
    pub rel_eff: f64,
    pub drel_eff_drel_ref: f64,
    pub atk_eff: f64,
    pub datk_eff_datk_ref: f64,
    pub kappa: f64,
    pub vca_w: f64,
    pub in_l_open: bool,
    pub in_r_open: bool,
    pub k_open: bool,
    pub tlp_open: bool,
    pub tbp_open: bool,
    pub thp_open: bool,
    pub kap_open: bool,
    pub vca_open: bool,
}

impl LaneCoeff {
    pub(super) fn from_model(m: &SonaModelF64, lane: usize, rho: f64) -> Self {
        let r_max = f64::from(MAX_PARALRU_R_F32);
        let (g_eff, dg_eff_dg_ref) = zoh_rescale_svf_g(m.sense_svf_g[lane], rho);
        let k = clamp_finite(
            m.sense_svf_k[lane],
            0.0,
            SENSE_SVF_K_MAX,
            core::f64::consts::FRAC_1_SQRT_2,
        );
        let a1 = 1.0 / (1.0 + g_eff * (g_eff + k));
        let a2 = g_eff * a1;
        let a3 = g_eff * a2;
        let (rel_eff, drel_eff_drel_ref) = zoh_rescale_pow_pole(m.sense_lru_rel[lane], r_max, rho);
        let (atk_eff, datk_eff_datk_ref) = zoh_rescale_pow_pole(m.sense_lru_atk[lane], 1.0, rho);
        Self {
            in_l: clamp_finite(m.sense_in_l[lane], -SENSE_IN_LIMIT, SENSE_IN_LIMIT, 0.0),
            in_r: clamp_finite(m.sense_in_r[lane], -SENSE_IN_LIMIT, SENSE_IN_LIMIT, 0.0),
            g_eff,
            dg_eff_dg_ref,
            k,
            a1,
            a2,
            a3,
            tone_lp: clamp_finite(
                m.sense_tone_lp[lane],
                -SENSE_TONE_LIMIT,
                SENSE_TONE_LIMIT,
                0.0,
            ),
            tone_bp: clamp_finite(
                m.sense_tone_bp[lane],
                -SENSE_TONE_LIMIT,
                SENSE_TONE_LIMIT,
                0.0,
            ),
            tone_hp: clamp_finite(
                m.sense_tone_hp[lane],
                -SENSE_TONE_LIMIT,
                SENSE_TONE_LIMIT,
                0.0,
            ),
            rel_eff,
            drel_eff_drel_ref,
            atk_eff,
            datk_eff_datk_ref,
            kappa: clamp_finite(m.sense_lru_kappa[lane], 0.0, 1.0, 0.0),
            vca_w: clamp_finite(m.sense_vca_w[lane], -SENSE_VCA_LIMIT, SENSE_VCA_LIMIT, 0.0),
            in_l_open: m.sense_in_l[lane].is_finite() && m.sense_in_l[lane].abs() < SENSE_IN_LIMIT,
            in_r_open: m.sense_in_r[lane].is_finite() && m.sense_in_r[lane].abs() < SENSE_IN_LIMIT,
            k_open: m.sense_svf_k[lane].is_finite()
                && m.sense_svf_k[lane] >= 0.0
                && m.sense_svf_k[lane] < SENSE_SVF_K_MAX,
            tlp_open: m.sense_tone_lp[lane].is_finite()
                && m.sense_tone_lp[lane].abs() < SENSE_TONE_LIMIT,
            tbp_open: m.sense_tone_bp[lane].is_finite()
                && m.sense_tone_bp[lane].abs() < SENSE_TONE_LIMIT,
            thp_open: m.sense_tone_hp[lane].is_finite()
                && m.sense_tone_hp[lane].abs() < SENSE_TONE_LIMIT,
            kap_open: m.sense_lru_kappa[lane].is_finite()
                && m.sense_lru_kappa[lane] >= 0.0
                && m.sense_lru_kappa[lane] < 1.0,
            vca_open: m.sense_vca_w[lane].is_finite()
                && m.sense_vca_w[lane].abs() < SENSE_VCA_LIMIT,
        }
    }
}
