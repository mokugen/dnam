//! High-precision `f64` reference oracle for central finite-difference verification of the
//! `SONA v5.0` `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` 28-feature strip and 3-source
//! Strip-Highway ingress (`ADR-0030`, `ref[arch.operators.differentiability]`).

use crate::simd::{
    GpuVec4, InterleavedStereo8, KernelVec4, SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP,
    SONA_V5_L4_READOUT_OFFSET, SONA_V5_L5_READOUT_OFFSET, SONA_V5_STAGES_L, SONA_V5_STAGES_M,
};
use crate::sona_core::strip::runner::{StripHotStateStereo8, StripParamsV5};

#[cfg(test)]
#[derive(Clone)]
pub(super) struct StripF64Oracle {
    pub(super) w_in_mid: [f64; 4],
    pub(super) w_in_side: [f64; 4],
    pub(super) w_hwy_mid: [f64; 4],
    pub(super) w_hwy_side: [f64; 4],
    pub(super) w_vt_mid: [f64; 4],
    pub(super) w_vt_side: [f64; 4],
    pub(super) l_g: [[f64; 4]; SONA_V5_STAGES_L],
    pub(super) l_k: [[f64; 4]; SONA_V5_STAGES_L],
    pub(super) l_wg: [[f64; 4]; SONA_V5_STAGES_L],
    pub(super) l_wp: [[f64; 4]; SONA_V5_STAGES_L],
    pub(super) l_wk: [[f64; 4]; SONA_V5_STAGES_L],
    pub(super) c_lp: [[f64; 4]; SONA_V5_STAGES_M],
    pub(super) c_bp: [[f64; 4]; SONA_V5_STAGES_M],
    pub(super) c_u: [[f64; 4]; SONA_V5_STAGES_M],
    pub(super) m_cols: [[[f64; 4]; 4]; SONA_V5_STAGES_M],
    pub(super) m_ms: [f64; SONA_V5_STAGES_M],
    pub(super) d_alpha: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_delta_alpha: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_bs: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_br: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_link: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_vca: [[[f64; 5]; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_wp: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) d_bdyn: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_drive: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_geven: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_wf: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_lin: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_hyst_rho: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_hyst_eta: [[f64; 4]; SONA_V5_CELLS_PER_STRIP],
    pub(super) s_alpha_demag: [f64; SONA_V5_CELLS_PER_STRIP],
    pub(super) w_ro: [[f64; SONA_V5_FEATURES_PER_STRIP]; 2],
    pub(super) g_strip: f64,
}

#[cfg(test)]
impl StripF64Oracle {
    pub(super) fn from_params(p: &StripParamsV5<GpuVec4>) -> Self {
        let mut o = Self {
            w_in_mid: p.w_in_mid.to_array().map(f64::from),
            w_in_side: p.w_in_side.to_array().map(f64::from),
            w_hwy_mid: p.w_hwy_mid.to_array().map(f64::from),
            w_hwy_side: p.w_hwy_side.to_array().map(f64::from),
            w_vt_mid: p.w_vt_mid.to_array().map(f64::from),
            w_vt_side: p.w_vt_side.to_array().map(f64::from),
            l_g: [[0.0; 4]; SONA_V5_STAGES_L],
            l_k: [[0.0; 4]; SONA_V5_STAGES_L],
            l_wg: [[0.0; 4]; SONA_V5_STAGES_L],
            l_wp: [[0.0; 4]; SONA_V5_STAGES_L],
            l_wk: [[0.0; 4]; SONA_V5_STAGES_L],
            c_lp: [[0.0; 4]; SONA_V5_STAGES_M],
            c_bp: [[0.0; 4]; SONA_V5_STAGES_M],
            c_u: [[0.0; 4]; SONA_V5_STAGES_M],
            m_cols: [[[0.0; 4]; 4]; SONA_V5_STAGES_M],
            m_ms: [0.0; SONA_V5_STAGES_M],
            d_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_delta_alpha: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_bs: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_br: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_link: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_vca: [[[0.0; 5]; 4]; SONA_V5_CELLS_PER_STRIP],
            d_wp: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            d_bdyn: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_drive: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_geven: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_wf: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_lin: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_hyst_rho: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_hyst_eta: [[0.0; 4]; SONA_V5_CELLS_PER_STRIP],
            s_alpha_demag: [0.0; SONA_V5_CELLS_PER_STRIP],
            w_ro: [p.w_ro[0].map(f64::from), p.w_ro[1].map(f64::from)],
            g_strip: f64::from(p.g_strip),
        };
        for c in 0..SONA_V5_CELLS_PER_STRIP {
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
            o.d_delta_alpha[c] = p.cells[c].d.delta_alpha.to_array().map(f64::from);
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
            o.s_hyst_rho[c] = p.cells[c].s.hyst_rho.to_array().map(f64::from);
            o.s_hyst_eta[c] = p.cells[c].s.hyst_eta.to_array().map(f64::from);
            o.s_alpha_demag[c] = f64::from(p.cells[c].s.alpha_demag);
        }
        o.l_g[4] = p.l4.g_base.to_array().map(f64::from);
        o.l_k[4] = p.l4.k_base.to_array().map(f64::from);
        o.l_wg[4] = p.l4.w_g.to_array().map(f64::from);
        o.l_wp[4] = p.l4.w_p.to_array().map(f64::from);
        o.l_wk[4] = p.l4.w_k.to_array().map(f64::from);
        o.c_lp[4] = p.l4_tone.c_lp.to_array().map(f64::from);
        o.c_bp[4] = p.l4_tone.c_bp.to_array().map(f64::from);
        o.c_u[4] = p.l4_tone.c_u.to_array().map(f64::from);
        for col in 0..4 {
            for r in 0..4 {
                o.m_cols[4][col][r] = f64::from(p.m4.cols[col][r]);
            }
        }
        o.m_ms[4] = f64::from(p.m4.ms_couple);

        o.l_g[5] = p.l5.g_base.to_array().map(f64::from);
        o.l_k[5] = p.l5.k_base.to_array().map(f64::from);
        o.l_wg[5] = p.l5.w_g.to_array().map(f64::from);
        o.l_wp[5] = p.l5.w_p.to_array().map(f64::from);
        o.l_wk[5] = p.l5.w_k.to_array().map(f64::from);
        o
    }

    pub(super) fn eval_loss(
        &self,
        hwy64: [[f64; 2]; 3],
        p_lr: [[f64; 4]; 2],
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

        let (um, us) = (
            0.5 * (hwy64[0][0] + hwy64[0][1]),
            0.5 * (hwy64[0][0] - hwy64[0][1]),
        );
        let (sm, ss) = (
            0.5 * (hwy64[1][0] + hwy64[1][1]),
            0.5 * (hwy64[1][0] - hwy64[1][1]),
        );
        let (vm, vs) = (
            0.5 * (hwy64[2][0] + hwy64[2][1]),
            0.5 * (hwy64[2][0] - hwy64[2][1]),
        );
        let mut x = [[0.0_f64; 4]; 2];
        for i in 0..4 {
            let mid = self.w_in_mid[i] * um + self.w_hwy_mid[i] * sm + self.w_vt_mid[i] * vm;
            let side = self.w_in_side[i] * us + self.w_hwy_side[i] * ss + self.w_vt_side[i] * vs;
            x[0][i] = mid + side;
            x[1][i] = mid - side;
        }
        let mut e = [[0.0_f64; 4]; 2];

        let mut l2_ro_curr = [0.0_f64; 2];
        for c in 0..SONA_V5_CELLS_PER_STRIP {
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
                        * 2.0_f64.powf(self.l_wg[c][i] * e[ch][i] + self.l_wp[c][i] * p_lr[ch][i]);
                    let k = self.l_k[c][i] + self.l_wk[c][i] * e[ch][i].max(0.0);
                    let a1 = 1.0 / (1.0 + g * (g + k));
                    let v1 = a1 * f64::from(s1a[i]) + a1 * g * (x[ch][i] - f64::from(s2a[i]));
                    let v2 = f64::from(s2a[i]) + g * v1;
                    if c == 2 {
                        l2_ro_curr[ch] += self.w_ro[ch][i] * v2 + self.w_ro[ch][4 + i] * v1;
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
                let da = self.d_delta_alpha[c][i];
                let ep = [f64::from(ep_l[i]), f64::from(ep_r[i])];
                let v = self.d_vca[c][i];
                for ch in 0..2 {
                    let drv = self.d_bs[c][i] * ym[ch][i] + self.d_br[c][i] * r_l[ch];
                    en[ch][i] = a * ep[ch] + (1.0 - a) * drv + da * soft_rect(drv - ep[ch]);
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
                let pp_a = if ch == 0 {
                    st.s_play_prev[c].left
                } else {
                    st.s_play_prev[c].right
                }
                .to_array();
                for i in 0..4 {
                    let (rp, dp, dc) = (f64::from(rp_a[i]), f64::from(dp_a[i]), yd[ch][i]);
                    let r_raw = dc * self.s_drive[c][i];
                    let rho = self.s_hyst_rho[c][i];
                    let eta = self.s_hyst_eta[c][i];
                    let p_dec = self.s_alpha_demag[c] * f64::from(pp_a[i]);
                    let p_new = if rho > 0.0 {
                        r_raw - (r_raw - p_dec).clamp(-rho, rho)
                    } else {
                        r_raw
                    };
                    let r_eff = r_raw + eta * (p_new - r_raw);
                    let (ao, ae) = alg_adaa1(rp, r_eff);
                    let wo = wf_odd(rp, r_eff);
                    let nl = (1.0 - self.s_wf[c][i]) * ao
                        + self.s_wf[c][i] * wo
                        + self.s_geven[c][i] * ae;
                    x[ch][i] = (1.0 - self.s_lin[c][i]) * nl + self.s_lin[c][i] * 0.5 * (dc + dp);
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

        // Coupled post-S_3 modal tail: L_4 -> M_4 -> L_5.
        let b4 = SONA_V5_L4_READOUT_OFFSET;
        let b5 = SONA_V5_L5_READOUT_OFFSET;
        let mut yl4 = [[0.0_f64; 4]; 2];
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
                ro[ch] += self.w_ro[ch][b4 + i] * v2 + self.w_ro[ch][b4 + 4 + i] * v1;
                yl4[ch][i] =
                    self.c_lp[4][i] * v2 + self.c_bp[4][i] * v1 + self.c_u[4][i] * x[ch][i];
            }
        }
        let mut ul5 = [[0.0_f64; 4]; 2];
        for r in 0..4 {
            let mut s = [0.0_f64; 2];
            for col in 0..4 {
                s[0] += self.m_cols[4][col][r] * yl4[0][col];
                s[1] += self.m_cols[4][col][r] * yl4[1][col];
            }
            let mid = 0.5 * (s[0] + s[1]);
            ul5[0][r] = s[0] + self.m_ms[4] * (mid - s[0]);
            ul5[1][r] = s[1] + self.m_ms[4] * (mid - s[1]);
        }
        for ch in 0..2 {
            let s1a = if ch == 0 {
                st.l_s1[5].left
            } else {
                st.l_s1[5].right
            }
            .to_array();
            let s2a = if ch == 0 {
                st.l_s2[5].left
            } else {
                st.l_s2[5].right
            }
            .to_array();
            for i in 0..4 {
                let g = self.l_g[5][i]
                    * 2.0_f64.powf(self.l_wg[5][i] * e[ch][i] + self.l_wp[5][i] * p_lr[ch][i]);
                let k = self.l_k[5][i] + self.l_wk[5][i] * e[ch][i].max(0.0);
                let a1 = 1.0 / (1.0 + g * (g + k));
                let v1 = a1 * f64::from(s1a[i]) + a1 * g * (ul5[ch][i] - f64::from(s2a[i]));
                let v2 = f64::from(s2a[i]) + g * v1;
                let hp = ul5[ch][i] - k * v1 - v2;
                ro[ch] += self.w_ro[ch][b5 + i] * v2
                    + self.w_ro[ch][b5 + 4 + i] * v1
                    + self.w_ro[ch][b5 + 8 + i] * hp;
            }
        }
        adj_out[0] * (self.g_strip * ro[0]) + adj_out[1] * (self.g_strip * ro[1])
    }
}
