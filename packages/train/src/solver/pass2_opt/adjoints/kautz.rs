//! Stereo complex-conjugate Kautz modal bank forward and exact reverse-time adjoint
//! evaluators with SONA v4 per-pair `onset_delay_samp` and `c_cross` cross-feed
//! (`ref[train.pipeline.backbone-trajectory-opt]`).

use core::f64::consts::PI;

use super::super::super::model::KautzPairF64;

/// Minimum active Kautz pole radius enforced by `dnam-vm` runtime hydration.
const KAUTZ_R_MIN: f64 = 0.25;
/// Maximum stable Kautz pole radius enforced by `dnam-vm` runtime hydration.
const KAUTZ_R_MAX: f64 = 0.9995;
/// Pre-ZOH radius clamp matching `dnam-vm::graph::convolver::kautz::KAUTZ_R_ZOH_PRE_MAX`.
pub(crate) const KAUTZ_R_ZOH_PRE_MAX: f64 = 0.9985;
/// Maximum Kautz pole angle enforced by `dnam-vm`.
const KAUTZ_THETA_MAX: f64 = PI - 1.0e-4;
/// Minimum post-ZOH Kautz pole angle enforced by `dnam-vm`.
const KAUTZ_THETA_ZOH_MIN: f64 = 1.0e-4;
/// Minimum `1 - r^2` denominator floor matching `dnam-vm`.
const KAUTZ_OMR2_MIN_F64: f64 = 1.0e-7;

const _: () = assert!(
    KAUTZ_R_MIN > 0.0
        && KAUTZ_R_MIN < KAUTZ_R_ZOH_PRE_MAX
        && KAUTZ_R_ZOH_PRE_MAX < KAUTZ_R_MAX
        && KAUTZ_R_MAX < 1.0
);

#[derive(Clone, Copy)]
struct KautzResolvedPair {
    active: bool,
    r: f64,
    st: f64,
    ct: f64,
    ar: f64,
    ai: f64,
    bg: f64,
    c_re: f64,
    c_im: f64,
    dr_host_dr_ref: f64,
    dth_host_dth_ref: f64,
    dbg_host_dbg_ref: f64,
    dbg_host_dr_ref: f64,
}

impl KautzResolvedPair {
    fn new_with_rho(pair: &KautzPairF64, is_right: bool, rho_vm: f64) -> Self {
        let r_raw = pair.r_low;
        if !r_raw.is_finite() || r_raw <= 0.0 || !pair.b_gamma.is_finite() || pair.b_gamma <= 0.0 {
            return Self {
                active: false,
                r: 0.0,
                st: 0.0,
                ct: 1.0,
                ar: 0.0,
                ai: 0.0,
                bg: 0.0,
                c_re: 0.0,
                c_im: 0.0,
                dr_host_dr_ref: 0.0,
                dth_host_dth_ref: 0.0,
                dbg_host_dbg_ref: 0.0,
                dbg_host_dr_ref: 0.0,
            };
        }
        let rho = if rho_vm.is_finite() && rho_vm > 0.0 {
            rho_vm
        } else {
            1.0
        };
        let is_48k = (rho - 1.0).abs() <= 1.0e-12;
        let r_base = r_raw.clamp(KAUTZ_R_MIN, KAUTZ_R_MAX);
        let (r_host, th_host, dr_host_dr_ref, dth_host_dth_ref) = if is_48k {
            let th = if pair.theta.is_finite() {
                pair.theta
            } else {
                0.0
            };
            (
                r_base,
                th,
                if r_raw > KAUTZ_R_MIN && r_raw < KAUTZ_R_MAX {
                    1.0
                } else {
                    0.0
                },
                1.0,
            )
        } else {
            let r_pre = r_raw.clamp(KAUTZ_R_MIN, KAUTZ_R_ZOH_PRE_MAX);
            let th_raw = if pair.theta.is_finite() {
                pair.theta
            } else {
                0.0
            };
            let th_pre = th_raw.clamp(0.0, KAUTZ_THETA_MAX);
            let r_zoh_raw = r_pre.powf(rho);
            let r_clamped = r_zoh_raw.clamp(KAUTZ_R_MIN, KAUTZ_R_MAX);
            let th_zoh_raw = rho * th_pre;
            let th_clamped = th_zoh_raw.clamp(KAUTZ_THETA_ZOH_MIN, KAUTZ_THETA_MAX);
            let dr = if r_raw > KAUTZ_R_MIN
                && r_raw < KAUTZ_R_ZOH_PRE_MAX
                && r_zoh_raw > KAUTZ_R_MIN
                && r_zoh_raw < KAUTZ_R_MAX
            {
                rho * r_pre.powf(rho - 1.0)
            } else {
                0.0
            };
            let dth = if pair.theta.is_finite()
                && th_raw > 0.0
                && th_raw < KAUTZ_THETA_MAX
                && th_zoh_raw > KAUTZ_THETA_ZOH_MIN
                && th_zoh_raw < KAUTZ_THETA_MAX
            {
                rho
            } else {
                0.0
            };
            (r_clamped, th_clamped, dr, dth)
        };

        let (bg, dbg_host_dbg_ref, dbg_host_dr_ref) = if is_48k {
            (pair.b_gamma, 1.0, 0.0)
        } else {
            let omr2_base = (1.0 - r_base * r_base).max(KAUTZ_OMR2_MIN_F64);
            let omr2_host = (1.0 - r_host * r_host).max(KAUTZ_OMR2_MIN_F64);
            let norm_base = omr2_base.sqrt();
            let norm_host = omr2_host.sqrt();
            let ratio = norm_host / norm_base;
            let d_norm_base = if 1.0 - r_base * r_base > KAUTZ_OMR2_MIN_F64
                && r_raw > KAUTZ_R_MIN
                && r_raw < KAUTZ_R_MAX
            {
                -r_base / norm_base
            } else {
                0.0
            };
            let d_norm_host = if 1.0 - r_host * r_host > KAUTZ_OMR2_MIN_F64 {
                -r_host / norm_host
            } else {
                0.0
            };
            let d_ratio_dr =
                (d_norm_host * dr_host_dr_ref * norm_base - norm_host * d_norm_base) / omr2_base;
            (pair.b_gamma * ratio, ratio, pair.b_gamma * d_ratio_dr)
        };

        let (st, ct) = th_host.sin_cos();
        let (c_re, c_im) = if is_right {
            (pair.c_re_r, pair.c_im_r)
        } else {
            (pair.c_re_l, pair.c_im_l)
        };
        Self {
            active: true,
            r: r_host,
            st,
            ct,
            ar: r_host * ct,
            ai: r_host * st,
            bg,
            c_re,
            c_im,
            dr_host_dr_ref,
            dth_host_dth_ref,
            dbg_host_dbg_ref,
            dbg_host_dr_ref,
        }
    }
}

/// Stateful per-frame Kautz modal channel evaluator with optional state trajectory recording.
pub(in super::super) struct KautzChannelStepper {
    pairs: Vec<KautzResolvedPair>,
    sr: Vec<f64>,
    si: Vec<f64>,
    sr_hist: Vec<f64>,
    si_hist: Vec<f64>,
}

impl KautzChannelStepper {
    #[must_use]
    pub(in super::super) fn new(pairs: &[KautzPairF64], is_right: bool, cap_frames: usize) -> Self {
        Self::new_at_sample_rate(pairs, is_right, cap_frames, 48_000.0)
    }

    #[must_use]
    pub(in super::super) fn new_at_sample_rate(
        pairs: &[KautzPairF64],
        is_right: bool,
        cap_frames: usize,
        sample_rate_hz: f64,
    ) -> Self {
        let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let rho_vm = 48_000.0 / sr;
        let m = pairs.len();
        let resolved = pairs
            .iter()
            .map(|p| KautzResolvedPair::new_with_rho(p, is_right, rho_vm))
            .collect();
        Self {
            pairs: resolved,
            sr: vec![0.0_f64; m],
            si: vec![0.0_f64; m],
            sr_hist: Vec::with_capacity(cap_frames * m),
            si_hist: Vec::with_capacity(cap_frames * m),
        }
    }

    #[inline]
    pub(in super::super) fn step_forward_frame(&mut self, u_t: f64, record_trace: bool) -> f64 {
        let mut y_t = 0.0_f64;
        for (k, p) in self.pairs.iter().enumerate() {
            if !p.active {
                if record_trace {
                    self.sr_hist.push(0.0);
                    self.si_hist.push(0.0);
                }
                continue;
            }
            let nr = p.ar * self.sr[k] - p.ai * self.si[k] + p.bg * u_t;
            let ni = p.ai * self.sr[k] + p.ar * self.si[k];
            self.sr[k] = nr;
            self.si[k] = ni;
            if record_trace {
                self.sr_hist.push(nr);
                self.si_hist.push(ni);
            }
            y_t += 2.0 * (p.c_re * nr - p.c_im * ni);
        }
        y_t
    }

    /// Returns recorded `(sr_hist, si_hist)` trajectories packed as `[t * m + k]`.
    #[inline]
    #[must_use]
    pub(in super::super) fn state_history(&self) -> (&[f64], &[f64]) {
        (&self.sr_hist, &self.si_hist)
    }
}

/// Reverse-time frame-by-frame adjoint accumulator paired with [`KautzChannelStepper`].
pub(in super::super) struct KautzChannelReverseState {
    lam_r: Vec<f64>,
    lam_i: Vec<f64>,
    d_ar: Vec<f64>,
    d_ai: Vec<f64>,
    d_bg: Vec<f64>,
    d_cre: Vec<f64>,
    d_cim: Vec<f64>,
}

impl KautzChannelReverseState {
    #[must_use]
    pub(in super::super) fn new(m: usize) -> Self {
        Self {
            lam_r: vec![0.0_f64; m],
            lam_i: vec![0.0_f64; m],
            d_ar: vec![0.0_f64; m],
            d_ai: vec![0.0_f64; m],
            d_bg: vec![0.0_f64; m],
            d_cre: vec![0.0_f64; m],
            d_cim: vec![0.0_f64; m],
        }
    }

    #[inline]
    pub(in super::super) fn step_reverse_frame(
        &mut self,
        fwd: &KautzChannelStepper,
        t: usize,
        u_t: f64,
        d_out_t: f64,
    ) -> f64 {
        let m = fwd.pairs.len();
        let dt2 = 2.0 * d_out_t;
        let mut gu_t = 0.0_f64;
        let cur_base = t * m;
        for (k, p) in fwd.pairs.iter().enumerate() {
            if !p.active {
                continue;
            }
            let cur_r = fwd.sr_hist[cur_base + k];
            let cur_i = fwd.si_hist[cur_base + k];
            let (prev_r, prev_i) = if t > 0 {
                let prev_base = (t - 1) * m;
                (fwd.sr_hist[prev_base + k], fwd.si_hist[prev_base + k])
            } else {
                (0.0, 0.0)
            };
            self.d_cre[k] += dt2 * cur_r;
            self.d_cim[k] -= dt2 * cur_i;
            let adj_r = dt2 * p.c_re + self.lam_r[k];
            let adj_i = -dt2 * p.c_im + self.lam_i[k];
            gu_t += p.bg * adj_r;
            self.d_bg[k] += adj_r * u_t;
            self.d_ar[k] += adj_r * prev_r + adj_i * prev_i;
            self.d_ai[k] += adj_i * prev_r - adj_r * prev_i;
            self.lam_r[k] = p.ar * adj_r + p.ai * adj_i;
            self.lam_i[k] = -p.ai * adj_r + p.ar * adj_i;
        }
        gu_t
    }

    #[must_use]
    pub(in super::super) fn finalize(&self, fwd: &KautzChannelStepper) -> Vec<[f64; 5]> {
        fwd.pairs
            .iter()
            .enumerate()
            .map(|(k, p)| {
                if !p.active {
                    [0.0; 5]
                } else {
                    let d_r_host = self.d_ar[k] * p.ct + self.d_ai[k] * p.st;
                    let d_theta_host = -self.d_ar[k] * p.r * p.st + self.d_ai[k] * p.r * p.ct;
                    let d_r = d_r_host * p.dr_host_dr_ref + self.d_bg[k] * p.dbg_host_dr_ref;
                    let d_theta = d_theta_host * p.dth_host_dth_ref;
                    let d_bg = self.d_bg[k] * p.dbg_host_dbg_ref;
                    [d_r, d_theta, d_bg, self.d_cre[k], self.d_cim[k]]
                }
            })
            .collect()
    }
}

/// Evaluates one stereo channel (`is_right = false -> L`, `true -> R`) of complex conjugate Kautz
/// resonators `kautz[0..count]` using exact runtime readout `2.0 * (c_re * sr - c_im * si)`,
/// returning reverse-time gradients `[d_r, d_theta, d_b_gamma, d_c_re, d_c_im]`.
pub fn eval_kautz_modal_channel_and_adjoint(
    u: &[f64],
    pairs: &[KautzPairF64],
    is_right: bool,
    d_out_opt: Option<&[f64]>,
    mut grad_u_opt: Option<&mut [f64]>,
) -> (Vec<f64>, Vec<[f64; 5]>) {
    let n = u.len();
    let m = pairs.len();
    let record = d_out_opt.is_some();
    let mut stepper = KautzChannelStepper::new(pairs, is_right, if record { n } else { 0 });
    let mut y = vec![0.0_f64; n];
    for t in 0..n {
        y[t] = stepper.step_forward_frame(u[t], record);
    }

    let Some(d_out) = d_out_opt else {
        return (y, vec![[0.0_f64; 5]; m]);
    };
    let mut rev = KautzChannelReverseState::new(m);
    for t in (0..n).rev() {
        let gu_t = rev.step_reverse_frame(&stepper, t, u[t], d_out[t]);
        if let Some(gu) = grad_u_opt.as_deref_mut() {
            gu[t] += gu_t;
        }
    }
    (y, rev.finalize(&stepper))
}

/// Evaluates the Left-channel complex conjugate Kautz modal bank via [`eval_kautz_modal_channel_and_adjoint`].
#[inline]
pub fn eval_kautz_modal_and_adjoint(
    u: &[f64],
    pairs: &[KautzPairF64],
    d_out_opt: Option<&[f64]>,
    grad_u_opt: Option<&mut [f64]>,
) -> (Vec<f64>, Vec<[f64; 5]>) {
    eval_kautz_modal_channel_and_adjoint(u, pairs, false, d_out_opt, grad_u_opt)
}

/// Converts a 48 kHz `KautzPairF64::onset_delay_samp` to host-rate samples matching `dnam-vm`.
#[inline]
#[must_use]
pub(crate) fn kautz_host_onset_delay(onset_48k: u16, sample_rate_hz: f64) -> usize {
    let clamped = f64::from(onset_48k.min(1_023));
    let sr = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
        sample_rate_hz
    } else {
        48_000.0
    };
    if (sr - 48_000.0).abs() <= 1.0e-6 {
        clamped as usize
    } else {
        let inv_rho = sr / 48_000.0;
        (clamped * inv_rho).round().clamp(0.0, 1_023.0) as usize
    }
}

/// Evaluates a stereo SONA v4 Kautz modal bank with per-pair `onset_delay_samp` and `c_cross`
/// cross-feed matching `dnam-vm`'s `step_er_sparse_and_kautz_onsets`, returning `(y_l, y_r, grads)`
/// where each gradient entry is `[d_r_low, d_theta, d_b_gamma, d_c_re_l, d_c_im_l, d_c_re_r, d_c_im_r]`.
pub(crate) fn eval_kautz_bank_stereo_v4_and_adjoint(
    pre_l: &[f64],
    pre_r: &[f64],
    pairs: &[KautzPairF64],
    sample_rate_hz: f64,
    d_out_opt: Option<(&[f64], &[f64])>,
    mut grad_pre_opt: Option<(&mut [f64], &mut [f64])>,
) -> (Vec<f64>, Vec<f64>, Vec<[f64; 7]>) {
    let n = pre_l.len().min(pre_r.len());
    let m = pairs.len();
    if m == 0 || n == 0 {
        return (vec![0.0; n], vec![0.0; n], vec![[0.0; 7]; m]);
    }
    let all_zero = pairs
        .iter()
        .all(|p| p.onset_delay_samp == 0 && p.c_cross == 0.0);
    if all_zero {
        let eval_chan = |sig: &[f64],
                         is_right: bool,
                         d_out_opt: Option<&[f64]>,
                         mut grad_u_opt: Option<&mut [f64]>| {
            let record = d_out_opt.is_some();
            let mut stepper = KautzChannelStepper::new_at_sample_rate(
                pairs,
                is_right,
                if record { n } else { 0 },
                sample_rate_hz,
            );
            let mut y = vec![0.0_f64; n];
            for t in 0..n {
                y[t] = stepper.step_forward_frame(sig[t], record);
            }
            let Some(d_out) = d_out_opt else {
                return (y, vec![[0.0_f64; 5]; m]);
            };
            let mut rev = KautzChannelReverseState::new(m);
            for t in (0..n).rev() {
                let gu_t = rev.step_reverse_frame(&stepper, t, sig[t], d_out[t]);
                if let Some(gu) = grad_u_opt.as_deref_mut() {
                    gu[t] += gu_t;
                }
            }
            (y, rev.finalize(&stepper))
        };
        let (dl, dr) = match d_out_opt {
            Some((l, r)) => (Some(l), Some(r)),
            None => (None, None),
        };
        let (yl, k_gl) = if let Some((ref mut gpl, _)) = grad_pre_opt {
            eval_chan(&pre_l[..n], false, dl, Some(gpl))
        } else {
            eval_chan(&pre_l[..n], false, dl, None)
        };
        let (yr, k_gr) = if let Some((_, ref mut gpr)) = grad_pre_opt {
            eval_chan(&pre_r[..n], true, dr, Some(gpr))
        } else {
            eval_chan(&pre_r[..n], true, dr, None)
        };
        let grads = (0..m)
            .map(|k| {
                [
                    k_gl[k][0] + k_gr[k][0],
                    k_gl[k][1] + k_gr[k][1],
                    k_gl[k][2] + k_gr[k][2],
                    k_gl[k][3],
                    k_gl[k][4],
                    k_gr[k][3],
                    k_gr[k][4],
                ]
            })
            .collect();
        return (yl, yr, grads);
    }

    let mut y_l = vec![0.0_f64; n];
    let mut y_r = vec![0.0_f64; n];
    let mut grads = vec![[0.0_f64; 7]; m];
    let mut done = vec![false; m];
    let need_adj = d_out_opt.is_some();
    let mut u_l = vec![0.0_f64; n];
    let mut u_r = vec![0.0_f64; n];
    let mut gu_l = if need_adj && grad_pre_opt.is_some() {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };
    let mut gu_r = if need_adj && grad_pre_opt.is_some() {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };

    for i in 0..m {
        if done[i] {
            continue;
        }
        let d = kautz_host_onset_delay(pairs[i].onset_delay_samp, sample_rate_hz);
        let cc = if pairs[i].c_cross.is_finite() {
            pairs[i].c_cross.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let mut group_idx = Vec::new();
        let mut group_pairs = Vec::new();
        for j in i..m {
            if done[j] {
                continue;
            }
            let dj = kautz_host_onset_delay(pairs[j].onset_delay_samp, sample_rate_hz);
            let ccj = if pairs[j].c_cross.is_finite() {
                pairs[j].c_cross.clamp(-2.0, 2.0)
            } else {
                0.0
            };
            if dj == d && (ccj - cc).abs() <= 1.0e-12 {
                done[j] = true;
                group_idx.push(j);
                group_pairs.push(pairs[j]);
            }
        }
        u_l[..d.min(n)].fill(0.0);
        u_r[..d.min(n)].fill(0.0);
        for t in d..n {
            let xl = pre_l[t - d];
            let xr = pre_r[t - d];
            u_l[t] = xl + cc * xr;
            u_r[t] = xr + cc * xl;
        }
        let eval_grp = |sig: &[f64],
                        is_right: bool,
                        d_out_opt: Option<&[f64]>,
                        mut grad_u_opt: Option<&mut [f64]>| {
            let record = d_out_opt.is_some();
            let mut stepper = KautzChannelStepper::new_at_sample_rate(
                &group_pairs,
                is_right,
                if record { sig.len() } else { 0 },
                sample_rate_hz,
            );
            let mut y = vec![0.0_f64; sig.len()];
            for t in 0..sig.len() {
                y[t] = stepper.step_forward_frame(sig[t], record);
            }
            let Some(d_out) = d_out_opt else {
                return (y, vec![[0.0_f64; 5]; group_pairs.len()]);
            };
            let mut rev = KautzChannelReverseState::new(group_pairs.len());
            for t in (0..sig.len()).rev() {
                let gu_t = rev.step_reverse_frame(&stepper, t, sig[t], d_out[t]);
                if let Some(gu) = grad_u_opt.as_deref_mut() {
                    gu[t] += gu_t;
                }
            }
            (y, rev.finalize(&stepper))
        };
        let (dl, dr) = match d_out_opt {
            Some((l, r)) => (Some(l), Some(r)),
            None => (None, None),
        };
        let (yl_g, k_gl) = if need_adj && grad_pre_opt.is_some() {
            gu_l.fill(0.0);
            eval_grp(&u_l, false, dl, Some(&mut gu_l))
        } else {
            eval_grp(&u_l, false, dl, None)
        };
        let (yr_g, k_gr) = if need_adj && grad_pre_opt.is_some() {
            gu_r.fill(0.0);
            eval_grp(&u_r, true, dr, Some(&mut gu_r))
        } else {
            eval_grp(&u_r, true, dr, None)
        };
        for t in 0..n {
            y_l[t] += yl_g[t];
            y_r[t] += yr_g[t];
        }
        for (pos, &orig_idx) in group_idx.iter().enumerate() {
            grads[orig_idx] = [
                k_gl[pos][0] + k_gr[pos][0],
                k_gl[pos][1] + k_gr[pos][1],
                k_gl[pos][2] + k_gr[pos][2],
                k_gl[pos][3],
                k_gl[pos][4],
                k_gr[pos][3],
                k_gr[pos][4],
            ];
        }
        if let Some((ref mut gpl, ref mut gpr)) = grad_pre_opt {
            for t in d..n {
                gpl[t - d] += gu_l[t] + cc * gu_r[t];
                gpr[t - d] += gu_r[t] + cc * gu_l[t];
            }
        }
    }

    (y_l, y_r, grads)
}
