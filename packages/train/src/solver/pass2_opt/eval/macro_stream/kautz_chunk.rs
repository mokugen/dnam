//! Chunked complex-conjugate `Kautz` modal bank forward and reverse BPTT matching
//! [`crate::solver::pass2_opt::adjoints::eval_kautz_bank_stereo_v4_and_adjoint`] with `O(1)`
//! chunk-boundary `(sr, si)` and `(lam_r, lam_i)` states (`SPEC.md` §3.2).

use core::f64::consts::PI;

use crate::solver::model::KautzPairF64;
use crate::solver::pass2_opt::adjoints::{KAUTZ_R_ZOH_PRE_MAX, kautz_host_onset_delay};

const KAUTZ_R_MIN: f64 = 0.25;
const KAUTZ_R_MAX: f64 = 0.9995;
const KAUTZ_THETA_MAX: f64 = PI - 1.0e-4;
const KAUTZ_THETA_ZOH_MIN: f64 = 1.0e-4;
const KAUTZ_OMR2_MIN_F64: f64 = 1.0e-7;

#[derive(Clone, Copy, Debug)]
struct ResolvedPair {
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

impl ResolvedPair {
    fn new(pair: &KautzPairF64, is_right: bool, rho_vm: f64) -> Self {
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
            let dr = if r_raw > KAUTZ_R_MIN && r_raw < KAUTZ_R_MAX {
                1.0
            } else {
                0.0
            };
            (r_base, th, dr, 1.0)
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

/// Chunk-resumable single-channel complex-conjugate Kautz resonator bank (`<= 32` pairs).
#[derive(Clone, Debug)]
pub(in crate::solver::pass2_opt) struct ChunkedKautzChannel {
    pairs: Vec<ResolvedPair>,
    pub sr: Vec<f64>,
    pub si: Vec<f64>,
}

impl ChunkedKautzChannel {
    #[must_use]
    pub(in crate::solver::pass2_opt) fn new(
        pairs: &[KautzPairF64],
        is_right: bool,
        sample_rate_hz: f64,
    ) -> Self {
        let sr_hz = if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
            sample_rate_hz
        } else {
            48_000.0
        };
        let rho_vm = 48_000.0 / sr_hz;
        let m = pairs.len();
        Self {
            pairs: pairs
                .iter()
                .map(|p| ResolvedPair::new(p, is_right, rho_vm))
                .collect(),
            sr: vec![0.0_f64; m],
            si: vec![0.0_f64; m],
        }
    }

    #[inline]
    pub(in crate::solver::pass2_opt) fn step_frame(&mut self, u_t: f64) -> f64 {
        let mut y_t = 0.0_f64;
        for (k, p) in self.pairs.iter().enumerate() {
            if !p.active {
                continue;
            }
            let nr = p.ar * self.sr[k] - p.ai * self.si[k] + p.bg * u_t;
            let ni = p.ai * self.sr[k] + p.ar * self.si[k];
            self.sr[k] = nr;
            self.si[k] = ni;
            y_t += 2.0 * (p.c_re * nr - p.c_im * ni);
        }
        y_t
    }
}

/// Exact reverse accumulator for [`ChunkedKautzChannel`] supporting chunk-seam `(entry_sr, entry_si)`
/// and reverse `(lam_r, lam_i)` carry across chunks.
#[derive(Clone, Debug)]
pub(in crate::solver::pass2_opt) struct ChunkedKautzReverse {
    pub lam_r: Vec<f64>,
    pub lam_i: Vec<f64>,
    d_ar: Vec<f64>,
    d_ai: Vec<f64>,
    d_bg: Vec<f64>,
    d_cre: Vec<f64>,
    d_cim: Vec<f64>,
}

impl ChunkedKautzReverse {
    #[must_use]
    pub(in crate::solver::pass2_opt) fn new(m: usize) -> Self {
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
    #[allow(clippy::too_many_arguments)]
    fn step_reverse(
        &mut self,
        pairs: &[ResolvedPair],
        prev_r: &[f64],
        prev_i: &[f64],
        cur_r: &[f64],
        cur_i: &[f64],
        u_t: f64,
        d_out_t: f64,
    ) -> f64 {
        let dt2 = 2.0 * d_out_t;
        let mut gu_t = 0.0_f64;
        for (k, p) in pairs.iter().enumerate() {
            if !p.active {
                continue;
            }
            self.d_cre[k] += dt2 * cur_r[k];
            self.d_cim[k] -= dt2 * cur_i[k];
            let adj_r = dt2 * p.c_re + self.lam_r[k];
            let adj_i = -dt2 * p.c_im + self.lam_i[k];
            gu_t += p.bg * adj_r;
            self.d_bg[k] += adj_r * u_t;
            self.d_ar[k] += adj_r * prev_r[k] + adj_i * prev_i[k];
            self.d_ai[k] += adj_i * prev_r[k] - adj_r * prev_i[k];
            self.lam_r[k] = p.ar * adj_r + p.ai * adj_i;
            self.lam_i[k] = -p.ai * adj_r + p.ar * adj_i;
        }
        gu_t
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::solver::pass2_opt) fn step_reverse_with_channel(
        &mut self,
        ch: &ChunkedKautzChannel,
        prev_r: &[f64],
        prev_i: &[f64],
        cur_r: &[f64],
        cur_i: &[f64],
        u_t: f64,
        d_out_t: f64,
    ) -> f64 {
        self.step_reverse(&ch.pairs, prev_r, prev_i, cur_r, cur_i, u_t, d_out_t)
    }

    /// Evaluates reverse chunk `[0..u_chunk.len()]` given `entry_sr, entry_si` before frame `0`.
    pub(in crate::solver::pass2_opt) fn run_reverse_chunk(
        &mut self,
        ch: &ChunkedKautzChannel,
        entry_sr: &[f64],
        entry_si: &[f64],
        u_chunk: &[f64],
        d_out_chunk: &[f64],
        grad_u_out: &mut [f64],
    ) {
        let m = ch.pairs.len();
        let n = u_chunk.len().min(d_out_chunk.len()).min(grad_u_out.len());
        if m == 0 || n == 0 {
            return;
        }
        let mut fwd = ch.clone();
        fwd.sr.copy_from_slice(entry_sr);
        fwd.si.copy_from_slice(entry_si);
        let mut sr_hist = Vec::with_capacity(n * m);
        let mut si_hist = Vec::with_capacity(n * m);
        for &ut in &u_chunk[..n] {
            let _ = fwd.step_frame(ut);
            sr_hist.extend_from_slice(&fwd.sr);
            si_hist.extend_from_slice(&fwd.si);
        }
        for t in (0..n).rev() {
            let cur_b = t * m;
            let (pr, pi): (&[f64], &[f64]) = if t > 0 {
                let pb = (t - 1) * m;
                (&sr_hist[pb..pb + m], &si_hist[pb..pb + m])
            } else {
                (entry_sr, entry_si)
            };
            grad_u_out[t] += self.step_reverse(
                &ch.pairs,
                pr,
                pi,
                &sr_hist[cur_b..cur_b + m],
                &si_hist[cur_b..cur_b + m],
                u_chunk[t],
                d_out_chunk[t],
            );
        }
    }

    #[must_use]
    pub(in crate::solver::pass2_opt) fn finalize(&self, ch: &ChunkedKautzChannel) -> Vec<[f64; 5]> {
        ch.pairs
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

/// Evaluates full `Kautz` bank forward & reverse chunk-by-chunk over `STREAMING_CHUNK_FRAMES`
/// segments (`0` full-clip `[n * 32]` history allocations!).
pub(in crate::solver::pass2_opt) fn eval_kautz_bank_chunked_and_adjoint(
    pre_l: &[f64],
    pre_r: &[f64],
    pairs: &[KautzPairF64],
    sample_rate_hz: f64,
    chunk_frames: usize,
    d_out_opt: Option<(&[f64], &[f64])>,
    mut grad_pre_opt: Option<(&mut [f64], &mut [f64])>,
) -> (Vec<f64>, Vec<f64>, Vec<[f64; 7]>) {
    let n = pre_l.len().min(pre_r.len());
    let m = pairs.len();
    let mut y_l = vec![0.0_f64; n];
    let mut y_r = vec![0.0_f64; n];
    let mut grads = vec![[0.0_f64; 7]; m];
    if n == 0 || m == 0 {
        return (y_l, y_r, grads);
    }
    let ch_len = chunk_frames.max(1);
    let mut done = vec![false; m];
    let need_adj = d_out_opt.is_some();
    let mut u_l = vec![0.0_f64; n];
    let mut u_r = vec![0.0_f64; n];
    let mut gu_l = vec![0.0_f64; if need_adj { n } else { 0 }];
    let mut gu_r = vec![0.0_f64; if need_adj { n } else { 0 }];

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
            u_l[t] = pre_l[t - d] + cc * pre_r[t - d];
            u_r[t] = pre_r[t - d] + cc * pre_l[t - d];
        }

        let eval_chan_chunked = |u: &[f64],
                                 y_acc: &mut [f64],
                                 is_right: bool,
                                 d_out_c: Option<&[f64]>,
                                 mut gu_opt: Option<&mut [f64]>| {
            let mut ch = ChunkedKautzChannel::new(&group_pairs, is_right, sample_rate_hz);
            let num_c = n.div_ceil(ch_len);
            let mut entry_sr = Vec::with_capacity(if d_out_c.is_some() { num_c } else { 0 });
            let mut entry_si = Vec::with_capacity(if d_out_c.is_some() { num_c } else { 0 });
            for c in 0..num_c {
                let s = c * ch_len;
                let e = (s + ch_len).min(n);
                if d_out_c.is_some() {
                    entry_sr.push(ch.sr.clone());
                    entry_si.push(ch.si.clone());
                }
                for t in s..e {
                    y_acc[t] += ch.step_frame(u[t]);
                }
            }
            let Some(d_out) = d_out_c else {
                return vec![[0.0_f64; 5]; group_pairs.len()];
            };
            let mut rev = ChunkedKautzReverse::new(group_pairs.len());
            let mut tmp_gu = vec![0.0_f64; ch_len.min(n)];
            for c in (0..num_c).rev() {
                let s = c * ch_len;
                let e = (s + ch_len).min(n);
                let cl = e - s;
                tmp_gu[..cl].fill(0.0);
                rev.run_reverse_chunk(
                    &ch,
                    &entry_sr[c],
                    &entry_si[c],
                    &u[s..e],
                    &d_out[s..e],
                    &mut tmp_gu[..cl],
                );
                if let Some(gu) = gu_opt.as_deref_mut() {
                    for lt in 0..cl {
                        gu[s + lt] += tmp_gu[lt];
                    }
                }
            }
            rev.finalize(&ch)
        };

        let (dl, dr) = match d_out_opt {
            Some((l, r)) => (Some(l), Some(r)),
            None => (None, None),
        };
        if need_adj {
            gu_l.fill(0.0);
            gu_r.fill(0.0);
        }
        let k_gl = eval_chan_chunked(
            &u_l,
            &mut y_l,
            false,
            dl,
            need_adj.then_some(gu_l.as_mut_slice()),
        );
        let k_gr = eval_chan_chunked(
            &u_r,
            &mut y_r,
            true,
            dr,
            need_adj.then_some(gu_r.as_mut_slice()),
        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::KautzPairF64;
    use crate::solver::pass2_opt::adjoints::eval_kautz_bank_stereo_v4_and_adjoint;

    #[test]
    fn test_kautz_chunked_matches_monolithic_across_onset_and_crossfeed() {
        let n = 385_usize;
        let sr = 96_000.0_f64;
        let pairs = [
            KautzPairF64 {
                r_low: 0.94,
                theta: 0.25,
                b_gamma: 0.35,
                c_re_l: 0.42,
                c_im_l: -0.18,
                c_re_r: -0.21,
                c_im_r: 0.33,
                onset_delay_samp: 0,
                c_cross: 0.0,
            },
            KautzPairF64 {
                r_low: 0.91,
                theta: 0.62,
                b_gamma: 0.28,
                c_re_l: -0.15,
                c_im_l: 0.29,
                c_re_r: 0.38,
                c_im_r: -0.12,
                onset_delay_samp: 11,
                c_cross: -0.35,
            },
        ];
        let pre_l: Vec<f64> = (0..n).map(|t| 0.4 * ((t as f64) * 0.13).sin()).collect();
        let pre_r: Vec<f64> = (0..n).map(|t| -0.3 * ((t as f64) * 0.19).cos()).collect();
        let dl: Vec<f64> = (0..n).map(|t| 0.5 * ((t as f64) * 0.11).cos()).collect();
        let dr: Vec<f64> = (0..n).map(|t| -0.4 * ((t as f64) * 0.23).sin()).collect();

        let mut mono_gl = vec![0.0_f64; n];
        let mut mono_gr = vec![0.0_f64; n];
        let (myl, myr, mg) = eval_kautz_bank_stereo_v4_and_adjoint(
            &pre_l,
            &pre_r,
            &pairs,
            sr,
            Some((&dl, &dr)),
            Some((&mut mono_gl, &mut mono_gr)),
        );

        let mut st_gl = vec![0.0_f64; n];
        let mut st_gr = vec![0.0_f64; n];
        let (syl, syr, sg) = eval_kautz_bank_chunked_and_adjoint(
            &pre_l,
            &pre_r,
            &pairs,
            sr,
            64,
            Some((&dl, &dr)),
            Some((&mut st_gl, &mut st_gr)),
        );

        for i in 0..n {
            assert!((myl[i] - syl[i]).abs() < 1.0e-14);
            assert!((myr[i] - syr[i]).abs() < 1.0e-14);
            assert!((mono_gl[i] - st_gl[i]).abs() < 1.0e-14);
            assert!((mono_gr[i] - st_gr[i]).abs() < 1.0e-14);
        }
        for k in 0..pairs.len() {
            for p in 0..7 {
                assert!((mg[k][p] - sg[k][p]).abs() < 1.0e-13);
            }
        }
    }
}
