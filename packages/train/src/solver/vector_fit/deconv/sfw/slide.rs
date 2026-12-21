//! Continuous-lag `(tau, pole)` atom evaluation (with optional stereo direct-arrival pulse
//! convolution `h_dir` on AR-whitened modal impulse responses), `uplo='U'` Cholesky stereo gain
//! projection, and joint `(g_l, g_r, tau, p)` Gauss–Newton sliding for Sliding Frank-Wolfe (`SFW`)
//! reflection deconvolution (`ADR-0030`, `ref[train.pipeline.physics-probe]`).

use core::f64::consts::TAU;

use crate::linalg::cholesky::solve_uplo_u_cholesky;
use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};

use super::{
    SFW_DARK_TEMPLATE_FC_HZ, SFW_MAX_TEMPLATE_LEN, SFW_MIN_TAP_SEPARATION_HOST,
    SFW_NUM_DAMP_TEMPLATES, SFW_WARM_TEMPLATE_FC_HZ,
};

/// Maximum 1-pole HF damping pole allowed inside SFW continuous sliding.
pub(super) const SFW_MAX_POLE: f64 = 0.96;

/// Buffer capacity for one compactly supported continuous-lag damped atom (`L + 4`).
pub(super) const SFW_ATOM_BUF_LEN: usize = SFW_MAX_TEMPLATE_LEN + 4;

#[derive(Clone, Copy, Debug)]
pub(super) struct DampTemplate {
    pub(super) pole: f64,
    pub(super) inv_norm_sq: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SfwAtom {
    pub(super) tau: f64,
    pub(super) pole: f64,
    pub(super) gain_l: f64,
    pub(super) gain_r: f64,
}

/// Optional reflection-free stereo direct-arrival innovation pulse `h_dir[0..L_dir]` used to
/// convolve SFW atoms cleanly on AR-whitened modal impulse responses.
pub(super) type StereoDirPulse<'a> = Option<(&'a [f64], &'a [f64])>;

/// Evaluated stereo continuous-lag atom `(a_l, a_r)` and exact analytical `(tau, pole)`
/// derivatives over `[start .. start + len)`.
#[derive(Clone, Copy)]
pub(super) struct StereoAtomEval {
    pub(super) start: usize,
    pub(super) len: usize,
    pub(super) al: [f64; SFW_ATOM_BUF_LEN],
    pub(super) ar: [f64; SFW_ATOM_BUF_LEN],
    pub(super) dtl: [f64; SFW_ATOM_BUF_LEN],
    pub(super) dtr: [f64; SFW_ATOM_BUF_LEN],
    pub(super) dpl: [f64; SFW_ATOM_BUF_LEN],
    pub(super) dpr: [f64; SFW_ATOM_BUF_LEN],
}

impl Default for StereoAtomEval {
    fn default() -> Self {
        Self {
            start: 0,
            len: 0,
            al: [0.0; SFW_ATOM_BUF_LEN],
            ar: [0.0; SFW_ATOM_BUF_LEN],
            dtl: [0.0; SFW_ATOM_BUF_LEN],
            dtr: [0.0; SFW_ATOM_BUF_LEN],
            dpl: [0.0; SFW_ATOM_BUF_LEN],
            dpr: [0.0; SFW_ATOM_BUF_LEN],
        }
    }
}

pub(super) fn build_damp_templates(sr: f64) -> [DampTemplate; SFW_NUM_DAMP_TEMPLATES] {
    let make = |fc_opt: Option<f64>| -> DampTemplate {
        match fc_opt {
            None => DampTemplate {
                pole: 0.0,
                inv_norm_sq: 1.0,
            },
            Some(fc) => {
                let fc_c = fc.clamp(80.0, 0.45 * sr);
                let p = (-TAU * fc_c / sr).exp().clamp(0.0, SFW_MAX_POLE);
                let len = SFW_MAX_TEMPLATE_LEN;
                let norm_sq = ((1.0 - p) / (1.0 + p)) * (1.0 - p.powi((2 * len) as i32));
                DampTemplate {
                    pole: p,
                    inv_norm_sq: 1.0 / norm_sq.max(1.0e-12),
                }
            }
        }
    };
    [
        make(None),
        make(Some(SFW_WARM_TEMPLATE_FC_HZ)),
        make(Some(SFW_DARK_TEMPLATE_FC_HZ)),
    ]
}

/// Evaluates Catmull-Rom interpolation weights `w[0..4]` and exact derivatives `dw/dmu[0..4]`
/// matching `erb_grid::hydrate_t_refl_tap_freq_params` identically.
#[inline]
pub(crate) fn catmull_rom_weights_and_derivs(mu: f64) -> ([f64; 4], [f64; 4]) {
    let mu2 = mu * mu;
    let mu3 = mu2 * mu;
    let w = [
        -0.5 * mu + mu2 - 0.5 * mu3,
        1.0 - 2.5 * mu2 + 1.5 * mu3,
        0.5 * mu + 2.0 * mu2 - 1.5 * mu3,
        -0.5 * mu2 + 0.5 * mu3,
    ];
    let dw = [
        -0.5 + 2.0 * mu - 1.5 * mu2,
        -5.0 * mu + 4.5 * mu2,
        0.5 + 4.0 * mu - 4.5 * mu2,
        -mu + 1.5 * mu2,
    ];
    (w, dw)
}

#[inline]
fn conv_trunc(src: &[f64], h: &[f64], len: usize, dst: &mut [f64; SFW_ATOM_BUF_LEN]) {
    let lh = h.len();
    for i in 0..len {
        let mut acc = 0.0_f64;
        let lim = (i + 1).min(lh);
        for j in 0..lim {
            acc += src[i - j] * h[j];
        }
        dst[i] = acc;
    }
}

/// Synthesizes compactly supported continuous-lag atom `a(tau, p)` and exact analytical
/// derivatives `(da/dtau, da/dp)` starting at integer index `start = floor(tau) - 1`.
pub(super) fn eval_atom_and_derivs(
    tau: f64,
    pole: f64,
    n: usize,
    a_buf: &mut [f64; SFW_ATOM_BUF_LEN],
    da_tau_buf: &mut [f64; SFW_ATOM_BUF_LEN],
    da_pole_buf: &mut [f64; SFW_ATOM_BUF_LEN],
) -> (usize, usize) {
    let d_int = (tau.floor() as usize).max(1);
    let mu = (tau - (d_int as f64)).clamp(0.0, 1.0 - 1.0e-12);
    let (w, dw) = catmull_rom_weights_and_derivs(mu);
    let start = d_int - 1;
    let p = pole.clamp(0.0, SFW_MAX_POLE);
    let raw_len = if p <= 1.0e-12 {
        8
    } else {
        (SFW_MAX_TEMPLATE_LEN + 3).min(SFW_ATOM_BUF_LEN)
    };
    let len = raw_len.min(n.saturating_sub(start));
    if len == 0 {
        return (start, 0);
    }

    let one_m_p = 1.0 - p;
    let mut y = 0.0_f64;
    let mut dy_tau = 0.0_f64;
    let mut dy_p = 0.0_f64;
    for k in 0..len {
        let u = if k < 4 { w[k] } else { 0.0 };
        let du = if k < 4 { dw[k] } else { 0.0 };
        let y_next = one_m_p * u + p * y;
        let dy_tau_next = one_m_p * du + p * dy_tau;
        let dy_p_next = -u + y + p * dy_p;
        y = y_next;
        dy_tau = dy_tau_next;
        dy_p = dy_p_next;
        a_buf[k] = y;
        da_tau_buf[k] = dy_tau;
        da_pole_buf[k] = dy_p;
    }
    (start, len)
}

/// Evaluates stereo continuous-lag atom `(a_l, a_r)` and exact `(da/dtau, da/dp)` optionally
/// convolved with the reflection-free direct-arrival pulse `h_dir`.
pub(super) fn eval_stereo_atom(
    tau: f64,
    pole: f64,
    n: usize,
    h_dir: StereoDirPulse<'_>,
    out: &mut StereoAtomEval,
) {
    let mut base_a = [0.0_f64; SFW_ATOM_BUF_LEN];
    let mut base_t = [0.0_f64; SFW_ATOM_BUF_LEN];
    let mut base_p = [0.0_f64; SFW_ATOM_BUF_LEN];
    let (st, raw_len) = eval_atom_and_derivs(tau, pole, n, &mut base_a, &mut base_t, &mut base_p);
    let len = if h_dir.is_some() {
        raw_len.min(32)
    } else {
        raw_len
    };
    out.start = st;
    out.len = len;
    if len == 0 {
        return;
    }
    if let Some((hdl, hdr)) = h_dir {
        conv_trunc(&base_a, hdl, len, &mut out.al);
        conv_trunc(&base_a, hdr, len, &mut out.ar);
        conv_trunc(&base_t, hdl, len, &mut out.dtl);
        conv_trunc(&base_t, hdr, len, &mut out.dtr);
        conv_trunc(&base_p, hdl, len, &mut out.dpl);
        conv_trunc(&base_p, hdr, len, &mut out.dpr);
    } else {
        out.al[..len].copy_from_slice(&base_a[..len]);
        out.ar[..len].copy_from_slice(&base_a[..len]);
        out.dtl[..len].copy_from_slice(&base_t[..len]);
        out.dtr[..len].copy_from_slice(&base_t[..len]);
        out.dpl[..len].copy_from_slice(&base_p[..len]);
        out.dpr[..len].copy_from_slice(&base_p[..len]);
    }
}

/// Computes one joint `(dgl, dgr, dtau, dp)` `4x4` Gauss–Newton step for a single atom against
/// stereo residual slices `res_l, res_r` (with the atom's own contribution already added back).
fn compute_single_atom_4x4_gn_step(
    res_l: &[f64],
    res_r: &[f64],
    ev: &StereoAtomEval,
    gl: f64,
    gr: f64,
) -> Option<[f64; 4]> {
    let mut gram = [0.0_f64; 10];
    let mut rhs = [0.0_f64; 4];
    for k in 0..ev.len {
        let rl = res_l[ev.start + k] - gl * ev.al[k];
        let rr = res_r[ev.start + k] - gr * ev.ar[k];
        let jl = [ev.al[k], 0.0, gl * ev.dtl[k], gl * ev.dpl[k]];
        let jr = [0.0, ev.ar[k], gr * ev.dtr[k], gr * ev.dpr[k]];
        for c in 0..4 {
            rhs[c] += jl[c] * rl + jr[c] * rr;
            let col_off = uplo_u_index(0, c);
            for r in 0..=c {
                gram[col_off + r] += jl[r] * jl[c] + jr[r] * jr[c];
            }
        }
    }
    let ridges = [1.0e-8, 1.0e-8, 1.0e-6, 1.0e-5];
    for (c, &rg) in ridges.iter().enumerate() {
        let idx = uplo_u_index(c, c);
        gram[idx] += (gram[idx] * 1.0e-4).max(rg);
    }
    let sol = solve_uplo_u_cholesky(&gram, &rhs, 1.0e-12).ok()?;
    Some([sol[0], sol[1], sol[2], sol[3]])
}

fn eval_atom_local_reduction(
    res_l: &[f64],
    res_r: &[f64],
    tau: f64,
    pole: f64,
    h_dir: StereoDirPulse<'_>,
    ev: &mut StereoAtomEval,
) -> (f64, f64, f64) {
    let n = res_l.len().min(res_r.len());
    eval_stereo_atom(tau, pole, n, h_dir, ev);
    let (mut aal, mut aar, mut rl, mut rr) = (0.0_f64, 0.0, 0.0, 0.0);
    for k in 0..ev.len {
        let vl = ev.al[k];
        let vr = ev.ar[k];
        aal += vl * vl;
        aar += vr * vr;
        rl += vl * res_l[ev.start + k];
        rr += vr * res_r[ev.start + k];
    }
    let gl = if aal > 1.0e-18 { rl / aal } else { 0.0 };
    let gr = if aar > 1.0e-18 { rr / aar } else { 0.0 };
    let red = gl * rl + gr * rr;
    (red, gl, gr)
}

/// Evaluates all `3` causal damping templates at candidate integer lag `lag_int` with continuous
/// joint `(g_l, g_r, tau, p)` Gauss–Newton sliding and picks `(best_pole, best_tau)` minimizing
/// local stereo residual SSE.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_best_template_and_lag(
    res_l: &[f64],
    res_r: &[f64],
    templates: &[DampTemplate; SFW_NUM_DAMP_TEMPLATES],
    active: &[SfwAtom],
    lag_int: usize,
    min_lag_host: f64,
    max_lag_host: f64,
    h_dir: StereoDirPulse<'_>,
) -> (f64, f64) {
    let mut best_pole = 0.0_f64;
    let mut best_tau = (lag_int as f64).clamp(min_lag_host, max_lag_host);
    let mut best_score = -1.0_f64;
    let mut ev = StereoAtomEval::default();

    for (t_idx, &tmpl) in templates.iter().enumerate() {
        let mut tau = (lag_int as f64).clamp(min_lag_host, max_lag_host);
        let mut pole = tmpl.pole;
        let mut cur_red = -1.0_f64;
        for &off in &[-0.45_f64, -0.15, 0.0, 0.25, 0.55] {
            let cand = ((lag_int as f64) + off).clamp(min_lag_host, max_lag_host);
            if active
                .iter()
                .any(|a| (a.tau - cand).abs() < SFW_MIN_TAP_SEPARATION_HOST)
            {
                continue;
            }
            let (red, _, _) = eval_atom_local_reduction(res_l, res_r, cand, pole, h_dir, &mut ev);
            if red > cur_red {
                cur_red = red;
                tau = cand;
            }
        }

        for _ in 0..5 {
            let (_, gl, gr) = eval_atom_local_reduction(res_l, res_r, tau, pole, h_dir, &mut ev);
            if gl * gl + gr * gr <= 1.0e-14 {
                break;
            }
            let Some(step) = compute_single_atom_4x4_gn_step(res_l, res_r, &ev, gl, gr) else {
                break;
            };
            let dt = step[2].clamp(-0.5, 0.5);
            let dp = if t_idx == 0 && h_dir.is_none() {
                0.0
            } else {
                step[3].clamp(-0.25, 0.25)
            };
            if dt.abs() < 1.0e-4 && dp.abs() < 1.0e-4 {
                break;
            }
            let mut moved = false;
            for &sc in &[1.0_f64, 0.5, 0.25] {
                let cand_tau = (tau + sc * dt).clamp(min_lag_host, max_lag_host);
                let cand_p = (pole + sc * dp).clamp(0.0, SFW_MAX_POLE);
                if active
                    .iter()
                    .any(|a| (a.tau - cand_tau).abs() < SFW_MIN_TAP_SEPARATION_HOST)
                {
                    continue;
                }
                let (red1, _, _) =
                    eval_atom_local_reduction(res_l, res_r, cand_tau, cand_p, h_dir, &mut ev);
                if red1 > cur_red + 1.0e-14 {
                    cur_red = red1;
                    tau = cand_tau;
                    pole = cand_p;
                    moved = true;
                    break;
                }
            }
            if !moved {
                break;
            }
        }

        let score = if pole <= 1.0e-4 && h_dir.is_none() {
            cur_red * 1.005
        } else {
            cur_red
        };
        if score > best_score {
            best_score = score;
            best_pole = if pole < 1.0e-4 { 0.0 } else { pole };
            best_tau = tau;
        }
    }

    (best_pole, best_tau)
}

/// Solves joint exact stereo gains `(gain_l, gain_r)` across all active SFW atoms via `uplo='U'`
/// Cholesky and updates `(res_l, res_r)` to the exact orthogonal residual.
pub(super) fn solve_joint_sfw_gains(
    sig_l: &[f64],
    sig_r: &[f64],
    atoms: &mut [SfwAtom],
    res_l: &mut [f64],
    res_r: &mut [f64],
    h_dir: StereoDirPulse<'_>,
) {
    let m = atoms.len();
    let n = sig_l.len().min(sig_r.len());
    res_l[..n].copy_from_slice(&sig_l[..n]);
    res_r[..n].copy_from_slice(&sig_r[..n]);
    if m == 0 {
        return;
    }

    let mut evals = vec![StereoAtomEval::default(); m];
    for (i, atom) in atoms.iter().enumerate() {
        eval_stereo_atom(atom.tau, atom.pole, n, h_dir, &mut evals[i]);
    }

    let mut gram_l = vec![0.0_f64; uplo_u_packed_len(m)];
    let mut gram_r = vec![0.0_f64; uplo_u_packed_len(m)];
    let mut rhs_l = vec![0.0_f64; m];
    let mut rhs_r = vec![0.0_f64; m];
    for col in 0..m {
        let ec = &evals[col];
        let st_c = ec.start;
        let end_c = st_c + ec.len;
        let (mut rl, mut rr) = (0.0_f64, 0.0);
        for k in 0..ec.len {
            rl += ec.al[k] * sig_l[st_c + k];
            rr += ec.ar[k] * sig_r[st_c + k];
        }
        rhs_l[col] = rl;
        rhs_r[col] = rr;

        let col_off = uplo_u_index(0, col);
        for row in 0..=col {
            let er = &evals[row];
            let st_r = er.start;
            let lo = st_c.max(st_r);
            let hi = end_c.min(st_r + er.len);
            if lo < hi {
                let (mut dl, mut dr) = (0.0_f64, 0.0);
                for idx in lo..hi {
                    dl += er.al[idx - st_r] * ec.al[idx - st_c];
                    dr += er.ar[idx - st_r] * ec.ar[idx - st_c];
                }
                gram_l[col_off + row] = dl;
                gram_r[col_off + row] = dr;
            }
        }
    }

    let mut dmax = 0.0_f64;
    for i in 0..m {
        dmax = dmax
            .max(gram_l[uplo_u_index(i, i)])
            .max(gram_r[uplo_u_index(i, i)]);
    }
    let ridge = (dmax * 1.0e-8).max(1.0e-12);
    if let (Ok(gl), Ok(gr)) = (
        solve_uplo_u_cholesky(&gram_l, &rhs_l, ridge),
        solve_uplo_u_cholesky(&gram_r, &rhs_r, ridge),
    ) {
        for i in 0..m {
            atoms[i].gain_l = gl[i].clamp(-4.0, 4.0);
            atoms[i].gain_r = gr[i].clamp(-4.0, 4.0);
            let ei = &evals[i];
            let gl_i = atoms[i].gain_l;
            let gr_i = atoms[i].gain_r;
            for k in 0..ei.len {
                res_l[ei.start + k] -= gl_i * ei.al[k];
                res_r[ei.start + k] -= gr_i * ei.ar[k];
            }
        }
    }
}

/// Slides each active SFW atom's continuous `(tau, pole, gain_l, gain_r)` via backtracking joint
/// `4x4` Gauss–Newton while strictly enforcing `[min_lag_host, max_lag_host]`, `pole in [0, 0.96]`,
/// and `|tau_i - tau_j| >= SFW_MIN_TAP_SEPARATION_HOST`.
#[allow(clippy::too_many_arguments)]
pub(super) fn slide_atoms_joint_tau_pole_gauss_newton(
    atoms: &mut [SfwAtom],
    res_l: &mut [f64],
    res_r: &mut [f64],
    min_lag_host: f64,
    max_lag_host: f64,
    iters: usize,
    h_dir: StereoDirPulse<'_>,
) {
    let m = atoms.len();
    let n = res_l.len().min(res_r.len());
    if m == 0 || iters == 0 {
        return;
    }

    let mut ev_cur = StereoAtomEval::default();
    let mut ev_try = StereoAtomEval::default();

    for _ in 0..iters {
        let mut max_step = 0.0_f64;
        for i in 0..m {
            let gl0 = atoms[i].gain_l;
            let gr0 = atoms[i].gain_r;
            if gl0 * gl0 + gr0 * gr0 <= 1.0e-12 {
                continue;
            }
            let tau0 = atoms[i].tau;
            let p0 = atoms[i].pole;
            eval_stereo_atom(tau0, p0, n, h_dir, &mut ev_cur);
            if ev_cur.len == 0 {
                continue;
            }

            for k in 0..ev_cur.len {
                res_l[ev_cur.start + k] += gl0 * ev_cur.al[k];
                res_r[ev_cur.start + k] += gr0 * ev_cur.ar[k];
            }

            let mut acc_tau = tau0;
            let mut acc_p = p0;
            let mut acc_gl = gl0;
            let mut acc_gr = gr0;
            let mut acc_ev = ev_cur;

            if let Some(step) = compute_single_atom_4x4_gn_step(res_l, res_r, &ev_cur, gl0, gr0) {
                let dgl = step[0].clamp(-1.0, 1.0);
                let dgr = step[1].clamp(-1.0, 1.0);
                let dt = step[2].clamp(-0.65, 0.65);
                let dp = step[3].clamp(-0.25, 0.25);
                if dt.abs() > 1.0e-5 || dp.abs() > 1.0e-5 {
                    for &scale in &[1.0_f64, 0.5, 0.25] {
                        let cand_tau = (tau0 + scale * dt).clamp(min_lag_host, max_lag_host);
                        let cand_p = (p0 + scale * dp).clamp(0.0, SFW_MAX_POLE);
                        let cand_gl = (gl0 + scale * dgl).clamp(-4.0, 4.0);
                        let cand_gr = (gr0 + scale * dgr).clamp(-4.0, 4.0);
                        let collides = atoms.iter().enumerate().any(|(j, other)| {
                            j != i && (other.tau - cand_tau).abs() < SFW_MIN_TAP_SEPARATION_HOST
                        });
                        if collides {
                            continue;
                        }
                        eval_stereo_atom(cand_tau, cand_p, n, h_dir, &mut ev_try);
                        let lo = ev_cur.start.min(ev_try.start);
                        let hi = (ev_cur.start + ev_cur.len).max(ev_try.start + ev_try.len);
                        let (mut sse_old, mut sse_new) = (0.0_f64, 0.0);
                        for idx in lo..hi {
                            let (v0l, v0r) =
                                if idx >= ev_cur.start && idx < ev_cur.start + ev_cur.len {
                                    (ev_cur.al[idx - ev_cur.start], ev_cur.ar[idx - ev_cur.start])
                                } else {
                                    (0.0, 0.0)
                                };
                            let (v1l, v1r) =
                                if idx >= ev_try.start && idx < ev_try.start + ev_try.len {
                                    (ev_try.al[idx - ev_try.start], ev_try.ar[idx - ev_try.start])
                                } else {
                                    (0.0, 0.0)
                                };
                            let rl0 = res_l[idx] - gl0 * v0l;
                            let rr0 = res_r[idx] - gr0 * v0r;
                            sse_old += rl0 * rl0 + rr0 * rr0;
                            let rl1 = res_l[idx] - cand_gl * v1l;
                            let rr1 = res_r[idx] - cand_gr * v1r;
                            sse_new += rl1 * rl1 + rr1 * rr1;
                        }
                        if sse_new + 1.0e-14 < sse_old {
                            max_step = max_step
                                .max((cand_tau - tau0).abs())
                                .max((cand_p - p0).abs());
                            acc_tau = cand_tau;
                            acc_p = if cand_p < 1.0e-4 { 0.0 } else { cand_p };
                            acc_gl = cand_gl;
                            acc_gr = cand_gr;
                            acc_ev = ev_try;
                            break;
                        }
                    }
                }
            }

            atoms[i].tau = acc_tau;
            atoms[i].pole = acc_p;
            atoms[i].gain_l = acc_gl;
            atoms[i].gain_r = acc_gr;
            for k in 0..acc_ev.len {
                res_l[acc_ev.start + k] -= acc_gl * acc_ev.al[k];
                res_r[acc_ev.start + k] -= acc_gr * acc_ev.ar[k];
            }
        }
        if max_step < 1.0e-4 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_atom_and_derivs_matches_central_fd_for_tau_and_pole() {
        let tau = 42.37_f64;
        let pole = 0.62_f64;
        let n = 128_usize;
        let mut a0 = [0.0; SFW_ATOM_BUF_LEN];
        let mut dt0 = [0.0; SFW_ATOM_BUF_LEN];
        let mut dp0 = [0.0; SFW_ATOM_BUF_LEN];
        let (st, ln) = eval_atom_and_derivs(tau, pole, n, &mut a0, &mut dt0, &mut dp0);
        assert_eq!(st, 41);
        assert!(ln >= 32);

        let eps = 1.0e-6;
        let mut ap = [0.0; SFW_ATOM_BUF_LEN];
        let mut am = [0.0; SFW_ATOM_BUF_LEN];
        let mut tmp1 = [0.0; SFW_ATOM_BUF_LEN];
        let mut tmp2 = [0.0; SFW_ATOM_BUF_LEN];
        let (st_tp, _) = eval_atom_and_derivs(tau + eps, pole, n, &mut ap, &mut tmp1, &mut tmp2);
        let (st_tm, _) = eval_atom_and_derivs(tau - eps, pole, n, &mut am, &mut tmp1, &mut tmp2);
        assert_eq!(st_tp, st);
        assert_eq!(st_tm, st);
        let mut max_dt_err = 0.0_f64;
        for k in 0..ln {
            let fd = (ap[k] - am[k]) / (2.0 * eps);
            max_dt_err = max_dt_err.max((dt0[k] - fd).abs());
        }
        assert!(max_dt_err < 1.0e-6, "da/dtau FD err={max_dt_err:.3e}");

        eval_atom_and_derivs(tau, pole + eps, n, &mut ap, &mut tmp1, &mut tmp2);
        eval_atom_and_derivs(tau, pole - eps, n, &mut am, &mut tmp1, &mut tmp2);
        let mut max_dp_err = 0.0_f64;
        for k in 0..ln {
            let fd = (ap[k] - am[k]) / (2.0 * eps);
            max_dp_err = max_dp_err.max((dp0[k] - fd).abs());
        }
        assert!(max_dp_err < 1.0e-6, "da/dp FD err={max_dp_err:.3e}");
    }
}
