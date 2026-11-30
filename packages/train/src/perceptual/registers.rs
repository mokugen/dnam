//! Domain 2b `5-View` Multi-Register Filterbank (`Fullband` + 4 uniform `~3.3`-octave $C^1$
//! raised-cosine log-registers) and signed `Skew_amp` / `Skew_slope` evaluation + exact VJP
//! (`ref[qual.uatt.eight-domains]`).

use core::f64::consts::PI;

use crate::error::TrainError;
use crate::losses::fft::{PairedFftWorkspace, Radix2FftPlan, paired_real_forward_unwindowed};

/// Total number of `5-View` asymmetry perspectives (`Fullband` + 4 log-registers).
pub const N_REGISTERS: usize = 5;

/// Number of frequency-domain `C^1` raised-cosine logarithmic registers (`1..=4`).
pub const N_LOG_REGISTERS: usize = 4;

/// Raised-cosine log-frequency taper fraction on each side of a register (`15%`).
pub const REGISTER_SKIRT_FRAC: f64 = 0.15;

/// Default variance stabilizer floor for `Skew_amp` and `Skew_slope`.
pub const SKEW_VAR_EPS: f64 = 1.0e-6;

/// Canonical `(f_lo_hz, f_hi_hz)` pairs for the 4 uniform `~3.3`-octave registers
/// (upper edge of register 3 is clamped to `0.48 * fs` when `fs < 44.1 kHz`).
pub const LOG_REGISTER_BANDS_HZ: [(f64, f64); N_LOG_REGISTERS] = [
    (20.0, 250.0),
    (120.0, 1_500.0),
    (600.0, 6_000.0),
    (2_400.0, 20_000.0),
];

const _: () = assert!(N_REGISTERS == 1 + N_LOG_REGISTERS);
const _: () = assert!(REGISTER_SKIRT_FRAC > 0.0 && REGISTER_SKIRT_FRAC < 0.5);
const _: () = assert!(SKEW_VAR_EPS > 0.0);

/// Precomputed one-sided `C^1` raised-cosine register windows sharing the global FFT grid.
#[derive(Clone, Debug, PartialEq)]
pub struct RegisterBank {
    /// Physical signal length in samples.
    pub sig_len: usize,
    /// Global FFT size (`plan_global.n_fft()`).
    pub n_fft: usize,
    /// Sample rate in Hz.
    pub sample_rate_hz: f64,
    /// One-sided windows (`[4][n_fft / 2 + 1]`) for registers `1..=4`.
    pub windows: [Vec<f64>; N_LOG_REGISTERS],
}

/// Reusable workspace for [`RegisterBank`] paired IFFT extraction and FFT pullback.
#[derive(Clone, Debug)]
pub struct RegisterWorkspace {
    pair_re: Vec<f64>,
    pair_im: Vec<f64>,
    g_re_a: Vec<f64>,
    g_im_a: Vec<f64>,
    g_re_b: Vec<f64>,
    g_im_b: Vec<f64>,
    /// Extracted time-domain views `[0..sig_len]` for the 4 log-registers.
    pub reg_time: [Vec<f64>; N_LOG_REGISTERS],
    /// Accumulated time-domain gradients `[0..sig_len]` for the 4 log-registers.
    pub grad_reg_time: [Vec<f64>; N_LOG_REGISTERS],
    /// Per-view active-sample amplitude skewness `S_amp`.
    pub skew_amp: [f64; N_REGISTERS],
    /// Per-view active-sample slope skewness `S_slope`.
    pub skew_slope: [f64; N_REGISTERS],
    /// Scratch buffer for skewness VJP.
    du_buf: Vec<f64>,
    /// Scratch buffer for sample differences `dx[i] = x[i] - x[i - 1]`.
    dx_buf: Vec<f64>,
    /// Scratch buffer for derivative active masks `mask[i] * mask[i - 1]`.
    dmask_buf: Vec<f64>,
}

impl RegisterWorkspace {
    /// Allocates reusable scratch buffers for `bank`.
    #[must_use]
    pub fn new(bank: &RegisterBank) -> Self {
        let half = bank.n_fft / 2 + 1;
        let sl = bank.sig_len;
        Self {
            pair_re: vec![0.0_f64; bank.n_fft],
            pair_im: vec![0.0_f64; bank.n_fft],
            g_re_a: vec![0.0_f64; half],
            g_im_a: vec![0.0_f64; half],
            g_re_b: vec![0.0_f64; half],
            g_im_b: vec![0.0_f64; half],
            reg_time: core::array::from_fn(|_| vec![0.0_f64; sl]),
            grad_reg_time: core::array::from_fn(|_| vec![0.0_f64; sl]),
            skew_amp: [0.0_f64; N_REGISTERS],
            skew_slope: [0.0_f64; N_REGISTERS],
            du_buf: vec![0.0_f64; sl],
            dx_buf: vec![0.0_f64; sl],
            dmask_buf: vec![0.0_f64; sl],
        }
    }
}

impl RegisterBank {
    /// Constructs one-sided `C^1` raised-cosine log-register windows for `(sig_len, n_fft, sr)`.
    pub fn new(sig_len: usize, n_fft: usize, sample_rate_hz: f64) -> Result<Self, TrainError> {
        if sig_len == 0 || n_fft < 64 || !n_fft.is_power_of_two() || sig_len > n_fft {
            return Err(TrainError::InvalidDimensions {
                context: "RegisterBank::new",
                expected: n_fft.max(64),
                actual: sig_len,
            });
        }
        if !sample_rate_hz.is_finite() || sample_rate_hz < 8_000.0 {
            return Err(TrainError::NonFiniteInput {
                context: "RegisterBank::new(sample_rate_hz)",
            });
        }
        let half = n_fft / 2 + 1;
        let df = sample_rate_hz / (n_fft as f64);
        let mut windows: [Vec<f64>; N_LOG_REGISTERS] =
            core::array::from_fn(|_| vec![0.0_f64; half]);

        for (r, &(f_lo, f_hi_nom)) in LOG_REGISTER_BANDS_HZ.iter().enumerate() {
            let f_hi = f_hi_nom.min(0.48 * sample_rate_hz);
            if f_hi <= f_lo {
                continue;
            }
            let log_lo = f_lo.ln();
            let log_hi = f_hi.ln();
            let span = log_hi - log_lo;
            let taper = REGISTER_SKIRT_FRAC * span;
            for (k, w_slot) in windows[r].iter_mut().enumerate().take(n_fft / 2).skip(1) {
                let f = (k as f64) * df;
                if f <= f_lo || f >= f_hi {
                    continue;
                }
                let lf = f.ln();
                let w = if lf < log_lo + taper {
                    0.5 * (1.0 - (PI * (lf - log_lo) / taper).cos())
                } else if lf > log_hi - taper {
                    0.5 * (1.0 - (PI * (log_hi - lf) / taper).cos())
                } else {
                    1.0
                };
                *w_slot = w;
            }
        }

        Ok(Self {
            sig_len,
            n_fft,
            sample_rate_hz,
            windows,
        })
    }

    /// Extracts the 4 zero-phase log-register time-domain signals from one-sided spectrum
    /// `(spec_re, spec_im)` via 2 paired complex IFFTs into `ws.reg_time[0..4]`.
    pub fn extract_registers(
        &self,
        plan: &Radix2FftPlan,
        spec_re: &[f64],
        spec_im: &[f64],
        ws: &mut RegisterWorkspace,
    ) -> Result<(), TrainError> {
        let half = self.n_fft / 2 + 1;
        if plan.n_fft() != self.n_fft || spec_re.len() != half || spec_im.len() != half {
            return Err(TrainError::InvalidDimensions {
                context: "RegisterBank::extract_registers",
                expected: half,
                actual: spec_re.len().min(spec_im.len()),
            });
        }
        for pair_idx in 0..2 {
            let wa = &self.windows[2 * pair_idx];
            let wb = &self.windows[2 * pair_idx + 1];
            ws.pair_re.fill(0.0);
            ws.pair_im.fill(0.0);
            ws.pair_re[0] = spec_re[0] * wa[0];
            ws.pair_im[0] = spec_re[0] * wb[0];
            ws.pair_re[self.n_fft / 2] = spec_re[self.n_fft / 2] * wa[self.n_fft / 2];
            ws.pair_im[self.n_fft / 2] = spec_re[self.n_fft / 2] * wb[self.n_fft / 2];
            for k in 1..(self.n_fft / 2) {
                let (xr, xi) = (spec_re[k], spec_im[k]);
                let (a, b) = (wa[k], wb[k]);
                let nk = self.n_fft - k;
                ws.pair_re[k] = xr * a - xi * b;
                ws.pair_im[k] = xi * a + xr * b;
                ws.pair_re[nk] = xr * a + xi * b;
                ws.pair_im[nk] = -xi * a + xr * b;
            }
            plan.ifft_in_place(&mut ws.pair_re, &mut ws.pair_im);
            ws.reg_time[2 * pair_idx][..self.sig_len].copy_from_slice(&ws.pair_re[..self.sig_len]);
            ws.reg_time[2 * pair_idx + 1][..self.sig_len]
                .copy_from_slice(&ws.pair_im[..self.sig_len]);
        }
        Ok(())
    }

    /// Pulls time-domain register gradients `ws.grad_reg_time[0..4]` back into one-sided
    /// global spectrum gradients `(grad_spec_re, grad_spec_im)` via 2 paired real FFTs.
    pub fn pullback_registers_to_spec(
        &self,
        plan: &Radix2FftPlan,
        fft_ws: &mut PairedFftWorkspace,
        ws: &mut RegisterWorkspace,
        grad_spec_re: &mut [f64],
        grad_spec_im: &mut [f64],
    ) -> Result<(), TrainError> {
        let half = self.n_fft / 2 + 1;
        if plan.n_fft() != self.n_fft || grad_spec_re.len() != half || grad_spec_im.len() != half {
            return Err(TrainError::InvalidDimensions {
                context: "RegisterBank::pullback_registers_to_spec",
                expected: half,
                actual: grad_spec_re.len().min(grad_spec_im.len()),
            });
        }
        let inv_n = 1.0 / (self.n_fft as f64);
        for pair_idx in 0..2 {
            let ra = &ws.grad_reg_time[2 * pair_idx];
            let rb = &ws.grad_reg_time[2 * pair_idx + 1];
            paired_real_forward_unwindowed(
                plan,
                ra,
                Some(rb),
                fft_ws,
                (&mut ws.g_re_a, &mut ws.g_im_a),
                Some((&mut ws.g_re_b, &mut ws.g_im_b)),
            );
            let wa = &self.windows[2 * pair_idx];
            let wb = &self.windows[2 * pair_idx + 1];
            for k in 0..half {
                let scale = if k == 0 || k == self.n_fft / 2 {
                    inv_n
                } else {
                    2.0 * inv_n
                };
                grad_spec_re[k] += scale * (wa[k] * ws.g_re_a[k] + wb[k] * ws.g_re_b[k]);
                grad_spec_im[k] += scale * (wa[k] * ws.g_im_a[k] + wb[k] * ws.g_im_b[k]);
            }
        }
        Ok(())
    }
}

/// Computes active-sample (`mask`) signed amplitude skewness `S_amp` and slope skewness `S_slope`
/// for a single time-domain view `x`, optionally accumulating exact gradients into `grad_opt`.
pub fn view_skew_loss_and_vjp(
    x: &[f64],
    mask: &[f64],
    targets: (f64, f64),
    eps_var: f64,
    weight: f64,
    ws: &mut RegisterWorkspace,
    mut grad_opt: Option<&mut [f64]>,
) -> (f64, f64, f64) {
    let (tgt_skew, tgt_slope_skew) = targets;
    let n = x.len().min(mask.len());
    if n < 2 {
        return (0.0, 0.0, 0.0);
    }
    let w_sum: f64 = mask[..n].iter().sum();
    if w_sum <= 1.0e-12 {
        return (0.0, 0.0, 0.0);
    }
    let stab_var = eps_var.max(1.0e-18);

    // 1. Amplitude skewness `S_amp(x) = mu_3 / m_2^(3/2)`.
    let mu: f64 = x[..n]
        .iter()
        .zip(&mask[..n])
        .map(|(&v, &m)| v * m)
        .sum::<f64>()
        / w_sum;
    let mut sum_u2 = 0.0_f64;
    let mut sum_u3 = 0.0_f64;
    for i in 0..n {
        let u = x[i] - mu;
        let u2 = u * u;
        sum_u2 += mask[i] * u2;
        sum_u3 += mask[i] * u2 * u;
    }
    let m2 = (sum_u2 / w_sum) + stab_var;
    let m3 = sum_u3 / w_sum;
    let m2_sqrt = m2.sqrt();
    let s_amp = m3 / (m2 * m2_sqrt);

    let d1 = s_amp - tgt_skew;
    let l1 = 0.5 * weight * d1 * d1;
    if let Some(grad) = grad_opt.as_deref_mut()
        && weight != 0.0
    {
        let c1 = 3.0 * weight * d1 / (w_sum * m2);
        let mut du_sum = 0.0_f64;
        for i in 0..n {
            let u = x[i] - mu;
            let du = mask[i] * c1 * (u * u / m2_sqrt - s_amp * u);
            ws.du_buf[i] = du;
            du_sum += du;
        }
        let inv_w = du_sum / w_sum;
        for i in 0..n {
            grad[i] += ws.du_buf[i] - mask[i] * inv_w;
        }
    }

    // 2. Slope skewness `S_slope(dx)` over `dx[i] = x[i] - x[i - 1]`.
    ws.dx_buf[0] = 0.0;
    ws.dmask_buf[0] = 0.0;
    let mut dw_sum = 0.0_f64;
    for i in 1..n {
        ws.dx_buf[i] = x[i] - x[i - 1];
        let dm = mask[i] * mask[i - 1];
        ws.dmask_buf[i] = dm;
        dw_sum += dm;
    }
    if dw_sum <= 1.0e-12 {
        return (l1, s_amp, 0.0);
    }
    let dmu: f64 = (1..n).map(|i| ws.dx_buf[i] * ws.dmask_buf[i]).sum::<f64>() / dw_sum;
    let mut sum_du2 = 0.0_f64;
    let mut sum_du3 = 0.0_f64;
    for i in 1..n {
        let u = ws.dx_buf[i] - dmu;
        let u2 = u * u;
        let dm = ws.dmask_buf[i];
        sum_du2 += dm * u2;
        sum_du3 += dm * u2 * u;
    }
    let dm2 = (sum_du2 / dw_sum) + stab_var;
    let dm3 = sum_du3 / dw_sum;
    let dm2_sqrt = dm2.sqrt();
    let s_slope = dm3 / (dm2 * dm2_sqrt);

    let d2 = s_slope - tgt_slope_skew;
    let l2 = 0.5 * weight * d2 * d2;
    if let Some(grad) = grad_opt
        && weight != 0.0
    {
        let c2 = 3.0 * weight * d2 / (dw_sum * dm2);
        let mut ddu_sum = 0.0_f64;
        for i in 1..n {
            let u = ws.dx_buf[i] - dmu;
            let du = ws.dmask_buf[i] * c2 * (u * u / dm2_sqrt - s_slope * u);
            ws.du_buf[i] = du;
            ddu_sum += du;
        }
        let inv_dw = ddu_sum / dw_sum;
        for i in 1..n {
            let g_dx = ws.du_buf[i] - ws.dmask_buf[i] * inv_dw;
            grad[i] += g_dx;
            grad[i - 1] -= g_dx;
        }
    }

    (l1 + l2, s_amp, s_slope)
}

/// Evaluates `5-View` signed `(Skew_amp, Skew_slope)` across `[Fullband, Reg0..Reg3]`.
pub fn compute_5view_skews(
    bank: &RegisterBank,
    plan: &Radix2FftPlan,
    x_time: &[f64],
    spec_re: &[f64],
    spec_im: &[f64],
    mask: &[f64],
    ws: &mut RegisterWorkspace,
) -> Result<([f64; N_REGISTERS], [f64; N_REGISTERS]), TrainError> {
    bank.extract_registers(plan, spec_re, spec_im, ws)?;
    let (_, a0, s0) = view_skew_loss_and_vjp(x_time, mask, (0.0, 0.0), SKEW_VAR_EPS, 0.0, ws, None);
    ws.skew_amp[0] = a0;
    ws.skew_slope[0] = s0;
    for r in 0..N_LOG_REGISTERS {
        let reg_slice = core::mem::take(&mut ws.reg_time[r]);
        let (_, ar, sr) =
            view_skew_loss_and_vjp(&reg_slice, mask, (0.0, 0.0), SKEW_VAR_EPS, 0.0, ws, None);
        ws.reg_time[r] = reg_slice;
        ws.skew_amp[r + 1] = ar;
        ws.skew_slope[r + 1] = sr;
    }
    Ok((ws.skew_amp, ws.skew_slope))
}

/// Evaluates differentiable `5-View` asymmetry loss against target `(tgt_skew, tgt_slope_skew)`
/// and accumulates exact gradients into `grad_time_out` (fullband) and `(grad_spec_re, grad_spec_im)`
/// (4 log-registers).
pub fn eval_5view_skew_loss_and_vjp(
    bank: &RegisterBank,
    fft_ctx: (&Radix2FftPlan, &mut PairedFftWorkspace),
    signal: (&[f64], &[f64], &[f64]),
    mask: &[f64],
    targets: (&[f64; N_REGISTERS], &[f64; N_REGISTERS]),
    weight_ws: (f64, &mut RegisterWorkspace),
    mut grad_spec_opt: Option<(&mut [f64], &mut [f64], &mut [f64])>,
) -> Result<f64, TrainError> {
    let (plan, fft_ws) = fft_ctx;
    let (x_time, spec_re, spec_im) = signal;
    let (tgt_skew, tgt_slope_skew) = targets;
    let (weight, ws) = weight_ws;
    bank.extract_registers(plan, spec_re, spec_im, ws)?;
    let per_view_w = weight / (N_REGISTERS as f64);

    let (l0, a0, s0) = view_skew_loss_and_vjp(
        x_time,
        mask,
        (tgt_skew[0], tgt_slope_skew[0]),
        SKEW_VAR_EPS,
        per_view_w,
        ws,
        grad_spec_opt.as_mut().map(|(gt, _, _)| &mut **gt),
    );
    ws.skew_amp[0] = a0;
    ws.skew_slope[0] = s0;
    let mut tot = l0;

    let need_grad = grad_spec_opt.is_some();
    for r in 0..N_LOG_REGISTERS {
        let reg_slice = core::mem::take(&mut ws.reg_time[r]);
        let mut grad_reg = if need_grad {
            let mut g = core::mem::take(&mut ws.grad_reg_time[r]);
            g.fill(0.0);
            Some(g)
        } else {
            None
        };
        let (lr, ar, sr) = view_skew_loss_and_vjp(
            &reg_slice,
            mask,
            (tgt_skew[r + 1], tgt_slope_skew[r + 1]),
            SKEW_VAR_EPS,
            per_view_w,
            ws,
            grad_reg.as_deref_mut(),
        );
        ws.reg_time[r] = reg_slice;
        if let Some(g) = grad_reg {
            ws.grad_reg_time[r] = g;
        }
        ws.skew_amp[r + 1] = ar;
        ws.skew_slope[r + 1] = sr;
        tot += lr;
    }

    if let Some((_, gsr, gsi)) = grad_spec_opt {
        bank.pullback_registers_to_spec(plan, fft_ws, ws, gsr, gsi)?;
    }
    Ok(tot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::fft::paired_real_backward_unwindowed;

    fn next_u64(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        2.0 * (((*state >> 11) as f64) / ((1_u64 << 53) as f64)) - 1.0
    }

    #[test]
    fn test_5view_register_linear_adjoint_and_skew_fd() {
        let n = 2_048_usize;
        let sr = 48_000.0_f64;
        let n_fft = 8_192_usize;
        let plan = Radix2FftPlan::new(n_fft).unwrap();
        let mut fft_ws = PairedFftWorkspace::new(n_fft);
        let bank = RegisterBank::new(n, n_fft, sr).unwrap();
        let mut ws = RegisterWorkspace::new(&bank);

        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let x: Vec<f64> = (0..n).map(|_| 0.35 * next_u64(&mut rng)).collect();
        let mask: Vec<f64> = (0..n).map(|i| if i < 1_800 { 1.0 } else { 0.0 }).collect();

        // 1. Linear adjoint identity `<RegFwd(x), y> == <x, RegBwd(y)>` < 1e-13.
        let half = n_fft / 2 + 1;
        let (mut sr_buf, mut si_buf) = (vec![0.0; half], vec![0.0; half]);
        paired_real_forward_unwindowed(
            &plan,
            &x,
            None,
            &mut fft_ws,
            (&mut sr_buf, &mut si_buf),
            None,
        );
        bank.extract_registers(&plan, &sr_buf, &si_buf, &mut ws)
            .unwrap();
        let mut lhs = 0.0_f64;
        for r in 0..N_LOG_REGISTERS {
            for i in 0..n {
                let y = next_u64(&mut rng);
                ws.grad_reg_time[r][i] = y;
                lhs += ws.reg_time[r][i] * y;
            }
        }
        let (mut gsr, mut gsi) = (vec![0.0; half], vec![0.0; half]);
        bank.pullback_registers_to_spec(&plan, &mut fft_ws, &mut ws, &mut gsr, &mut gsi)
            .unwrap();
        let mut gx = vec![0.0_f64; n];
        paired_real_backward_unwindowed(&plan, (&gsr, &gsi), None, &mut fft_ws, &mut gx, None);
        let rhs: f64 = x.iter().zip(&gx).map(|(a, b)| a * b).sum();
        let adj_rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0e-12);
        assert!(
            adj_rel < 1.0e-13,
            "register linear adjoint rel={adj_rel:.3e}"
        );

        // 2. Central FD check on full 5-View Skew_amp + Skew_slope (< 1e-6).
        let tgt_s = [0.2, -0.4, 0.5, -0.3, 0.6];
        let tgt_ss = [-0.5, 0.3, -0.7, 0.8, -1.1];
        gsr.fill(0.0);
        gsi.fill(0.0);
        gx.fill(0.0);
        let l0 = eval_5view_skew_loss_and_vjp(
            &bank,
            (&plan, &mut fft_ws),
            (&x, &sr_buf, &si_buf),
            &mask,
            (&tgt_s, &tgt_ss),
            (1.0, &mut ws),
            Some((&mut gx, &mut gsr, &mut gsi)),
        )
        .unwrap();
        paired_real_backward_unwindowed(&plan, (&gsr, &gsi), None, &mut fft_ws, &mut gx, None);
        assert!(l0 > 0.0);

        let dir: Vec<f64> = (0..n).map(|_| next_u64(&mut rng)).collect();
        let nrm = dir.iter().map(|v| v * v).sum::<f64>().sqrt();
        let dir: Vec<f64> = dir.iter().map(|v| v / nrm).collect();
        let ana: f64 = gx.iter().zip(&dir).map(|(a, b)| a * b).sum();
        let eps = 1.0e-6_f64;
        let xp: Vec<f64> = x.iter().zip(&dir).map(|(a, b)| a + eps * b).collect();
        let xm: Vec<f64> = x.iter().zip(&dir).map(|(a, b)| a - eps * b).collect();
        paired_real_forward_unwindowed(
            &plan,
            &xp,
            None,
            &mut fft_ws,
            (&mut sr_buf, &mut si_buf),
            None,
        );
        let lp = eval_5view_skew_loss_and_vjp(
            &bank,
            (&plan, &mut fft_ws),
            (&xp, &sr_buf, &si_buf),
            &mask,
            (&tgt_s, &tgt_ss),
            (1.0, &mut ws),
            None,
        )
        .unwrap();
        paired_real_forward_unwindowed(
            &plan,
            &xm,
            None,
            &mut fft_ws,
            (&mut sr_buf, &mut si_buf),
            None,
        );
        let lm = eval_5view_skew_loss_and_vjp(
            &bank,
            (&plan, &mut fft_ws),
            (&xm, &sr_buf, &si_buf),
            &mask,
            (&tgt_s, &tgt_ss),
            (1.0, &mut ws),
            None,
        )
        .unwrap();
        let fd = (lp - lm) / (2.0 * eps);
        let rel = (ana - fd).abs() / fd.abs().max(ana.abs()).max(1.0e-12);
        assert!(
            rel < 1.0e-6,
            "5-View FD mismatch: ana={ana} fd={fd} rel={rel:.3e}"
        );

        // 3. Silent mask safety check.
        let zero_mask = vec![0.0_f64; n];
        let (lz, az, sz) =
            view_skew_loss_and_vjp(&x, &zero_mask, (0.5, 0.5), SKEW_VAR_EPS, 1.0, &mut ws, None);
        assert_eq!((lz, az, sz), (0.0, 0.0, 0.0));
        assert!(RegisterBank::new(0, n_fft, sr).is_err());
        assert!(RegisterBank::new(n, n_fft, f64::NAN).is_err());
    }
}
