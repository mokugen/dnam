//! Off-`48 kHz` (`44.1 kHz` `Case (b)`, `48 < f_s <= 192 kHz` `HighSrKaiser`, and
//! `> 192 kHz` `CatmullRomFallback`) linear FIR basis mirroring `dnam-vm::ConvolverHighSrFirExt`
//! without its nonlinear DC normalization, plus DC-norm pre-compensation and rank-1 KKT projection
//! (`ref[dsp.zoh.cabinet-fir-onset]`, `ref[train.pipeline.nested-varpro-schur]`).

use core::f64::consts::PI;

use dnam_vm::{CONVOLVER_MAX_FIR_TAPS, ConvolverHighSrMode};

use crate::linalg::cholesky::{solve_factorized_uplo_u, solve_uplo_adaptive_ridge};

/// Canonical `64`-tap gain-bounded fractional first-tap prototype (`44.1 kHz` reference)
/// matching `dnam_vm::graph::convolver::high_sr::sub48k::GAIN_BOUNDED_FIRST_TAP_64_BITS`
/// (`ref[dsp.zoh.cabinet-fir-onset]`).
const GAIN_BOUNDED_FIRST_TAP_64_BITS: [u32; 64] = [
    0x3d6c_9268,
    0x3f83_725f,
    0xbdf0_a4f1,
    0x3dad_b502,
    0xbd9d_a17d,
    0x3d95_380c,
    0xbd94_9c5f,
    0x3d91_792e,
    0xbd91_ce40,
    0x3d8d_d068,
    0xbd8b_eae0,
    0x3d85_3dac,
    0xbd80_189f,
    0x3d6c_7fa0,
    0xbd5b_a083,
    0x3d42_31cb,
    0xbd2b_f99b,
    0x3d0e_88f9,
    0xbcea_4a93,
    0x3cac_58c1,
    0xbc71_4876,
    0x3bf4_c5f0,
    0xbae2_2743,
    0xbb96_2d07,
    0x3c16_34d0,
    0xbc65_add4,
    0x3c8b_7e54,
    0xbca4_d3dc,
    0x3caf_0e76,
    0xbcb9_82b1,
    0x3cb5_d3c2,
    0xbcb2_e27a,
    0x3ca3_932b,
    0xbc96_3f77,
    0x3c7d_c51e,
    0xbc56_5369,
    0x3c1f_d21c,
    0xbbe7_f768,
    0x3b77_5394,
    0xbaa9_8a21,
    0xbacf_4513,
    0x3b66_e3c0,
    0xbbba_af04,
    0x3be2_53a0,
    0xbc07_70ed,
    0x3c0e_a839,
    0xbc18_1cd3,
    0x3c14_420d,
    0xbc13_3bf5,
    0x3c07_4843,
    0xbbfe_526f,
    0x3bdd_6c26,
    0xbbc6_2d29,
    0x3ba3_1dc4,
    0xbb8b_1039,
    0x3b56_8017,
    0xbb2d_823b,
    0x3af6_3e3f,
    0xbaba_d495,
    0x3a6a_e4c8,
    0xba23_1f37,
    0x39a6_0fed,
    0xb943_301a,
    0x386d_c990,
];

const RATE_44K1_F64: f64 = 44_100.0;
const RATE_REF_48K_F64: f64 = 48_000.0;
const RATE_192K_F64: f64 = 192_000.0;
const INV_3900_F64: f64 = 1.0 / (RATE_REF_48K_F64 - RATE_44K1_F64);
const KAISER_BETA_F64: f64 = 8.6;
const KAISER_HALF_WIDTH_F64: f64 = 12.0;
const KAISER_INV_HALF_WIDTH_SQ_F64: f64 = 1.0 / (KAISER_HALF_WIDTH_F64 * KAISER_HALF_WIDTH_F64);
const STAGE3_EXT_FIR_CAP: usize = 2_048;
const DC_NORM_MIN_SUM_VM: f64 = 1.0e-9;
const SAFE_DC_NORM_FLOOR: f64 = 1.0e-4;
const MAX_FIR_COMP_SCALE: f64 = 4.0;
const MIN_FIR_COMP_SCALE: f64 = 0.1;
const MAX_COMPENSATED_FIR_TAP_ABS: f64 = 16.0;
const TIER_EARLY_FIR_TAPS: [usize; 4] = [32, 48, 96, CONVOLVER_MAX_FIR_TAPS];

const _: () = assert!(GAIN_BOUNDED_FIRST_TAP_64_BITS[0] == 0x3d6c_9268);
const _: () = assert!(GAIN_BOUNDED_FIRST_TAP_64_BITS[63] == 0x386d_c990);
const _: () = assert!(TIER_EARLY_FIR_TAPS[0] == 32 && TIER_EARLY_FIR_TAPS[3] == 128);
const _: () = assert!(SAFE_DC_NORM_FLOOR > DC_NORM_MIN_SUM_VM * 1.0e4);
const _: () = assert!(MIN_FIR_COMP_SCALE > 0.0 && MAX_FIR_COMP_SCALE > MIN_FIR_COMP_SCALE);

const fn build_inv_m_sq() -> [f64; 29] {
    let mut out = [0.0_f64; 29];
    let mut m = 1_usize;
    while m <= 28 {
        out[m] = 1.0 / ((m * m) as f64);
        m += 1;
    }
    out
}

const INV_M_SQ: [f64; 29] = build_inv_m_sq();

const fn const_kaiser_i0_f64(z: f64) -> f64 {
    let h2 = 0.25 * z * z;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut m = 1_usize;
    while m <= 28 {
        term *= h2 * INV_M_SQ[m];
        sum += term;
        m += 1;
    }
    sum
}

const KAISER_INV_I0_BETA_F64: f64 = 1.0 / const_kaiser_i0_f64(KAISER_BETA_F64);

#[inline]
fn sinc_f64(x: f64) -> f64 {
    if x.abs() < 1.0e-12 {
        return 1.0;
    }
    let px = PI * x;
    px.sin() / px
}

#[inline]
fn kaiser_window_f64(delta: f64) -> f64 {
    let norm_sq = delta * delta * KAISER_INV_HALF_WIDTH_SQ_F64;
    if norm_sq >= 1.0 {
        return 0.0;
    }
    let rad = (1.0 - norm_sq).max(0.0).sqrt();
    const_kaiser_i0_f64(KAISER_BETA_F64 * rad) * KAISER_INV_I0_BETA_F64
}

/// Returns the `48 kHz` FIR length (`0`, `32`, `48`, `96`, or `128`) passed by `SonaVm` into
/// `ConvolverHighSrFirExt::prepare` for `tier_idx` (`[Lite, Full, Pro, Ultra]`).
#[inline]
#[must_use]
pub(crate) const fn tier_prep_len(tier_idx: usize, active_fir_taps: usize) -> usize {
    if active_fir_taps == 0 {
        return 0;
    }
    let idx = if tier_idx < 3 { tier_idx } else { 3 };
    TIER_EARLY_FIR_TAPS[idx]
}

#[inline]
fn classify_rate_mode(fs_vm: f64) -> ConvolverHighSrMode {
    if !fs_vm.is_finite() || fs_vm <= 0.0 || (fs_vm - RATE_REF_48K_F64).abs() <= 1.0e-6 {
        return ConvolverHighSrMode::Native48k;
    }
    if (RATE_44K1_F64..RATE_REF_48K_F64).contains(&fs_vm) {
        return ConvolverHighSrMode::CaseB;
    }
    if fs_vm > RATE_REF_48K_F64 && fs_vm <= RATE_192K_F64 + 1.0e-6 {
        return ConvolverHighSrMode::HighSrKaiser;
    }
    ConvolverHighSrMode::CatmullRomFallback
}

fn eval_catmull_rom_unit_col(
    tap_idx: usize,
    prep_len: usize,
    out_len: usize,
    rho_vm: f64,
) -> Vec<f64> {
    let in_len = prep_len + 1;
    let max_idx = (in_len - 1) as isize;
    let mut ir = vec![0.0_f64; out_len];
    for (n, dst) in ir.iter_mut().enumerate() {
        let u = (n as f64) * rho_vm;
        let u_floor = u.floor();
        let i_floor = u_floor as isize;
        let a = (u - u_floor) as f32;
        let a2 = a * a;
        let a3 = a2 * a;
        let mut acc = 0.0_f64;
        for (k, wk) in [
            (-1_isize, -0.5 * a3 + a2 - 0.5 * a),
            (0, 1.5 * a3 - 2.5 * a2 + 1.0),
            (1, -1.5 * a3 + 2.0 * a2 + 0.5 * a),
            (2, 0.5 * a3 - 0.5 * a2),
        ] {
            let src = (i_floor + k).clamp(0, max_idx) as usize;
            if src == tap_idx {
                acc += f64::from(wk);
            }
        }
        *dst = rho_vm * acc;
    }
    ir
}

fn eval_case_b_tap1_ir(fs_vm: f64, out_len: usize) -> Vec<f64> {
    let lambda = (RATE_REF_48K_F64 - fs_vm) * INV_3900_F64;
    let mut tap1_diff = [0.0_f32; 63];
    let mut acc = f64::from(f32::from_bits(GAIN_BOUNDED_FIRST_TAP_64_BITS[0]));
    tap1_diff[0] = (lambda * acc) as f32;
    for j in 1..63 {
        acc += f64::from(f32::from_bits(GAIN_BOUNDED_FIRST_TAP_64_BITS[j]));
        tap1_diff[j] = (lambda * (acc - 1.0)) as f32;
    }
    let mut ir = vec![0.0_f64; out_len.max(64)];
    ir[0] = f64::from(tap1_diff[0]);
    ir[1] = 1.0 + f64::from(tap1_diff[1]) - f64::from(tap1_diff[0]);
    for j in 2..63 {
        ir[j] = f64::from(tap1_diff[j]) - f64::from(tap1_diff[j - 1]);
    }
    ir[63] = -f64::from(tap1_diff[62]);
    ir
}

fn eval_kaiser_unit_col(tap_idx: usize, prep_len: usize, out_len: usize, rho_vm: f64) -> Vec<f64> {
    let max_m = (prep_len.saturating_sub(1)) as isize;
    let mut ir = vec![0.0_f64; out_len];
    let m_target = tap_idx as isize;
    for (n, dst) in ir.iter_mut().enumerate() {
        let center = (n as f64) * rho_vm;
        let m_lo = (center - KAISER_HALF_WIDTH_F64).ceil() as isize;
        let m_hi = ((center + KAISER_HALF_WIDTH_F64).floor() as isize).min(max_m);
        if m_target >= m_lo.max(0) && m_target <= m_hi {
            let d = center - (tap_idx as f64);
            *dst = rho_vm * sinc_f64(d) * kaiser_window_f64(d);
        }
    }
    ir
}

/// Returns `(tap_idx_48k, weight_col_idx)` pairs for all FIR columns present in Pass-3 weights
/// at `tier_idx` (`0..=3`) given `active_taps`.
#[must_use]
pub(crate) fn fir_tap_col_map(tier_idx: usize, active_taps: usize) -> Vec<(usize, usize)> {
    let capped = active_taps.min(CONVOLVER_MAX_FIR_TAPS);
    let lite_fir = capped.min(32);
    let full_fir = capped.saturating_sub(32).min(16);
    let pro_fir = capped.saturating_sub(48).min(48);
    let ultra_fir = capped.saturating_sub(96).min(32);
    let tier_defs = [
        (16_usize, 0..lite_fir),
        (8_usize, 32..(32 + full_fir)),
        (8_usize, 48..(48 + pro_fir)),
        (8_usize, 96..(96 + ultra_fir)),
    ];
    let mut pairs = Vec::with_capacity(capped);
    let mut col = 2_usize;
    for (t, (lanes, fir_range)) in tier_defs.into_iter().enumerate() {
        if t > tier_idx {
            break;
        }
        col += lanes * 3;
        for tap_idx in fir_range {
            pairs.push((tap_idx, col));
            col += 1;
        }
    }
    pairs
}

/// Extracts `48 kHz` FIR tap weights from a Pass-3 tier weight vector into a `[0..capped]` slice.
#[must_use]
pub(crate) fn extract_fir_taps_from_weights(
    weights: &[f64],
    tier_idx: usize,
    active_taps: usize,
) -> Vec<f64> {
    let capped = active_taps.min(CONVOLVER_MAX_FIR_TAPS);
    let mut fir = vec![0.0_f64; capped];
    for (tap_idx, col) in fir_tap_col_map(tier_idx, capped) {
        if let Some(&w) = weights.get(col)
            && tap_idx < capped
        {
            fir[tap_idx] = w;
        }
    }
    fir
}

/// Evaluates the exact KKT constraint vector `c` (`c[col] = col_dc_sum[tap] - 1.0`) over mapped
/// `(tap_idx, weight_col_idx)` entries.
#[must_use]
fn build_dc_constraint_vector(
    col_dc_sums: &[f64],
    dc_start: usize,
    prep_len: usize,
    dim: usize,
    tap_cols: &[(usize, usize)],
) -> Option<Vec<f64>> {
    let mut c_vec = vec![0.0_f64; dim];
    let mut has_nz = false;
    for &(tap_idx, col) in tap_cols {
        if tap_idx >= dc_start && tap_idx < prep_len && col < dim {
            let ck = col_dc_sums[tap_idx] - 1.0;
            c_vec[col] = ck;
            if ck.abs() > 1.0e-12 {
                has_nz = true;
            }
        }
    }
    has_nz.then_some(c_vec)
}

/// Linear host-rate impulse basis for `48 kHz` FIR columns `[0..prep_len]` matching
/// `dnam_vm::ConvolverHighSrFirExt` without its nonlinear DC-normalization factor.
#[derive(Clone, Debug)]
pub struct HostFirLinearBasis {
    #[cfg(test)]
    sample_rate_hz: f64,
    prep_len: usize,
    mode: ConvolverHighSrMode,
    dc_start: usize,
    out_len: usize,
    kernels: Vec<Vec<f64>>,
    col_dc_sums: Vec<f64>,
}

impl HostFirLinearBasis {
    /// Builds the linear host-rate basis kernels for `(sample_rate_hz, prep_len)`.
    #[must_use]
    pub fn new(sample_rate_hz: f64, prep_len: usize) -> Self {
        let clamped_prep = prep_len.min(CONVOLVER_MAX_FIR_TAPS);
        let mode = classify_rate_mode(sample_rate_hz);
        if clamped_prep == 0 || matches!(mode, ConvolverHighSrMode::Native48k) {
            let mut kernels = Vec::with_capacity(clamped_prep);
            for k in 0..clamped_prep {
                let mut ir = vec![0.0_f64; k + 1];
                ir[k] = 1.0;
                kernels.push(ir);
            }
            return Self {
                #[cfg(test)]
                sample_rate_hz: if sample_rate_hz.is_finite() && sample_rate_hz > 0.0 {
                    sample_rate_hz
                } else {
                    RATE_REF_48K_F64
                },
                prep_len: clamped_prep,
                mode: ConvolverHighSrMode::Native48k,
                dc_start: clamped_prep,
                out_len: clamped_prep,
                kernels,
                col_dc_sums: vec![1.0; clamped_prep],
            };
        }

        let rho_vm = RATE_REF_48K_F64 / sample_rate_hz;
        let out_len = match mode {
            ConvolverHighSrMode::CaseB => clamped_prep.max(64),
            ConvolverHighSrMode::HighSrKaiser | ConvolverHighSrMode::CatmullRomFallback => {
                (((clamped_prep as f64) * sample_rate_hz / RATE_REF_48K_F64).ceil() as usize)
                    .clamp(clamped_prep, STAGE3_EXT_FIR_CAP)
            }
            ConvolverHighSrMode::Native48k => clamped_prep,
        };
        let dc_start = if matches!(mode, ConvolverHighSrMode::CaseB) {
            2.min(clamped_prep)
        } else {
            0
        };

        let mut kernels = Vec::with_capacity(clamped_prep);
        let mut col_dc_sums = Vec::with_capacity(clamped_prep);
        for k in 0..clamped_prep {
            let ir = match mode {
                ConvolverHighSrMode::CaseB => {
                    if k == 0 {
                        vec![1.0]
                    } else if k == 1 {
                        eval_case_b_tap1_ir(sample_rate_hz, 64)
                    } else {
                        eval_catmull_rom_unit_col(k, clamped_prep, clamped_prep, rho_vm)
                    }
                }
                ConvolverHighSrMode::HighSrKaiser => {
                    eval_kaiser_unit_col(k, clamped_prep, out_len, rho_vm)
                }
                ConvolverHighSrMode::CatmullRomFallback => {
                    eval_catmull_rom_unit_col(k, clamped_prep, out_len, rho_vm)
                }
                ConvolverHighSrMode::Native48k => unreachable!(),
            };
            let dc: f64 = ir.iter().sum();
            col_dc_sums.push(dc);
            kernels.push(ir);
        }

        Self {
            #[cfg(test)]
            sample_rate_hz,
            prep_len: clamped_prep,
            mode,
            dc_start,
            out_len,
            kernels,
            col_dc_sums,
        }
    }

    /// Returns `true` when the configured host rate matches native `48 kHz`.
    #[inline]
    #[must_use]
    pub const fn is_native_48k(&self) -> bool {
        matches!(self.mode, ConvolverHighSrMode::Native48k)
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }

    #[inline]
    #[must_use]
    pub(crate) const fn prep_len(&self) -> usize {
        self.prep_len
    }

    #[inline]
    #[must_use]
    pub(crate) const fn out_len(&self) -> usize {
        self.out_len
    }

    #[inline]
    #[must_use]
    pub(crate) fn kernel(&self, tap_idx: usize) -> Option<&[f64]> {
        self.kernels.get(tap_idx).map(Vec::as_slice)
    }

    /// Evaluates the exact host-rate impulse response matching `ConvolverHighSrFirExt`
    /// (including `f32` rounding and VM DC normalization).
    #[must_use]
    pub(crate) fn vm_equivalent_host_ir(&self, taps_48k: &[f64]) -> Vec<f64> {
        let k_end = taps_48k.len().min(self.prep_len);
        if self.is_native_48k() {
            return (0..k_end)
                .map(|k| {
                    let v = taps_48k[k];
                    if v.is_finite() { v } else { 0.0 }
                })
                .collect();
        }
        let dense_len = if matches!(self.mode, ConvolverHighSrMode::CaseB) {
            self.prep_len.max(64)
        } else {
            self.out_len
        };
        let mut out = vec![0.0_f64; dense_len.max(1)];
        for (k, &w) in taps_48k[..k_end].iter().enumerate().take(self.dc_start) {
            let w_32 = if w.is_finite() {
                f64::from((w as f32).clamp(-16.0, 16.0))
            } else {
                0.0
            };
            if w_32 == 0.0 {
                continue;
            }
            for (dst, &hk) in out.iter_mut().zip(&self.kernels[k]) {
                *dst += w_32 * hk;
            }
        }
        let mut s_in_tail = 0.0_f64;
        let mut dense_tail = vec![0.0_f64; dense_len];
        for (k, &w) in taps_48k[..k_end].iter().enumerate().skip(self.dc_start) {
            let w_32 = if w.is_finite() {
                f64::from((w as f32).clamp(-16.0, 16.0))
            } else {
                0.0
            };
            s_in_tail += w_32;
            if w_32 == 0.0 {
                continue;
            }
            for (dst, &hk) in dense_tail.iter_mut().zip(&self.kernels[k]) {
                *dst += w_32 * hk;
            }
        }
        let s_out_tail: f64 = dense_tail.iter().map(|&v| f64::from(v as f32)).sum();
        let m_dc = if s_in_tail.abs() > DC_NORM_MIN_SUM_VM && s_out_tail.abs() > DC_NORM_MIN_SUM_VM
        {
            s_in_tail / s_out_tail
        } else {
            1.0
        };
        for (dst, &dt) in out.iter_mut().zip(&dense_tail) {
            *dst += f64::from((m_dc * f64::from(dt as f32)) as f32);
        }
        out
    }

    /// Convolves `input` with the linear host-rate impulse of `48 kHz` FIR column `tap_idx`.
    #[must_use]
    pub fn convolve_column(&self, tap_idx: usize, input: &[f64]) -> Vec<f64> {
        let n = input.len();
        let mut out = vec![0.0_f64; n];
        let Some(ir) = self.kernels.get(tap_idx) else {
            return out;
        };
        for (h_idx, &coeff) in ir.iter().enumerate() {
            if coeff == 0.0 || h_idx >= n {
                continue;
            }
            for t in h_idx..n {
                out[t] += coeff * input[t - h_idx];
            }
        }
        out
    }

    /// Synthesizes the linear host-rate FIR impulse response for `48 kHz` tap weights without DC norm.
    #[must_use]
    pub(crate) fn host_ir_for_weights(&self, weights_48k: &[f64]) -> Vec<f64> {
        let mut ir_out = vec![0.0_f64; self.out_len.max(1)];
        let k_end = weights_48k.len().min(self.kernels.len());
        for (k, &w) in weights_48k[..k_end].iter().enumerate() {
            if !w.is_finite() || w == 0.0 {
                continue;
            }
            for (dst, &hk) in ir_out.iter_mut().zip(&self.kernels[k]) {
                *dst += w * hk;
            }
        }
        ir_out
    }

    fn eval_unnormalized_sums_f32(&self, taps: &[f64], scale: f64, k_end: usize) -> (f64, f64) {
        let dense_len = if matches!(self.mode, ConvolverHighSrMode::CaseB) {
            self.prep_len
        } else {
            self.out_len
        };
        let mut s_in_32 = 0.0_f64;
        let mut dense = vec![0.0_f64; dense_len];
        for (k, &w) in taps.iter().enumerate().take(k_end) {
            let scaled = if k >= self.dc_start { w * scale } else { w };
            let w_32 = f64::from(scaled as f32);
            if k >= self.dc_start {
                s_in_32 += w_32;
                for (dst, &hk) in dense.iter_mut().zip(&self.kernels[k]) {
                    *dst += w_32 * hk;
                }
            }
        }
        let s_out_32: f64 = dense.iter().map(|&v| f64::from(v as f32)).sum();
        (s_in_32, s_out_32)
    }

    /// Pre-compensates `fir_taps[dc_start..k_end]` by `s_out / s_in` so `SonaVm`'s nonlinear DC
    /// normalization evaluates to `m_dc == 1.0`, matching the linear Pass-3 basis (`true` if safe).
    pub fn compensate_fir_for_vm_dc_norm(&self, fir_taps: &mut [f64], active_taps: usize) -> bool {
        if self.is_native_48k() || self.prep_len == 0 || active_taps <= self.dc_start {
            return true;
        }
        let k_end = active_taps.min(fir_taps.len()).min(self.prep_len);
        let mut s_in = 0.0_f64;
        let mut s_out = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for (k, &w) in fir_taps.iter().enumerate().take(k_end).skip(self.dc_start) {
            if !w.is_finite() {
                return false;
            }
            s_in += w;
            s_out += w * self.col_dc_sums[k];
            max_abs = max_abs.max(w.abs());
        }

        if s_in.abs() <= 1.0e-12 {
            let (s_in_32, _) = self.eval_unnormalized_sums_f32(fir_taps, 1.0, k_end);
            return s_in_32.abs() <= DC_NORM_MIN_SUM_VM;
        }
        if (s_in - s_out).abs() <= 1.0e-7 {
            let (s_in_32, s_out_32) = self.eval_unnormalized_sums_f32(fir_taps, 1.0, k_end);
            if s_in_32.abs() <= DC_NORM_MIN_SUM_VM
                || (s_in_32 * s_out_32 > 0.0 && ((s_in_32 / s_out_32) - 1.0).abs() <= 0.02)
            {
                return true;
            }
        }

        if s_in * s_out <= 0.0
            || s_in.abs() <= SAFE_DC_NORM_FLOOR
            || s_out.abs() <= SAFE_DC_NORM_FLOOR
        {
            return false;
        }
        let scale = s_out / s_in;
        if !scale.is_finite()
            || !(MIN_FIR_COMP_SCALE..=MAX_FIR_COMP_SCALE).contains(&scale)
            || max_abs * scale > MAX_COMPENSATED_FIR_TAP_ABS
        {
            return false;
        }

        let (s_in_32, s_out_32) = self.eval_unnormalized_sums_f32(fir_taps, scale, k_end);
        if s_in_32 * s_out_32 <= 0.0
            || s_in_32.abs() <= SAFE_DC_NORM_FLOOR
            || s_out_32.abs() <= SAFE_DC_NORM_FLOOR
        {
            return false;
        }

        for w in fir_taps[self.dc_start..k_end].iter_mut() {
            *w *= scale;
        }
        true
    }

    fn apply_kkt_projection(&self, sol: &mut [f64], vec_inv_c: &[f64], c_vec: &[f64]) -> bool {
        let denom: f64 = c_vec.iter().zip(vec_inv_c).map(|(c, v)| c * v).sum();
        if !denom.is_finite() || denom <= 1.0e-15 {
            return false;
        }
        let c_dot_w: f64 = c_vec.iter().zip(sol.iter()).map(|(c, w)| c * w).sum();
        if !c_dot_w.is_finite() {
            return false;
        }
        let alpha = c_dot_w / denom;
        for (w, &v) in sol.iter_mut().zip(vec_inv_c) {
            *w -= alpha * v;
        }
        true
    }

    /// Enforces `s_out(w) - s_in(w) == 0` via exact rank-1 KKT projection `w <- w - alpha * G^{-1} c`
    /// using an already-factored `uplo='U'` Cholesky upper factor `r_upper`.
    pub(crate) fn dc_constraint_vector_and_enforce(
        &self,
        sol: &mut [f64],
        r_upper: &[f64],
        dim: usize,
        tap_cols: &[(usize, usize)],
    ) -> bool {
        if self.is_native_48k() || sol.len() < dim {
            return true;
        }
        let Some(c_vec) = build_dc_constraint_vector(
            &self.col_dc_sums,
            self.dc_start,
            self.prep_len,
            dim,
            tap_cols,
        ) else {
            return true;
        };
        let Ok(v) = solve_factorized_uplo_u(dim, r_upper, &c_vec) else {
            return false;
        };
        self.apply_kkt_projection(&mut sol[..dim], &v, &c_vec)
    }

    /// Gram-backed variant of [`Self::dc_constraint_vector_and_enforce`] for unfactored `uplo='U'` grams.
    pub fn dc_constraint_vector_and_enforce_with_gram(
        &self,
        sol: &mut [f64],
        gram_uplo: &[f64],
        dim: usize,
        tap_cols: &[(usize, usize)],
    ) -> bool {
        if self.is_native_48k() || sol.len() < dim {
            return true;
        }
        let Some(c_vec) = build_dc_constraint_vector(
            &self.col_dc_sums,
            self.dc_start,
            self.prep_len,
            dim,
            tap_cols,
        ) else {
            return true;
        };
        let Ok((v, _)) = solve_uplo_adaptive_ridge(dim, gram_uplo, &c_vec, &[], None, 1.0e-8)
        else {
            return false;
        };
        self.apply_kkt_projection(&mut sol[..dim], &v, &c_vec)
    }
}

/// Ensures `sol`'s FIR taps can be pre-compensated for `SonaVm` DC-norm cleanly, enforcing
/// rank-1 KKT projection (`s_out == s_in`) against `gram_uplo` whenever needed.
pub(crate) fn ensure_weights_fir_vm_dc_safe(
    sr_hz: f64,
    tier_idx: usize,
    active_taps: usize,
    sol: &mut [f64],
    gram_uplo: &[f64],
    dim: usize,
) {
    if active_taps == 0 || (sr_hz - RATE_REF_48K_F64).abs() <= 1.0e-6 {
        return;
    }
    let basis = HostFirLinearBasis::new(sr_hz, tier_prep_len(tier_idx, active_taps));
    let mut fir = extract_fir_taps_from_weights(sol, tier_idx, active_taps);
    if !basis.compensate_fir_for_vm_dc_norm(&mut fir, active_taps) {
        let tap_cols = fir_tap_col_map(tier_idx, active_taps);
        let _ = basis.dc_constraint_vector_and_enforce_with_gram(sol, gram_uplo, dim, &tap_cols);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::cholesky::factorize_uplo_u_cholesky;
    use crate::wide_gram::{uplo_u_index, uplo_u_packed_len};
    use dnam_vm::ConvolverHighSrFirExt;

    fn run_vm_impulse_response(taps_48k: &[f64], sr_hz: f64, prep_len: usize) -> Vec<f64> {
        let mut fir_f32 = vec![0.0_f32; prep_len];
        for (dst, &src) in fir_f32.iter_mut().zip(taps_48k.iter()) {
            *dst = src as f32;
        }
        let mut ext = ConvolverHighSrFirExt::new_owned_for_rate(sr_hz, false).unwrap();
        ext.prepare(&fir_f32, &fir_f32, sr_hz, false).unwrap();
        let n_out = ext.out_len().max(64);
        let mut ir = Vec::with_capacity(n_out);
        for t in 0..n_out {
            let x = if t == 0 { 1.0_f32 } else { 0.0_f32 };
            let ((el, _), _) = ext.step_frame(x, x);
            ir.push(f64::from(el));
        }
        ir
    }

    fn nesr_db(ref_ir: &[f64], test_ir: &[f64]) -> f64 {
        let len = ref_ir.len().min(test_ir.len());
        let sig: f64 = ref_ir[..len].iter().map(|v| v * v).sum();
        let err: f64 = ref_ir[..len]
            .iter()
            .zip(&test_ir[..len])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        10.0 * (err.max(1.0e-20) / sig.max(1.0e-20)).log10()
    }

    #[test]
    fn test_host_fir_linear_basis_matches_vm_across_sample_rates() {
        let rates = [44_100.0, 96_000.0, 192_000.0, 384_000.0];
        let prep_len = 128_usize;

        let mut multi_tap = vec![0.0_f64; 48];
        multi_tap[0] = 0.35;
        multi_tap[1] = -0.22;
        multi_tap[2] = 0.18;
        multi_tap[5] = -0.09;
        multi_tap[14] = 0.14;
        multi_tap[47] = -0.06;

        let mut unit_tap0 = vec![0.0_f64; 32];
        unit_tap0[0] = 0.75;

        let mut zero_dc = vec![0.0_f64; 32];
        zero_dc[2] = 0.5;
        zero_dc[3] = -0.5;

        for &sr in &rates {
            let basis = HostFirLinearBasis::new(sr, prep_len);
            assert!(!basis.is_native_48k());
            assert_eq!(basis.sample_rate_hz(), sr);
            assert_eq!(basis.prep_len(), prep_len);

            for (label, taps) in [
                ("multi_tap", &multi_tap),
                ("unit_tap0", &unit_tap0),
                ("zero_dc", &zero_dc),
            ] {
                let expected_ir = basis.host_ir_for_weights(taps);
                let mut comp = taps.clone();
                assert!(
                    basis.compensate_fir_for_vm_dc_norm(&mut comp, taps.len()),
                    "{label} @ {sr} should compensate safely"
                );
                let vm_ir = run_vm_impulse_response(&comp, sr, prep_len);
                let db = nesr_db(&expected_ir, &vm_ir);
                assert!(
                    db < -100.0,
                    "{label} @ {sr} Hz parity db={db:.2} >= -100 dB"
                );
            }
        }

        let b48 = HostFirLinearBasis::new(48_000.0, 32);
        assert!(b48.is_native_48k());
        let mut t48 = vec![0.4, -0.2];
        assert!(b48.compensate_fir_for_vm_dc_norm(&mut t48, 2));
        assert_eq!(t48, vec![0.4, -0.2]);
        assert_eq!(tier_prep_len(0, 0), 0);
        assert_eq!(tier_prep_len(0, 8), 32);
        assert_eq!(tier_prep_len(1, 36), 48);
        assert_eq!(tier_prep_len(2, 72), 96);
        assert_eq!(tier_prep_len(3, 48), 128);
    }

    #[test]
    fn test_host_fir_dc_kkt_projection_enforces_vm_parity_on_opposed_dc() {
        let sr = 96_000.0;
        let prep_len = 48_usize;
        let active_taps = 48_usize;
        let basis = HostFirLinearBasis::new(sr, prep_len);

        // Construct FIR weights whose linear basis sum `s_out` opposes raw `s_in` (`s_in * s_out < 0`):
        // tap 0..47 weights chosen with near-zero `s_in` and tiny opposite `s_out`.
        let k0 = basis
            .col_dc_sums
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let k1 = basis
            .col_dc_sums
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_ne!(k0, k1);

        let mut opposed = vec![0.0_f64; active_taps];
        let c0 = basis.col_dc_sums[k0];
        let c1 = basis.col_dc_sums[k1];
        // Choose w0 = 1.0, w1 = -(c0 + c1) / (2 * c1) -> wait, solve midpoint of -1 and -c0/c1:
        let ratio = c0 / c1;
        let mid_neg = -0.5 * (1.0 + ratio);
        opposed[k0] = 1.0;
        opposed[k1] = mid_neg;
        assert!(
            !basis.compensate_fir_for_vm_dc_norm(&mut opposed, active_taps),
            "opposed-DC taps must reject naive scaling and require KKT"
        );

        let dim = active_taps;
        let mut gram = vec![0.0_f64; uplo_u_packed_len(dim)];
        for j in 0..dim {
            gram[uplo_u_index(j, j)] = 1.0;
        }
        let r_upper = factorize_uplo_u_cholesky(dim, &gram, 1.0e-12).unwrap();
        let mut sol_kkt = opposed.clone();
        let tap_cols: Vec<(usize, usize)> = (0..active_taps).map(|k| (k, k)).collect();
        assert!(basis.dc_constraint_vector_and_enforce(&mut sol_kkt, &r_upper, dim, &tap_cols));
        let expected_ir = basis.host_ir_for_weights(&sol_kkt);
        let vm_ir = run_vm_impulse_response(&sol_kkt, sr, prep_len);
        let db = nesr_db(&expected_ir, &vm_ir);
        assert!(
            db < -100.0,
            "KKT-projected FIR @ {sr} Hz parity db={db:.2} >= -100 dB"
        );
    }
}
