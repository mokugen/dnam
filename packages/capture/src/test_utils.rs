//! `#[cfg(test)]` multi-rate `4x` TPT SVF oversampling test helper for `dnam-capture` unit tests
//! (keeps `packages/capture/src/` self-contained with zero external fixture dependencies).

use core::f64::consts::PI;

const fn const_sin_cos_f64(x: f64) -> (f64, f64) {
    let k_real = x * core::f64::consts::FRAC_2_PI;
    let k = if k_real >= 0.0 {
        (k_real + 0.5) as i64
    } else {
        (k_real - 0.5) as i64
    };
    let r = x - (k as f64) * core::f64::consts::FRAC_PI_2;
    let r2 = r * r;
    let mut sin_term = r;
    let mut sin_sum = r;
    let mut n = 1_u32;
    while n <= 10 {
        sin_term = -sin_term * r2 / ((2 * n) * (2 * n + 1)) as f64;
        sin_sum += sin_term;
        n += 1;
    }
    let mut cos_term = 1.0_f64;
    let mut cos_sum = 1.0_f64;
    let mut m = 1_u32;
    while m <= 10 {
        cos_term = -cos_term * r2 / ((2 * m - 1) * (2 * m)) as f64;
        cos_sum += cos_term;
        m += 1;
    }
    match k & 3 {
        0 => (sin_sum, cos_sum),
        1 => (cos_sum, -sin_sum),
        2 => (-sin_sum, -cos_sum),
        _ => (-cos_sum, sin_sum),
    }
}

const fn const_tan_f64(x: f64) -> f64 {
    let (s, c) = const_sin_cos_f64(x);
    s / c
}

const fn const_butter_two_r(order: usize, k: usize) -> f64 {
    let angle = ((2 * k + 1) as f64) * PI / ((2 * order) as f64);
    2.0 * const_sin_cos_f64(angle).0
}

const BUTTER4_TWO_R: [f64; 2] = [const_butter_two_r(4, 0), const_butter_two_r(4, 1)];
const BUTTER8_TWO_R: [f64; 4] = [
    const_butter_two_r(8, 0),
    const_butter_two_r(8, 1),
    const_butter_two_r(8, 2),
    const_butter_two_r(8, 3),
];
const AA_SVF_G: f64 = const_tan_f64(PI * 0.475 / 4.0);
const ZOH_DROOP_COMP_CURR: f64 = 1.185;
const ZOH_DROOP_COMP_PREV: f64 = ZOH_DROOP_COMP_CURR - 1.0;

const _: () = assert!(BUTTER4_TWO_R[0] < BUTTER4_TWO_R[1] && BUTTER4_TWO_R[1] < 2.0);
const _: () = assert!(BUTTER8_TWO_R[0] < BUTTER8_TWO_R[3] && BUTTER8_TWO_R[3] < 2.0);
const _: () = assert!(AA_SVF_G > 0.39 && AA_SVF_G < 0.40);

#[inline]
fn flush_subnormal_f64(x: f64) -> f64 {
    if x.abs() < f64::MIN_POSITIVE { 0.0 } else { x }
}

#[inline]
fn step_butter_svf_lp<const STAGES: usize>(
    x: f64,
    two_rs: &[f64; STAGES],
    state: &mut [[f64; 2]; STAGES],
) -> f64 {
    let mut sig = x;
    for (stage, &two_r) in state.iter_mut().zip(two_rs) {
        let a1 = 1.0 / (1.0 + AA_SVF_G * (AA_SVF_G + two_r));
        let a2 = AA_SVF_G * a1;
        let a3 = AA_SVF_G * a2;
        let v3 = sig - stage[1];
        let v1 = a1 * stage[0] + a2 * v3;
        let v2 = stage[1] + a2 * stage[0] + a3 * v3;
        stage[0] = flush_subnormal_f64(2.0 * v1 - stage[0]);
        stage[1] = flush_subnormal_f64(2.0 * v2 - stage[1]);
        sig = flush_subnormal_f64(v2);
    }
    sig
}

/// Pure `f64` `4x` sinc-droop-compensated ZOH + Butterworth TPT SVF oversampler for unit tests.
#[derive(Clone, Debug, Default)]
pub(crate) struct TestOversampler4x {
    prev_in_l: f64,
    prev_in_r: f64,
    up_l: [[f64; 2]; 2],
    up_r: [[f64; 2]; 2],
    down_l: [[f64; 2]; 4],
    down_r: [[f64; 2]; 4],
}

impl TestOversampler4x {
    #[inline]
    pub(crate) fn process_frame_4x<F>(&mut self, in_l: f64, in_r: f64, mut f_substep: F) -> [f64; 2]
    where
        F: FnMut(usize, f64, f64) -> [f64; 2],
    {
        let x_l = ZOH_DROOP_COMP_CURR * in_l - ZOH_DROOP_COMP_PREV * self.prev_in_l;
        let x_r = ZOH_DROOP_COMP_CURR * in_r - ZOH_DROOP_COMP_PREV * self.prev_in_r;
        self.prev_in_l = in_l;
        self.prev_in_r = in_r;

        let mut out_l = 0.0_f64;
        let mut out_r = 0.0_f64;

        for sub in 0..4 {
            let u_l = step_butter_svf_lp(x_l, &BUTTER4_TWO_R, &mut self.up_l);
            let u_r = step_butter_svf_lp(x_r, &BUTTER4_TWO_R, &mut self.up_r);

            let [y_l, y_r] = f_substep(sub, u_l, u_r);

            let d_l = step_butter_svf_lp(y_l, &BUTTER8_TWO_R, &mut self.down_l);
            let d_r = step_butter_svf_lp(y_r, &BUTTER8_TWO_R, &mut self.down_r);
            if sub == 3 {
                out_l = d_l;
                out_r = d_r;
            }
        }
        [out_l, out_r]
    }
}
