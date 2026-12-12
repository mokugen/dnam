//! Deterministic CPU reference implementations of all five SONA v5.0 strip and readout compute
//! kernels (`strip_lm_fwd_256`, `strip_lm_adj_256`, `strip_ds_fwd_256`, `strip_ds_adj_256`, and
//! `readout_downsample_256`; `ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`,
//! `ref[train.pipeline.isomorphism-parity]`).

mod readout;
mod strip_ds;
mod strip_lm;

pub use readout::run_readout_downsample_cpu;
pub use strip_ds::{run_strip_ds_adj_cpu, run_strip_ds_fwd_cpu};
pub use strip_lm::{run_strip_lm_adj_cpu, run_strip_lm_fwd_cpu};

use dnam_kernels::{
    IEEE754_F32_ABS_MASK, IEEE754_F32_EXP_MASK, IEEE754_F32_SIGN_MASK, canonicalize_zero_f32_bits,
};

#[inline(always)]
pub(crate) const fn flush_zero(x: f32) -> f32 {
    canonicalize_zero_f32_bits(x)
}

#[inline(always)]
pub(crate) const fn flush_vec4(v: [f32; 4]) -> [f32; 4] {
    [
        flush_zero(v[0]),
        flush_zero(v[1]),
        flush_zero(v[2]),
        flush_zero(v[3]),
    ]
}

#[inline(always)]
pub(crate) const fn clamp_f32_fallback(x: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    let bits = x.to_bits();
    if (bits & IEEE754_F32_EXP_MASK) == IEEE754_F32_EXP_MASK {
        if (bits & IEEE754_F32_ABS_MASK) > IEEE754_F32_EXP_MASK {
            flush_zero(fallback)
        } else if (bits & IEEE754_F32_SIGN_MASK) != 0 {
            flush_zero(lo)
        } else {
            flush_zero(hi)
        }
    } else if x < lo {
        flush_zero(lo)
    } else if x > hi {
        flush_zero(hi)
    } else {
        flush_zero(x)
    }
}

#[inline(always)]
pub(crate) fn load_v4(buf: &[[f32; 4]], idx: usize) -> [f32; 4] {
    buf.get(idx).copied().unwrap_or([0.0; 4])
}

#[inline(always)]
pub(crate) fn v4_add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline(always)]
pub(crate) fn v4_sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline(always)]
pub(crate) fn v4_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}

#[inline(always)]
pub(crate) fn v4_scale(a: [f32; 4], s: f32) -> [f32; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

#[inline(always)]
pub(crate) fn v4_dot(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline(always)]
pub(crate) fn v4_add_assign(dst: &mut [f32; 4], rhs: [f32; 4]) {
    dst[0] += rhs[0];
    dst[1] += rhs[1];
    dst[2] += rhs[2];
    dst[3] += rhs[3];
}
