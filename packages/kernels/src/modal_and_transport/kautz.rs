//! Contractive unit rotor and `4`-lane `Q0.32` quadrature phasor facade
//! (`ref[dsp.op-m.rotor.contractive]`, `ref[dsp.op-m.rotor.q0-192-lfo]`).
//!
//! Strictly 32-bit, `#![no_std]`, zero `FDIV`/`FSQRT`/`UDIV`, zero 64-bit scalars, and zero `libm`
//! calls in runtime code (`ref[sdk.rust.shared-nostd-kernels]`).

pub mod rotor_and_phasor;

pub use rotor_and_phasor::{PhasorQ32Bank4, algebraic_unit_rotor_f32, eval_q32_quadrature_f32};
