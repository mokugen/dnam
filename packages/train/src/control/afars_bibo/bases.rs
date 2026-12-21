//! Physical base-parameter extraction (`SonaV5ModelF64` / `DnamBinView` -> `AfarsPhysicalBasesF32`)
//! and Fritsch–Carlson monotone cubic Hermite slope limiting (`ADR-0030`,
//! `ref[dsp.ctrl.afars.bibo-convex-hull]`).

use dnam_kernels::{MAX_LTV_TPT_K_BASE, SONA_V5_MAX_STRIPS, SONA_V5_STAGES_L, fp16_to_f32};
use dnam_vm::Tier;
use dnam_vm::bin::{AFARS_MAX_KNOTS, DnamBinView, SonaV5AtomicStripWire, TransportQuadWire};
use dnam_vm::control::AfarsPhysicalBasesF32;
use zerocopy::byteorder::little_endian::U16;

use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP};
use crate::solver::model::SonaV5ModelF64;
use crate::solver::pooled::is_op_t_quad_active;

/// Minimum passive `TPT-SVF` damping (`k >= 0.01`).
pub(super) const MIN_TPT_K_F32: f32 = 0.01_f32;

#[inline]
pub(super) fn decode_fp16_clean(bits: U16) -> f32 {
    let v = fp16_to_f32(bits.get());
    if v.is_finite() { v } else { 0.0 }
}

/// Builds authoritative [`AfarsPhysicalBasesF32`] from a host [`SonaV5ModelF64`] so
/// `audit_afars_bibo_with_bases_f32` enforces exact physical base headroom across `L_0..L_5`
/// damping, `Op-T` bipolar loop feedback, damping pole, Schroeder allpass, and causal delay floor.
#[must_use]
pub fn build_afars_physical_bases_from_model(model: &SonaV5ModelF64) -> AfarsPhysicalBasesF32 {
    let mut bases = AfarsPhysicalBasesF32::default();
    let coupled = model.is_temporal_crossbar_coupled();
    let delay_floor = if coupled {
        MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        MIN_DELAY_STANDALONE_SAMP as f32
    };
    for s in 0..SONA_V5_MAX_STRIPS {
        for st in 0..SONA_V5_STAGES_L {
            for l in 0..4 {
                let k = model.strips[s].stages_l[st].k[l];
                bases.strip_l_k_base[s][st][l] = if k.is_finite() {
                    (k as f32).clamp(MIN_TPT_K_F32, MAX_LTV_TPT_K_BASE)
                } else {
                    core::f32::consts::FRAC_1_SQRT_2
                };
            }
        }
    }
    for q in 0..4 {
        let tq = &model.transport_quads[q];
        bases.quad_delay_floor[q] = delay_floor;
        bases.quad_g_loop_base[q] = tq.g_loop as f32;
        bases.quad_damp_pole_base[q] = tq.damp_pole.max(0.0) as f32;
        for l in 0..4 {
            bases.quad_allpass_g_base[q][l] = tq.allpass_g[l] as f32;
        }
        if is_op_t_quad_active(tq) {
            let mut min_d = f32::INFINITY;
            let mut max_lfo = 0.0_f32;
            let mut max_span = 0.0_f32;
            for l in 0..4 {
                let d = tq.delay_samples[l] as f32;
                if d.is_finite() && d > 0.0 {
                    min_d = min_d.min(d);
                }
                let ld = (tq.lfo_depths[l] as f32).abs();
                if ld.is_finite() {
                    max_lfo = max_lfo.max(ld);
                }
                let sp = (tq.ramp_spans_samples[l] as f32).abs();
                if sp.is_finite() {
                    max_span = max_span.max(sp);
                }
            }
            bases.quad_min_delay_48k[q] = if min_d.is_finite() { min_d } else { 0.0 };
            bases.quad_max_lfo_depth[q] = max_lfo;
            bases.quad_max_ramp_span[q] = max_span;
        }
    }
    bases
}

fn fill_quad_bases_from_wire(
    tq: &TransportQuadWire,
    q: usize,
    delay_floor: f32,
    bases: &mut AfarsPhysicalBasesF32,
) {
    bases.quad_delay_floor[q] = delay_floor;
    let g_loop = tq.g_loop.get();
    bases.quad_g_loop_base[q] = if g_loop.is_finite() { g_loop } else { 0.0 };
    let damp = tq.damp_pole.get();
    bases.quad_damp_pole_base[q] = if damp.is_finite() { damp.max(0.0) } else { 0.0 };
    for l in 0..4 {
        bases.quad_allpass_g_base[q][l] = decode_fp16_clean(tq.allpass_g_fp16[l]);
    }
    let is_active = g_loop.abs() > 1.0e-7
        || tq
            .input_gains_fp16
            .iter()
            .any(|v| decode_fp16_clean(*v).abs() > 1.0e-7);
    if is_active {
        let mut min_d = f32::INFINITY;
        let mut max_lfo = 0.0_f32;
        let mut max_span = 0.0_f32;
        for l in 0..4 {
            let d = tq.delay_samples[l].get();
            if d.is_finite() && d > 0.0 {
                min_d = min_d.min(d);
            }
            max_lfo = max_lfo.max(decode_fp16_clean(tq.lfo_depths_fp16[l]).abs());
            let sp = tq.ramp_spans_samples[l].get().abs();
            if sp.is_finite() {
                max_span = max_span.max(sp);
            }
        }
        bases.quad_min_delay_48k[q] = if min_d.is_finite() { min_d } else { 0.0 };
        bases.quad_max_lfo_depth[q] = max_lfo;
        bases.quad_max_ramp_span[q] = max_span;
    }
}

fn fill_strip_bases_from_wire(
    sw: &SonaV5AtomicStripWire,
    s_idx: usize,
    bases: &mut AfarsPhysicalBasesF32,
) {
    for st in 0..SONA_V5_STAGES_L {
        for l in 0..4 {
            let k = decode_fp16_clean(sw.stages_l[st].k_fp16[l]);
            bases.strip_l_k_base[s_idx][st][l] = if k > 0.0 {
                k.clamp(MIN_TPT_K_F32, MAX_LTV_TPT_K_BASE)
            } else {
                core::f32::consts::FRAC_1_SQRT_2
            };
        }
    }
}

/// Builds authoritative [`AfarsPhysicalBasesF32`] directly from a validated [`DnamBinView`].
#[must_use]
pub fn build_afars_physical_bases_from_view(
    view: &DnamBinView<'_>,
    tier: Tier,
    crossbar_coupled: bool,
) -> AfarsPhysicalBasesF32 {
    let mut bases = AfarsPhysicalBasesF32::default();
    let delay_floor = if crossbar_coupled {
        MIN_DELAY_CROSSBAR_SAMP as f32
    } else {
        MIN_DELAY_STANDALONE_SAMP as f32
    };
    fill_strip_bases_from_wire(&view.arena0.strip_0, 0, &mut bases);
    fill_quad_bases_from_wire(&view.arena0.transport_lite, 0, delay_floor, &mut bases);

    if tier >= Tier::Full
        && let Some(a1) = view.arena1
    {
        fill_strip_bases_from_wire(&a1.strip_1, 1, &mut bases);
        fill_quad_bases_from_wire(&a1.transport_full, 1, delay_floor, &mut bases);
    }
    if tier >= Tier::Pro
        && let Some(a2) = view.arena2
    {
        fill_strip_bases_from_wire(&a2.strips_pro[0], 2, &mut bases);
        fill_strip_bases_from_wire(&a2.strips_pro[1], 3, &mut bases);
        fill_quad_bases_from_wire(&a2.transport_pro, 2, delay_floor, &mut bases);
    }
    if tier >= Tier::Ultra
        && let Some(a3) = view.arena3
    {
        for i in 0..4 {
            fill_strip_bases_from_wire(&a3.strips_ultra[i], 4 + i, &mut bases);
        }
        fill_quad_bases_from_wire(&a3.transport_ultra, 3, delay_floor, &mut bases);
    }
    bases
}

/// Enforces Fritsch–Carlson monotone / overshoot-bounded cubic Hermite slopes `s[0..n_knots]` on
/// `knots[0..n_knots]` (`2 <= n_knots <= 5`) so every cubic-Bernstein control point stays tightly
/// bounded without artificial Runge overshoot (`ref[dsp.ctrl.afars.bibo-convex-hull]`).
pub fn enforce_fritsch_carlson_slopes_f32(
    knots: &[f32; AFARS_MAX_KNOTS],
    n_knots: usize,
    y: &[f32; AFARS_MAX_KNOTS],
    s: &mut [f32; AFARS_MAX_KNOTS],
) {
    let n = n_knots.clamp(2, AFARS_MAX_KNOTS);
    let mut sec = [0.0_f32; AFARS_MAX_KNOTS];
    for i in 0..(n - 1) {
        let h = (knots[i + 1] - knots[i]).max(1.0e-6);
        sec[i] = (y[i + 1] - y[i]) / h;
    }

    for k in 1..(n - 1) {
        let d_prev = sec[k - 1];
        let d_next = sec[k];
        if d_prev * d_next <= 0.0 {
            s[k] = 0.0;
        } else {
            let lim = 3.0 * d_prev.abs().min(d_next.abs());
            if s[k] * d_prev < 0.0 {
                s[k] = 0.0;
            } else {
                s[k] = s[k].clamp(-lim, lim);
            }
        }
    }

    if s[0] * sec[0] < 0.0 {
        s[0] = 0.0;
    } else {
        let lim0 = 3.0 * sec[0].abs();
        s[0] = s[0].clamp(-lim0, lim0);
    }
    let last_sec = sec[n - 2];
    if s[n - 1] * last_sec < 0.0 {
        s[n - 1] = 0.0;
    } else {
        let lim_last = 3.0 * last_sec.abs();
        s[n - 1] = s[n - 1].clamp(-lim_last, lim_last);
    }

    for i in 0..(n - 1) {
        let d = sec[i];
        if d.abs() <= 1.0e-12 {
            s[i] = 0.0;
            s[i + 1] = 0.0;
            continue;
        }
        let alpha = s[i] / d;
        let beta = s[i + 1] / d;
        let r2 = alpha * alpha + beta * beta;
        if r2 > 9.0 {
            let tau = 3.0 / r2.sqrt();
            s[i] = tau * alpha * d;
            s[i + 1] = tau * beta * d;
        }
    }
    for slot in s.iter_mut().skip(n) {
        *slot = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use crate::solver::model::encode_v5_model_to_dnam_bin;

    use super::*;

    #[test]
    fn test_physical_bases_from_model_and_view_all_tiers_and_fritsch_carlson_edge_cases() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.strips[0].stages_l[0].k[0] = f64::NAN;
        model.strips[0].stages_l[0].k[1] = 0.85;
        for q in 0..4 {
            model.transport_quads[q].g_loop = 0.45;
            model.transport_quads[q].damp_pole = 0.35;
            model.transport_quads[q].allpass_g = [0.25; 4];
            model.transport_quads[q].input_gains = [0.5; 4];
            model.transport_quads[q].delay_samples = [48.0 + (q as f64) * 16.0; 4];
            model.transport_quads[q].lfo_depths = [2.0; 4];
            model.transport_quads[q].ramp_spans_samples = [12.0; 4];
        }
        let b_standalone = build_afars_physical_bases_from_model(&model);
        assert!(
            (b_standalone.strip_l_k_base[0][0][0] - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6
        );
        assert_eq!(
            b_standalone.quad_delay_floor[0],
            MIN_DELAY_STANDALONE_SAMP as f32
        );
        assert!((b_standalone.quad_min_delay_48k[0] - 48.0).abs() < 1e-5);
        assert!((b_standalone.quad_max_lfo_depth[0] - 2.0).abs() < 1e-5);
        assert!((b_standalone.quad_max_ramp_span[0] - 12.0).abs() < 1e-5);

        model.pooled_p.crossbar_op_gains[1] = 0.5;
        model.temporal_route.opt_to_lr[0] = [0.3, 0.3];
        model.strips[0].w_vt_mid = [0.25; 4];
        let b_coupled = build_afars_physical_bases_from_model(&model);
        assert_eq!(
            b_coupled.quad_delay_floor[0],
            MIN_DELAY_CROSSBAR_SAMP as f32
        );

        let mut model_valid = model.clone();
        model_valid.strips[0].stages_l[0].k[0] = 0.707;
        let bytes = encode_v5_model_to_dnam_bin(&model_valid, Tier::Ultra).unwrap();
        let view = DnamBinView::parse(&bytes).unwrap();
        let b_view = build_afars_physical_bases_from_view(&view, Tier::Ultra, true);
        assert_eq!(b_view.quad_delay_floor[3], MIN_DELAY_CROSSBAR_SAMP as f32);
        assert!((b_view.quad_min_delay_48k[3] - 96.0).abs() < 1e-3);
        assert!((b_view.quad_g_loop_base[2] - 0.45).abs() < 1e-4);

        let b_view_lite = build_afars_physical_bases_from_view(&view, Tier::Lite, false);
        assert_eq!(
            b_view_lite.quad_delay_floor[0],
            MIN_DELAY_STANDALONE_SAMP as f32
        );

        // Exercise Fritsch-Carlson sign-reversal, r2 > 9.0 circle clamp, and flat segment zeroing.
        let knots = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
        let y = [0.0_f32, 1.0, 1.0, 2.0, 1.5];
        let mut s = [-2.0_f32, 8.0, 8.0, -5.0, 4.0];
        enforce_fritsch_carlson_slopes_f32(&knots, 5, &y, &mut s);
        assert_eq!(s[0], 0.0);
        assert_eq!(s[1], 0.0);
        assert_eq!(s[2], 0.0);
        assert_eq!(s[3], 0.0);
        assert_eq!(s[4], 0.0);

        let y_mono = [0.0_f32, 1.0, 2.0, 3.0, 4.0];
        let mut s_big = [6.0_f32, 6.0, -1.0, 6.0, 6.0];
        enforce_fritsch_carlson_slopes_f32(&knots, 5, &y_mono, &mut s_big);
        assert_eq!(s_big[2], 0.0);
        let alpha = s_big[0] / 2.0;
        let beta = s_big[1] / 2.0;
        assert!(alpha * alpha + beta * beta <= 9.001);
    }
}
