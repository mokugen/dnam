//! Runtime `ControlBus v4 (GRA)` evaluator (`0 FDIV`, `0 FSQRT`, `0-ULP StarCenter`,
//! `Padé-[1/1]` via `recip_nr3_pos_vec4`, zero-anchored `SwiGLU`, anchored `1.5-Entmax`,
//! and Stage 4 bilinear/inertia gate; `#![no_std]`, `#![forbid(unsafe_code)]`,
//! `ref[dsp.ctrl.gra.rational-and-entmax]`).

#![forbid(unsafe_code)]

pub mod dynamic;
pub mod types;

pub use dynamic::{eval_gra_dynamic_stage, eval_gra_dynamic_stage_12ch};
pub use types::{GraDynGateWeights, GraOutputsF32, GraStaticCache, GraWeights};

use crate::math::{
    MathBackend, SimdVec4, clamp_finite_f32, recip_nr3_pos_vec4, sanitize_finite_f32,
    trust_clip_outward_4d,
};

use super::entmax::{GRA_MAX_M, canonicalize_zero_f32, entmax15_forward_f32};
use super::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_D, GRA_MAX_XI, PADE_DEN_MAX, PADE_DEN_MIN,
    TRUST_RAD_MAX, TRUST_RAD_MIN,
};

/// Smooth cubic step polynomial `sigma_poly(x) = clamp(0.125*x + 0.5, 0, 1)^2 * (3 - 2*u)`
/// (`0.5` at `0`, `0` on `x <= -4`, `1` on `x >= +4`, exact `0-ULP` at `0`).
#[inline(always)]
#[must_use]
pub fn sigma_poly_f32(x: f32) -> f32 {
    let x_safe = sanitize_finite_f32(x);
    let u = (0.125_f32 * x_safe + 0.5_f32).clamp(0.0_f32, 1.0_f32);
    u * u * (3.0_f32 - 2.0_f32 * u)
}

/// Evaluates `GRA` Stages 1–3 (unrotated `W_in * xi`, `SwiGLU` + `4-D` outward trust clip,
/// `Padé-[1/1]` via `recip_nr3_pos_vec4`, anchored `1.5-Entmax`) and populates `cache`.
pub fn eval_gra_static_stages<
    B: MathBackend,
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    xi_slice: &[f32],
    cache: &mut GraStaticCache,
) {
    let (d_prof, h_prof, m_prof, r_prof) = weights.profile.dims();
    let d = d_prof.min(D_CAP).min(GRA_MAX_D);
    let h = h_prof.min(H_CAP);
    let m = m_prof.min(M_CAP).min(GRA_MAX_M);
    let r_pade = r_prof.min(R_CAP);
    let xi_dim = usize::from(weights.xi_dim).min(GRA_MAX_XI);
    let r_trust = clamp_finite_f32(weights.trust_radius, TRUST_RAD_MIN, TRUST_RAD_MAX, 2.0);
    let anchor_margin = clamp_finite_f32(
        weights.anchor_margin,
        ANCHOR_MARGIN_MIN,
        ANCHOR_MARGIN_MAX,
        1.0,
    );

    let mut xi = [0.0_f32; GRA_MAX_XI];
    for i in 0..xi_dim {
        let v = xi_slice.get(i).copied().unwrap_or(0.0);
        xi[i] = canonicalize_zero_f32(sanitize_finite_f32(v));
    }

    let mut h0 = [0.0_f32; GRA_MAX_D];
    for row in 0..d {
        let mut acc = 0.0_f32;
        for col in 0..xi_dim {
            acc += weights.w_in[row][col] * xi[col];
        }
        h0[row] = canonicalize_zero_f32(acc);
    }

    let mut a = [0.0_f32; 16];
    for row in 0..h {
        let mut g_acc = 0.0_f32;
        let mut v_acc = 0.0_f32;
        for col in 0..d {
            let h0_c = h0[col];
            g_acc += weights.w_g[row][col] * h0_c;
            v_acc += weights.w_v[row][col] * h0_c;
        }
        a[row] = canonicalize_zero_f32(v_acc * g_acc * sigma_poly_f32(g_acc));
    }

    let mut h1 = [0.0_f32; GRA_MAX_D];
    for row in 0..d {
        let mut acc = h0[row];
        for col in 0..h {
            acc += weights.w_o[row][col] * a[col];
        }
        h1[row] = canonicalize_zero_f32(acc);
    }
    for b in 0..(d / 4) {
        let base = b * 4;
        let mut blk = [h1[base], h1[base + 1], h1[base + 2], h1[base + 3]];
        trust_clip_outward_4d(&mut blk, r_trust);
        for i in 0..4 {
            h1[base + i] = canonicalize_zero_f32(blk[i]);
        }
    }

    let mut rho = [1.0_f32; 8];
    let r_blocks = r_pade.div_ceil(4);
    for rb in 0..r_blocks {
        let base = rb * 4;
        let mut den_arr = [1.0_f32; 4];
        for lane in 0..4 {
            let r = base + lane;
            if r < r_pade {
                let mut d_acc = 0.0_f32;
                for col in 0..d {
                    d_acc += weights.w_den[r][col] * h1[col];
                }
                let dc = sanitize_finite_f32(d_acc).clamp(PADE_DEN_MIN, PADE_DEN_MAX);
                den_arr[lane] = 1.0_f32 + dc;
            }
        }
        let inv = recip_nr3_pos_vec4::<B>(B::Vec4::from_array(den_arr)).to_array();
        for lane in 0..4 {
            let r = base + lane;
            if r < r_pade {
                rho[r] = inv[lane];
            }
        }
    }

    let mut y_rat = [0.0_f32; GRA_MAX_M];
    for k in 0..m {
        let mut n_acc = 0.0_f32;
        for col in 0..d {
            n_acc += weights.w_num[k][col] * h1[col];
        }
        let grp = weights.profile.pade_group(k).min(r_pade.saturating_sub(1));
        y_rat[k] = canonicalize_zero_f32(n_acc * rho[grp]);
    }

    let mut scores = [0.0_f32; GRA_MAX_M];
    scores[0] = 2.0_f32 * anchor_margin + y_rat[0];
    scores[1..m].copy_from_slice(&y_rat[1..m]);
    let (probs, _) = entmax15_forward_f32(&scores[..m]);

    for (out_idx, dst) in cache.static_flat.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for k in 1..m {
            acc += probs[k] * weights.v_proto[k][out_idx];
        }
        if weights.has_rat_direct {
            for k in 0..m {
                acc += weights.w_rat_direct[out_idx][k] * y_rat[k];
            }
        }
        *dst = canonicalize_zero_f32(acc);
    }

    let mut rate_target = 0.0_f32;
    for col in 0..d {
        rate_target += weights.dyn_gate.lfo_rate_knob[col] * h1[col];
    }
    cache.lfo_rate_target = canonicalize_zero_f32(rate_target);
    for i in 0..4 {
        let mut g2 = weights.dyn_gate.w_lfo_base[i];
        let mut g3 = weights.dyn_gate.w_env_base[i];
        for col in 0..d {
            g2 += weights.dyn_gate.w_knob_lfo[i][col] * h1[col];
            g3 += weights.dyn_gate.w_knob_env[i][col] * h1[col];
        }
        cache.q2_gain_base[i] = canonicalize_zero_f32(g2);
        cache.q3_gain_base[i] = canonicalize_zero_f32(g3);
    }
    if weights.dyn_gate.quad_lfo_active {
        for j in 0..3 {
            let mut rt = 0.0_f32;
            for col in 0..d {
                rt += weights.dyn_gate.lfo_rate_knobs_ext[j][col] * h1[col];
            }
            cache.lfo_rate_targets_ext[j] = canonicalize_zero_f32(rt);
        }
        for i in 0..4 {
            let mut g2e = weights.dyn_gate.w_lfo_base_ext[i];
            for col in 0..d {
                g2e += weights.dyn_gate.w_knob_lfo_ext[i][col] * h1[col];
            }
            cache.q2_gain_base_ext[i] = canonicalize_zero_f32(g2e);
        }
    } else {
        cache.lfo_rate_targets_ext = [0.0; 3];
        cache.q2_gain_base_ext = [0.0; 4];
    }
    cache.h1 = h1;
    cache.valid = true;
}

/// Evaluates full `GRA` forward pass (recomputing Stages 1–3 only when `!cache.valid`).
#[must_use]
pub fn eval_gra_forward_cached<
    B: MathBackend,
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    xi_slice: &[f32],
    q2: [f32; 4],
    q3: [f32; 4],
    lfo_rate_prev: f32,
    is_dirty: bool,
    cache: &mut GraStaticCache,
) -> GraOutputsF32 {
    if is_dirty || !cache.valid {
        eval_gra_static_stages::<B, D_CAP, H_CAP, M_CAP, R_CAP>(weights, xi_slice, cache);
    }
    eval_gra_dynamic_stage::<B, D_CAP>(&weights.dyn_gate, cache, q2, q3, lfo_rate_prev)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::super::{GRA_OUT_DELTA_DIM, GraTierProfile};
    use super::*;
    use crate::math::ScalarBackend;

    fn oracle_sqrt_pos_f64(x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let mut g = if x >= 1.0 { x } else { 1.0 };
        for _ in 0..48 {
            g = 0.5 * (g + x / g);
        }
        g
    }

    fn oracle_entmax15_f64(scores: &[f64]) -> [f64; GRA_MAX_M] {
        let m = scores.len();
        let mut s_tilde = [0.0_f64; GRA_MAX_M];
        let mut sorted = [0.0_f64; GRA_MAX_M];
        for i in 0..m {
            s_tilde[i] = 0.5 * scores[i];
            sorted[i] = s_tilde[i];
        }
        for i in 0..m {
            for j in (i + 1)..m {
                if sorted[j] > sorted[i] {
                    sorted.swap(i, j);
                }
            }
        }
        let mut probs = [0.0_f64; GRA_MAX_M];
        if sorted[0] - sorted[1] >= 1.0 {
            let mut winner = 0_usize;
            for i in 1..m {
                if s_tilde[i] > s_tilde[winner] {
                    winner = i;
                }
            }
            probs[winner] = 1.0;
            return probs;
        }
        let s_max = sorted[0];
        let mut mu_rel = 0.0_f64;
        let mut m2 = 0.0_f64;
        let mut best_k = 1_usize;
        let mut best_mu = 0.0_f64;
        let mut best_rem = 1.0_f64;
        for (j, &x) in sorted.iter().enumerate().take(m).skip(1) {
            let k = j + 1;
            let xr = x - s_max;
            let d1 = xr - mu_rel;
            mu_rel += d1 / (k as f64);
            let d2 = xr - mu_rel;
            m2 += d1 * d2;
            let rem = 1.0 - m2;
            if rem <= 0.0 {
                break;
            }
            let diff = mu_rel - xr;
            if rem > (k as f64) * diff * diff {
                best_k = k;
                best_mu = mu_rel;
                best_rem = rem;
            }
        }
        let tau_rel = best_mu - oracle_sqrt_pos_f64(best_rem / (best_k as f64));
        for i in 0..m {
            let q = ((s_tilde[i] - s_max) - tau_rel).max(0.0);
            probs[i] = q * q;
        }
        probs
    }

    fn build_sample_weights(profile: GraTierProfile, xi_dim: usize) -> GraWeights<16, 16, 16, 8> {
        let mut w = GraWeights::<16, 16, 16, 8>::zeros(profile);
        w.active = true;
        w.xi_dim = xi_dim as u8;
        w.trust_radius = 1.75;
        w.anchor_margin = 1.05;
        w.has_rat_direct = true;
        let (d, h, m, r_pade) = profile.dims();
        for row in 0..d {
            for col in 0..xi_dim {
                w.w_in[row][col] = 0.32 * ((((row * 7 + col * 3 + 1) & 15) as f32) - 7.5) * 0.125;
            }
        }
        for row in 0..h {
            for col in 0..d {
                w.w_g[row][col] = 0.25 * ((((row * 5 + col * 11 + 2) & 7) as f32) - 3.5);
                w.w_v[row][col] = 0.20 * ((((row * 3 + col * 13 + 4) & 7) as f32) - 3.5);
                w.w_o[col][row] = 0.18 * ((((row * 9 + col * 2 + 5) & 7) as f32) - 3.5);
            }
        }
        for r in 0..r_pade {
            for col in 0..d {
                w.w_den[r][col] = 0.22 * ((((r * 7 + col * 5 + 1) & 7) as f32) - 3.5);
            }
        }
        for k in 0..m {
            for col in 0..d {
                w.w_num[k][col] = 0.30 * ((((k * 11 + col * 3 + 2) & 7) as f32) - 3.5);
            }
            if k > 0 {
                for o in 0..GRA_OUT_DELTA_DIM {
                    w.v_proto[k][o] = 0.12 * ((((k * 17 + o * 13 + 3) & 7) as f32) - 3.5);
                }
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                w.w_rat_direct[o][k] = 0.04 * ((((o + k * 3) & 7) as f32) - 3.5);
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                w.dyn_gate.dyn_to_out[o][j] = 0.08 * ((((o * 5 + j * 11 + 1) & 7) as f32) - 3.5);
            }
        }
        for i in 0..4 {
            w.dyn_gate.env_pade_den[i] = 0.4 + 0.1 * (i as f32);
            for col in 0..d {
                w.dyn_gate.w_knob_lfo[i][col] = 0.15 * ((((i * 7 + col + 1) & 7) as f32) - 3.5);
                w.dyn_gate.w_knob_env[i][col] = 0.12 * ((((i * 5 + col + 2) & 7) as f32) - 3.5);
            }
        }
        for col in 0..d {
            w.dyn_gate.lfo_rate_knob[col] = 0.18 * ((((col + 1) & 7) as f32) - 3.5);
        }
        w.enforce_anchor_invariant();
        w
    }

    fn eval_oracle_f64(
        w: &GraWeights<16, 16, 16, 8>,
        xi: &[f32],
        q2: [f32; 4],
        q3: [f32; 4],
        rate_prev: f32,
    ) -> ([f64; GRA_OUT_DELTA_DIM], f64) {
        let (d, h, m, r_pade) = w.profile.dims();
        let xi_dim = usize::from(w.xi_dim);
        let mut h0 = [0.0_f64; 16];
        for r in 0..d {
            for c in 0..xi_dim {
                h0[r] += f64::from(w.w_in[r][c]) * f64::from(xi[c]);
            }
        }
        let mut a = [0.0_f64; 16];
        for r in 0..h {
            let (mut ga, mut va) = (0.0_f64, 0.0_f64);
            for c in 0..d {
                ga += f64::from(w.w_g[r][c]) * h0[c];
                va += f64::from(w.w_v[r][c]) * h0[c];
            }
            let u = (0.125 * ga + 0.5).clamp(0.0, 1.0);
            let sg = u * u * (3.0 - 2.0 * u);
            a[r] = va * ga * sg;
        }
        let mut h1 = [0.0_f64; 16];
        for r in 0..d {
            let mut acc = h0[r];
            for c in 0..h {
                acc += f64::from(w.w_o[r][c]) * a[c];
            }
            h1[r] = acc;
        }
        let rt = f64::from(w.trust_radius);
        for b in 0..(d / 4) {
            let base = b * 4;
            let sq = h1[base] * h1[base]
                + h1[base + 1] * h1[base + 1]
                + h1[base + 2] * h1[base + 2]
                + h1[base + 3] * h1[base + 3];
            let norm = oracle_sqrt_pos_f64(sq);
            if norm > rt {
                let sc = rt / norm;
                for i in 0..4 {
                    h1[base + i] *= sc;
                }
            }
        }
        let mut rho = [1.0_f64; 8];
        for r in 0..r_pade {
            let mut da = 0.0_f64;
            for c in 0..d {
                da += f64::from(w.w_den[r][c]) * h1[c];
            }
            rho[r] = 1.0 / (1.0 + da.clamp(f64::from(PADE_DEN_MIN), f64::from(PADE_DEN_MAX)));
        }
        let mut y_rat = [0.0_f64; GRA_MAX_M];
        for k in 0..m {
            let mut na = 0.0_f64;
            for c in 0..d {
                na += f64::from(w.w_num[k][c]) * h1[c];
            }
            y_rat[k] = na * rho[k % r_pade];
        }
        let mut scores = [0.0_f64; GRA_MAX_M];
        scores[0] = 2.0 * f64::from(w.anchor_margin) + y_rat[0];
        scores[1..m].copy_from_slice(&y_rat[1..m]);
        let probs = oracle_entmax15_f64(&scores[..m]);

        let mut rtgt = 0.0_f64;
        for c in 0..d {
            rtgt += f64::from(w.dyn_gate.lfo_rate_knob[c]) * h1[c];
        }
        let alpha = if rtgt >= f64::from(rate_prev) {
            f64::from(w.dyn_gate.alpha_up)
        } else {
            f64::from(w.dyn_gate.alpha_dn)
        };
        let rnext = f64::from(rate_prev) + alpha * (rtgt - f64::from(rate_prev));

        let mut dv = [0.0_f64; 8];
        for i in 0..4 {
            let mut g2 = f64::from(w.dyn_gate.w_lfo_base[i]);
            let mut g3 = f64::from(w.dyn_gate.w_env_base[i]);
            for c in 0..d {
                g2 += f64::from(w.dyn_gate.w_knob_lfo[i][c]) * h1[c];
                g3 += f64::from(w.dyn_gate.w_knob_env[i][c]) * h1[c];
            }
            dv[i] = g2 * f64::from(q2[i]);
            dv[4 + i] = g3 * f64::from(q3[i])
                / (1.0 + f64::from(w.dyn_gate.env_pade_den[i]) * f64::from(q3[i]).abs());
        }

        let mut flat = [0.0_f64; GRA_OUT_DELTA_DIM];
        for (o, dst) in flat.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for k in 1..m {
                acc += probs[k] * f64::from(w.v_proto[k][o]);
            }
            for k in 0..m {
                acc += f64::from(w.w_rat_direct[o][k]) * y_rat[k];
            }
            for j in 0..8 {
                acc += f64::from(w.dyn_gate.dyn_to_out[o][j]) * dv[j];
            }
            *dst = acc;
        }
        (flat, rnext)
    }

    /// verify[dsp.ctrl.gra.rational-and-entmax]
    /// verify[dsp.ctrl.accum.anova-fm]
    /// verify[dsp.ctrl.accum.exact-int]
    /// verify[dsp.ctrl.op-n.engine]
    /// verify[dsp.op-n.ctrl.fm-interaction]
    /// verify[dsp.op-n.ctrl.incremental-update]
    #[test]
    fn verify_gra_star_center_zero_ulp_pade_safety_and_cache_skip() {
        for profile in [
            GraTierProfile::Lite,
            GraTierProfile::Full,
            GraTierProfile::Pro,
            GraTierProfile::Ultra,
        ] {
            let w = build_sample_weights(profile, 8);
            let mut cache = GraStaticCache::new();
            let xi_zero = [-0.0_f32; 8];
            let out_star = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi_zero,
                [0.8, -0.4, 0.3, -0.7],
                [0.2, 0.5, 0.9, 1.4],
                0.0,
                true,
                &mut cache,
            );
            for v in out_star.stage_targets {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.slot31_lr {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.z_stage {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.z_head {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.g_strip {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.op_t_q {
                assert_eq!(v.to_bits(), 0);
            }
            assert_eq!(out_star.lfo_rate_next.to_bits(), 0);

            let xi_active = [0.75, -0.5, 1.0, -0.25, 0.3, -0.8, 0.15, 0.6];
            let out_dirty = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi_active,
                [0.5, -0.25, 0.1, 0.4],
                [0.3, 0.6, 0.2, 0.1],
                0.1,
                true,
                &mut cache,
            );
            let xi_ignored = [9.0_f32; 8];
            let out_cached = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi_ignored,
                [0.5, -0.25, 0.1, 0.4],
                [0.3, 0.6, 0.2, 0.1],
                0.1,
                false,
                &mut cache,
            );
            assert_eq!(out_dirty, out_cached);
        }
    }

    /// verify[dsp.ctrl.gra.rational-and-entmax]
    #[test]
    fn verify_gra_f32_matches_f64_oracle_under_extreme_inputs() {
        proptest!(ProptestConfig::with_cases(32), |(
            xi in prop::array::uniform8(-1.0_f32..=1.0_f32),
            q2 in prop::array::uniform4(-1.0_f32..=1.0_f32),
            q3 in prop::array::uniform4(0.0_f32..=4.0_f32),
            rate_prev in -2.0_f32..=2.0_f32,
            ultra in any::<bool>(),
        )| {
            let prof = if ultra { GraTierProfile::Ultra } else { GraTierProfile::Lite };
            let w = build_sample_weights(prof, 8);
            let mut cache = GraStaticCache::new();
            let got = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w, &xi, q2, q3, rate_prev, true, &mut cache
            );
            let (exp_flat, exp_rate) = eval_oracle_f64(&w, &xi, q2, q3, rate_prev);
            let mut got_flat = [0.0_f32; GRA_OUT_DELTA_DIM];
            got_flat[0..32].copy_from_slice(&got.stage_targets);
            got_flat[31] = got.slot31_lr[0];
            got_flat[32] = got.slot31_lr[1];
            got_flat[33..49].copy_from_slice(&got.z_stage);
            got_flat[49..57].copy_from_slice(&got.z_head);
            got_flat[57..65].copy_from_slice(&got.g_strip);
            got_flat[65..81].copy_from_slice(&got.op_t_q);
            for i in 0..GRA_OUT_DELTA_DIM {
                prop_assert!((f64::from(got_flat[i]) - exp_flat[i]).abs() < 2.0e-5, "lane {i}");
            }
            prop_assert!((f64::from(got.lfo_rate_next) - exp_rate).abs() < 1.0e-5);
        });
    }

    #[test]
    fn test_gra_eval_matches_train_f64_formula_for_lite_and_ultra() {
        assert!((sigma_poly_f32(1.0) - 0.68359375).abs() < 1.0e-7);
        assert!((sigma_poly_f32(3.0) - 0.95703125).abs() < 1.0e-7);
        assert_eq!(sigma_poly_f32(-4.0), 0.0);
        assert_eq!(sigma_poly_f32(4.0), 1.0);

        let xi = [0.85_f32, -0.55, 0.40, -0.75, 0.90, -0.30, 0.25, -0.15];
        let q2 = [0.65_f32, -0.40, 0.35, -0.25];
        let q3 = [0.45_f32, 0.85, 1.25, 0.15];
        for profile in [GraTierProfile::Lite, GraTierProfile::Ultra] {
            let w = build_sample_weights(profile, 8);
            let mut cache = GraStaticCache::new();
            let got = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w, &xi, q2, q3, 0.2, true, &mut cache,
            );
            let (exp_flat, exp_rate) = eval_oracle_f64(&w, &xi, q2, q3, 0.2);
            let mut got_flat = [0.0_f32; GRA_OUT_DELTA_DIM];
            got_flat[0..32].copy_from_slice(&got.stage_targets);
            got_flat[31] = got.slot31_lr[0];
            got_flat[32] = got.slot31_lr[1];
            got_flat[33..49].copy_from_slice(&got.z_stage);
            got_flat[49..57].copy_from_slice(&got.z_head);
            got_flat[57..65].copy_from_slice(&got.g_strip);
            got_flat[65..81].copy_from_slice(&got.op_t_q);
            for i in 0..GRA_OUT_DELTA_DIM {
                assert!(
                    (f64::from(got_flat[i]) - exp_flat[i]).abs() < 1.0e-5,
                    "{profile:?} lane {i}: got={} exp={}",
                    got_flat[i],
                    exp_flat[i]
                );
            }
            assert!((f64::from(got.lfo_rate_next) - exp_rate).abs() < 1.0e-5);
        }
    }
}
