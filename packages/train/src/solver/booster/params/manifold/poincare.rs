//! Amari Poincaré upper-half-plane ($\mathbb{H}^2$) diagonal `H_0` metric scales aligned 1-to-1
//! with [`super::pack_tier_params`] (`ADR-0030`, `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! Under log-damping `LogBox` coordinates $\eta = \ln k$, the hyperbolic metric tensor on the
//! `TPT-SVF` upper half-plane $(\omega_0, \sigma = \tfrac{1}{2} k \omega_0)$ scales
//! $\mathrm{d}(\log_2 f_c)^2 / k^2 + \mathrm{d}\eta^2$, so normalizing relative to Butterworth
//! default `k_ref = 1 / sqrt(2)` scales `log2_fc_hz` by
//! $(\mathrm{clamp}(k, 0.05, 1/\sqrt{2}) / (1/\sqrt{2}))^2 \in [0.005, 1.0]$ (giving `200:1`
//! stiffness neutralization on high-`Q` poles while leaving default Butterworth and broad `k >= k_ref`
//! filters conditioned by the `5.05`-octave `tanh` chart at `1.0`) and leaves $\eta$ and all other
//! reduced-manifold coordinates at `1.0`. Placing this factor strictly inside
//! `EmpiricalFisherLbfgs::compute_direction`'s diagonal `H_0` preconditioner (never inside
//! `pack_tier_grads`) preserves exact `< 1e-6` central FD and symmetric `(s, y)` secant pairs.

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_STAGES_L, SONA_V5_STAGES_M};

use crate::solver::model::SonaV5ModelF64;

use super::super::super::wire_snap::{tier_new_strip_range, tier_new_t_refl_range};
use super::super::TierParamMask;
use super::super::cayley_m::KREIN_CAYLEY_M4_DIM;
use super::transforms::{
    lane_is_asymmetric_pair, model_has_active_pooled_p, model_has_active_vt_for_tier,
    poincare_h0_scale_for_k,
};

/// Packs per-coordinate Poincaré $\mathbb{H}^2$ diagonal `H_0` preconditioner scales aligned
/// 1-to-1 with [`super::pack_tier_params`]: `(clamp(k, 0.05, 1/sqrt(2)) / (1/sqrt(2)))^2` on every
/// `stages_l[i].log2_fc_hz` slot and `1.0` on every other coordinate (including `LogBox` SVF
/// damping `eta = ln k`).
#[must_use]
pub fn pack_tier_poincare_h0_scales(model: &SonaV5ModelF64, mask: TierParamMask) -> Vec<f64> {
    let has_p = model_has_active_pooled_p(model);
    let has_vt = model_has_active_vt_for_tier(model, mask.tier);
    let mut scales = Vec::with_capacity(640);

    for s in tier_new_strip_range(mask.tier) {
        let st = &model.strips[s];
        // Ingress: w_in_mid[4] (+ w_in_side[4]), w_hwy (s > 0), w_vt (has_vt).
        let in_count = 4 * (1 + usize::from(mask.is_stereo));
        scales.extend(core::iter::repeat_n(1.0_f64, in_count));
        if s > 0 {
            scales.extend(core::iter::repeat_n(1.0_f64, in_count));
        }
        if has_vt {
            scales.extend(core::iter::repeat_n(1.0_f64, in_count));
        }

        let l_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_L
        };
        let m_end = if mask.lock_post_clip_tail {
            4
        } else {
            SONA_V5_STAGES_M
        };

        for i in 0..l_end {
            for l in 0..4 {
                // `log2_fc_hz[l]` receives Butterworth-normalized Poincaré scale; `eta = ln(k[l])` stays `1.0`.
                scales.push(poincare_h0_scale_for_k(st.stages_l[i].k[l]));
                scales.push(1.0);
            }
            if i < SONA_V5_STAGES_M {
                // c_u[4], c_lp[4], c_bp[4]
                scales.extend(core::iter::repeat_n(1.0_f64, 12));
            }
            if i > 0 {
                let per_lane = 2 * usize::from(mask.opt_dynamics) + usize::from(has_p);
                scales.extend(core::iter::repeat_n(1.0_f64, 4 * per_lane));
            } else if has_p {
                scales.extend(core::iter::repeat_n(1.0_f64, 4));
            }
        }

        let m_per_stage = KREIN_CAYLEY_M4_DIM + usize::from(mask.is_stereo);
        scales.extend(core::iter::repeat_n(1.0_f64, m_end * m_per_stage));

        for c in 0..SONA_V5_CELLS_PER_STRIP {
            if mask.opt_dynamics {
                // tau_atk (+ tau_rel when asymmetric pair), beta_rect, beta_signed, [stereo_link],
                // theta_lin, c_knee, l_scale, slope, b_makeup, b_dyn, [w_p]
                let extra_asym = (0..4)
                    .filter(|&l| lane_is_asymmetric_pair(&st.stages_d[c], l))
                    .count();
                let d_per_lane = 9 + usize::from(mask.is_stereo) + usize::from(has_p);
                scales.extend(core::iter::repeat_n(1.0_f64, 4 * d_per_lane + extra_asym));
            }
            // S stage: drive, g_even, wf_mix, lin_mix for 4 lanes.
            scales.extend(core::iter::repeat_n(1.0_f64, 16));
        }
    }

    if mask.opt_acoustic {
        for r in tier_new_t_refl_range(mask.tier) {
            let tap = &model.t_reflections[r];
            if tap.delay_samples_48k > 0.0 {
                scales.push(1.0);
                if tap.damp_log2_fc_hz > 0.0 {
                    scales.push(1.0);
                }
            }
        }
    }

    scales
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use dnam_vm::Tier;
    use dnam_vm::bin::DNBN_FLAG_STEREO_OUT;

    use crate::solver::booster::params::manifold::{
        pack_tier_grads, pack_tier_params, unpack_tier_params,
    };
    use crate::solver::booster::seeding::seed_strip_at_erb_peak;
    use crate::solver::eval::{
        SonaV5EvalConfig, eval_v5_model_chunked_bptt, eval_v5_model_forward,
    };
    use crate::solver::model::SparseErTapF64;

    use super::super::transforms::SVF_K_MAX;
    use super::*;

    #[test]
    fn test_poincare_h0_scales_align_1to1_across_all_mask_permutations() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.oversample_factor = 1;
        model.header_flags = DNBN_FLAG_STEREO_OUT;
        model.pooled_p.crossbar_op_gains = [0.5, 0.5];
        model.pooled_p.phasor_freq_hz[0] = 4.0;
        model.transport_quads[0].delay_samples[0] = 64.0;
        model.transport_quads[0].input_gains[0] = 0.5;
        model.temporal_route.opt_to_lr[0] = [0.5, 0.5];
        model.t_reflections[0] = SparseErTapF64 {
            delay_samples_48k: 24.0,
            gain_l: 0.2,
            gain_r: 0.2,
            damp_log2_fc_hz: 12.0,
        };
        model.t_reflections[1] = SparseErTapF64 {
            delay_samples_48k: 48.0,
            gain_l: 0.1,
            gain_r: 0.1,
            damp_log2_fc_hz: 0.0,
        };
        for s in 0..8 {
            model.strips[s].stages_l[0].k = [0.05, 0.25, 1.0, 3.5];
        }

        for tier in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra] {
            for is_stereo in [false, true] {
                for opt_acoustic in [false, true] {
                    for opt_dynamics in [false, true] {
                        for lock_post_clip_tail in [false, true] {
                            let mask = TierParamMask {
                                tier,
                                is_stereo,
                                opt_acoustic,
                                opt_dynamics,
                                min_svf_k: 0.05,
                                lock_post_clip_tail,
                            };
                            let (x, _, _) = pack_tier_params(&model, mask);
                            let h0 = pack_tier_poincare_h0_scales(&model, mask);
                            assert_eq!(
                                h0.len(),
                                x.len(),
                                "Poincare H0 scale length mismatch for {mask:?}"
                            );
                            assert!(h0.iter().all(|&v| v.is_finite() && v > 0.0));
                        }
                    }
                }
            }
        }

        // Verify exact slot values on Strip 0 `L_0`: w_in(8) + w_vt(8) = offset 16.
        let mask_lite = TierParamMask {
            tier: Tier::Lite,
            is_stereo: true,
            opt_acoustic: false,
            opt_dynamics: false,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let h0 = pack_tier_poincare_h0_scales(&model, mask_lite);
        // k = [0.05, 0.25, 1.0, 3.5] -> (clamp(k, 0.05, 1/sqrt(2)) / (1/sqrt(2)))^2 = [0.005, 0.125, 1.0, 1.0].
        let expected = [0.005_f64, 0.125, 1.0, 1.0];
        for (l, &exp) in expected.iter().enumerate() {
            let fc_slot = 16 + 2 * l;
            let k_slot = fc_slot + 1;
            assert!(
                (h0[fc_slot] - exp).abs() < 1.0e-14,
                "lane {l} log2_fc_hz Poincare scale mismatch: got {} expected {exp}",
                h0[fc_slot]
            );
            assert!(
                (h0[k_slot] - 1.0).abs() < 1.0e-15,
                "lane {l} LogBox eta=ln(k) slot must remain 1.0, got {}",
                h0[k_slot]
            );
        }
        assert!((poincare_h0_scale_for_k(core::f64::consts::FRAC_1_SQRT_2) - 1.0).abs() < 1.0e-15);
        assert!((poincare_h0_scale_for_k(f64::NAN) - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn test_svf_logbox_k_and_euclidean_log2_fc_preserve_central_fd_below_1e6_at_q20() {
        let sr = 48_000.0;
        let n = 192;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                0.4 * (TAU * 320.0 * t).sin() + 0.3 * (TAU * 1_150.0 * t).cos()
            })
            .collect();
        let adj_l: Vec<f64> = (0..n).map(|i| 0.5 * ((i as f64) * 0.17).sin()).collect();

        let mut model = SonaV5ModelF64::new(sr);
        model.oversample_factor = 1;
        seed_strip_at_erb_peak(&mut model.strips[0], 1_150.0, 0, sr, false);
        // Test across the full `LogBox` span `[0.05, 4.0]` including high-Q (`k = 0.055`, `Q ~ 18`).
        model.strips[0].stages_l[0].k = [0.055, 0.22, 1.15, 3.40];
        model.strips[0].stages_l[0].c_bp = [0.6, -0.4, 0.5, -0.3];
        model.strips[0].w_ro_lr[0][16..20].copy_from_slice(&[0.5, -0.4, 0.35, -0.3]);
        model.strips[0].w_ro_lr[1][16..20].copy_from_slice(&[0.5, -0.4, 0.35, -0.3]);

        let mask = TierParamMask {
            tier: Tier::Lite,
            is_stereo: false,
            opt_acoustic: false,
            opt_dynamics: false,
            min_svf_k: 0.05,
            lock_post_clip_tail: false,
        };
        let (x, lo, hi) = pack_tier_params(&model, mask);
        // Strip 0 mono without vt: w_in_mid(4) -> L_0 `(log2_fc_hz, eta=ln k)` at indices 4..12.
        for l in 0..4 {
            let k_slot = 4 + 2 * l + 1;
            let expected_eta = model.strips[0].stages_l[0].k[l].ln();
            assert!((x[k_slot] - expected_eta).abs() < 1.0e-12);
            assert!((lo[k_slot] - 0.05_f64.ln()).abs() < 1.0e-12);
            assert!((hi[k_slot] - SVF_K_MAX.ln()).abs() < 1.0e-12);
        }

        let cfg = SonaV5EvalConfig {
            tier: Tier::Lite,
            sample_rate_hz: sr,
            oversample_factor: 1,
            ..SonaV5EvalConfig::default()
        };
        let bptt = eval_v5_model_chunked_bptt(&model, &in_l, &in_l, &adj_l, &adj_l, &cfg).unwrap();
        let ana = pack_tier_grads(&model, &bptt.grads, mask);
        let eval_obj = |m: &SonaV5ModelF64| -> f64 {
            let fwd = eval_v5_model_forward(m, &in_l, &in_l, &cfg).unwrap();
            (0..n).map(|i| 2.0 * fwd.out_l[i] * adj_l[i]).sum()
        };
        let eps = 3.0e-6;
        for slot in 4..12 {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[slot] += eps;
            xm[slot] -= eps;
            let mut mp = model.clone();
            let mut mm = model.clone();
            unpack_tier_params(&mut mp, mask, &xp);
            unpack_tier_params(&mut mm, mask, &xm);
            let fd = (eval_obj(&mp) - eval_obj(&mm)) / (2.0 * eps);
            let rel = (ana[slot] - fd).abs() / ana[slot].abs().max(fd.abs()).max(1.0e-3);
            assert!(
                rel < 1.0e-6,
                "SVF LogBox/Poincare-Euclidean FD mismatch at slot {slot}: ana={:.10e} fd={:.10e} rel={rel:.3e}",
                ana[slot],
                fd
            );
        }
    }
}
