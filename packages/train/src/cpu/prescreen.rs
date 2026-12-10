//! Deterministic CPU reference runner for `prescreen_population`
//! (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

use core::f32::consts::FRAC_1_SQRT_2;

use dnam_kernels::{
    GpuVec4, KernelVec4, MIN_SAG_GAIN, SonaParaLruDuhemCoeffs4, TptSvfCoeffs4,
    apply_stereo_link_vec4_pair, canonicalize_zero_f32_bits, eval_alg_adaa1_vec4,
    prewarp_tan_pi_f_over_fs_f32, scrub_clamped_alg_endpoint_f32, step_paralru_duhem_v4_vec4,
    step_tpt_svf_vec4,
};

use crate::error::TrainError;
use crate::gpu::abi::{PRESCREEN_SEED_PARAM_STRIDE, TILE_FRAMES};
use crate::runner::types::PrescreenInput;

const MIN_EPS_NOISE: f32 = 1.0e-12;
const IEEE_F32_EXP_MASK: u32 = 0x7f80_0000;

#[inline(always)]
const fn is_finite_f32(x: f32) -> bool {
    (x.to_bits() & IEEE_F32_EXP_MASK) != IEEE_F32_EXP_MASK
}

#[inline(always)]
fn clamp_f32_safe(x: f32, lo: f32, hi: f32) -> f32 {
    if is_finite_f32(x) {
        canonicalize_zero_f32_bits(x.clamp(lo, hi))
    } else if x.is_nan() {
        lo
    } else if x > 0.0 {
        hi
    } else {
        lo
    }
}

struct PrescreenQuad {
    svf: TptSvfCoeffs4<GpuVec4>,
    two_svf_g: f32,
    w_lp: f32,
    w_bp: f32,
    w_hp: f32,
    w_dir: f32,
    lru: SonaParaLruDuhemCoeffs4<GpuVec4>,
    rect_sign: f32,
    sag_depth: f32,
    adaa_drive: f32,
    lru_bias_drive: f32,
}

fn load_prescreen_quad(
    seed_params: &[f32],
    seed_idx: usize,
    quad_idx: usize,
    num_seeds: usize,
    num_quads: usize,
) -> PrescreenQuad {
    let per_quad_len = num_seeds * num_quads * PRESCREEN_SEED_PARAM_STRIDE;
    let base = if seed_params.len() >= per_quad_len {
        (seed_idx * num_quads + quad_idx) * PRESCREEN_SEED_PARAM_STRIDE
    } else {
        seed_idx * PRESCREEN_SEED_PARAM_STRIDE
    };
    let read = |off: usize| seed_params[(base + off).min(seed_params.len() - 1)];
    let fc_ratio = if is_finite_f32(read(0)) {
        read(0)
    } else {
        1.0e-3
    };
    let g = prewarp_tan_pi_f_over_fs_f32(fc_ratio);
    let q_val = if is_finite_f32(read(1)) {
        clamp_f32_safe(read(1), 0.05, 64.0)
    } else {
        FRAC_1_SQRT_2
    };
    let k = 1.0 / q_val;
    PrescreenQuad {
        svf: TptSvfCoeffs4::from_gk(GpuVec4::splat(g), GpuVec4::splat(k)),
        two_svf_g: clamp_f32_safe(g + g, 0.0, 128.0),
        w_lp: canonicalize_zero_f32_bits(read(2)),
        w_bp: canonicalize_zero_f32_bits(read(3)),
        w_hp: canonicalize_zero_f32_bits(read(4)),
        w_dir: canonicalize_zero_f32_bits(read(5)),
        lru: SonaParaLruDuhemCoeffs4::from_clamped(
            GpuVec4::splat(canonicalize_zero_f32_bits(read(6))),
            GpuVec4::splat(canonicalize_zero_f32_bits(read(7))),
            GpuVec4::splat(canonicalize_zero_f32_bits(read(8))),
            GpuVec4::splat(canonicalize_zero_f32_bits(read(9))),
            GpuVec4::splat(canonicalize_zero_f32_bits(read(10))),
            GpuVec4::splat(canonicalize_zero_f32_bits(read(11))),
        ),
        rect_sign: clamp_f32_safe(read(12), -1.0, 1.0),
        sag_depth: clamp_f32_safe(read(13), -4.0, 4.0),
        adaa_drive: clamp_f32_safe(read(14), -64.0, 64.0),
        lru_bias_drive: clamp_f32_safe(read(15), -64.0, 64.0),
    }
}

/// Deterministic CPU reference implementation of `prescreen_population`.
pub fn run_prescreen_population_cpu(input: &PrescreenInput<'_>) -> Result<Vec<f32>, TrainError> {
    let (num_seeds, num_frames, num_quads, num_stems) = input.validate()?;
    let num_tiles = num_frames.div_ceil(TILE_FRAMES);
    let eps_floor =
        if is_finite_f32(input.uniforms.eps_floor) && input.uniforms.eps_floor > MIN_EPS_NOISE {
            input.uniforms.eps_floor
        } else {
            MIN_EPS_NOISE
        };
    let mut losses = Vec::with_capacity(num_stems * num_seeds * num_tiles);

    for s in 0..num_stems {
        for seed in 0..num_seeds {
            for tile in 0..num_tiles {
                let start = tile * TILE_FRAMES;
                let end = (start + TILE_FRAMES).min(num_frames);
                let mut pred = vec![[0.0_f32; 2]; end - start];
                for q in 0..num_quads {
                    let qp = load_prescreen_quad(input.seed_params, seed, q, num_seeds, num_quads);
                    let (mut s1_l, mut s2_l, mut s1_r, mut s2_r) = (
                        GpuVec4::zero(),
                        GpuVec4::zero(),
                        GpuVec4::zero(),
                        GpuVec4::zero(),
                    );
                    let (mut v_l, mut v_r, mut rp_l, mut rp_r) = (
                        GpuVec4::zero(),
                        GpuVec4::zero(),
                        GpuVec4::zero(),
                        GpuVec4::zero(),
                    );
                    for (lt, frame) in (start..end).enumerate() {
                        let [in_l, in_r] = input.input_audio[s * num_frames + frame];
                        let (in_l, in_r) = (
                            canonicalize_zero_f32_bits(in_l),
                            canonicalize_zero_f32_bits(in_r),
                        );
                        let sl =
                            step_tpt_svf_vec4(GpuVec4::splat(in_l), &mut s1_l, &mut s2_l, &qp.svf);
                        let sr =
                            step_tpt_svf_vec4(GpuVec4::splat(in_r), &mut s1_r, &mut s2_r, &qp.svf);
                        let tone_l = sl.lp.to_array()[0] * qp.w_lp
                            + sl.bp.to_array()[0] * qp.w_bp
                            + sl.hp.to_array()[0] * qp.w_hp
                            + in_l * qp.w_dir;
                        let tone_r = sr.lp.to_array()[0] * qp.w_lp
                            + sr.bp.to_array()[0] * qp.w_bp
                            + sr.hp.to_array()[0] * qp.w_hp
                            + in_r * qp.w_dir;
                        let vl = step_paralru_duhem_v4_vec4(
                            GpuVec4::splat(qp.rect_sign * tone_l),
                            GpuVec4::splat(qp.two_svf_g * sl.bp.to_array()[0]),
                            &mut v_l,
                            &qp.lru,
                        );
                        let vr = step_paralru_duhem_v4_vec4(
                            GpuVec4::splat(qp.rect_sign * tone_r),
                            GpuVec4::splat(qp.two_svf_g * sr.bp.to_array()[0]),
                            &mut v_r,
                            &qp.lru,
                        );
                        let (vel, ver) = apply_stereo_link_vec4_pair(vl, vr, qp.lru.stereo_link);
                        let sag_l = (1.0 - qp.sag_depth * vel.to_array()[0]).max(MIN_SAG_GAIN);
                        let sag_r = (1.0 - qp.sag_depth * ver.to_array()[0]).max(MIN_SAG_GAIN);
                        let r_l = GpuVec4::splat(scrub_clamped_alg_endpoint_f32(
                            tone_l * qp.adaa_drive * sag_l + qp.lru_bias_drive * vel.to_array()[0],
                        ));
                        let r_r = GpuVec4::splat(scrub_clamped_alg_endpoint_f32(
                            tone_r * qp.adaa_drive * sag_r + qp.lru_bias_drive * ver.to_array()[0],
                        ));
                        let (ol, _, _) = eval_alg_adaa1_vec4(rp_l, r_l);
                        let (or, _, _) = eval_alg_adaa1_vec4(rp_r, r_r);
                        rp_l = r_l;
                        rp_r = r_r;
                        pred[lt][0] += ol.to_array()[0];
                        pred[lt][1] += or.to_array()[0];
                    }
                }
                let mut pred_e = 0.0_f32;
                let mut tgt_e = 0.0_f32;
                let mut dot_pt = 0.0_f32;
                for (lt, frame) in (start..end).enumerate() {
                    let [tl, tr] = input.target_audio[s * num_frames + frame];
                    let (pl, pr) = (pred[lt][0], pred[lt][1]);
                    pred_e += pl * pl + pr * pr;
                    tgt_e += tl * tl + tr * tr;
                    dot_pt += pl * tl + pr * tr;
                }
                let r_sq = (dot_pt / (pred_e + eps_floor)) * (dot_pt / (tgt_e + eps_floor));
                losses.push(clamp_f32_safe(1.0 - r_sq, 0.0, 1.0));
            }
        }
    }
    Ok(losses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::abi::PrescreenUniforms;

    #[test]
    fn test_cpu_prescreen_population() {
        // verify[train.pipeline.webgpu-scans-and-ozaki]
        let n = 300;
        let in_a: Vec<[f32; 2]> = (0..n)
            .map(|t| {
                let ph = t as f32;
                [
                    0.55 * (0.21 * ph).sin() + 0.30 * (1.35 * ph).cos() + 0.22 * (2.55 * ph).sin(),
                    0.45 * (0.21 * ph).cos() + 0.28 * (1.42 * ph).sin() + 0.18 * (2.63 * ph).cos(),
                ]
            })
            .collect();
        let tg_a: Vec<[f32; 2]> = (0..n)
            .map(|t| {
                let ph = t as f32;
                [
                    0.35 * (0.21 * ph).sin() + 0.24 * (1.35 * ph).cos() + 0.16 * (2.55 * ph).sin(),
                    0.25 * (0.23 * ph).cos() + 0.22 * (1.42 * ph).sin() + 0.14 * (2.63 * ph).cos(),
                ]
            })
            .collect();
        let mut seeds = vec![0.0_f32; 32];
        for i in 0..2 {
            let b = i * 16;
            seeds[b] = 0.05 + 0.04 * (i as f32);
            seeds[b + 1] = 0.8;
            seeds[b + 2] = 0.5;
            seeds[b + 6] = 0.8;
            seeds[b + 7] = 0.3;
            seeds[b + 12] = 1.0;
            seeds[b + 14] = 1.2;
        }
        let losses = run_prescreen_population_cpu(&PrescreenInput {
            uniforms: PrescreenUniforms {
                num_seeds: 2,
                num_frames: n as u32,
                num_quads: 1,
                num_stems: 1,
                sample_rate_hz: 48_000.0,
                eps_floor: 1.0e-5,
                _pad0: 0,
                _pad1: 0,
            },
            input_audio: &in_a,
            target_audio: &tg_a,
            seed_params: &seeds,
        })
        .unwrap();
        assert_eq!(losses.len(), 4);
        assert!(losses.iter().all(|v| v.is_finite() && *v > 0.0));

        // Cover non-finite seed_params/eps handling (`clamp_f32_safe` NaN/±inf) and shared per-seed params (`num_quads = 2`).
        let mut nf_seeds = vec![0.0_f32; 32];
        nf_seeds[0] = f32::NAN;
        nf_seeds[1] = f32::INFINITY;
        nf_seeds[2] = -f32::INFINITY;
        nf_seeds[12] = f32::NAN;
        nf_seeds[13] = f32::INFINITY;
        nf_seeds[14] = -f32::INFINITY;
        nf_seeds[15] = 1.0;
        let nf_losses = run_prescreen_population_cpu(&PrescreenInput {
            uniforms: PrescreenUniforms {
                num_seeds: 2,
                num_frames: 32,
                num_quads: 2,
                num_stems: 1,
                sample_rate_hz: 48_000.0,
                eps_floor: f32::NAN,
                _pad0: 0,
                _pad1: 0,
            },
            input_audio: &in_a[..32],
            target_audio: &tg_a[..32],
            seed_params: &nf_seeds,
        })
        .unwrap();
        assert_eq!(nf_losses.len(), 2);
        assert!(nf_losses.iter().all(|v| v.is_finite()));

        // Scale invariance: scaling targets by 10x and 0.1x preserves rank and loss (`1 - cos^2`).
        let scale_vec = |v: &[[f32; 2]], k: f32| -> Vec<[f32; 2]> {
            v.iter().map(|&[l, r]| [l * k, r * k]).collect()
        };
        let tg_big = scale_vec(&tg_a, 10.0);
        let tg_small = scale_vec(&tg_a, 0.1);
        let losses_big = run_prescreen_population_cpu(&PrescreenInput {
            uniforms: PrescreenUniforms {
                num_seeds: 2,
                num_frames: n as u32,
                num_quads: 1,
                num_stems: 1,
                sample_rate_hz: 48_000.0,
                eps_floor: 1.0e-5,
                _pad0: 0,
                _pad1: 0,
            },
            input_audio: &in_a,
            target_audio: &tg_big,
            seed_params: &seeds,
        })
        .unwrap();
        let losses_small = run_prescreen_population_cpu(&PrescreenInput {
            uniforms: PrescreenUniforms {
                num_seeds: 2,
                num_frames: n as u32,
                num_quads: 1,
                num_stems: 1,
                sample_rate_hz: 48_000.0,
                eps_floor: 1.0e-5,
                _pad0: 0,
                _pad1: 0,
            },
            input_audio: &in_a,
            target_audio: &tg_small,
            seed_params: &seeds,
        })
        .unwrap();
        for (&lb, &ls) in losses_big.iter().zip(&losses_small) {
            assert!((lb - ls).abs() < 5.0e-3, "big={lb} small={ls}");
        }
    }
}
