//! Per-stem pre-core and post-core forward evaluators plus FiLM parameter injection.

use core::f64::consts::LN_2;

use dnam_kernels::{
    CORE_OS_LIVE_LATENCY_1X, MAX_ADAA_DRIVE, MAX_LRU_BIAS_DRIVE, MAX_OUT_GAIN, MIN_TPT_G,
    SOFT_RECT_EPS, SONA_V4_FRONT_SVF_SLOTS, TINY_CROSSING_EPS,
};

use super::{G_OCT_LIMIT, PerStemFilmState, SVF_K_MAX, SVF_K_MIN};
use crate::TrainError;
use crate::gpu::abi::{
    BLOCK_IDX_DIRECT_LINEAR, CORE_INPUT_VEC4_STRIDE, FEATURE_VEC4_STRIDE, FusedScanUniforms,
};
use crate::runner::{FusedCoreScanInput, TrainRunner};
use crate::solver::model::cascade::{
    downsample_lane_2x_f64, front_svf_count_for_quads, pack_front_svf_params, sanitize_unit_f64,
    upsample_stereo_2x_f64,
};
use crate::solver::model::{CoreQuadF64, SonaModelF64};
use crate::solver::pass2_opt::adjoints::{
    eval_kautz_bank_stereo_v4_and_adjoint, eval_ro_pole_hp_and_adjoint,
};
use crate::solver::pass2_opt::crossbar::{CrossbarForwardTrace, eval_crossbar_forward_at_rate};
use crate::solver::pass2_opt::eval::core_adj::active_tiles_for_quads as core_active_tiles_for_quads;
use crate::solver::pass2_opt::op_n_pre::{OpNPreParams, eval_op_n_pre_with_kappa_and_adjoint};
use crate::solver::pass2_opt::op_t_quad::{
    OpTBankEvalSpec, eval_op_t_bank_stereo_with_cb_lfo_and_adjoint, is_op_t_quad_active,
};
use crate::solver::pass2_opt::sensory::eval_sensory_quad_and_adjoint;

/// Cached per-stem pre-core state needed for exact reverse-time BPTT.
pub(crate) struct StemPreCache {
    pub n: usize,
    pub os_lat: usize,
    pub n_eff: usize,
    pub frames_core: usize,
    pub os2x: bool,
    pub rho_core: f64,
    pub in_pad_l: Vec<f64>,
    pub in_pad_r: Vec<f64>,
    pub sense_l: Vec<f64>,
    pub sense_r: Vec<f64>,
    pub u_core_l: Vec<f64>,
    pub u_core_r: Vec<f64>,
    pub crossbar: CrossbarForwardTrace,
    pub num_front: usize,
    pub front_inputs: Vec<[f32; 4]>,
    pub front_checkpoints: Vec<[f32; 4]>,
    pub front_outputs: Vec<[f32; 4]>,
    pub op_t_wet_l: Vec<f64>,
    pub op_t_wet_r: Vec<f64>,
}

pub(super) struct StemPostCache {
    pub(super) pre_conv_l: Vec<f64>,
    pub(super) pre_conv_r: Vec<f64>,
    pub(super) pred_l: Vec<f64>,
    pub(super) pred_r: Vec<f64>,
}

#[inline]
pub(crate) fn active_tiles_for_quads(q_opt: usize) -> usize {
    core_active_tiles_for_quads(q_opt)
}

/// Applies FiLM deltas (`stem_idx == 0` is `StarCenter` identity) to `base[..q_opt]`.
#[must_use]
pub(crate) fn apply_film_to_quads(
    base: &[CoreQuadF64],
    film: &PerStemFilmState,
    stem_idx: usize,
    q_opt: usize,
) -> Vec<CoreQuadF64> {
    let mut out = base[..q_opt].to_vec();
    if stem_idx == 0 {
        return out;
    }
    let rep_idx = stem_idx - 1;
    let g_min = f64::from(MIN_TPT_G);
    let adaa_max = f64::from(MAX_ADAA_DRIVE);
    let lru_max = f64::from(MAX_LRU_BIAS_DRIVE);
    let out_max = f64::from(MAX_OUT_GAIN);
    for (q, quad) in out.iter_mut().enumerate() {
        for c in 0..4 {
            let d = film.lane_slice(rep_idx, q * 4 + c);
            let g_oct = d[0].clamp(-G_OCT_LIMIT, G_OCT_LIMIT);
            quad.svf_g[c] = (quad.svf_g[c] * (g_oct * LN_2).exp()).clamp(g_min, 64.0);
            quad.svf_k[c] = (quad.svf_k[c] + d[1]).clamp(SVF_K_MIN, SVF_K_MAX);
            quad.adaa_drive[c] = (quad.adaa_drive[c] + d[2]).clamp(-adaa_max, adaa_max);
            quad.lru_bias_drive[c] = (quad.lru_bias_drive[c] + d[3]).clamp(-lru_max, lru_max);
            quad.out_gain[c] = (quad.out_gain[c] + d[4]).clamp(-out_max, out_max);
        }
    }
    out
}

pub(super) fn is_front_svf_active(model: &SonaModelF64, num_front: usize) -> bool {
    model.front_svf[..num_front].iter().any(|fs| {
        fs.front_c_lp.iter().any(|&v| v.abs() > 1e-12)
            || fs.front_c_bp.iter().any(|&v| v.abs() > 1e-12)
            || fs.front_c_u.iter().any(|&v| (v - 1.0).abs() > 1e-12)
    })
}

pub(crate) fn eval_stem_pre_core(
    runner: &TrainRunner,
    model: &SonaModelF64,
    in_l: &[f64],
    in_r: &[f64],
    q_opt: usize,
) -> Result<(StemPreCache, Vec<[f32; 4]>), TrainError> {
    let n = in_l.len().min(in_r.len());
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let os2x = sr <= 192_000.0;
    let os_lat = if os2x { CORE_OS_LIVE_LATENCY_1X } else { 0 };
    let n_eff = n + os_lat;
    let mut in_pad_l = Vec::with_capacity(n_eff);
    in_pad_l.extend_from_slice(&in_l[..n]);
    in_pad_l.resize(n_eff, 0.0);
    let mut in_pad_r = Vec::with_capacity(n_eff);
    in_pad_r.extend_from_slice(&in_r[..n]);
    in_pad_r.resize(n_eff, 0.0);

    let rho_sr = 48_000.0 / sr;
    let rho_core = if os2x { 0.5 * rho_sr } else { rho_sr };
    let frames_core = if os2x { 2 * n_eff } else { n_eff };
    let sr_core = if os2x { 2.0 * sr } else { sr };

    let (sense_l, sense_r, _) =
        eval_sensory_quad_and_adjoint(model, &in_pad_l, &in_pad_r, None, None);
    let op_n_params = OpNPreParams {
        gamma_bc: model.op_n_pre_gamma_bc,
        zoh_hold_depth: model.op_n_pre_zoh_hold_depth,
        kappa_h: model.op_n_pre_kappa_h,
        beta_q: model.op_n_pre_beta_q,
        sample_rate_hz: sr,
    };
    let (pre_l, _) = eval_op_n_pre_with_kappa_and_adjoint(&sense_l, op_n_params, None, None);
    let (pre_r, _) = eval_op_n_pre_with_kappa_and_adjoint(&sense_r, op_n_params, None, None);

    let (u_core_l, u_core_r) = if os2x {
        upsample_stereo_2x_f64(&pre_l, &pre_r)
    } else {
        (pre_l, pre_r)
    };
    let include_stereo_phase = q_opt > 4;
    let crossbar = eval_crossbar_forward_at_rate(
        model,
        &u_core_l,
        &u_core_r,
        q_opt,
        include_stereo_phase,
        sr_core,
    );

    let mut base_core_inputs = vec![[0.0_f32; 4]; q_opt * frames_core * CORE_INPUT_VEC4_STRIDE];
    for q in 0..q_opt {
        let quad = &model.core_quads[q];
        let in_mid: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_mid_weight[d], -16.0, 16.0, 0.0));
        let in_side: [f64; 4] =
            core::array::from_fn(|d| sanitize_unit_f64(quad.in_side_weight[d], -16.0, 16.0, 0.0));
        for t in 0..frames_core {
            let ul = sanitize_unit_f64(u_core_l[t], -1.0e6, 1.0e6, 0.0);
            let ur = sanitize_unit_f64(u_core_r[t], -1.0e6, 1.0e6, 0.0);
            let mid = 0.5 * (ul + ur);
            let side = 0.5 * (ul - ur);
            let cb_l = crossbar.cb_add_l[q * frames_core + t];
            let cb_r = crossbar.cb_add_r[q * frames_core + t];
            let base = (q * frames_core + t) * CORE_INPUT_VEC4_STRIDE;
            let mut acc_l = [0.0_f32; 4];
            let mut acc_r = [0.0_f32; 4];
            for d in 0..4 {
                acc_l[d] = (in_mid[d] * mid + in_side[d] * side + cb_l[d]) as f32;
                acc_r[d] = (in_mid[d] * mid - in_side[d] * side + cb_r[d]) as f32;
            }
            base_core_inputs[base] = acc_l;
            base_core_inputs[base + 1] = acc_r;
        }
    }

    let num_front = front_svf_count_for_quads(q_opt).min(3);
    let mut front_inputs = Vec::new();
    let mut front_checkpoints = Vec::new();
    let mut front_outputs = Vec::new();
    if is_front_svf_active(model, num_front) {
        front_inputs = vec![[0.0_f32; 4]; num_front * frames_core * CORE_INPUT_VEC4_STRIDE];
        for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
            let src = &base_core_inputs[cq * frames_core * CORE_INPUT_VEC4_STRIDE
                ..(cq + 1) * frames_core * CORE_INPUT_VEC4_STRIDE];
            let dst = &mut front_inputs[fi * frames_core * CORE_INPUT_VEC4_STRIDE
                ..(fi + 1) * frames_core * CORE_INPUT_VEC4_STRIDE];
            dst.copy_from_slice(src);
        }
        let front_params = pack_front_svf_params(model, num_front, rho_core);
        let num_tiles = frames_core.div_ceil(256);
        let fwd = runner.fused_core_scan_256(&FusedCoreScanInput {
            uniforms: FusedScanUniforms {
                num_frames: frames_core as u32,
                num_tiles: num_tiles as u32,
                num_quads: num_front as u32,
                num_stems: 1,
                tile_start: 0,
                soft_rect_eps: SOFT_RECT_EPS,
                tiny_crossing_eps: TINY_CROSSING_EPS,
                block_idx: BLOCK_IDX_DIRECT_LINEAR,
            },
            core_inputs: &front_inputs,
            quad_params: &front_params,
            initial_checkpoints: None,
        })?;
        for (fi, &cq) in SONA_V4_FRONT_SVF_SLOTS[..num_front].iter().enumerate() {
            for t in 0..frames_core {
                let f_base = (fi * frames_core + t) * FEATURE_VEC4_STRIDE;
                let dst_base = (cq * frames_core + t) * CORE_INPUT_VEC4_STRIDE;
                base_core_inputs[dst_base] = fwd.feature_outputs[f_base + 2];
                base_core_inputs[dst_base + 1] = fwd.feature_outputs[f_base + 3];
            }
        }
        front_checkpoints = fwd.tile_checkpoints;
        front_outputs = fwd.feature_outputs;
    }

    Ok((
        StemPreCache {
            n,
            os_lat,
            n_eff,
            frames_core,
            os2x,
            rho_core,
            in_pad_l,
            in_pad_r,
            sense_l,
            sense_r,
            u_core_l,
            u_core_r,
            crossbar,
            num_front,
            front_inputs,
            front_checkpoints,
            front_outputs,
            op_t_wet_l: Vec::new(),
            op_t_wet_r: Vec::new(),
        },
        base_core_inputs,
    ))
}

pub(super) fn eval_stem_post_core(
    model: &SonaModelF64,
    pre: &StemPreCache,
    stem_features: &[[f32; 4]],
    q_opt: usize,
    k_opt: usize,
) -> StemPostCache {
    let frames_core = pre.frames_core;
    let n = pre.n;
    let n_eff = pre.n_eff;
    let os_lat = pre.os_lat;
    let sr = if model.sample_rate_hz.is_finite() && model.sample_rate_hz > 0.0 {
        model.sample_rate_hz
    } else {
        48_000.0
    };
    let mut pre_ro_l = vec![0.0_f64; frames_core];
    let mut pre_ro_r = vec![0.0_f64; frames_core];
    let mut dir_ro_l = vec![0.0_f64; frames_core];
    let mut dir_ro_r = vec![0.0_f64; frames_core];

    for q in 0..q_opt {
        for t in 0..frames_core {
            let f_base = (q * frames_core + t) * FEATURE_VEC4_STRIDE;
            let lru_l = stem_features[f_base];
            let lru_r = stem_features[f_base + 1];
            let odd_l = stem_features[f_base + 2];
            let odd_r = stem_features[f_base + 3];
            let even_l = stem_features[f_base + 4];
            let even_r = stem_features[f_base + 5];
            let (mut pl, mut pr, mut dl, mut dr) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for c in 0..4 {
                let w = &model.w_ro[q * 4 + c];
                let (ol, or_) = (f64::from(odd_l[c]), f64::from(odd_r[c]));
                let (el, er) = (f64::from(even_l[c]), f64::from(even_r[c]));
                let (ll, lr) = (f64::from(lru_l[c]), f64::from(lru_r[c]));
                pl += w[0] * ol + w[2] * el + w[4] * ll;
                pr += w[1] * or_ + w[3] * er + w[5] * lr;
                dl += w[6] * ol + w[8] * el + w[10] * ll;
                dr += w[7] * or_ + w[9] * er + w[11] * lr;
            }
            pre_ro_l[t] += pl;
            pre_ro_r[t] += pr;
            dir_ro_l[t] += dl;
            dir_ro_r[t] += dr;
        }
    }

    let (hp_l, _) =
        eval_ro_pole_hp_and_adjoint(&pre.u_core_l, model.ro_pole_48k, pre.rho_core, None, None);
    let (hp_r, _) =
        eval_ro_pole_hp_and_adjoint(&pre.u_core_r, model.ro_pole_48k, pre.rho_core, None, None);
    for t in 0..frames_core {
        pre_ro_l[t] +=
            model.pre_conv_u_gain[0] * pre.u_core_l[t] + model.pre_conv_hp_gain[0] * hp_l[t];
        pre_ro_r[t] +=
            model.pre_conv_u_gain[1] * pre.u_core_r[t] + model.pre_conv_hp_gain[1] * hp_r[t];
        dir_ro_l[t] +=
            model.direct_s2_u_gain[0] * pre.u_core_l[t] + model.direct_s2_hp_gain[0] * hp_l[t];
        dir_ro_r[t] +=
            model.direct_s2_u_gain[1] * pre.u_core_r[t] + model.direct_s2_hp_gain[1] * hp_r[t];
    }

    let (pre_conv_l, pre_conv_r, mut x_tank_l, mut x_tank_r) = if pre.os2x {
        (
            downsample_lane_2x_f64(&pre_ro_l),
            downsample_lane_2x_f64(&pre_ro_r),
            downsample_lane_2x_f64(&dir_ro_l),
            downsample_lane_2x_f64(&dir_ro_r),
        )
    } else {
        (pre_ro_l, pre_ro_r, dir_ro_l, dir_ro_r)
    };

    let active_fir = model.active_fir_taps.min(model.fir_l.len());
    for t in 0..n_eff {
        let mut fl = 0.0_f64;
        let mut fr = 0.0_f64;
        let taps = active_fir.min(t + 1);
        for k in 0..taps {
            fl += model.fir_l[k] * pre_conv_l[t - k];
            fr += model.fir_r[k] * pre_conv_r[t - k];
        }
        x_tank_l[t] += fl;
        x_tank_r[t] += fr;
    }

    if k_opt > 0 {
        let (k_l, k_r, _) = eval_kautz_bank_stereo_v4_and_adjoint(
            &pre_conv_l,
            &pre_conv_r,
            &model.kautz[..k_opt],
            sr,
            None,
            None,
        );
        for t in 0..n_eff {
            x_tank_l[t] += k_l[t];
            x_tank_r[t] += k_r[t];
        }
    }

    let dry_mix = sanitize_unit_f64(model.tank_dry_mix, -2.0, 2.0, 1.0);
    let wet_scale = sanitize_unit_f64(model.op_t_wet_scale, 0.0, 2.0, 1.0);
    let mut full_l: Vec<f64> = x_tank_l.iter().map(|&v| dry_mix * v).collect();
    let mut full_r: Vec<f64> = x_tank_r.iter().map(|&v| dry_mix * v).collect();
    if model.transport_quads.iter().any(is_op_t_quad_active) {
        let active_opt =
            crate::solver::pass2_opt::eval::core_adj::active_opt_quads_for_core_quads(q_opt);
        let cb_lfo = model.extract_cb_lfo_context();
        let (op_t_wet_l, op_t_wet_r, _) = eval_op_t_bank_stereo_with_cb_lfo_and_adjoint(
            (&x_tank_l, &x_tank_r),
            &model.transport_quads,
            OpTBankEvalSpec {
                active_quads: active_opt,
                sample_rate_hz: sr,
                wet_dc_pole_48k: model.dc_blocker_pole_5hz,
                cb_lfo: &cb_lfo,
            },
            None,
        );
        for t in 0..n_eff {
            full_l[t] += wet_scale * op_t_wet_l[t];
            full_r[t] += wet_scale * op_t_wet_r[t];
        }
    }
    let _ = (&pre.op_t_wet_l, &pre.op_t_wet_r);
    StemPostCache {
        pre_conv_l,
        pre_conv_r,
        pred_l: full_l[os_lat..os_lat + n].to_vec(),
        pred_r: full_r[os_lat..os_lat + n].to_vec(),
    }
}
