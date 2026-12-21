//! SONA v5.0 `Arena 0..3` invariant clamping (`SonaV5AtomicStripWire`,
//! `TransportReflectionBank16Wire`, `TransportQuadWire`, `ControlBusAfarsV5Wire`) and Phase-2
//! 2,048-sample differential stereo `[CLAMP-RAIL]` lockup burst (`ADR-0030`,
//! `ref[train.audit.phase2.clamp-rail]`).

use dnam_kernels::{
    MAX_DYN_D_B_DYN, MAX_DYN_D_BETA, MAX_DYN_D_W_P, MAX_LTV_OCT_WEIGHT, MAX_LTV_TPT_K_BASE,
    MAX_LTV_TPT_W_K, MAX_MIX_M_MS_COUPLE, MAX_SHAPE_S_DRIVE, MAX_SHAPE_S_G_EVEN,
    MAX_SHAPE_S_HYST_ETA, MAX_SHAPE_S_HYST_RHO, MIN_SHAPE_S_ACTIVE_HYST_RHO, MixMParams,
    TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32, TANK_MAX_SIGMA_SAT_FP16, f32_to_fp16, fp16_to_f32,
};
use dnam_vm::bin::{
    AFARS_Z_HEAD_DIM, AfarsTargetKind, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT, DnamBinView, STRIP_RECT_SIGN_MASK_VALID,
    SonaV5AtomicStripWire, T_REFL_BANK_TAPS, TRANSPORT_FLAG_EXT_F32, TransportQuadWire,
    TransportReflectionBank16Wire,
};
use dnam_vm::math::{DefaultMathBackend, TANK_DC_BLOCKER_48K_F32};
use dnam_vm::{SonaVm, Tier};
use zerocopy::byteorder::little_endian::{F32, U16};

use crate::error::TrainError;

use super::{
    RAIL_BURST_FRAMES, RAIL_OUTPUT_CEIL, RAIL_OUTPUT_HIT_THRESHOLD, RAIL_PREACT_HIT_THRESHOLD,
    RAIL_STIM_OMEGA_A, RAIL_STIM_OMEGA_B, SAT_OCCUPANCY_LIMIT,
};

fn clamp_f32_wire(w: F32, lo: f32, hi: f32, fallback: f32) -> F32 {
    let v = w.get();
    F32::new(if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    })
}

fn clamp_fp16_wire(w: U16, lo: f32, hi: f32, fallback: f32) -> U16 {
    let v = fp16_to_f32(w.get());
    let clamped = if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    };
    U16::new(f32_to_fp16(if clamped == 0.0 { 0.0 } else { clamped }))
}

/// Adjusts quantized `(delay_samples, ramp_spans_samples, lfo_depth_bits)` so
/// `f64::from(d) - f64::from(fp16_to_f32(lfo_bits)).abs() - 0.5 * f64::from(s).abs() >= lane_floor`
/// holds strictly after `f32`/`fp16` quantization (`ref[train.audit.phase3.clamp-dynamic]`).
/// Clamps all active `TransportQuad` delays inside `a0..a3` to the causal floor after quantization.
pub fn enforce_post_quant_transport_delay_floor(
    delay_samples: f32,
    ramp_spans_samples: f32,
    lfo_depth_bits: u16,
    lane_floor: f64,
) -> (f32, f32, u16) {
    let floor_f64 = lane_floor.clamp(5.0, 240_000.0);
    let floor_f32 = floor_f64 as f32;
    let mut d = if delay_samples.is_finite() {
        delay_samples.clamp(floor_f32, 240_000.0)
    } else {
        floor_f32.max(16.0)
    };
    let mut s = if ramp_spans_samples.is_finite() {
        ramp_spans_samples.clamp(0.0, 48_000.0)
    } else {
        0.0
    };
    let lfo_f32 = fp16_to_f32(lfo_depth_bits);
    let mut lfo_bits = if lfo_f32.is_finite() {
        let clamped = lfo_f32.clamp(0.0, 512.0);
        if clamped == 0.0 {
            0
        } else {
            f32_to_fp16(clamped)
        }
    } else {
        0
    };
    let margin_ok = |dv: f32, sv: f32, lb: u16| -> bool {
        let dl = f64::from(fp16_to_f32(lb)).abs();
        f64::from(dv) - dl - 0.5 * f64::from(sv).abs() >= floor_f64
    };
    if !margin_ok(d, s, lfo_bits) {
        let dl = f64::from(fp16_to_f32(lfo_bits)).abs();
        let req = floor_f64 + dl + 0.5 * f64::from(s).abs();
        if req <= 240_000.0 {
            d = (req as f32).clamp(floor_f32, 240_000.0);
            while !margin_ok(d, s, lfo_bits) && d < 240_000.0 {
                d = f32::from_bits(d.to_bits() + 1);
            }
        }
        if !margin_ok(d, s, lfo_bits) {
            while !margin_ok(d, s, lfo_bits) && lfo_bits > 0 {
                lfo_bits -= 1;
            }
            if !margin_ok(d, s, lfo_bits) {
                let max_s = ((f64::from(d) - floor_f64) * 2.0).max(0.0);
                s = (max_s as f32).clamp(0.0, 48_000.0);
                while !margin_ok(d, s, lfo_bits) && s > 0.0 {
                    s = f32::from_bits(s.to_bits() - 1);
                }
            }
        }
    }
    (d, s, lfo_bits)
}

fn clamp_strip_wire(strip: &mut SonaV5AtomicStripWire) {
    for l in 0..4 {
        strip.w_in_mid_fp16[l] = clamp_fp16_wire(strip.w_in_mid_fp16[l], -16.0, 16.0, 0.0);
        strip.w_in_side_fp16[l] = clamp_fp16_wire(strip.w_in_side_fp16[l], -16.0, 16.0, 0.0);
        strip.w_hwy_mid_fp16[l] = clamp_fp16_wire(strip.w_hwy_mid_fp16[l], -16.0, 16.0, 0.0);
        strip.w_hwy_side_fp16[l] = clamp_fp16_wire(strip.w_hwy_side_fp16[l], -16.0, 16.0, 0.0);
        strip.w_vt_mid_fp16[l] = clamp_fp16_wire(strip.w_vt_mid_fp16[l], -16.0, 16.0, 0.0);
        strip.w_vt_side_fp16[l] = clamp_fp16_wire(strip.w_vt_side_fp16[l], -16.0, 16.0, 0.0);
    }
    for (s_idx, lw) in strip.stages_l.iter_mut().enumerate() {
        for l in 0..4 {
            lw.log2_fc_hz[l] = clamp_f32_wire(
                lw.log2_fc_hz[l],
                core::f32::consts::LOG2_10,
                18.0,
                3.0 * core::f32::consts::LOG2_10,
            );
            lw.k_fp16[l] = clamp_fp16_wire(
                lw.k_fp16[l],
                0.01,
                MAX_LTV_TPT_K_BASE,
                core::f32::consts::FRAC_1_SQRT_2,
            );
            lw.c_lp_fp16[l] = clamp_fp16_wire(lw.c_lp_fp16[l], -16.0, 16.0, 0.0);
            lw.c_bp_fp16[l] = clamp_fp16_wire(lw.c_bp_fp16[l], -16.0, 16.0, 0.0);
            lw.c_u_fp16[l] = clamp_fp16_wire(lw.c_u_fp16[l], -16.0, 16.0, 0.0);
            if s_idx == 0 {
                lw.env_w_g_fp16[l] = U16::new(0);
                lw.env_w_k_fp16[l] = U16::new(0);
            } else {
                lw.env_w_g_fp16[l] = clamp_fp16_wire(
                    lw.env_w_g_fp16[l],
                    -MAX_LTV_OCT_WEIGHT,
                    MAX_LTV_OCT_WEIGHT,
                    0.0,
                );
                lw.env_w_k_fp16[l] = clamp_fp16_wire(lw.env_w_k_fp16[l], 0.0, MAX_LTV_TPT_W_K, 0.0);
            }
            lw.p_w_g_fp16[l] = clamp_fp16_wire(
                lw.p_w_g_fp16[l],
                -MAX_LTV_OCT_WEIGHT,
                MAX_LTV_OCT_WEIGHT,
                0.0,
            );
        }
    }
    for mw in &mut strip.stages_m {
        let mut raw_cols = [[0.0_f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                let v = fp16_to_f32(mw.cols_fp16[col][row].get());
                raw_cols[col][row] = if v.is_finite() { v } else { 0.0 };
            }
        }
        let ms = fp16_to_f32(mw.ms_couple_fp16.get());
        let ms_c = if ms.is_finite() {
            ms.clamp(0.0, MAX_MIX_M_MS_COUPLE)
        } else {
            0.0
        };
        let proj = MixMParams::from_cols_contractive(raw_cols, ms_c);
        for col in 0..4 {
            for row in 0..4 {
                mw.cols_fp16[col][row] = U16::new(f32_to_fp16(proj.cols[col][row]));
            }
        }
        mw.ms_couple_fp16 = U16::new(f32_to_fp16(proj.ms_couple));
        mw.reserved = U16::new(0);
    }
    for dw in &mut strip.stages_d {
        for l in 0..4 {
            dw.tau_atk_inv_hz[l] = clamp_f32_wire(dw.tau_atk_inv_hz[l], 0.0, 1.0e6, 0.0);
            dw.tau_rel_inv_hz[l] = clamp_f32_wire(dw.tau_rel_inv_hz[l], 0.0, 1.0e6, 0.0);
            dw.beta_signed_fp16[l] =
                clamp_fp16_wire(dw.beta_signed_fp16[l], -MAX_DYN_D_BETA, MAX_DYN_D_BETA, 0.0);
            dw.beta_rect_fp16[l] = clamp_fp16_wire(dw.beta_rect_fp16[l], 0.0, MAX_DYN_D_BETA, 0.0);
            dw.stereo_link_fp16[l] = clamp_fp16_wire(dw.stereo_link_fp16[l], 0.0, 1.0, 0.0);
            dw.w_p_fp16[l] = clamp_fp16_wire(dw.w_p_fp16[l], -MAX_DYN_D_W_P, MAX_DYN_D_W_P, 0.0);
            dw.b_dyn_fp16[l] =
                clamp_fp16_wire(dw.b_dyn_fp16[l], -MAX_DYN_D_B_DYN, MAX_DYN_D_B_DYN, 0.0);
        }
    }
    for sw in &mut strip.stages_s {
        for l in 0..4 {
            sw.drive_fp16[l] = clamp_fp16_wire(sw.drive_fp16[l], 0.0, MAX_SHAPE_S_DRIVE, 0.0);
            sw.g_even_fp16[l] = clamp_fp16_wire(
                sw.g_even_fp16[l],
                -MAX_SHAPE_S_G_EVEN,
                MAX_SHAPE_S_G_EVEN,
                0.0,
            );
            sw.wf_mix_fp16[l] = clamp_fp16_wire(sw.wf_mix_fp16[l], 0.0, 1.0, 0.0);
            sw.lin_mix_fp16[l] = clamp_fp16_wire(sw.lin_mix_fp16[l], 0.0, 1.0, 1.0);
        }
        sw.rect_sign_mask = U16::new(sw.rect_sign_mask.get() & STRIP_RECT_SIGN_MASK_VALID);
    }
    for c in 0..4 {
        for l in 0..4 {
            let rho = fp16_to_f32(strip.hyst_rho_fp16[c][l].get());
            let rho_c = if rho.is_finite() && rho >= MIN_SHAPE_S_ACTIVE_HYST_RHO {
                rho.min(MAX_SHAPE_S_HYST_RHO)
            } else {
                0.0
            };
            strip.hyst_rho_fp16[c][l] = U16::new(f32_to_fp16(rho_c));
            strip.hyst_eta_fp16[c][l] =
                clamp_fp16_wire(strip.hyst_eta_fp16[c][l], 0.0, MAX_SHAPE_S_HYST_ETA, 0.0);
        }
    }
    for b in &mut strip.post_s3_b_modal_f32 {
        let v = b.get();
        *b = F32::new(if !v.is_finite() || v == 0.0 {
            1.0
        } else {
            v.clamp(0.0625, 16.0)
        });
    }
    strip._pad_64 = [0; 4];
}

fn clamp_reflection_bank_wire(bank: &mut TransportReflectionBank16Wire) {
    for i in 0..T_REFL_BANK_TAPS {
        let d = bank.delay_samples_48k[i].get();
        bank.delay_samples_48k[i] = F32::new(if d.is_finite() && d >= 1.0 {
            d.min(240_000.0)
        } else {
            0.0
        });
        bank.damp_log2_fc_hz[i] = clamp_f32_wire(bank.damp_log2_fc_hz[i], 0.0, 18.5, 0.0);
        bank.gain_l_f32[i] = clamp_f32_wire(bank.gain_l_f32[i], -16.0, 16.0, 0.0);
        bank.gain_r_f32[i] = clamp_f32_wire(bank.gain_r_f32[i], -16.0, 16.0, 0.0);
    }
}

fn clamp_transport_quad_wire(tq: &mut TransportQuadWire) {
    tq.g_loop = clamp_f32_wire(tq.g_loop, -TANK_MAX_G_LIN_F32, TANK_MAX_G_LIN_F32, 0.0);
    tq.r_dc = clamp_f32_wire(tq.r_dc, 0.95, 0.999_995, TANK_DC_BLOCKER_48K_F32);
    tq.damp_pole = clamp_f32_wire(tq.damp_pole, 0.0, 0.9995, 0.0);
    tq.lfo_rate_hz = clamp_f32_wire(tq.lfo_rate_hz, 0.0, 16.0, 0.0);
    tq.ramp_rate_hz = clamp_f32_wire(tq.ramp_rate_hz, -64.0, 64.0, 0.0);
    tq.reserved_52_56 = F32::new(0.0);
    tq.scat_psi_fp16 = clamp_fp16_wire(
        tq.scat_psi_fp16,
        -core::f32::consts::PI,
        core::f32::consts::PI,
        0.0,
    );
    tq.fb_psi_fp16 = clamp_fp16_wire(
        tq.fb_psi_fp16,
        -core::f32::consts::PI,
        core::f32::consts::PI,
        0.0,
    );
    let sig_raw = fp16_to_f32(tq.sigma_knee_fp16.get());
    let sig_bits = if !sig_raw.is_finite() || sig_raw <= 0.0 || sig_raw >= TANK_MAX_SIGMA_SAT_F32 {
        TANK_MAX_SIGMA_SAT_FP16
    } else {
        f32_to_fp16(sig_raw.clamp(1.0e-3, TANK_MAX_SIGMA_SAT_F32))
    };
    tq.sigma_knee_fp16 = U16::new(sig_bits);
    tq.freeze_mix_fp16 = clamp_fp16_wire(tq.freeze_mix_fp16, 0.0, 0.999, 0.0);
    tq.flags &= TRANSPORT_FLAG_EXT_F32;
    tq.reserved = 0;
    let mut clean_src = 0_u16;
    for k in 0..4 {
        let nib = (tq.lfo_lane_src_packed.get() >> (k * 4)) & 0x0F;
        if nib <= 4 {
            clean_src |= nib << (k * 4);
        }
        tq.allpass_g_fp16[k] = clamp_fp16_wire(tq.allpass_g_fp16[k], -0.75, 0.75, 0.0);
    }
    tq.lfo_lane_src_packed = U16::new(clean_src);
    tq.reserved_v4_ext = [U16::new(0); 11];
}

/// Clamps all SONA v5.0 `Arena 0` stability invariants in place (`ref[train.audit.phase2.clamp-rail]`).
pub fn enforce_arena0_stability_invariants(a0: &mut Arena0LiteWire) {
    clamp_strip_wire(&mut a0.strip_0);
    clamp_reflection_bank_wire(&mut a0.reflections_lite);
    clamp_transport_quad_wire(&mut a0.transport_lite);
}

/// Clamps all SONA v5.0 `Arena 0..3` stability invariants across present tiers.
pub fn enforce_all_v5_arenas_stability_invariants(
    a0: &mut Arena0LiteWire,
    a1: Option<&mut Arena1FullDeltaWire>,
    a2: Option<&mut Arena2ProDeltaWire>,
    a3: Option<&mut Arena3UltraDeltaWire>,
) {
    enforce_arena0_stability_invariants(a0);
    if let Some(a1) = a1 {
        clamp_strip_wire(&mut a1.strip_1);
        clamp_reflection_bank_wire(&mut a1.reflections_full);
        clamp_transport_quad_wire(&mut a1.transport_full);
    }
    if let Some(a2) = a2 {
        for s in &mut a2.strips_pro {
            clamp_strip_wire(s);
        }
        clamp_reflection_bank_wire(&mut a2.reflections_pro);
        clamp_transport_quad_wire(&mut a2.transport_pro);
    }
    if let Some(a3) = a3 {
        for s in &mut a3.strips_ultra {
            clamp_strip_wire(s);
        }
        clamp_reflection_bank_wire(&mut a3.reflections_ultra);
        clamp_transport_quad_wire(&mut a3.transport_ultra);
    }
}

/// Outcome of the Phase-2 2,048-sample differential stereo `[CLAMP-RAIL]` burst.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RailBurstReport {
    /// Count of samples exceeding `|y_c[n]| >= 25.0` or non-finite.
    pub sat_hits: usize,
    /// Fraction `sat_hits / 2048`.
    pub occupancy: f64,
    /// Peak output sample magnitude observed across the burst.
    pub max_abs_out: f32,
    /// Whether any output sample was `NaN` or infinite.
    pub non_finite: bool,
    /// Whether rail lockup / saturation occupancy `> 0.95` / ceiling breach triggered.
    pub flagged: bool,
    /// Safe input attenuation factor (`clamp(2.0 / max(eff_drive, 2.0), 0.05, 1.0)` when flagged).
    pub safe_scale: f64,
}

/// Borrowed latched `AFARS` target deltas and `SO(8)` `z_head[0..8]` pair for [`run_phase2_rail_burst_reuse`].
pub type AfarsLatchedTargets<'a> = (&'a [(AfarsTargetKind, f32)], &'a [f32; AFARS_Z_HEAD_DIM]);

/// Runs the normative Phase-2 `[CLAMP-RAIL]` 2,048-sample differential stereo `[+x[n], -x[n]]`
/// stability burst on an existing persistent `SonaVm` (`ref[train.audit.phase2.clamp-rail]`).
pub fn run_phase2_rail_burst_reuse(
    vm: &mut SonaVm<'_, DefaultMathBackend>,
    is_stereo: bool,
    d_corner: f64,
    latched_afars: Option<AfarsLatchedTargets<'_>>,
) -> Result<RailBurstReport, TrainError> {
    let eff_drive = if d_corner.is_finite() {
        d_corner.clamp(0.1, 64.0)
    } else {
        1.0
    };
    let mut stim = [0.0_f32; RAIL_BURST_FRAMES];
    for (n, dst) in stim.iter_mut().enumerate() {
        let nf = n as f64;
        *dst = (0.85
            * eff_drive
            * ((RAIL_STIM_OMEGA_A * nf).sin() + 0.35 * (RAIL_STIM_OMEGA_B * nf).cos()))
            as f32;
    }

    let mut eval_polarity = |sign_r: f32| -> Result<(usize, f32, bool), TrainError> {
        if let Some((targets, z_head)) = latched_afars {
            vm.reset_with_latched_afars_targets(targets, z_head);
        } else {
            vm.reset_and_set_controls_immediate(&[])?;
        }
        let mut in_r = [0.0_f32; RAIL_BURST_FRAMES];
        for (dst, &s) in in_r.iter_mut().zip(&stim) {
            *dst = sign_r * s;
        }
        let mut out_l = [0.0_f32; RAIL_BURST_FRAMES];
        let mut out_r = [0.0_f32; RAIL_BURST_FRAMES];
        let mut off = 0_usize;
        while off < RAIL_BURST_FRAMES {
            let chunk = (RAIL_BURST_FRAMES - off).min(64);
            vm.process_block(
                &stim[off..off + chunk],
                &in_r[off..off + chunk],
                &mut out_l[off..off + chunk],
                &mut out_r[off..off + chunk],
            )?;
            off += chunk;
        }
        let mut sat_hits = 0_usize;
        let mut max_abs_out = 0.0_f32;
        let mut non_finite = false;
        for (&yl, &yr) in out_l.iter().zip(&out_r) {
            if !yl.is_finite() || !yr.is_finite() {
                non_finite = true;
                sat_hits += 1;
                continue;
            }
            let mag = yl.abs().max(yr.abs());
            max_abs_out = max_abs_out.max(mag);
            if mag >= RAIL_OUTPUT_HIT_THRESHOLD {
                sat_hits += 1;
            }
        }
        Ok((sat_hits, max_abs_out, non_finite))
    };

    let (mut sat_hits, mut max_abs_out, mut non_finite) = eval_polarity(-1.0)?;
    if !is_stereo {
        let (sh2, max2, nf2) = eval_polarity(1.0)?;
        sat_hits = sat_hits.max(sh2);
        max_abs_out = max_abs_out.max(max2);
        non_finite |= nf2;
    }

    let occupancy = (sat_hits as f64) / (RAIL_BURST_FRAMES as f64);
    let flagged = non_finite || max_abs_out > RAIL_OUTPUT_CEIL || occupancy > SAT_OCCUPANCY_LIMIT;
    let safe_scale = if flagged {
        (2.0 / eff_drive.max(2.0)).clamp(0.05, 1.0)
    } else {
        1.0
    };
    Ok(RailBurstReport {
        sat_hits,
        occupancy,
        max_abs_out,
        non_finite,
        flagged,
        safe_scale,
    })
}

/// Runs the normative Phase-2 `[CLAMP-RAIL]` 2,048-sample differential stereo `[+x[n], -x[n]]`
/// stability burst through `dnam_vm::SonaVm` on `tier` (`ref[train.audit.phase2.clamp-rail]`).
pub fn run_phase2_rail_burst(
    dnam_bin: &[u8],
    tier: Tier,
    sample_rate_hz: f32,
    d_corner: f64,
) -> Result<RailBurstReport, TrainError> {
    let view = DnamBinView::parse(dnam_bin)?;
    let is_stereo = (view.header.flags.get() & DNBN_FLAG_STEREO_OUT) != 0;
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(dnam_bin, tier, sample_rate_hz)?;
    run_phase2_rail_burst_reuse(&mut vm, is_stereo, d_corner, None)
}

/// Evaluates whether a scalar pre-activation trajectory stayed strictly below the
/// `[CLAMP-RAIL]` occupancy ceiling (`|u_nl| >= 8.0`).
#[must_use]
pub fn check_preact_occupancy(u_nl: &[f64]) -> bool {
    if u_nl.is_empty() {
        return true;
    }
    let hits = u_nl
        .iter()
        .filter(|&&v| !v.is_finite() || v.abs() >= RAIL_PREACT_HIT_THRESHOLD)
        .count();
    (hits as f64) / (u_nl.len() as f64) <= SAT_OCCUPANCY_LIMIT
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_vm::DnamBinBuildInput;
    use dnam_vm::bin::{DNBN_FLAG_STEREO_OUT, encode_dnam_bin};

    #[test]
    fn test_v5_arena0_invariants_and_rail_burst() {
        assert!(check_preact_occupancy(&[1.0, 2.0, 9.0, 0.5]));
        assert!(!check_preact_occupancy(&[9.0; 25]));

        let mut a0_safe = DnamBinBuildInput::default_arena0_lite();
        a0_safe.meta_and_pooled_pq.g_di_lr = [F32::new(1.0), F32::new(1.0)];
        a0_safe.transport_lite.r_dc = F32::new(0.985);
        a0_safe.transport_lite.sigma_knee_fp16 = U16::new(0xFC00);
        a0_safe.reflections_lite.delay_samples_48k[0] = F32::new(0.5);
        a0_safe.reflections_lite.gain_l_f32[0] = F32::new(32.0);
        a0_safe.strip_0.post_s3_b_modal_f32[0] = F32::new(0.0);
        a0_safe.strip_0.stages_s[0].rect_sign_mask = U16::new(0xFFFF);
        a0_safe.transport_lite.lfo_lane_src_packed = U16::new(0xF531);

        let mut a1 = Arena1FullDeltaWire::default_v5();
        let mut a2 = Arena2ProDeltaWire::default_v5();
        let mut a3 = Arena3UltraDeltaWire::default_v5();
        enforce_all_v5_arenas_stability_invariants(
            &mut a0_safe,
            Some(&mut a1),
            Some(&mut a2),
            Some(&mut a3),
        );
        assert_eq!(a0_safe.transport_lite.r_dc.get(), 0.985);
        assert_eq!(
            a0_safe.transport_lite.sigma_knee_fp16.get(),
            TANK_MAX_SIGMA_SAT_FP16
        );
        assert_eq!(a0_safe.reflections_lite.delay_samples_48k[0].get(), 0.0);
        assert_eq!(a0_safe.reflections_lite.gain_l_f32[0].get(), 16.0);
        assert_eq!(a0_safe.strip_0.post_s3_b_modal_f32[0].get(), 1.0);
        assert_eq!(
            a0_safe.strip_0.stages_s[0].rect_sign_mask.get(),
            STRIP_RECT_SIGN_MASK_VALID
        );
        assert_eq!(a0_safe.transport_lite.lfo_lane_src_packed.get(), 0x0031);

        let bin_safe = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 100.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [7; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0_safe,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let rep_safe = run_phase2_rail_burst(&bin_safe, Tier::Lite, 48_000.0, 1.0).unwrap();
        assert!(!rep_safe.flagged && rep_safe.safe_scale == 1.0);

        let mut a0_hot = a0_safe;
        a0_hot.meta_and_pooled_pq.g_di_lr = [F32::new(12.0), F32::new(12.0)];
        let bin_hot = encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 4_096,
            dc_blocker_pole_5hz: TANK_DC_BLOCKER_48K_F32,
            tail_time_ms: 100.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [8; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0_hot,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .unwrap();
        let rep_hot = run_phase2_rail_burst(&bin_hot, Tier::Lite, 48_000.0, 40.0).unwrap();
        assert!(rep_hot.flagged && (rep_hot.safe_scale - 0.05).abs() < 1.0e-12);
    }
}
