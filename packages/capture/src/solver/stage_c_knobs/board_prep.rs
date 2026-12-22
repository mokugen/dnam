#![forbid(unsafe_code)]
//! Stage C control normalization, `MODE_A_SWEEP` window slicing, `0-ULP` `ReferencePivot`-preserving
//! board preparation, and per-stem `7,104 B` `"CTLC"` capsule serialization
//! (`solver::stage_c_knobs::board_prep`).

use std::collections::BTreeMap;

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_MAX_STRIPS};
use dnam_train::{
    AfarsControlMeta, CircuitUnionBoardResult, PerSettingSolveResult, SonaV5ModelF64,
    SweepWindowSlice, is_op_t_quad_active,
};
use dnam_vm::Tier;
use dnam_vm::bin::AFARS_Z_HEAD_DIM;
use dnam_vm::control::ControlClampDescriptor;
use zerocopy::IntoBytes;

use super::sweep_windows::{build_mode_a_sweep_schedule, eval_sweep_schedule_at_frame};
use crate::proj::directory::StmcTrajectoryWindow;
use crate::proj::schema::DnamProjManifest;

/// Extracts validated monotonic `[0, r2_start, r3_start, r4_start, total]` coreset regime offsets
/// from `manifest.stems_registry` (preferring the enabled `ReferencePivot`, falling back to any
/// enabled stem with populated `extracted_physics.coreset_regime_offsets`).
#[must_use]
pub(crate) fn extract_coreset_regime_offsets(manifest: &DnamProjManifest) -> Option<[u32; 5]> {
    let valid_offsets = |ep: &crate::proj::schema::ExtractedPhysics| -> Option<[u32; 5]> {
        let o = ep.coreset_regime_offsets;
        if o[0] == 0
            && o[1] > 0
            && o[1] < o[2]
            && o[2] < o[3]
            && o[3] < o[4]
            && (o[4] as usize) >= dnam_train::solver::afars::MULTIPLE_SHOOTING_TOTAL_FRAMES
        {
            Some(o)
        } else {
            None
        }
    };
    if let Some(star) = manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        && let Some(ep) = star.extracted_physics.as_ref()
        && let Some(o) = valid_offsets(ep)
    {
        return Some(o);
    }
    manifest
        .stems_registry
        .iter()
        .filter(|s| s.enabled)
        .filter_map(|s| s.extracted_physics.as_ref().and_then(valid_offsets))
        .next()
}

/// Computes the per-stem decoded frame limit for Stage C: full `stem_active_len` on all non-fast
/// captures (enabling 4-regime warm-carry multiple-shooting across off-pivot stationary stems) and
/// `fast_fit_len` (`<= 1,536` frames) for stationary stems in fast test mode.
#[inline]
#[must_use]
pub(super) const fn stage_c_stationary_stem_cap(
    is_sweep: bool,
    is_reference_pivot: bool,
    any_sweep_enabled: bool,
    fast_mode: bool,
    stem_active_len: usize,
    fast_fit_len: usize,
) -> usize {
    if !fast_mode || is_sweep || (is_reference_pivot && any_sweep_enabled) {
        stem_active_len
    } else if fast_fit_len < stem_active_len {
        fast_fit_len
    } else {
        stem_active_len
    }
}

pub(super) fn normalize_phys_controls_to_sw_and_u(
    descs: &[ControlClampDescriptor],
    meta: &AfarsControlMeta,
    phys_f32: &[f32],
) -> ([u8; 16], [f32; 16]) {
    let mut sw = meta.default_switch_opts;
    let mut u = meta.default_u_norm;
    let p = descs.len().min(16);
    if p == 0 {
        return (sw, u);
    }
    let mut clamped_in = [0.0_f32; 16];
    for c in 0..p {
        let v = phys_f32.get(c).copied().unwrap_or(0.0);
        clamped_in[c] = if v.is_finite() { v } else { 0.0 };
    }
    let mut clamped_out = [0.0_f32; 16];
    let mut norm_out = [0.0_f32; 16];
    ControlClampDescriptor::clamp_and_normalize_all(
        &descs[..p],
        p,
        &clamped_in[..p],
        &mut clamped_out[..p],
        &mut norm_out[..p],
        &mut sw[..p],
    );
    for c in 0..p {
        if !meta.is_switch(c) {
            let uv = norm_out[c].clamp(-1.0, 1.0);
            u[c] = if uv.is_finite() { uv } else { 0.0 };
        }
    }
    (sw, u)
}

fn tail_energy_and_centroid(dry_lr: &[[f32; 2]], start: usize, end: usize) -> (f64, usize) {
    let win_len = end.saturating_sub(start);
    let tail_off = (win_len * 7) / 20;
    let tail_s = (start + tail_off).min(end);
    if tail_s >= end {
        return (0.0, start);
    }
    let mut e_sum = 0.0_f64;
    let mut t_sum = 0.0_f64;
    for (idx, &[l, r]) in dry_lr[tail_s..end].iter().enumerate() {
        let e = f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
        e_sum += e;
        t_sum += e * ((tail_s + idx) as f64);
    }
    let rms = (e_sum / ((end - tail_s) as f64)).sqrt();
    let centroid = if e_sum > 1.0e-12 {
        (t_sum / e_sum).round() as usize
    } else {
        start + (win_len * 27) / 40
    };
    (rms, centroid.clamp(start, end.saturating_sub(1)))
}

pub(super) fn build_sweep_window_slices(
    windows: &[StmcTrajectoryWindow],
    phys_f32: &[f32],
    dry_lr: &[[f32; 2]],
    n_s: usize,
    descs: &[ControlClampDescriptor],
    meta: &AfarsControlMeta,
) -> Vec<SweepWindowSlice> {
    let sched = build_mode_a_sweep_schedule(windows, phys_f32);
    let avail = dry_lr.len().min(n_s);
    // Exclude any trailing literal-zero settle pad so the outer sweep knot always sees live audio.
    let active_end = dry_lr[..avail]
        .iter()
        .rposition(|&[l, r]| l.abs().max(r.abs()) > 1.0e-4)
        .map_or(avail, |i| (i + 1).min(avail));
    let span_len = active_end.max(avail.min(1_024));

    // Place `sched.m_max` uniform knot-aligned windows for multi-knot V-fold sweeps (`M_max >= 5`,
    // covering all 9 symmetric forward/return knots `[-1, -0.5, 0, +0.5, +1, +0.5, 0, -0.5, -1]`)
    // or `6` broadband windows for legacy 2-knot ramps.
    let n_targets = if sched.m_max >= 5 {
        sched.m_max.min(16)
    } else {
        6
    };
    let win_w = (span_len / n_targets.max(2))
        .clamp(512, 1_536)
        .min(span_len);
    if span_len < 1_024 || win_w * 2 > span_len {
        let mid = span_len / 2;
        let spans = [(0, mid), (mid, span_len)];
        return spans
            .into_iter()
            .filter(|&(s, e)| e > s)
            .map(|(start_frame, end_frame)| {
                let (_, sample_frame) = tail_energy_and_centroid(dry_lr, start_frame, end_frame);
                let phys_at_win = eval_sweep_schedule_at_frame(&sched, sample_frame, n_s);
                let (switch_opts, u_norm) =
                    normalize_phys_controls_to_sw_and_u(descs, meta, &phys_at_win);
                SweepWindowSlice {
                    start_frame,
                    end_frame,
                    switch_opts,
                    u_norm,
                    weight: 1.0,
                }
            })
            .collect();
    }

    let max_s = span_len.saturating_sub(win_w);
    let probe_step = (win_w / 2).max(128);
    let mut peak_rms = 0.0_f64;
    let mut pos = 0_usize;
    while pos <= max_s {
        let (r, _) = tail_energy_and_centroid(dry_lr, pos, pos + win_w);
        peak_rms = peak_rms.max(r);
        if pos == max_s {
            break;
        }
        pos = (pos + probe_step).min(max_s);
    }
    let rms_floor = 0.15 * peak_rms;

    let targets: Vec<usize> = if sched.m_max >= 5 {
        (0..n_targets)
            .map(|k| {
                if n_targets <= 1 {
                    0
                } else {
                    (k * max_s) / (n_targets - 1)
                }
            })
            .collect()
    } else {
        vec![
            0_usize,
            (max_s * 18) / 100,
            (max_s * 36) / 100,
            (max_s * 54) / 100,
            (max_s * 75) / 100,
            max_s,
        ]
    };
    let search_rad = if sched.m_max >= 5 {
        (span_len / (n_targets * 3)).max(win_w / 4)
    } else {
        (span_len / 10).max(win_w)
    };
    let step = (win_w / 4).max(64);
    let active_min_rms = 1.0e-3_f64.min(0.1 * peak_rms);
    let mut chosen_starts: Vec<usize> = Vec::with_capacity(targets.len());
    for (idx, &tgt) in targets.iter().enumerate() {
        let min_s = chosen_starts
            .last()
            .map_or(0, |&prev| (prev + win_w / 2).min(max_s));
        let lo = tgt.saturating_sub(search_rad).max(min_s).min(max_s);
        let hi = tgt.saturating_add(search_rad).min(max_s).max(lo);
        let search_range = |r_lo: usize, r_hi: usize| -> (usize, bool, usize, f64) {
            let r_hi = r_hi.max(r_lo);
            let mut b_s = tgt.clamp(r_lo, r_hi);
            let mut b_ok = false;
            let mut b_dist = usize::MAX;
            let mut b_rms = -1.0_f64;
            let mut cand = r_lo;
            while cand <= r_hi {
                let (rms, _) = tail_energy_and_centroid(dry_lr, cand, cand + win_w);
                let dist = cand.abs_diff(tgt);
                let ok = rms >= rms_floor;
                let better = if ok && !b_ok {
                    true
                } else if ok == b_ok {
                    if ok { dist < b_dist } else { rms > b_rms }
                } else {
                    false
                };
                if better {
                    b_s = cand;
                    b_ok = ok;
                    b_dist = dist;
                    b_rms = rms;
                }
                if cand == r_hi {
                    break;
                }
                cand = (cand + step).min(r_hi);
            }
            (b_s, b_ok, b_dist, b_rms)
        };
        let (mut best_s, _best_ok, _best_dist, mut best_rms) = search_range(lo, hi);
        if active_min_rms > 0.0 && best_rms < active_min_rms {
            // Widen outward from silent decay gaps (e.g., Schoukens R2 tail pauses) to the
            // nearest active dry window while preserving monotonic room for subsequent knots.
            let wide_hi = if idx + 1 < targets.len() {
                targets[idx + 1]
                    .saturating_sub(win_w / 2)
                    .max(hi)
                    .min(max_s)
            } else {
                max_s
            };
            let (w_s, _, _, w_rms) = search_range(min_s, wide_hi);
            if w_rms > best_rms {
                best_s = w_s;
                best_rms = w_rms;
            }
            if best_rms < active_min_rms && wide_hi < max_s {
                let (f_s, _, _, f_rms) = search_range(min_s, max_s);
                if f_rms > best_rms {
                    best_s = f_s;
                }
            }
        }
        if idx + 1 == targets.len() && best_s < min_s {
            continue;
        }
        chosen_starts.push(best_s);
    }

    let mut slices = Vec::with_capacity(chosen_starts.len());
    for start_frame in chosen_starts {
        let end_frame = (start_frame + win_w).min(avail);
        if end_frame <= start_frame + 255 {
            continue;
        }
        let (_, sample_frame) = tail_energy_and_centroid(dry_lr, start_frame, end_frame);
        let phys_at_win = eval_sweep_schedule_at_frame(&sched, sample_frame, n_s);
        let (switch_opts, u_norm) = normalize_phys_controls_to_sw_and_u(descs, meta, &phys_at_win);
        slices.push(SweepWindowSlice {
            start_frame,
            end_frame,
            switch_opts,
            u_norm,
            weight: 1.0,
        });
    }
    slices
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn detect_active_tier(model: &SonaV5ModelF64) -> Tier {
    let strip_active = |s: usize| -> bool {
        let st = &model.strips[s];
        (st.w_in_mid.iter().any(|&v| v.abs() > 1.0e-7)
            || st.w_in_side.iter().any(|&v| v.abs() > 1.0e-7)
            || st.w_hwy_mid.iter().any(|&v| v.abs() > 1.0e-7)
            || st.w_hwy_side.iter().any(|&v| v.abs() > 1.0e-7)
            || st.w_vt_mid.iter().any(|&v| v.abs() > 1.0e-7)
            || st.w_vt_side.iter().any(|&v| v.abs() > 1.0e-7))
            && (st.w_ro_lr[0].iter().any(|&v| v.abs() > 1.0e-7)
                || st.w_ro_lr[1].iter().any(|&v| v.abs() > 1.0e-7))
    };
    let quad_active = |q: usize| -> bool { is_op_t_quad_active(&model.transport_quads[q]) };
    let refl_active = |range: core::ops::Range<usize>| -> bool {
        model.t_reflections[range]
            .iter()
            .any(|t| (t.gain_l.abs() + t.gain_r.abs()) > 1.0e-7)
    };
    if (4..8).any(strip_active) || quad_active(3) || refl_active(48..64) {
        Tier::Ultra
    } else if (2..4).any(strip_active) || quad_active(2) || refl_active(32..48) {
        Tier::Pro
    } else if strip_active(1) || quad_active(1) || refl_active(16..32) {
        Tier::Full
    } else {
        Tier::Lite
    }
}

/// Builds the Stage C homotopy board from Stage B's converged `ReferencePivot` model while adopting
/// `R_s^2`-weighted SVD `w_ro_head[0..8]` and performing `0-ULP`-safe wakes for any dormant
/// operators needed by off-center stems. Returns `(board_model, needs_star_origin_shift)`.
pub(super) fn prepare_board_preserving_reference_pivot(
    seed_model: &SonaV5ModelF64,
    board_res: &CircuitUnionBoardResult,
) -> (SonaV5ModelF64, bool) {
    let mut board = seed_model.clone();
    // Keep `w_ro_head[0..8]` exclusively on Arena 0 (`Strip 0`) so broadcast `z_head[0..8]`
    // delivers identical `0-ULP` control response across `Lite ⊂ Full ⊂ Pro ⊂ Ultra` (`REQ-5.5`).
    board.strips[0].w_ro_head = board_res.board_model.strips[0].w_ro_head;
    for st in board.strips.iter_mut().skip(1) {
        st.w_ro_head = [[[0.0; 28]; 2]; 8];
    }

    // Wake S_c drive on pure-linear bypass lanes (`lin_mix >= 0.999` -> 0-ULP at ReferencePivot).
    if board_res.has_active_nonlinear {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            for l in 0..4 {
                if board.strips[0].stages_s[c].drive[l] <= 1.0e-6
                    && board.strips[0].stages_s[c].lin_mix[l] >= 0.999
                {
                    board.strips[0].stages_s[c].drive[l] =
                        board_res.board_model.strips[0].stages_s[c].drive[l];
                }
            }
        }
    }

    // Wake D_c ballistics on dormant modulation lanes (0-ULP when all D_c gains are 0).
    if board_res.has_active_dynamics {
        for c in 0..SONA_V5_CELLS_PER_STRIP {
            let ds = &mut board.strips[0].stages_d[c];
            let src = &board_res.board_model.strips[0].stages_d[c];
            for l in 0..4 {
                let gain_zero = ds.b_dyn[l] == 0.0
                    && ds.beta_signed[l] == 0.0
                    && ds.beta_rect[l] == 0.0
                    && ds.vca_slope[l] == 0.0
                    && ds.w_p[l] == 0.0;
                if gain_zero && ds.tau_atk_inv_hz[l] <= 0.0 && ds.tau_rel_inv_hz[l] <= 0.0 {
                    ds.tau_atk_inv_hz[l] = src.tau_atk_inv_hz[l];
                    ds.tau_rel_inv_hz[l] = src.tau_rel_inv_hz[l];
                }
            }
        }
    }

    // Wake Pooled Q routing at zero crush depth (0-ULP at ReferencePivot while gamma_bc == zoh == 0).
    if board_res.has_active_quantizer
        && board.pooled_q.pre_mix <= 0.0
        && board.pooled_q.post_mix <= 0.0
    {
        board.pooled_q.post_mix = board_res.board_model.pooled_q.post_mix;
        board.pooled_q.beta_q = board_res.board_model.pooled_q.beta_q;
    }

    // Wake Pooled P carrier phasor when completely dormant (0-ULP when carrier gains are 0).
    if board_res.has_active_pooled_p
        && board
            .pooled_p
            .phasor_freq_hz
            .iter()
            .all(|&f| f.abs() <= 1.0e-6)
        && board
            .pooled_p
            .carrier_basis_w
            .iter()
            .flatten()
            .all(|&w| w.abs() <= 1.0e-6)
    {
        board.pooled_p.phasor_freq_hz = board_res.board_model.pooled_p.phasor_freq_hz;
        board.pooled_p.carrier_basis_w = board_res.board_model.pooled_p.carrier_basis_w;
    }

    // Wake dormant Op-T Quad 0 only when ReferencePivot was dry and off-center stems have transport.
    let mut needs_origin_shift = false;
    if board_res.has_active_transport && !is_op_t_quad_active(&board.transport_quads[0]) {
        board.transport_quads[0] = board_res.board_model.transport_quads[0];
        board.pooled_p.crossbar_op_gains[1] = board_res.board_model.pooled_p.crossbar_op_gains[1];
        for k in 0..4 {
            board.temporal_route.opt_to_lr[k] = board_res.board_model.temporal_route.opt_to_lr[k];
        }
        needs_origin_shift = true;
    }

    (board, needs_origin_shift)
}

/// Merges mirror/duplicate knot observations within one `chunk_id` (such as symmetric 9-knot
/// V-fold sweep legs) by precision-weighted averaging into `<= 5` canonical knot records so each
/// packed `"CTLC"` chunk stays compact (`W_s x 7,104 B`, `W_s = 1` stationary, `W_s <= 5` sweep)
/// and re-centers every record ONCE to `Theta_base` (`absorbed_deltas`, `absorbed_z_head`) for
/// `< 2 ms` `0-ULP` reversible Path-1 Studio zero-WAV toggles (`ref[container.proj.stat-uplo-u]`).
pub(crate) fn serialize_ctlc_capsules_by_chunk_id(
    settings: &[PerSettingSolveResult],
    meta: &AfarsControlMeta,
    active_tier: Tier,
    board_digest: [u8; 32],
    absorbed_deltas: &[f64],
    absorbed_z_head: &[f64; AFARS_Z_HEAD_DIM],
) -> BTreeMap<u32, Vec<u8>> {
    let mut by_id: BTreeMap<u32, Vec<&PerSettingSolveResult>> = BTreeMap::new();
    for s in settings {
        by_id.entry(u32::from(s.stem_index)).or_default().push(s);
    }

    let mut out = BTreeMap::new();
    for (cid, group) in by_id {
        // Group records within `cid` that share the same `(switch_opts, quantized u_norm)`
        // (collapsing symmetric V-fold forward/return legs cleanly onto the 5 canonical knots).
        let mut merged_records: Vec<PerSettingSolveResult> = Vec::new();
        for s in group {
            let match_pos = merged_records.iter().position(|prev| {
                prev.switch_opts == s.switch_opts
                    && prev
                        .u_norm
                        .iter()
                        .zip(&s.u_norm)
                        .take(meta.num_controls.min(16))
                        .all(|(&a, &b)| (a - b).abs() <= 0.12)
            });
            if let Some(pos) = match_pos {
                let dst = &mut merged_records[pos];
                let w_old = dst.stem_weight.max(1.0e-6);
                let w_new = s.stem_weight.max(1.0e-6);
                let w_tot = w_old + w_new;
                for c in 0..meta.num_controls.min(16) {
                    dst.u_norm[c] = ((f64::from(dst.u_norm[c]) * w_old
                        + f64::from(s.u_norm[c]) * w_new)
                        / w_tot) as f32;
                }
                for i in 0..dst.theta_hat_delta.len().min(s.theta_hat_delta.len()) {
                    let p_old = dst.hess_diag.get(i).copied().unwrap_or(1.0).max(1.0e-4) * w_old;
                    let p_new = s.hess_diag.get(i).copied().unwrap_or(1.0).max(1.0e-4) * w_new;
                    dst.theta_hat_delta[i] = (p_old * dst.theta_hat_delta[i]
                        + p_new * s.theta_hat_delta[i])
                        / (p_old + p_new);
                    if let Some(h) = dst.hess_diag.get_mut(i) {
                        *h = (*h + s.hess_diag.get(i).copied().unwrap_or(0.0)).min(1.0e12);
                    }
                }
                for m in 0..AFARS_Z_HEAD_DIM {
                    let p_old = f64::from(dst.z_head_prec[0][m]).max(1.0e-4) * w_old;
                    let p_new = f64::from(s.z_head_prec[0][m]).max(1.0e-4) * w_new;
                    dst.z_head_hat_per_strip[0][m] =
                        ((p_old * f64::from(dst.z_head_hat_per_strip[0][m])
                            + p_new * f64::from(s.z_head_hat_per_strip[0][m]))
                            / (p_old + p_new)) as f32;
                    dst.z_head_prec[0][m] =
                        (dst.z_head_prec[0][m] + s.z_head_prec[0][m]).min(1.0e6);
                }
                dst.stem_weight = w_tot;
                dst.uatt_loss = dst.uatt_loss.min(s.uatt_loss);
            } else {
                merged_records.push((*s).clone());
            }
        }
        // Cap any sweep chunk to at most `5` evenly spaced canonical knot records (`<= 35,520 B`).
        if merged_records.len() > 5 {
            let last = merged_records.len() - 1;
            let kept_idx = [0, last / 4, last / 2, (3 * last) / 4, last];
            merged_records = kept_idx
                .into_iter()
                .map(|i| merged_records[i].clone())
                .collect();
        }

        let mut packed = Vec::with_capacity(merged_records.len() * dnam_train::CTLC_WIRE_BYTES);
        for mut shifted in merged_records {
            for (dst, &off) in shifted.theta_hat_delta.iter_mut().zip(absorbed_deltas) {
                *dst -= off;
            }
            for (dst, &off) in shifted.z_head_hat_per_strip[0]
                .iter_mut()
                .zip(absorbed_z_head)
            {
                *dst -= off as f32;
            }
            let at_default = meta
                .moved_controls_from_default(&shifted.switch_opts, &shifted.u_norm)
                .is_empty();
            if at_default && absorbed_deltas.iter().all(|&v| v.abs() <= 1.0e-9) {
                shifted.theta_hat_delta.fill(0.0);
                shifted.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
            }
            if let Ok(wire) = shifted.to_ctlc_capsule(meta.num_controls, active_tier, board_digest)
            {
                packed.extend_from_slice(wire.as_bytes());
            }
        }
        if !packed.is_empty() {
            out.insert(cid, packed);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_active_tier_and_empty_control_normalization() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        assert_eq!(detect_active_tier(&model), Tier::Lite);
        model.t_reflections[20].gain_l = 0.25;
        assert_eq!(detect_active_tier(&model), Tier::Full);
        model.t_reflections[40].gain_l = 0.25;
        assert_eq!(detect_active_tier(&model), Tier::Pro);
        model.t_reflections[52].gain_r = 0.25;
        assert_eq!(detect_active_tier(&model), Tier::Ultra);

        let meta = AfarsControlMeta::default();
        let (sw, u) = normalize_phys_controls_to_sw_and_u(&[], &meta, &[]);
        assert_eq!(sw, [0; 16]);
        assert_eq!(u, [0.0; 16]);
    }

    #[test]
    fn test_extract_coreset_offsets_and_full_coreset_stage_c_stem_cap() {
        use crate::proj::schema::{ExtractedPhysics, StemProvenance, StemRegistryEntry};

        let mut manifest = DnamProjManifest::default_reference();
        assert_eq!(extract_coreset_regime_offsets(&manifest), None);

        let mk_stem = |id: &str, is_pivot: bool, offsets: [u32; 5]| StemRegistryEntry {
            stem_id: id.to_string(),
            chunk_id: if is_pivot { 1 } else { 2 },
            enabled: true,
            is_reference_pivot: is_pivot,
            controls_meta: BTreeMap::new(),
            provenance: StemProvenance {
                input_pcm_sha256: "0".repeat(64),
                target_pcm_sha256: "1".repeat(64),
                num_frames: 120_000,
            },
            extracted_physics: Some(ExtractedPhysics {
                coreset_regime_offsets: offsets,
                ..ExtractedPhysics::default()
            }),
            user_metadata: BTreeMap::new(),
        };

        manifest.stems_registry = vec![
            mk_stem("star", true, [0, 32_768, 73_568, 99_968, 120_000]),
            mk_stem("off", false, [0, 16_384, 52_384, 76_384, 96_000]),
        ];
        assert_eq!(
            extract_coreset_regime_offsets(&manifest),
            Some([0, 32_768, 73_568, 99_968, 120_000])
        );

        // Fallback to non-pivot enabled stem when pivot lacks populated offsets.
        manifest.stems_registry[0]
            .extracted_physics
            .as_mut()
            .unwrap()
            .coreset_regime_offsets = [0; 5];
        assert_eq!(
            extract_coreset_regime_offsets(&manifest),
            Some([0, 16_384, 52_384, 76_384, 96_000])
        );

        // Non-monotonic or too-short offsets fall back to None.
        manifest.stems_registry[1]
            .extracted_physics
            .as_mut()
            .unwrap()
            .coreset_regime_offsets = [0, 2_000, 4_000, 6_000, 8_000];
        assert_eq!(extract_coreset_regime_offsets(&manifest), None);
        manifest.stems_registry[1]
            .extracted_physics
            .as_mut()
            .unwrap()
            .coreset_regime_offsets = [0, 50_000, 40_000, 80_000, 120_000];
        assert_eq!(extract_coreset_regime_offsets(&manifest), None);

        // Full Stage C preserves full 120k coreset on off-pivot stationary stems; fast mode keeps 1,536.
        assert_eq!(
            stage_c_stationary_stem_cap(false, false, false, false, 120_000, 1_536),
            120_000
        );
        assert_eq!(
            stage_c_stationary_stem_cap(false, false, false, true, 120_000, 1_536),
            1_536
        );
        assert_eq!(
            stage_c_stationary_stem_cap(false, false, false, true, 512, 1_536),
            512
        );
        assert_eq!(
            stage_c_stationary_stem_cap(true, false, true, true, 96_000, 1_536),
            96_000
        );
        assert_eq!(
            stage_c_stationary_stem_cap(false, true, true, true, 96_000, 1_536),
            96_000
        );
    }

    #[test]
    fn test_build_sweep_window_slices_escapes_schoukens_r2_silent_decay_gap() {
        // 2.0 s (`96_000` frames at 48 kHz) Schoukens coreset has a 12,000-sample literal-zero R2
        // decay gap `[40_384..52_384]` right across the `u = +1.0` V-fold midpoint (`~47_232`);
        // every placed window must still land on active dry audio (`rms >= 1e-2`) while spanning
        // both negative and positive knots.
        let n_s = 96_000_usize;
        let dry_lr: Vec<[f32; 2]> = (0..n_s)
            .map(|i| {
                if (40_384..52_384).contains(&i) {
                    [0.0, 0.0]
                } else {
                    let t = (i as f64) / 48_000.0;
                    let s = (0.35 * (core::f64::consts::TAU * 310.0 * t).sin()) as f32;
                    [s, s]
                }
            })
            .collect();
        let vfold = [0.0_f32, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0];
        let windows: Vec<StmcTrajectoryWindow> = vfold
            .iter()
            .map(|&val| StmcTrajectoryWindow {
                control_id: 0,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: val,
                window_weight: 1.0,
                emr_velocity: 0.0,
            })
            .collect();
        let desc = ControlClampDescriptor::range(0.0, 1.0, 0.5, 0, [0.0; 3]);
        let wire_desc = desc.to_wire();
        let meta = AfarsControlMeta::from_descriptors(&[wire_desc]);
        let slices = build_sweep_window_slices(&windows, &[0.5], &dry_lr, n_s, &[desc], &meta);
        assert_eq!(slices.len(), 9);
        let mut u_min = f32::INFINITY;
        let mut u_max = f32::NEG_INFINITY;
        for (idx, s) in slices.iter().enumerate() {
            let (rms, _) = tail_energy_and_centroid(&dry_lr, s.start_frame, s.end_frame);
            assert!(
                rms >= 1.0e-2,
                "window {idx} [{}, {}) landed in silent gap: dry_rms={rms:.4e}",
                s.start_frame,
                s.end_frame
            );
            u_min = u_min.min(s.u_norm[0]);
            u_max = u_max.max(s.u_norm[0]);
        }
        assert!(u_min <= -0.80, "expected negative sweep span, got {u_min}");
        assert!(u_max >= 0.70, "expected positive apex span, got {u_max}");

        // Short sweep clips where `min_s > tgt + search_rad` must clamp safely without panicking.
        let short_n = 1_536_usize;
        let short_slices = build_sweep_window_slices(
            &windows,
            &[0.5],
            &dry_lr[..short_n],
            short_n,
            &[desc],
            &meta,
        );
        assert!(!short_slices.is_empty());
        assert!(short_slices.iter().all(|s| s.end_frame <= short_n));
    }
}
