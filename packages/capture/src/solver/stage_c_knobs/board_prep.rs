#![forbid(unsafe_code)]
//! Stage C control normalization, `MODE_A_SWEEP` window slicing, `0-ULP` `StarCenter`-preserving
//! board preparation, and per-stem `7,104 B` `"GRAS"` capsule serialization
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

    // Place `6` compact causal windows across `[0..span_len)` (`0%..100%`) so the coupled 1D
    // sweep curve solver spans all broadband and dynamic regimes while shifting any window that
    // lands on a silent gap onto the nearest active-energy segment.
    let win_w = (span_len / 8).clamp(512, 1_536).min(span_len);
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

    let targets = [
        0_usize,
        (max_s * 18) / 100,
        (max_s * 36) / 100,
        (max_s * 54) / 100,
        (max_s * 75) / 100,
        max_s,
    ];
    let search_rad = (span_len / 10).max(win_w);
    let step = (win_w / 4).max(64);
    let mut chosen_starts: Vec<usize> = Vec::with_capacity(targets.len());
    for (idx, &tgt) in targets.iter().enumerate() {
        let min_s = chosen_starts
            .last()
            .map_or(0, |&prev| (prev + win_w / 2).min(max_s));
        let lo = tgt.saturating_sub(search_rad).max(min_s);
        let hi = tgt.saturating_add(search_rad).min(max_s);
        let mut best_s = tgt.clamp(min_s, max_s);
        let mut best_ok = false;
        let mut best_dist = usize::MAX;
        let mut best_rms = -1.0_f64;
        let mut cand = lo;
        while cand <= hi {
            let (rms, _) = tail_energy_and_centroid(dry_lr, cand, cand + win_w);
            let dist = cand.abs_diff(tgt);
            let ok = rms >= rms_floor;
            let better = if ok && !best_ok {
                true
            } else if ok == best_ok {
                if ok { dist < best_dist } else { rms > best_rms }
            } else {
                false
            };
            if better {
                best_s = cand;
                best_ok = ok;
                best_dist = dist;
                best_rms = rms;
            }
            if cand == hi {
                break;
            }
            cand = (cand + step).min(hi);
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

/// Builds the Stage C homotopy board from Stage B's converged `StarCenter` model while adopting
/// `R_s^2`-weighted SVD `w_ro_head[0..8]` and performing `0-ULP`-safe wakes for any dormant
/// operators needed by off-center stems. Returns `(board_model, needs_star_origin_shift)`.
pub(super) fn prepare_board_preserving_star_center(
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

    // Wake S_c drive on pure-linear bypass lanes (`lin_mix >= 0.999` -> 0-ULP at StarCenter).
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

    // Wake Pooled Q routing at zero crush depth (0-ULP at StarCenter while gamma_bc == zoh == 0).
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

    // Wake dormant Op-T Quad 0 only when StarCenter was dry and off-center stems have transport.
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

fn setting_excursion_energy(res: &PerSettingSolveResult) -> f64 {
    let th_e: f64 = res.theta_hat_delta.iter().map(|&v| v * v).sum();
    let zh_e: f64 = res.z_head_hat_per_strip[0]
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    th_e + zh_e
}

pub(super) fn serialize_gras_capsules_by_chunk_id(
    settings: &[PerSettingSolveResult],
    num_controls: usize,
    active_tier: Tier,
    board_digest: [u8; 32],
    star_delta_offset: &[f64],
    star_z_offset: &[f32; AFARS_Z_HEAD_DIM],
) -> BTreeMap<u32, Vec<u8>> {
    // Multiple MODE_A_SWEEP windows share one `stem_index` (`chunk_id`); select the highest-energy
    // window per `chunk_id` so Path-1 zero-WAV Studio mute/re-enable preserves non-null sensitivity.
    let mut best_by_id: BTreeMap<u32, (&PerSettingSolveResult, f64)> = BTreeMap::new();
    for s in settings {
        let cid = u32::from(s.stem_index);
        let energy = setting_excursion_energy(s);
        match best_by_id.get(&cid) {
            Some(&(_, best_e)) if energy <= best_e => {}
            _ => {
                best_by_id.insert(cid, (s, energy));
            }
        }
    }

    let mut out = BTreeMap::new();
    for (cid, (s, _)) in best_by_id {
        let mut shifted = s.clone();
        for (dst, &off) in shifted.theta_hat_delta.iter_mut().zip(star_delta_offset) {
            *dst -= off;
        }
        for (dst, &off) in shifted.z_head_hat_per_strip[0]
            .iter_mut()
            .zip(star_z_offset)
        {
            *dst -= off;
        }
        if shifted.is_star_center {
            shifted.theta_hat_delta.fill(0.0);
            shifted.z_head_hat_per_strip = [[0.0; AFARS_Z_HEAD_DIM]; SONA_V5_MAX_STRIPS];
        }
        if let Ok(wire) = shifted.to_gras_capsule(num_controls, active_tier, board_digest) {
            out.insert(cid, wire.as_bytes().to_vec());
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
}
