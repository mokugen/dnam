//! `0.000000 ULP` Signed-Permutation Strip-Lane & Intra-Tier `SO(k)` Strip-Permutation Buyer Gauge
//! Watermarking across `[1, 2, 4, 8]` `SONA v5.0` atomic strips (`16 / 32 / 64 / 128` hidden cell
//! lanes, `ref[sec.watermark.reciprocal-gauge]`).
//!
//! Each atomic strip `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` has `4` cells × `4` lanes = `16`
//! independent hidden sign bits `s[c][l] in {-1, +1}`:
//! - `w_in_mid[l]`, `w_in_side[l]`, `w_hwy_mid[l]`, `w_hwy_side[l]`, `w_vt_mid[l]`, `w_vt_side[l]`
//!   scaled by `s[0][l]`
//! - `M_0[src][dst]` scaled by `s[0][dst] * s[0][src]`; `M_c[src][dst]` (`c = 1..3`) scaled by
//!   `s[c][dst] * s[c-1][src]`; `M_4[src][dst]` scaled by `s[3][dst] * s[3][src]` (preserving
//!   `||M_c||_1`, `||M_c||_inf`, and `from_cols_contractive` to `0 ULP`)
//! - `D_c`: `beta_signed[l]` and `b_dyn[l]` scaled by `s[c][l]`
//! - `S_c`: `g_even[l]` scaled by `s[c][l]` and `rect_sign_mask` bit `l` toggled when `s[c][l] < 0`
//! - `ControlBusAfarsV5Wire`: sign-odd single-lane `AFARS` target weights (`D_c.b_dyn`,
//!   `D_c.beta_signed`, `S_c.g_even` across `sw_rows`, `terms_1d` `y_knots` & `s_knots`,
//!   `clique_terms`, and `dyn_terms`) XOR'd with `0x8000` when `s[c][l] < 0`
//! - `W_ro[28]` / `W_ro_head[8][2][28]`: `L_2` features `[0..8]` scaled by `s[1][f & 3]`, post-`S_3`
//!   `[L_4, L_5]` features `[8..28]` scaled by `s[3][f & 3]`.
//!
//! Additionally, strips with inactive external lane-indexed couplings (`p_w_g == 0`, `w_p == 0`,
//! zero active lane-specific `AFARS` targets on that strip, and either `strip > 0` or `AFARS`
//! inactive) support exact `0.000000 ULP` lane-pair `(0, 1) <-> (2, 3)` permutations, while `Pro`
//! (`Strips 2 <-> 3`) and `Ultra` (`(4 <-> 5)`, `(6 <-> 7)`, `((4, 5) <-> (6, 7))`) support exact
//! `0.000000 ULP` intra-tier signed-permutation `SO(k)` strip swaps paired with
//! `ControlBusAfarsV5Wire` `target_ids` `unit` remapping.

use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::{F32, U16};

use super::{STRIP_WIRE_OFFSETS_8, max_tiers_for_arena_len};
use crate::provenance::sha256::sha256_digest;
use crate::schema::DnamError;
use dnam_kernels::{SONA_V5_FEATURES_PER_STRIP, SONA_V5_L4_READOUT_OFFSET};
use dnam_vm::bin::{
    AFARS_MAX_CLIQUE_TERMS, AFARS_MAX_DYN_TERMS, AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS,
    AFARS_MAX_TERMS_1D, ARENA_TIER_BYTES, AfarsTargetId, AfarsTargetKind, Arena0LiteWire,
    Arena2ProDeltaWire, Arena3UltraDeltaWire, ControlBusAfarsV5Wire, SonaV5AtomicStripWire,
    StripDParam, StripSParam,
};

const ARENA_LITE_BYTES: usize = ARENA_TIER_BYTES[0];

/// Cumulative SONA v5.0 hidden strip-cell lanes per tier (`16 / 32 / 64 / 128` across `1 / 2 / 4 / 8` strips).
pub const SONA_SIGN_LANES_PER_TIER: [usize; 4] = [16, 32, 64, 128];
/// Maximum hidden strip-cell lanes across all `8` SONA v5.0 atomic strips (`8 x 16 = 128`).
pub const SONA_TOTAL_LANES: usize = 128;

const STRIPS_PER_TIER_CUMULATIVE: [usize; 4] = [1, 2, 4, 8];
const SIGN_BIT_FP16: u16 = 0x8000;

#[inline]
fn flip_f32_wire(slot: &mut F32, sign: f32) {
    if sign < 0.0 {
        let v = slot.get();
        if v != 0.0 {
            *slot = F32::new(-v);
        }
    }
}

#[inline]
fn flip_fp16_wire(slot: &mut U16, sign: f32) {
    if sign < 0.0 {
        let bits = slot.get();
        if (bits & 0x7FFF) != 0 {
            *slot = U16::new(bits ^ SIGN_BIT_FP16);
        }
    }
}

#[inline]
fn flip_rect_sign_mask_bit(rect_sign_mask: &mut U16, lane: usize, sign: f32) {
    if sign < 0.0 {
        *rect_sign_mask = U16::new(rect_sign_mask.get() ^ (1_u16 << lane));
    }
}

#[inline]
fn swap_lane_pairs_4<T: Copy>(arr: &mut [T; 4]) {
    arr.swap(0, 2);
    arr.swap(1, 3);
}

fn afars_targets_strip_lanes(cb: &ControlBusAfarsV5Wire, strip_idx: usize) -> bool {
    if !cb.is_active() {
        return false;
    }
    let n_targets = usize::from(cb.hdr.num_targets).min(AFARS_MAX_TARGETS);
    for slot in 0..n_targets {
        match AfarsTargetId(cb.target_ids[slot].get()).decode() {
            Some(
                AfarsTargetKind::StripL { strip, .. }
                | AfarsTargetKind::StripS { strip, .. }
                | AfarsTargetKind::StripD { strip, .. },
            ) if usize::from(strip) == strip_idx => return true,
            _ => {}
        }
    }
    false
}

fn strip_eligible_for_pair_swap(
    strip: &SonaV5AtomicStripWire,
    is_strip0_env_active: bool,
    has_lane_afars_targets: bool,
) -> bool {
    if is_strip0_env_active || has_lane_afars_targets {
        return false;
    }
    for l in &strip.stages_l {
        if l.p_w_g_fp16.iter().any(|v| (v.get() & 0x7FFF) != 0) {
            return false;
        }
    }
    for d in &strip.stages_d {
        if d.w_p_fp16.iter().any(|v| (v.get() & 0x7FFF) != 0) {
            return false;
        }
    }
    true
}

fn apply_lane_pair_swap_strip(strip: &mut SonaV5AtomicStripWire) {
    swap_lane_pairs_4(&mut strip.w_in_mid_fp16);
    swap_lane_pairs_4(&mut strip.w_in_side_fp16);
    swap_lane_pairs_4(&mut strip.w_hwy_mid_fp16);
    swap_lane_pairs_4(&mut strip.w_hwy_side_fp16);
    swap_lane_pairs_4(&mut strip.w_vt_mid_fp16);
    swap_lane_pairs_4(&mut strip.w_vt_side_fp16);
    for l in &mut strip.stages_l {
        swap_lane_pairs_4(&mut l.log2_fc_hz);
        swap_lane_pairs_4(&mut l.k_fp16);
        swap_lane_pairs_4(&mut l.c_lp_fp16);
        swap_lane_pairs_4(&mut l.c_bp_fp16);
        swap_lane_pairs_4(&mut l.c_u_fp16);
        swap_lane_pairs_4(&mut l.env_w_g_fp16);
        swap_lane_pairs_4(&mut l.env_w_k_fp16);
        swap_lane_pairs_4(&mut l.p_w_g_fp16);
    }
    for m in &mut strip.stages_m {
        for col in &mut m.cols_fp16 {
            swap_lane_pairs_4(col);
        }
        swap_lane_pairs_4(&mut m.cols_fp16);
    }
    for d in &mut strip.stages_d {
        swap_lane_pairs_4(&mut d.tau_atk_inv_hz);
        swap_lane_pairs_4(&mut d.tau_rel_inv_hz);
        swap_lane_pairs_4(&mut d.beta_signed_fp16);
        swap_lane_pairs_4(&mut d.beta_rect_fp16);
        swap_lane_pairs_4(&mut d.stereo_link_fp16);
        swap_lane_pairs_4(&mut d.vca_theta_lin_fp16);
        swap_lane_pairs_4(&mut d.vca_c_knee_fp16);
        swap_lane_pairs_4(&mut d.vca_l_scale_fp16);
        swap_lane_pairs_4(&mut d.vca_slope_fp16);
        swap_lane_pairs_4(&mut d.vca_b_makeup_fp16);
        swap_lane_pairs_4(&mut d.w_p_fp16);
        swap_lane_pairs_4(&mut d.b_dyn_fp16);
    }
    for s in &mut strip.stages_s {
        swap_lane_pairs_4(&mut s.drive_fp16);
        swap_lane_pairs_4(&mut s.g_even_fp16);
        swap_lane_pairs_4(&mut s.wf_mix_fp16);
        swap_lane_pairs_4(&mut s.lin_mix_fp16);
        let mask = s.rect_sign_mask.get();
        let lo = mask & 0x0003;
        let hi = (mask >> 2) & 0x0003;
        s.rect_sign_mask = U16::new((lo << 2) | hi);
    }
    for c in 0..4 {
        swap_lane_pairs_4(&mut strip.hyst_rho_fp16[c]);
        swap_lane_pairs_4(&mut strip.hyst_eta_fp16[c]);
    }
    strip.post_s3_b_modal_f32.swap(0, 2);
    strip.post_s3_b_modal_f32.swap(1, 3);
    strip.post_s3_b_modal_f32.swap(4, 6);
    strip.post_s3_b_modal_f32.swap(5, 7);
    for ch in 0..2 {
        for base in [0_usize, 4, 8, 12, 16, 20, 24] {
            strip.w_ro_lr_f32[ch].swap(base, base + 2);
            strip.w_ro_lr_f32[ch].swap(base + 1, base + 3);
        }
    }
    for mode in &mut strip.w_ro_head_fp16 {
        for ch_row in mode.iter_mut() {
            for base in [0_usize, 4, 8, 12, 16, 20, 24] {
                ch_row.swap(base, base + 2);
                ch_row.swap(base + 1, base + 3);
            }
        }
    }
}

pub(crate) fn flip_strip_v5_wire(strip: &mut SonaV5AtomicStripWire, s: &[[f32; 4]; 4]) {
    for l in 0..4 {
        flip_fp16_wire(&mut strip.w_in_mid_fp16[l], s[0][l]);
        flip_fp16_wire(&mut strip.w_in_side_fp16[l], s[0][l]);
        flip_fp16_wire(&mut strip.w_hwy_mid_fp16[l], s[0][l]);
        flip_fp16_wire(&mut strip.w_hwy_side_fp16[l], s[0][l]);
        flip_fp16_wire(&mut strip.w_vt_mid_fp16[l], s[0][l]);
        flip_fp16_wire(&mut strip.w_vt_side_fp16[l], s[0][l]);
    }
    for c in 0..4 {
        let s_in = if c == 0 { s[0] } else { s[c - 1] };
        let s_out = s[c];
        for src in 0..4 {
            for dst in 0..4 {
                flip_fp16_wire(
                    &mut strip.stages_m[c].cols_fp16[src][dst],
                    s_out[dst] * s_in[src],
                );
            }
        }
        for l in 0..4 {
            let sign = s_out[l];
            flip_fp16_wire(&mut strip.stages_d[c].beta_signed_fp16[l], sign);
            flip_fp16_wire(&mut strip.stages_d[c].b_dyn_fp16[l], sign);
            flip_fp16_wire(&mut strip.stages_s[c].g_even_fp16[l], sign);
            flip_rect_sign_mask_bit(&mut strip.stages_s[c].rect_sign_mask, l, sign);
        }
    }
    for src in 0..4 {
        for dst in 0..4 {
            flip_fp16_wire(
                &mut strip.stages_m[4].cols_fp16[src][dst],
                s[3][dst] * s[3][src],
            );
        }
    }
    for ch in 0..2 {
        for f in 0..SONA_V5_L4_READOUT_OFFSET {
            flip_f32_wire(&mut strip.w_ro_lr_f32[ch][f], s[1][f & 3]);
        }
        for f in SONA_V5_L4_READOUT_OFFSET..SONA_V5_FEATURES_PER_STRIP {
            flip_f32_wire(&mut strip.w_ro_lr_f32[ch][f], s[3][f & 3]);
        }
    }
    for mode in &mut strip.w_ro_head_fp16 {
        for ch_row in mode.iter_mut() {
            for f in 0..SONA_V5_L4_READOUT_OFFSET {
                flip_fp16_wire(&mut ch_row[f], s[1][f & 3]);
            }
            for f in SONA_V5_L4_READOUT_OFFSET..SONA_V5_FEATURES_PER_STRIP {
                flip_fp16_wire(&mut ch_row[f], s[3][f & 3]);
            }
        }
    }
}

/// Deterministically derives a prefix-independent 128-lane buyer sign-flip key across all `8`
/// SONA v5.0 atomic strips (`16` lanes/strip, `±1.0_f32`, `SHA-256("DNAM-WM-SONA-SIGN-V5:" || buyer_seed || [tier])`).
#[must_use]
pub fn derive_sona_sign_gauge_128(buyer_seed: &[u8; 32]) -> [f32; SONA_TOTAL_LANES] {
    let mut signs = [1.0_f32; SONA_TOTAL_LANES];
    let mut msg = [0u8; 21 + 32 + 1];
    msg[0..21].copy_from_slice(b"DNAM-WM-SONA-SIGN-V5:");
    msg[21..53].copy_from_slice(buyer_seed);

    let ranges = [(0usize, 16usize), (16, 32), (32, 64), (64, 128)];
    for (tier, &(start, end)) in ranges.iter().enumerate() {
        msg[53] = tier as u8;
        let digest = sha256_digest(&msg);
        for (bit_idx, idx) in (start..end).enumerate() {
            let byte = digest[(bit_idx >> 3) & 31];
            let bit = (byte >> (bit_idx & 7)) & 1;
            signs[idx] = if bit == 1 { 1.0 } else { -1.0 };
        }
    }
    signs
}

/// Compatibility alias returning the 128-lane SONA v5.0 buyer sign-flip gauge vector.
#[must_use]
pub fn derive_sona_sign_gauge_40(buyer_seed: &[u8; 32]) -> [f32; SONA_TOTAL_LANES] {
    derive_sona_sign_gauge_128(buyer_seed)
}

/// Deterministically derives per-strip `(0, 1) <-> (2, 3)` lane-pair swap permutation bits for
/// strips `0..8` (`SHA-256("DNAM-WM-SONA-PERM-V5:" || buyer_seed || [tier])`).
#[must_use]
pub fn derive_sona_strip_pair_perm_8(buyer_seed: &[u8; 32]) -> [bool; 8] {
    let mut perms = [false; 8];
    let mut msg = [0u8; 21 + 32 + 1];
    msg[0..21].copy_from_slice(b"DNAM-WM-SONA-PERM-V5:");
    msg[21..53].copy_from_slice(buyer_seed);
    let tier_strips = [(0usize, 1usize), (1, 2), (2, 4), (4, 8)];
    for (tier, &(s0, s1)) in tier_strips.iter().enumerate() {
        msg[53] = tier as u8;
        let digest = sha256_digest(&msg);
        for (k, slot) in perms[s0..s1].iter_mut().enumerate() {
            *slot = ((digest[0] >> k) & 1) != 0;
        }
    }
    perms
}

/// Flips IEEE-754 sign bits (`XOR 0x8000`) on every active `AFARS` weight targeting a sign-odd
/// single-lane strip parameter (`D_c.b_dyn`, `D_c.beta_signed`, or `S_c.g_even`) whose `(strip,
/// cell, lane)` sign in `signs` is negative (`ref[sec.watermark.reciprocal-gauge]`).
fn flip_afars_odd_parity_targets(cb: &mut ControlBusAfarsV5Wire, signs: &[f32]) {
    if !cb.is_active() {
        return;
    }
    let n_targets = usize::from(cb.hdr.num_targets).min(AFARS_MAX_TARGETS);
    let mut slot_flip = [false; AFARS_MAX_TARGETS];
    let mut any_flip = false;
    for slot in 0..n_targets {
        let odd_scl = match AfarsTargetId(cb.target_ids[slot].get()).decode() {
            Some(AfarsTargetKind::StripD {
                strip,
                cell,
                lane,
                param: StripDParam::BDyn | StripDParam::BetaSigned,
            })
            | Some(AfarsTargetKind::StripS {
                strip,
                cell,
                lane,
                param: StripSParam::GEven,
            }) => Some((usize::from(strip), usize::from(cell), usize::from(lane))),
            _ => None,
        };
        if let Some((strip, cell, lane)) = odd_scl {
            let idx = strip * 16 + cell * 4 + lane;
            if idx < signs.len() && signs[idx] < 0.0 {
                slot_flip[slot] = true;
                any_flip = true;
            }
        }
    }
    if !any_flip {
        return;
    }
    let n_sw = usize::from(cb.hdr.num_sw_rows).min(AFARS_MAX_SW_ROWS);
    for r in 0..n_sw {
        for slot in 0..n_targets {
            if slot_flip[slot] {
                flip_fp16_wire(&mut cb.sw_rows[r].deltas_fp16[slot], -1.0);
            }
        }
    }
    let n_terms1d = usize::from(cb.hdr.num_terms_1d).min(AFARS_MAX_TERMS_1D);
    for t in 0..n_terms1d {
        let slot = usize::from(cb.terms_1d[t].target_slot);
        if slot < n_targets && slot_flip[slot] {
            for y in &mut cb.terms_1d[t].y_knots_fp16 {
                flip_fp16_wire(y, -1.0);
            }
            for s in &mut cb.terms_1d[t].s_knots_fp16 {
                flip_fp16_wire(s, -1.0);
            }
        }
    }
    let n_cterm = usize::from(cb.hdr.num_clique_terms).min(AFARS_MAX_CLIQUE_TERMS);
    for t in 0..n_cterm {
        let slot = usize::from(cb.clique_terms[t].target_slot);
        if slot < n_targets && slot_flip[slot] {
            for c in &mut cb.clique_terms[t].coeffs_fp16 {
                flip_fp16_wire(c, -1.0);
            }
        }
    }
    let n_dyn = usize::from(cb.hdr.num_dyn_terms).min(AFARS_MAX_DYN_TERMS);
    for e in 0..n_dyn {
        let slot = usize::from(cb.dyn_terms[e].target_slot);
        if slot < n_targets && slot_flip[slot] {
            flip_fp16_wire(&mut cb.dyn_terms[e].weight_fp16, -1.0);
        }
    }
}

/// Applies the **`0.000000 ULP` Signed-Permutation Strip-Lane Buyer Gauge** across all retained
/// SONA v5.0 atomic strips (`1 / 2 / 4 / 8` strips = `16 / 32 / 64 / 128` hidden cell lanes)
/// paired with sign-odd single-lane `AFARS` target sign flips, commuting losslessly with tier
/// truncation (`Lite..Ultra`).
pub fn apply_sona_signed_permutation_gauge(
    arena: &mut [u8],
    signs: &[f32],
    pair_swaps: Option<&[bool; 8]>,
) -> Result<(), DnamError> {
    let max_tiers = max_tiers_for_arena_len(arena.len());
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_LITE_BYTES,
            actual: arena.len(),
        });
    }
    let active_lanes = SONA_SIGN_LANES_PER_TIER[max_tiers - 1];
    if signs.len() < active_lanes {
        return Err(DnamError::BufferTooSmall {
            expected: active_lanes,
            actual: signs.len(),
        });
    }
    let mut ctrl_active = false;
    let mut strip_has_lane_afars = [false; 8];
    if let Ok((a0, _)) = Arena0LiteWire::mut_from_prefix(arena) {
        ctrl_active = a0.control_bus.is_active();
        if ctrl_active {
            for (s_idx, flag) in strip_has_lane_afars.iter_mut().enumerate() {
                *flag = afars_targets_strip_lanes(&a0.control_bus, s_idx);
            }
            flip_afars_odd_parity_targets(&mut a0.control_bus, signs);
        }
    }

    let arena_len = arena.len();
    let num_strips = STRIPS_PER_TIER_CUMULATIVE[max_tiers - 1];
    for (strip_idx, &base) in STRIP_WIRE_OFFSETS_8[..num_strips].iter().enumerate() {
        let (strip, _) =
            SonaV5AtomicStripWire::mut_from_prefix(&mut arena[base..]).map_err(|_| {
                DnamError::BufferTooSmall {
                    expected: base + dnam_vm::bin::SONA_V5_STRIP_WIRE_BYTES,
                    actual: arena_len,
                }
            })?;
        let mut s = [[1.0_f32; 4]; 4];
        for c in 0..4 {
            for l in 0..4 {
                let raw = signs[strip_idx * 16 + c * 4 + l];
                s[c][l] = if raw < 0.0 { -1.0 } else { 1.0 };
            }
        }
        flip_strip_v5_wire(strip, &s);

        if let Some(swaps) = pair_swaps
            && swaps[strip_idx]
            && strip_eligible_for_pair_swap(
                strip,
                strip_idx == 0 && ctrl_active,
                strip_has_lane_afars[strip_idx],
            )
        {
            apply_lane_pair_swap_strip(strip);
        }
    }
    Ok(())
}

/// Remaps every active strip target in `ControlBusAfarsV5Wire::target_ids` according to the
/// bijection `old_to_new[old_strip] = new_strip`, preserving `owner_tier` and `tier_target_end`.
fn remap_afars_strip_ids(arena: &mut [u8], old_to_new: &[u8; 8]) {
    if let Ok((a0, _)) = Arena0LiteWire::mut_from_prefix(arena)
        && a0.control_bus.is_active()
    {
        let cb = &mut a0.control_bus;
        let n_targets = usize::from(cb.hdr.num_targets).min(AFARS_MAX_TARGETS);
        for slot in 0..n_targets {
            let remapped = AfarsTargetId(cb.target_ids[slot].get()).with_remapped_strip(old_to_new);
            cb.target_ids[slot] = U16::new(remapped.raw());
        }
    }
}

/// Deterministically derives intra-tier `0.000000 ULP` `SO(k)` signed-permutation strip swap bits
/// `(swap_pro_2_3, [swap_ultra_4_5, swap_ultra_6_7, swap_ultra_pairs_45_67])` from `buyer_seed`.
#[must_use]
pub fn derive_sona_intra_tier_strip_perm(buyer_seed: &[u8; 32]) -> (bool, [bool; 3]) {
    let mut msg = [0u8; 21 + 32 + 1];
    msg[0..21].copy_from_slice(b"DNAM-WM-STRIP-SO-K-5:");
    msg[21..53].copy_from_slice(buyer_seed);
    msg[53] = 2;
    let dig_pro = sha256_digest(&msg);
    msg[53] = 3;
    let dig_ult = sha256_digest(&msg);
    (
        (dig_pro[0] & 1) != 0,
        [
            (dig_ult[0] & 1) != 0,
            (dig_ult[0] & 2) != 0,
            (dig_ult[0] & 4) != 0,
        ],
    )
}

/// Applies the **`0.000000 ULP` Intra-Tier `SO(k)` Strip-Permutation Buyer Gauge** (`REQ-8.5`,
/// `ref[sec.watermark.reciprocal-gauge]`):
/// - `Pro` (`max_tiers >= 3`): swaps `strips_pro[0] <-> strips_pro[1]` + remaps `AFARS` `unit`
///   indices `2 <-> 3` in `target_ids`
/// - `Ultra` (`max_tiers >= 4`): swaps `(4 <-> 5)`, `(6 <-> 7)`, and/or `((4, 5) <-> (6, 7))`
///   paired with the matching `ControlBusAfarsV5Wire` `target_ids` `unit` remapping.
pub fn apply_sona_intra_tier_strip_permutation_gauge(
    arena: &mut [u8],
    swap_pro: bool,
    swap_ultra: [bool; 3],
) -> Result<(), DnamError> {
    let max_tiers = max_tiers_for_arena_len(arena.len());
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_LITE_BYTES,
            actual: arena.len(),
        });
    }
    // Track `slot_holds[new_slot] = old_strip` identically to wire swaps, then invert to `old_to_new`.
    let mut slot_holds = [0_u8, 1, 2, 3, 4, 5, 6, 7];
    if max_tiers >= 3 && swap_pro {
        if let Ok((a2, _)) = Arena2ProDeltaWire::mut_from_prefix(&mut arena[ARENA_TIER_BYTES[1]..])
        {
            a2.strips_pro.swap(0, 1);
        }
        slot_holds.swap(2, 3);
    }
    if max_tiers >= 4 {
        if swap_ultra[0] {
            if let Ok((a3, _)) =
                Arena3UltraDeltaWire::mut_from_prefix(&mut arena[ARENA_TIER_BYTES[2]..])
            {
                a3.strips_ultra.swap(0, 1);
            }
            slot_holds.swap(4, 5);
        }
        if swap_ultra[1] {
            if let Ok((a3, _)) =
                Arena3UltraDeltaWire::mut_from_prefix(&mut arena[ARENA_TIER_BYTES[2]..])
            {
                a3.strips_ultra.swap(2, 3);
            }
            slot_holds.swap(6, 7);
        }
        if swap_ultra[2] {
            if let Ok((a3, _)) =
                Arena3UltraDeltaWire::mut_from_prefix(&mut arena[ARENA_TIER_BYTES[2]..])
            {
                a3.strips_ultra.swap(0, 2);
                a3.strips_ultra.swap(1, 3);
            }
            slot_holds.swap(4, 6);
            slot_holds.swap(5, 7);
        }
    }
    let mut old_to_new = [0_u8; 8];
    for (new_slot, &old_strip) in slot_holds.iter().enumerate() {
        old_to_new[usize::from(old_strip)] = new_slot as u8;
    }
    remap_afars_strip_ids(arena, &old_to_new);
    Ok(())
}

/// Applies the **`0.000000 ULP` Strip-Lane Sign-Flip Buyer Gauge** across all retained SONA v5.0
/// atomic strips (`16 / 32 / 64 / 128` hidden cell lanes).
pub fn apply_sona_sign_gauge_watermark(arena: &mut [u8], signs: &[f32]) -> Result<(), DnamError> {
    apply_sona_signed_permutation_gauge(arena, signs, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::{extract_structural_hash_224d, structural_cosine_similarity};
    use dnam_kernels::f32_to_fp16;
    use dnam_vm::SonaVm;
    use dnam_vm::bin::{
        Arena1FullDeltaWire, Arena2ProDeltaWire, Arena3UltraDeltaWire, DNBN_FLAG_STEREO_OUT,
        DnamBinBuildInput, encode_dnam_bin,
    };
    use dnam_vm::types::Tier;
    use proptest::prelude::*;
    use zerocopy::IntoBytes;

    fn populate_rich_strip(strip: &mut SonaV5AtomicStripWire, s_idx: usize) {
        *strip = SonaV5AtomicStripWire::identity();
        for l in 0..4 {
            let sgn = if ((s_idx + l) & 1) == 0 { 1.0 } else { -1.0 };
            strip.w_in_mid_fp16[l] = U16::new(f32_to_fp16((0.35 - 0.02 * (s_idx as f32)) * sgn));
            strip.w_in_side_fp16[l] = U16::new(f32_to_fp16((0.12 - 0.01 * (s_idx as f32)) * sgn));
            if s_idx > 0 {
                strip.w_hwy_mid_fp16[l] = U16::new(f32_to_fp16(0.14 * sgn));
                strip.w_hwy_side_fp16[l] = U16::new(f32_to_fp16(-0.05 * sgn));
            }
        }
        for c in 0..4 {
            for l in 0..4 {
                let sgn = if ((s_idx + c + l) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                strip.stages_l[c].log2_fc_hz[l] = F32::new(8.5 + 0.25 * (l as f32));
                strip.stages_l[c].k_fp16[l] = U16::new(f32_to_fp16(0.707));
                strip.stages_l[c].c_lp_fp16[l] = U16::new(f32_to_fp16(0.45));
                strip.stages_l[c].c_bp_fp16[l] = U16::new(f32_to_fp16(0.25));
                strip.stages_l[c].c_u_fp16[l] = U16::new(f32_to_fp16(0.30));
                strip.stages_d[c].tau_atk_inv_hz[l] = F32::new(180.0);
                strip.stages_d[c].tau_rel_inv_hz[l] = F32::new(25.0);
                strip.stages_d[c].beta_signed_fp16[l] = U16::new(f32_to_fp16(0.3 * sgn));
                strip.stages_d[c].beta_rect_fp16[l] = U16::new(f32_to_fp16(0.5));
                strip.stages_d[c].vca_slope_fp16[l] = U16::new(f32_to_fp16(0.25));
                strip.stages_d[c].b_dyn_fp16[l] = U16::new(f32_to_fp16(0.12 * sgn));
                strip.stages_s[c].drive_fp16[l] = U16::new(f32_to_fp16(1.1 + 0.1 * (l as f32)));
                strip.stages_s[c].g_even_fp16[l] = U16::new(f32_to_fp16(0.18 * sgn));
                strip.stages_s[c].wf_mix_fp16[l] =
                    U16::new(f32_to_fp16(if (l & 1) == 0 { 0.2 } else { 0.0 }));
                strip.stages_s[c].lin_mix_fp16[l] = U16::new(f32_to_fp16(0.2));
                strip.hyst_rho_fp16[c][l] = U16::new(f32_to_fp16(0.15 + 0.05 * (l as f32)));
                strip.hyst_eta_fp16[c][l] = U16::new(f32_to_fp16(0.35 + 0.05 * (l as f32)));
            }
            for src in 0..4 {
                for dst in 0..4 {
                    let v = if src == dst {
                        0.72
                    } else {
                        0.08 * if ((src + dst) & 1) == 0 { 1.0 } else { -1.0 }
                    };
                    strip.stages_m[c].cols_fp16[src][dst] = U16::new(f32_to_fp16(v));
                }
            }
            strip.stages_m[c].ms_couple_fp16 = U16::new(f32_to_fp16(0.15));
        }
        for post_l in 4..6 {
            for l in 0..4 {
                strip.stages_l[post_l].log2_fc_hz[l] =
                    F32::new(8.8 + 0.3 * (l as f32) + 0.1 * ((post_l - 4) as f32));
                strip.stages_l[post_l].k_fp16[l] = U16::new(f32_to_fp16(0.45));
                if post_l == 4 {
                    strip.stages_l[post_l].c_bp_fp16[l] = U16::new(f32_to_fp16(0.30));
                    strip.stages_l[post_l].c_u_fp16[l] = U16::new(f32_to_fp16(0.70));
                }
            }
        }
        for src in 0..4 {
            for dst in 0..4 {
                let v = if src == dst { 0.68 } else { 0.06 };
                strip.stages_m[4].cols_fp16[src][dst] = U16::new(f32_to_fp16(v));
            }
        }
        strip.stages_m[4].ms_couple_fp16 = U16::new(f32_to_fp16(0.12));
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                let sgn = if ((s_idx + ch + f) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                strip.w_ro_lr_f32[ch][f] = F32::new(0.05 * sgn * (1.0 + 0.025 * (f as f32)));
            }
        }
    }

    fn build_rich_test_sona_arena() -> alloc::vec::Vec<u8> {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x000F);
        populate_rich_strip(&mut a0.strip_0, 0);
        let cb = &mut a0.control_bus;
        *cb = ControlBusAfarsV5Wire::active_empty();
        let tids = [
            AfarsTargetKind::StripD {
                strip: 0,
                cell: 0,
                lane: 1,
                param: StripDParam::BDyn,
            },
            AfarsTargetKind::StripS {
                strip: 2,
                cell: 1,
                lane: 2,
                param: StripSParam::GEven,
            },
            AfarsTargetKind::StripD {
                strip: 4,
                cell: 2,
                lane: 0,
                param: StripDParam::BetaSigned,
            },
        ];
        for (slot, &k) in tids.iter().enumerate() {
            cb.target_ids[slot] = U16::new(AfarsTargetId::encode(k).unwrap().raw());
        }
        cb.hdr.num_targets = tids.len() as u8;
        cb.recompute_tier_target_ends().unwrap();
        cb.hdr.switch_ctrl_mask = U16::new(1);
        cb.hdr.num_sw_rows = 1;
        cb.sw_rows[0].match_mask = U16::new(1);
        cb.sw_rows[0].match_opts[0] = 1;
        cb.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.1));
        cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        cb.hdr.num_curves_1d = 1;
        cb.hdr.num_terms_1d = 1;
        cb.terms_1d[0].target_slot = 1;
        cb.terms_1d[0].curve_idx = 0;
        cb.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(0.15));
        cb.terms_1d[0].s_knots_fp16[1] = U16::new(f32_to_fp16(0.12));
        cb.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[1, 2],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        cb.hdr.num_cliques = 1;
        cb.hdr.num_clique_terms = 1;
        cb.clique_terms[0].target_slot = 2;
        cb.clique_terms[0].clique_idx = 0;
        cb.clique_terms[0].coeffs_fp16[0] = U16::new(f32_to_fp16(0.08));
        cb.hdr.num_dyn_terms = 1;
        cb.dyn_terms[0] = dnam_vm::bin::AfarsDynTermWire {
            target_slot: 0,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.05)),
        };
        cb.validate().unwrap();

        let mut a1 = Arena1FullDeltaWire::default_v5();
        populate_rich_strip(&mut a1.strip_1, 1);

        let mut a2 = Arena2ProDeltaWire::default_v5();
        populate_rich_strip(&mut a2.strips_pro[0], 2);
        populate_rich_strip(&mut a2.strips_pro[1], 3);

        let mut a3 = Arena3UltraDeltaWire::default_v5();
        for i in 0..4 {
            populate_rich_strip(&mut a3.strips_ultra[i], 4 + i);
        }

        let mut arena = alloc::vec::Vec::with_capacity(ARENA_TIER_BYTES[3]);
        arena.extend_from_slice(a0.as_bytes());
        arena.extend_from_slice(a1.as_bytes());
        arena.extend_from_slice(a2.as_bytes());
        arena.extend_from_slice(a3.as_bytes());
        arena
    }

    fn build_dnam_bin_from_arena(arena: &[u8], tier: Tier) -> alloc::vec::Vec<u8> {
        let mut a0 = *Arena0LiteWire::ref_from_prefix(arena).unwrap().0;
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new((1_u16 << (tier.index() + 1)) - 1);
        let a1 = (tier >= Tier::Full).then(|| {
            Arena1FullDeltaWire::ref_from_prefix(&arena[ARENA_TIER_BYTES[0]..])
                .unwrap()
                .0
        });
        let a2 = (tier >= Tier::Pro).then(|| {
            Arena2ProDeltaWire::ref_from_prefix(&arena[ARENA_TIER_BYTES[1]..])
                .unwrap()
                .0
        });
        let a3 = (tier >= Tier::Ultra).then(|| {
            Arena3UltraDeltaWire::ref_from_prefix(&arena[ARENA_TIER_BYTES[2]..])
                .unwrap()
                .0
        });
        encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: DNBN_FLAG_STEREO_OUT,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 256,
            dc_blocker_pole_5hz: 0.995,
            tail_time_ms: 50.0,
            switch_xfade_samples: 64,
            content_hash_prefix: [7; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: a1,
            arena2: a2,
            arena3: a3,
        })
        .unwrap()
    }

    /// verify[sec.watermark.reciprocal-gauge]
    #[test]
    fn test_sona_signed_permutation_gauge_zero_ulp_parity_all_tiers() {
        let master = build_rich_test_sona_arena();
        let buyer_seed = [0x6D_u8; 32];
        let signs = derive_sona_sign_gauge_128(&buyer_seed);
        let perms = derive_sona_strip_pair_perm_8(&buyer_seed);
        let mut buyer = master.clone();
        apply_sona_signed_permutation_gauge(&mut buyer, &signs, Some(&perms)).unwrap();
        let (swap_pro, swap_ultra) = derive_sona_intra_tier_strip_perm(&buyer_seed);
        apply_sona_intra_tier_strip_permutation_gauge(
            &mut buyer,
            swap_pro || true,
            [true, swap_ultra[1], true],
        )
        .unwrap();
        assert_ne!(buyer, master);

        let h_m = extract_structural_hash_224d(&master).unwrap();
        let h_b = extract_structural_hash_224d(&buyer).unwrap();
        assert!((structural_cosine_similarity(&h_m, &h_b) - 1.0).abs() < 1e-12);

        let in_l: [f32; 64] = core::array::from_fn(|i| 0.35 * ((i as f32) * 0.23).sin());
        let in_r: [f32; 64] = core::array::from_fn(|i| 0.30 * ((i as f32) * 0.17 + 0.5).cos());

        for (t_idx, tier) in [Tier::Lite, Tier::Full, Tier::Pro, Tier::Ultra]
            .iter()
            .copied()
            .enumerate()
        {
            let m_bin = build_dnam_bin_from_arena(&master[..ARENA_TIER_BYTES[t_idx]], tier);
            let b_bin = build_dnam_bin_from_arena(&buyer[..ARENA_TIER_BYTES[t_idx]], tier);
            let m_view = dnam_vm::bin::DnamBinView::parse(&m_bin).unwrap();
            let b_view = dnam_vm::bin::DnamBinView::parse(&b_bin).unwrap();
            let mut vm_m = SonaVm::<dnam_vm::math::ScalarBackend>::from_view_owned(
                &m_view, tier, 48_000.0, false,
            )
            .unwrap();
            let mut vm_b = SonaVm::<dnam_vm::math::ScalarBackend>::from_view_owned(
                &b_view, tier, 48_000.0, false,
            )
            .unwrap();
            let (mut ml, mut mr) = ([0.0_f32; 64], [0.0_f32; 64]);
            let (mut bl, mut br) = ([0.0_f32; 64], [0.0_f32; 64]);
            vm_m.process_block(&in_l, &in_r, &mut ml, &mut mr).unwrap();
            vm_b.process_block(&in_l, &in_r, &mut bl, &mut br).unwrap();
            for i in 0..64 {
                assert_eq!(
                    ml[i].to_bits(),
                    bl[i].to_bits(),
                    "tier {tier:?} L sample {i} deviated from 0-ULP: {} vs {}",
                    ml[i],
                    bl[i]
                );
                assert_eq!(
                    mr[i].to_bits(),
                    br[i].to_bits(),
                    "tier {tier:?} R sample {i} deviated from 0-ULP: {} vs {}",
                    mr[i],
                    br[i]
                );
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(8))]

        #[test]
        fn prop_sona_sign_gauge_commutes_with_tier_truncation(seed in any::<[u8; 32]>()) {
            let master = build_rich_test_sona_arena();
            let signs = derive_sona_sign_gauge_128(&seed);
            let mut ultra = master.clone();
            apply_sona_sign_gauge_watermark(&mut ultra, &signs).unwrap();
            for &end in &ARENA_TIER_BYTES[..3] {
                let mut truncated = master[..end].to_vec();
                apply_sona_sign_gauge_watermark(&mut truncated, &signs).unwrap();
                prop_assert_eq!(&ultra[..end], truncated.as_slice());
            }
        }
    }
}
