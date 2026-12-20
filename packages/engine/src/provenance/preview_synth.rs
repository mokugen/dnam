//! Stateless `< 0.1 ms` Stage-Fused `.dnam-prev` Storefront Preview Synthesis
//! (`preview_synth.rs`, `REQ-8.7`, `ref[sec.preview.containment]`).
//!
//! Synthesizes ephemeral `Lite`-only (`Arena 0 = 15,552 B`) `.dnam-prev` containers directly from
//! a plaintext `SONA v5.0` master `.dnam` container with zero per-session storage multiplication:
//! 1. **High-Tier Physical Omission (`Layer 1`):** Physically strips `Arena 1..3` (`Full`/`Pro`/
//!    `Ultra`), clamps `DnamBinHeaderWire::max_present_tier = 0` (`Lite`), sets
//!    `container_kind: "preview"`, and updates `.dnam-bin` & `DCRC` `CRC32C` digests.
//! 2. **Session-Keyed `SO(4)` + Signed-Permutation Gauge (`Layer 3`):** Strips higher-tier `AFARS`
//!    target slots `>= tier_target_end[0]` physically to `0`, applies a deterministic `SO(4)`
//!    orthogonal rotation on `ControlBusAfarsV5Wire` dense `z_head[0..4]` paired with `strip_0`
//!    `W_ro_head[0..4]`, plus a `0.000000 ULP` signed-permutation gauge across `strip_0`
//!    (`M_0..M_3`, `L_0..L_4`, `W_ro_0`, `W_ro_head`, and sign-odd `AFARS` targets).
//! 3. **Flat-Magnitude `[1, -k, 1]` All-Pass Tap Perturbation on `L_0..L_3` (`Layer 4`):**
//!    Flips the numerator bandpass sign `c_bp' = -c_bp - 2 * k * c_u` across session-selected
//!    `(stage in 0..4, lane in 0..4)` slots of `strip_0.stages_l[0..4]`, preserving `0.00 dB`
//!    linear magnitude response across `DC..Nyquist` while imparting non-removable internal
//!    nonlinear phase dispersion (`|20 log10 |H_disp(e^{jw})|| <= 0.05 dB`).
//!
//! Strictly `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero `libm` calls.

use alloc::string::ToString;
use alloc::vec::Vec;

use dnam_kernels::{f32_to_fp16, fp16_to_f32};
use dnam_vm::bin::{
    AFARS_MAX_CLIQUE_TERMS, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_DYN_TERMS,
    AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D, AFARS_TARGET_NONE_RAW,
    ARENA_TIER_BYTES, AfarsCliqueTermWire, AfarsDynTermWire, AfarsSpline1DTermWire, Arena0LiteWire,
    ControlBusAfarsV5Wire, DnamBinHeaderWire, DnamBinView,
};
use dnam_vm::math::q32_phase_to_phasor;
use zerocopy::byteorder::little_endian::{U16, U32};
use zerocopy::{FromBytes, FromZeros, IntoBytes};

use crate::container::{
    DCRC_MAGIC, DCRC_RECORD_SIZE, DNAM_MAGIC, DcrcAuthRecordWire, FLAG_ENCRYPTED_ARENA,
    FLAG_HAS_LITE, FLAG_STEREO_OUT, V4_PREAMBLE_SIZE, V4ContainerBuildSpec,
    build_v4_dnam_container_with_dbin, crc32c_update, parse_dcrc_record,
    validate_v4_dnam_layout_with_max_profile,
};
use crate::schema::DnamError;

use super::sha256::sha256_digest;
use super::watermark::{
    apply_sona_signed_permutation_gauge, apply_z_head_so4_rotation, derive_sona_sign_gauge_128,
    derive_sona_strip_pair_perm_8,
};

const ARENA_LITE_BYTES: usize = ARENA_TIER_BYTES[0];
const STRIP_L_MAX_ABS_COEFF: f32 = 16.0;
const ALLPASS_MIN_K: f32 = 0.05;
const ALLPASS_MIN_DELTA: f32 = 1.0e-4;

const SO4_GIVENS_PAIRS: [(usize, usize); 6] = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)];

/// Computes an orthogonal `(cos, sin)` pair from a 32-bit phase word without `libm`, refined to
/// `f64` unit length (`|c^2 + s^2 - 1| < 1e-13`) via two Newton-Raphson inverse-sqrt steps.
#[inline]
pub(crate) fn unit_rotor_f64_from_q32(phase_q32: u32) -> (f64, f64) {
    let (c0, s0) = q32_phase_to_phasor(phase_q32);
    let mut c = f64::from(c0);
    let mut s = f64::from(s0);
    for _ in 0..2 {
        let norm_sq = c * c + s * s;
        let inv = 1.5_f64 - 0.5_f64 * norm_sq;
        c *= inv;
        s *= inv;
    }
    (c, s)
}

/// Deterministically derives an orthogonal matrix `Q in SO(4)` (`Q^T Q = I_4`, `det(Q) = +1`)
/// from a 32-byte seed as a product of 6 Givens plane rotations (zero `libm`).
#[must_use]
pub fn derive_so4_rotation_from_seed(seed: &[u8; 32]) -> [[f32; 4]; 4] {
    let mut msg = [0_u8; 52];
    msg[..32].copy_from_slice(seed);
    msg[32..52].copy_from_slice(b"dnam-so4-gauge-v5.0!");
    let digest = sha256_digest(&msg);

    let mut q = [
        [1.0_f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for (idx, &(a, b)) in SO4_GIVENS_PAIRS.iter().enumerate() {
        let off = idx * 4;
        let (phase_word, _) = U32::read_from_prefix(&digest[off..off + 4]).unwrap();
        // Avoid near-identity angles so every session produces a distinct rotation.
        let phase_q32 = phase_word.get() | 0x0800_0001;
        let (c, s) = unit_rotor_f64_from_q32(phase_q32);
        for col in 0..4 {
            let qa = q[a][col];
            let qb = q[b][col];
            q[a][col] = c * qa - s * qb;
            q[b][col] = s * qa + c * qb;
        }
    }
    let mut out = [[0.0_f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = q[r][c] as f32;
        }
    }
    out
}

/// Applies the flat-magnitude `[1, -k, 1]` all-pass tap perturbation
/// `c_bp' = -c_bp - 2 * k * c_u` across session-selected lanes of `strip_0.stages_l[0..4]`
/// (`L_0..L_3`), preserving `0.00 dB` linear magnitude response while altering internal phase.
///
/// Returns the number of `(stage, lane)` slots perturbed (`>= 1` whenever at least one
/// non-degenerate `L_0..L_3` lane exists).
pub fn apply_preview_allpass_dispersion_l0_l3(
    arena0: &mut Arena0LiteWire,
    session_seed: &[u8; 32],
) -> usize {
    let mut msg = [0_u8; 52];
    msg[..32].copy_from_slice(session_seed);
    msg[32..52].copy_from_slice(b"dnam-prev-allpass-v5");
    let digest = sha256_digest(&msg);
    let mask = U16::read_from_prefix(&digest[0..2])
        .map(|(w, _)| w.get())
        .unwrap_or(0xA55A);

    let mut flipped = 0_usize;
    let mut first_candidate: Option<(usize, usize, f32)> = None;

    for stage_idx in 0..4 {
        let st = &mut arena0.strip_0.stages_l[stage_idx];
        for lane in 0..4 {
            let k = fp16_to_f32(st.k_fp16[lane].get());
            let c_bp = fp16_to_f32(st.c_bp_fp16[lane].get());
            let c_u = fp16_to_f32(st.c_u_fp16[lane].get());
            if !(k.is_finite() && c_bp.is_finite() && c_u.is_finite()) || k < ALLPASS_MIN_K {
                continue;
            }
            let c_bp_new = -c_bp - 2.0_f32 * k * c_u;
            if !c_bp_new.is_finite()
                || c_bp_new.abs() > STRIP_L_MAX_ABS_COEFF
                || (c_bp_new - c_bp).abs() < ALLPASS_MIN_DELTA
            {
                continue;
            }
            if first_candidate.is_none() {
                first_candidate = Some((stage_idx, lane, c_bp_new));
            }
            let bit = stage_idx * 4 + lane;
            if ((mask >> bit) & 1) != 0 {
                st.c_bp_fp16[lane] = U16::new(f32_to_fp16(c_bp_new));
                flipped += 1;
            }
        }
    }

    if flipped == 0
        && let Some((stage_idx, lane, c_bp_new)) = first_candidate
    {
        arena0.strip_0.stages_l[stage_idx].c_bp_fp16[lane] = U16::new(f32_to_fp16(c_bp_new));
        flipped = 1;
    }

    flipped
}

/// Physically scrubs all higher-tier (`slot >= tier_target_end[0]`) `AFARS` target slots and
/// compacts active `Lite`-only terms in place (`0` heap allocations, preserving `validate()`).
fn strip_afars_targets_to_lite_in_place(cb: &mut ControlBusAfarsV5Wire) {
    if !cb.is_active() {
        return;
    }
    let n_targets = usize::from(cb.hdr.num_targets).min(AFARS_MAX_TARGETS);
    let t0 = usize::from(cb.hdr.tier_target_end[0]).min(n_targets);
    for slot in t0..AFARS_MAX_TARGETS {
        cb.target_ids[slot] = U16::new(AFARS_TARGET_NONE_RAW);
    }
    cb.hdr.num_targets = t0 as u8;
    cb.hdr.tier_target_end = [t0 as u8; 4];

    for r in 0..AFARS_MAX_SW_ROWS {
        for slot in t0..AFARS_MAX_TARGETS {
            cb.sw_rows[r].deltas_fp16[slot] = U16::new(0);
        }
    }

    let n_curves = usize::from(cb.hdr.num_curves_1d).min(AFARS_MAX_CURVES_1D);
    let n_terms1d = usize::from(cb.hdr.num_terms_1d).min(AFARS_MAX_TERMS_1D);
    let mut compacted_1d = [AfarsSpline1DTermWire::new_zeroed(); AFARS_MAX_TERMS_1D];
    let mut write_1d = 0_usize;
    for c in 0..n_curves {
        let orig_start = usize::from(cb.curves_1d[c].term_start);
        let orig_end = (orig_start + usize::from(cb.curves_1d[c].term_count)).min(n_terms1d);
        let new_start = write_1d;
        for t in orig_start..orig_end {
            if usize::from(cb.terms_1d[t].target_slot) < t0 {
                compacted_1d[write_1d] = cb.terms_1d[t];
                write_1d += 1;
            }
        }
        cb.curves_1d[c].term_start = new_start as u8;
        cb.curves_1d[c].term_count = (write_1d - new_start) as u8;
    }
    cb.terms_1d = compacted_1d;
    cb.hdr.num_terms_1d = write_1d as u8;

    let n_cliques = usize::from(cb.hdr.num_cliques).min(AFARS_MAX_CLIQUES);
    let n_cterm = usize::from(cb.hdr.num_clique_terms).min(AFARS_MAX_CLIQUE_TERMS);
    let mut compacted_cl = [AfarsCliqueTermWire::new_zeroed(); AFARS_MAX_CLIQUE_TERMS];
    let mut write_cl = 0_usize;
    for cl in 0..n_cliques {
        let orig_start = usize::from(cb.cliques[cl].term_start);
        let orig_end = (orig_start + usize::from(cb.cliques[cl].term_count)).min(n_cterm);
        let new_start = write_cl;
        for t in orig_start..orig_end {
            if usize::from(cb.clique_terms[t].target_slot) < t0 {
                compacted_cl[write_cl] = cb.clique_terms[t];
                write_cl += 1;
            }
        }
        cb.cliques[cl].term_start = new_start as u8;
        cb.cliques[cl].term_count = (write_cl - new_start) as u8;
    }
    cb.clique_terms = compacted_cl;
    cb.hdr.num_clique_terms = write_cl as u8;

    let n_dyn = usize::from(cb.hdr.num_dyn_terms).min(AFARS_MAX_DYN_TERMS);
    let mut write_dyn = 0_usize;
    for e in 0..n_dyn {
        if usize::from(cb.dyn_terms[e].target_slot) < t0 {
            cb.dyn_terms[write_dyn] = cb.dyn_terms[e];
            write_dyn += 1;
        }
    }
    for e in write_dyn..AFARS_MAX_DYN_TERMS {
        cb.dyn_terms[e] = AfarsDynTermWire::new_zeroed();
    }
    cb.hdr.num_dyn_terms = write_dyn as u8;
}

/// Applies stateless stage-fused `.dnam-prev` Arena 0 obfuscation in place (`REQ-8.7`):
/// 1. Clamps `cell_desc.tier_flags` to `Lite` (`0x0001`) and scrubs higher-tier `AFARS` targets
///    (`slot >= tier_target_end[0]`) physically to zero.
/// 2. Rotates `ControlBusAfarsV5Wire` dense `z_head[0..4]` and `strip_0.w_ro_head_fp16[0..4]` by a
///    session-keyed `SO(4)` gauge (`derive_so4_rotation_from_seed`).
/// 3. Applies a `0.000000 ULP` session-keyed signed-permutation gauge across `strip_0`
///    (`M_0..M_3`, `L_0..L_4`, `W_ro_0`, `W_ro_head`, and sign-odd `AFARS` targets).
/// 4. Applies flat-magnitude `[1, -k, 1]` all-pass tap perturbation on `L_0..L_3`.
pub fn apply_stage_fused_preview_arena0_in_place(
    arena0_bytes: &mut [u8],
    session_seed: &[u8; 32],
) -> Result<usize, DnamError> {
    if arena0_bytes.len() < ARENA_LITE_BYTES {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_LITE_BYTES,
            actual: arena0_bytes.len(),
        });
    }
    let arena0_slice = &mut arena0_bytes[..ARENA_LITE_BYTES];

    // 1. Clamp Lite-only tier flag mask and scrub higher-tier AFARS targets in Arena 0.
    {
        let (a0, _) = Arena0LiteWire::mut_from_prefix(arena0_slice).map_err(|_| {
            DnamError::SchemaValidationError("invalid Arena0LiteWire alignment/size".to_string())
        })?;
        a0.meta_and_pooled_pq.cell_desc.tier_flags = U16::new(0x0001);
        strip_afars_targets_to_lite_in_place(&mut a0.control_bus);
    }

    // 2. Session-keyed SO(4) rotation across AFARS dense z_head[0..4] and strip_0 W_ro_head[0..4].
    let q4 = derive_so4_rotation_from_seed(session_seed);
    apply_z_head_so4_rotation(arena0_slice, &q4)?;

    // 3. Session-keyed 0-ULP signed-permutation gauge across strip_0 & Lite AFARS odd targets.
    let signs = derive_sona_sign_gauge_128(session_seed);
    let pair_perms = derive_sona_strip_pair_perm_8(session_seed);
    apply_sona_signed_permutation_gauge(arena0_slice, &signs, Some(&pair_perms))?;

    // 4. Flat-magnitude [1, -k, 1] all-pass tap perturbation across L_0..L_3.
    let (a0, _) = Arena0LiteWire::mut_from_prefix(arena0_slice).map_err(|_| {
        DnamError::SchemaValidationError("invalid Arena0LiteWire alignment/size".to_string())
    })?;
    let flipped = apply_preview_allpass_dispersion_l0_l3(a0, session_seed);
    Ok(flipped)
}

#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Rewrites `"container_kind"` in a JSON header slice to `"preview"` in `O(header_len)` without
/// full JSON parsing on JCS-canonicalized headers, falling back to `serde_json` for non-canonical
/// formatting.
fn rewrite_header_container_kind_preview(header_bytes: &[u8]) -> Result<Vec<u8>, DnamError> {
    const PATTERN_DNAM: &[u8] = br#""container_kind":"dnam""#;
    const PATTERN_PREVIEW: &[u8] = br#""container_kind":"preview""#;

    if find_subslice(header_bytes, PATTERN_PREVIEW).is_some() {
        return Ok(header_bytes.to_vec());
    }
    if let Some(pos) = find_subslice(header_bytes, PATTERN_DNAM) {
        let mut out = Vec::with_capacity(header_bytes.len() + 3);
        out.extend_from_slice(&header_bytes[..pos]);
        out.extend_from_slice(PATTERN_PREVIEW);
        out.extend_from_slice(&header_bytes[pos + PATTERN_DNAM.len()..]);
        return Ok(out);
    }

    let mut val: serde_json::Value = serde_json::from_slice(header_bytes)
        .map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))?;
    let obj = val.as_object_mut().ok_or_else(|| {
        DnamError::InvalidJsonHeader("header JSON root must be an object".to_string())
    })?;
    obj.insert(
        "container_kind".to_string(),
        serde_json::Value::String("preview".to_string()),
    );
    serde_json::to_vec(&val).map_err(|e| DnamError::InvalidJsonHeader(e.to_string()))
}

/// Patches a copied `.dnam-bin` prefix (`0..arena0_offset`) down to `Lite`-only (`Arena 0`)
/// and recomputes `tier_arena_crc32c[0]` and `prefix_crc32c`.
fn patch_dbin_prefix_for_preview_arena0(
    src_prefix: &[u8],
    arena0_bytes: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let (mut hdr, _) = DnamBinHeaderWire::read_from_prefix(src_prefix)
        .map_err(|_| DnamError::SchemaValidationError("truncated DNBN header".to_string()))?;
    let arena0_off = hdr.arena0_offset.get() as usize;
    if arena0_off != src_prefix.len() {
        return Err(DnamError::SchemaValidationError(
            "dbin_prefix length does not match DNBN arena0_offset".to_string(),
        ));
    }
    hdr.max_present_tier = 0;
    hdr.flags = U16::new((hdr.flags.get() & !0x000F) | 0x0001);
    hdr.tier_end_offsets = [
        U32::new((arena0_off + ARENA_LITE_BYTES) as u32),
        U32::new(0),
        U32::new(0),
        U32::new(0),
    ];
    hdr.tier_arena_crc32c = [
        U32::new(crc32c_update(0, arena0_bytes)),
        U32::new(0),
        U32::new(0),
        U32::new(0),
    ];

    let mut prefix = src_prefix.to_vec();
    prefix[..64].copy_from_slice(hdr.as_bytes());
    let prefix_crc = crc32c_update(crc32c_update(0, &prefix[..20]), &prefix[24..]);
    hdr.prefix_crc32c = U32::new(prefix_crc);
    prefix[..64].copy_from_slice(hdr.as_bytes());
    Ok(prefix)
}

/// Synthesizes a stateless, session-keyed, `Lite`-only `.dnam-prev` container (`< 0.1 ms` at the
/// CDN edge) directly from a plaintext `SONA v5.0` master `.dnam` container (`REQ-8.7`,
/// `ref[sec.preview.containment]`).
///
/// The emitted container:
/// - Carries `"container_kind": "preview"` so DAW/hardware loaders fail closed with
///   [`DnamError::PreviewContainerRejected`], while [`crate::DnamEngine::from_preview_bytes`]
///   loads it with Layer 5/6 [`super::PreviewGuardState`] armed.
/// - Physically omits `Arena 1..3` (`Full`/`Pro`/`Ultra`), retaining only `Arena 0` (`15,552 B`).
/// - Applies session-keyed `SO(4)` + signed-permutation gauge obfuscation and flat-magnitude
///   `[1, -k, 1]` all-pass phase dispersion across `L_0..L_3`.
pub fn synthesize_dnam_preview(
    master_dnam: &[u8],
    session_seed: &[u8; 32],
) -> Result<Vec<u8>, DnamError> {
    if master_dnam.len() < V4_PREAMBLE_SIZE {
        return Err(DnamError::BufferTooSmall {
            expected: V4_PREAMBLE_SIZE,
            actual: master_dnam.len(),
        });
    }
    if master_dnam[0..4] != DNAM_MAGIC {
        return Err(DnamError::InvalidMagic([
            master_dnam[0],
            master_dnam[1],
            master_dnam[2],
            master_dnam[3],
        ]));
    }
    let layout = validate_v4_dnam_layout_with_max_profile(master_dnam, 1)?;
    let auth_slice =
        &master_dnam[layout.auth_extent.0..layout.auth_extent.0 + layout.auth_extent.1];
    let maybe_dcrc = parse_dcrc_record(auth_slice)?;
    let is_encrypted = maybe_dcrc.map_or(layout.protection_profile != 0, |d| {
        (d.flags_hint & FLAG_ENCRYPTED_ARENA) != 0
    });
    if is_encrypted {
        return Err(DnamError::EncryptedArenaRequiresDeviceKey);
    }

    let arena0_end = layout.tier_ends[0];
    let arena0_len = arena0_end.saturating_sub(layout.tier_start);
    if arena0_len != ARENA_LITE_BYTES {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_LITE_BYTES,
            actual: arena0_len,
        });
    }

    let mut arena0 = [0_u8; ARENA_LITE_BYTES];
    arena0.copy_from_slice(&master_dnam[layout.tier_start..arena0_end]);
    let _ = apply_stage_fused_preview_arena0_in_place(&mut arena0, session_seed)?;

    let preview_header_bytes = rewrite_header_container_kind_preview(
        &master_dnam[layout.header_extent.0..layout.header_extent.0 + layout.header_extent.1],
    )?;

    let preview_dbin_prefix = if layout.dbin_extent.1 > 0 {
        let src_prefix = &master_dnam[layout.dbin_extent.0..layout.tier_start];
        patch_dbin_prefix_for_preview_arena0(src_prefix, &arena0)?
    } else {
        Vec::new()
    };

    let shared_slice = if preview_dbin_prefix.is_empty() {
        &master_dnam[layout.shared_extent.0..layout.shared_extent.0 + layout.shared_extent.1]
    } else {
        &[]
    };

    let num_controls = maybe_dcrc.map_or(0, |d| d.num_controls);
    let tail_time_ms_bits = maybe_dcrc.map_or(0, |d| d.tail_time_ms_bits);
    let stereo_flag = maybe_dcrc.map_or(FLAG_STEREO_OUT, |d| d.flags_hint & FLAG_STEREO_OUT);
    let placeholder_auth = DcrcAuthRecordWire {
        magic: DCRC_MAGIC,
        crc_prefix: U32::new(0),
        crc_tiers: [U32::new(0); 4],
        num_controls: U16::new(num_controls),
        flags_hint: U16::new(FLAG_HAS_LITE | stereo_flag),
        tail_time_ms_bits: U32::new(tail_time_ms_bits),
        crc_dbin_prefix: U32::new(0),
        reserved_pad: [0; 28],
    };
    let mut out = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        protection_profile: 0,
        header_bytes: &preview_header_bytes,
        shared_bytes: shared_slice,
        auth_bytes: placeholder_auth.as_bytes(),
        dbin_prefix_bytes: &preview_dbin_prefix,
        tier_slices: &[arena0.as_slice()],
        mutable_frame_bytes: None,
        auth_kind: 0,
    })?;

    // Fill the 64 B DCRC record in place using exact byte extents from the built preview layout.
    let out_layout = validate_v4_dnam_layout_with_max_profile(&out, 0)?;
    let crc_prefix = crc32c_update(0, &out[..out_layout.auth_extent.0]);
    let crc_dbin_prefix = if out_layout.dbin_extent.1 > 0 {
        crc32c_update(0, &out[out_layout.dbin_extent.0..out_layout.tier_start])
    } else {
        0
    };
    let crc_lite = crc32c_update(0, &arena0);
    let dcrc = DcrcAuthRecordWire {
        magic: DCRC_MAGIC,
        crc_prefix: U32::new(crc_prefix),
        crc_tiers: [U32::new(crc_lite), U32::new(0), U32::new(0), U32::new(0)],
        num_controls: U16::new(num_controls),
        flags_hint: U16::new(FLAG_HAS_LITE | stereo_flag),
        tail_time_ms_bits: U32::new(tail_time_ms_bits),
        crc_dbin_prefix: U32::new(crc_dbin_prefix),
        reserved_pad: [0; 28],
    };
    out[out_layout.auth_extent.0..out_layout.auth_extent.0 + DCRC_RECORD_SIZE]
        .copy_from_slice(dcrc.as_bytes());

    if !preview_dbin_prefix.is_empty() {
        let dbin_slice = &out[out_layout.dbin_extent.0..out_layout.tier_ends[0]];
        debug_assert!(DnamBinView::parse(dbin_slice).is_ok());
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::{DnamContainerView, build_dnam_container, extract_dnam_bin};
    use crate::engine::DnamEngine;
    use crate::provenance::OpenArenaCryptoProvider;
    use crate::schema::DnamJsonHeader;
    use crate::test_support::build_spatial_test_dnam_container;
    use crate::types::Tier;
    use dnam_vm::math::ScalarBackend;
    use proptest::prelude::*;

    fn eval_l_stage_response(
        fc_hz: f32,
        k: f32,
        c_lp: f32,
        c_bp: f32,
        c_u: f32,
        freq_hz: f32,
    ) -> (f64, f64) {
        let w = f64::from(freq_hz) / f64::from(fc_hz);
        let w2 = w * w;
        let k64 = f64::from(k);
        let num_re = f64::from(c_lp) + f64::from(c_u) * (1.0 - w2);
        let num_im = (f64::from(c_bp) + k64 * f64::from(c_u)) * w;
        let den_re = 1.0 - w2;
        let den_im = k64 * w;
        let den_mag_sq = den_re * den_re + den_im * den_im;
        let h_re = (num_re * den_re + num_im * den_im) / den_mag_sq;
        let h_im = (num_im * den_re - num_re * den_im) / den_mag_sq;
        let mag_db = 10.0 * (h_re * h_re + h_im * h_im).max(1.0e-30).log10();
        let phase = h_im.atan2(h_re);
        (mag_db, phase)
    }

    fn det4_f64(m: &[[f32; 4]; 4]) -> f64 {
        let a: [[f64; 4]; 4] =
            core::array::from_fn(|r| core::array::from_fn(|c| f64::from(m[r][c])));
        let det3 = |r0: usize, r1: usize, r2: usize, c0: usize, c1: usize, c2: usize| {
            a[r0][c0] * (a[r1][c1] * a[r2][c2] - a[r1][c2] * a[r2][c1])
                - a[r0][c1] * (a[r1][c0] * a[r2][c2] - a[r1][c2] * a[r2][c0])
                + a[r0][c2] * (a[r1][c0] * a[r2][c1] - a[r1][c1] * a[r2][c0])
        };
        a[0][0] * det3(1, 2, 3, 1, 2, 3) - a[0][1] * det3(1, 2, 3, 0, 2, 3)
            + a[0][2] * det3(1, 2, 3, 0, 1, 3)
            - a[0][3] * det3(1, 2, 3, 0, 1, 2)
    }

    /// verify[sec.preview.containment]
    #[test]
    fn test_synthesize_dnam_preview_strips_high_tiers_disperses_phase_and_guards_daw_loaders() {
        let mut hdr = DnamJsonHeader::default_reference();
        let master = build_spatial_test_dnam_container(&mut hdr, Tier::Ultra);
        let seed_a = [0x3C_u8; 32];
        let seed_b = [0x91_u8; 32];

        let prev_a = synthesize_dnam_preview(&master, &seed_a).unwrap();
        let prev_b = synthesize_dnam_preview(&master, &seed_b).unwrap();
        assert_ne!(prev_a, prev_b);

        // Must be strictly Lite-only (`15,552 B` Arena 0) with valid `.dnam-bin` and `"preview"` kind.
        let view_a =
            DnamContainerView::from_bytes_allowing_preview(&prev_a, &OpenArenaCryptoProvider)
                .unwrap();
        assert_eq!(view_a.header.container_kind, "preview");
        assert_eq!(view_a.preamble.highest_tier(), Tier::Lite);
        assert_eq!(view_a.arena_storage.as_bytes().len(), ARENA_LITE_BYTES);
        let dbin_a = extract_dnam_bin(&prev_a).unwrap();
        let dbin_view = DnamBinView::parse(dbin_a).unwrap();
        assert_eq!(dbin_view.retained_tier, Tier::Lite);

        // Standard DAW loaders must reject `.dnam-prev` fail-closed.
        assert!(matches!(
            DnamContainerView::from_bytes(&prev_a, &OpenArenaCryptoProvider),
            Err(DnamError::PreviewContainerRejected)
        ));
        assert!(matches!(
            DnamEngine::<ScalarBackend>::from_bytes(&prev_a, Tier::Lite, 48_000),
            Err(DnamError::PreviewContainerRejected)
        ));

        // Preview loader succeeds, clamps to Lite, and renders finite audio.
        let mut prev_eng =
            DnamEngine::<ScalarBackend>::from_preview_bytes(&prev_a, Tier::Ultra, 48_000).unwrap();
        assert!(prev_eng.is_preview_mode());
        assert_eq!(prev_eng.effective_tier(), Tier::Lite);
        let in_l: [f32; 128] = core::array::from_fn(|i| 0.3 * ((i as f32) * 0.13).sin());
        let in_r: [f32; 128] = core::array::from_fn(|i| 0.3 * ((i as f32) * 0.11).cos());
        let (mut ol, mut or) = ([0.0_f32; 128], [0.0_f32; 128]);
        prev_eng.process_block(&in_l, &in_r, &mut ol, &mut or);
        assert!(ol.iter().all(|v| v.is_finite()) && or.iter().all(|v| v.is_finite()));
        assert!(ol.iter().any(|&v| v.abs() > 1.0e-4));

        // Idempotent re-keying from an already-preview container works cleanly.
        let prev_rekeyed = synthesize_dnam_preview(&prev_a, &seed_b).unwrap();
        assert_eq!(
            DnamContainerView::from_bytes_allowing_preview(&prev_rekeyed, &OpenArenaCryptoProvider)
                .unwrap()
                .header
                .container_kind,
            "preview"
        );

        // Flat-magnitude `[1, -k, 1]` all-pass dispersion check across DC..20 kHz.
        let mut a0 = dnam_vm::bin::DnamBinBuildInput::default_arena0_lite();
        let orig_l0 = a0.strip_0.stages_l[0];
        let flipped = apply_preview_allpass_dispersion_l0_l3(&mut a0, &seed_a);
        assert!(flipped >= 1);
        let mut max_mag_err_db = 0.0_f64;
        let mut max_phase_diff = 0.0_f64;
        for stage in 0..4 {
            for lane in 0..4 {
                let fc = 2.0_f32.powf(orig_l0.log2_fc_hz[lane].get());
                let k = fp16_to_f32(orig_l0.k_fp16[lane].get());
                let c_lp = fp16_to_f32(orig_l0.c_lp_fp16[lane].get());
                let c_bp_orig = fp16_to_f32(orig_l0.c_bp_fp16[lane].get());
                let c_bp_disp = fp16_to_f32(a0.strip_0.stages_l[stage].c_bp_fp16[lane].get());
                let c_u = fp16_to_f32(orig_l0.c_u_fp16[lane].get());
                for &freq in &[50.0_f32, 250.0, 1000.0, 4000.0, 12_000.0] {
                    let (m0, p0) = eval_l_stage_response(fc, k, c_lp, c_bp_orig, c_u, freq);
                    let (m1, p1) = eval_l_stage_response(fc, k, c_lp, c_bp_disp, c_u, freq);
                    max_mag_err_db = max_mag_err_db.max((m1 - m0).abs());
                    let mut dp = (p1 - p0).abs();
                    if dp > core::f64::consts::PI {
                        dp = core::f64::consts::TAU - dp;
                    }
                    max_phase_diff = max_phase_diff.max(dp);
                }
            }
        }
        assert!(
            max_mag_err_db < 0.01,
            "all-pass perturbation drifted magnitude by {max_mag_err_db:.6} dB"
        );
        assert!(
            max_phase_diff > 0.25,
            "all-pass perturbation failed to disperse phase: max_phase_diff={max_phase_diff:.6}"
        );

        // Reject truncated / invalid magic / encrypted containers cleanly.
        assert!(synthesize_dnam_preview(&[0_u8; 16], &seed_a).is_err());
        let mut bad_magic = master.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(matches!(
            synthesize_dnam_preview(&bad_magic, &seed_a),
            Err(DnamError::InvalidMagic(_))
        ));
        let enc = build_dnam_container(
            &mut DnamJsonHeader::default_reference(),
            &[0_u8; ARENA_LITE_BYTES],
            &[0_u8; ARENA_LITE_BYTES],
            true,
        )
        .unwrap();
        assert!(matches!(
            synthesize_dnam_preview(&enc, &seed_a),
            Err(DnamError::EncryptedArenaRequiresDeviceKey)
        ));

        // Arena-only container without `dbin_prefix` and non-canonical spaced JSON rewrite fallback.
        let mut plain_hdr = DnamJsonHeader::default_reference();
        let arena_only = build_dnam_container(
            &mut plain_hdr,
            &[0_u8; ARENA_LITE_BYTES],
            &[0_u8; ARENA_LITE_BYTES],
            false,
        )
        .unwrap();
        let prev_plain = synthesize_dnam_preview(&arena_only, &seed_a).unwrap();
        assert_eq!(
            DnamContainerView::from_bytes_allowing_preview(&prev_plain, &OpenArenaCryptoProvider)
                .unwrap()
                .header
                .container_kind,
            "preview"
        );
        let rewritten =
            rewrite_header_container_kind_preview(br#"{ "container_kind": "dnam" }"#).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(parsed["container_kind"], "preview");
        assert!(apply_stage_fused_preview_arena0_in_place(&mut [0_u8; 32], &seed_a).is_err());

        // Verify higher-tier AFARS targets (>= tier_target_end[0]) are physically scrubbed to 0.
        let mut a0_afars = dnam_vm::bin::DnamBinBuildInput::default_arena0_lite();
        let cb = &mut a0_afars.control_bus;
        *cb = ControlBusAfarsV5Wire::active_empty();
        let t_lite =
            dnam_vm::bin::AfarsTargetId::encode(dnam_vm::bin::AfarsTargetKind::StripLog2Gain {
                strip: 0,
            })
            .unwrap();
        let t_ultra =
            dnam_vm::bin::AfarsTargetId::encode(dnam_vm::bin::AfarsTargetKind::StripLog2Gain {
                strip: 4,
            })
            .unwrap();
        cb.target_ids[0] = U16::new(t_lite.raw());
        cb.target_ids[1] = U16::new(t_ultra.raw());
        cb.hdr.num_targets = 2;
        cb.recompute_tier_target_ends().unwrap();
        cb.hdr.switch_ctrl_mask = U16::new(1);
        cb.hdr.num_sw_rows = 1;
        cb.sw_rows[0].match_mask = U16::new(1);
        cb.sw_rows[0].match_opts[0] = 1;
        cb.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.25));
        cb.sw_rows[0].deltas_fp16[1] = U16::new(f32_to_fp16(0.75));
        cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            2,
        )
        .unwrap();
        cb.hdr.num_curves_1d = 1;
        cb.hdr.num_terms_1d = 2;
        cb.terms_1d[0].target_slot = 0;
        cb.terms_1d[0].curve_idx = 0;
        cb.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(0.4));
        cb.terms_1d[1].target_slot = 1;
        cb.terms_1d[1].curve_idx = 0;
        cb.terms_1d[1].y_knots_fp16[2] = U16::new(f32_to_fp16(0.9));
        cb.hdr.num_dyn_terms = 2;
        cb.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 0,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.1)),
        };
        cb.dyn_terms[1] = AfarsDynTermWire {
            target_slot: 1,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.8)),
        };
        cb.validate().unwrap();
        let mut raw_a0 = a0_afars.as_bytes().to_vec();
        apply_stage_fused_preview_arena0_in_place(&mut raw_a0, &seed_a).unwrap();
        let (stripped_a0, _) = Arena0LiteWire::ref_from_prefix(&raw_a0).unwrap();
        assert!(stripped_a0.control_bus.validate().is_ok());
        assert_eq!(stripped_a0.control_bus.hdr.num_targets, 1);
        assert_eq!(stripped_a0.control_bus.hdr.tier_target_end, [1, 1, 1, 1]);
        assert_eq!(stripped_a0.control_bus.target_ids[1].get(), 0);
        assert_eq!(stripped_a0.control_bus.sw_rows[0].deltas_fp16[1].get(), 0);
        assert_eq!(stripped_a0.control_bus.hdr.num_terms_1d, 1);
        assert_eq!(stripped_a0.control_bus.terms_1d[1].y_knots_fp16[2].get(), 0);
        assert_eq!(stripped_a0.control_bus.hdr.num_dyn_terms, 1);
        assert_eq!(stripped_a0.control_bus.dyn_terms[1].weight_fp16.get(), 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_so4_rotation_is_orthogonal_unit_det_and_allpass_is_flat(
            seed in proptest::array::uniform32(any::<u8>()),
            k_val in 0.1_f32..3.0_f32,
            c_lp in -2.0_f32..2.0_f32,
            c_bp in -1.5_f32..1.5_f32,
            c_u in 0.2_f32..1.5_f32,
        ) {
            let q = derive_so4_rotation_from_seed(&seed);
            for r in 0..4 {
                for c in 0..4 {
                    let mut dot = 0.0_f64;
                    for k in 0..4 {
                        dot += f64::from(q[k][r]) * f64::from(q[k][c]);
                    }
                    let expected = if r == c { 1.0 } else { 0.0 };
                    prop_assert!((dot - expected).abs() < 1.0e-5, "Q^T Q[{r}][{c}] = {dot}");
                }
            }
            let det = det4_f64(&q);
            prop_assert!((det - 1.0).abs() < 1.0e-4, "det(Q) = {det}");

            let k_q = fp16_to_f32(f32_to_fp16(k_val));
            let c_lp_q = fp16_to_f32(f32_to_fp16(c_lp));
            let c_bp_q = fp16_to_f32(f32_to_fp16(c_bp));
            let c_u_q = fp16_to_f32(f32_to_fp16(c_u));
            let c_bp_new = -c_bp_q - 2.0_f32 * k_q * c_u_q;
            if c_bp_new.abs() <= STRIP_L_MAX_ABS_COEFF {
                let c_bp_new_q = fp16_to_f32(f32_to_fp16(c_bp_new));
                let (m0, _) = eval_l_stage_response(1000.0, k_q, c_lp_q, c_bp_q, c_u_q, 1000.0);
                let (m1, _) = eval_l_stage_response(1000.0, k_q, c_lp_q, c_bp_new_q, c_u_q, 1000.0);
                prop_assert!((m1 - m0).abs() < 0.05, "mag diff = {}", (m1 - m0).abs());
            }
        }
    }
}
