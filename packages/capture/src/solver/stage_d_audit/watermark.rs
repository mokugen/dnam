#![forbid(unsafe_code)]
//! 3-Layer SONA v5.0 Buyer Watermarking & `< 0.1 ms` Storefront `.dnam-prev` Preview Synthesis
//! (`solver::stage_d_audit::watermark`):
//! - **Layer 1 (`REQ-8.5`):** Live-carrier `EMR`-masked Two-Seed Arcsine Tardos (`4,336` active
//!   Role B `F32`/`fp16` carriers across `W_ro`, `1x` `T` reflections, strip modal `L` stages,
//!   `W_ro_head`, and `GRA`
//!   linear rows, with `>= 2 * fp16_ulp(w)` survival floor and active `g_strip` masking).
//! - **Layer 2 (`REQ-8.3`/`8.4`):** `0-ULP` signed-permutation strip-lane gauge (`128` lanes and
//!   `8` lane-pair permutations), `0-ULP` `z_stage[0..16]` sign gauge, continuous `SO(8)` `z_head`
//!   and reciprocal strip modal `L`-stage buyer gauge, and modal pole-frequency (`log2_fc_hz`) phase
//!   coding
//!   with black-box audio-only pole identification.
//! - **Storefront Preview (`REQ-8.7`):** Stateless `< 0.1 ms` `Lite`-only `.dnam-prev` synthesis
//!   delegating directly to [`dnam_engine::provenance::synthesize_dnam_preview`].
//!
//! Canonical Reference: `docs/specs/security/watermarking_and_marketplace.md` (`ref[sec.watermark.reciprocal-gauge]`).

use std::f64::consts::TAU;

use dnam_engine::container::{
    DnamContainerView, build_dnam_container_from_dnam_bin, extract_dnam_bin,
    strip_container_to_tier,
};
use dnam_engine::provenance::{
    COMPOSITE_SIG_PUBKEY_BYTES, DefaultCryptoProvider, KAUTZ_TOTAL_CHANNELS, PHASE_CODING_MAX_RAD,
    STAGE3_KAUTZ_BLOCKS_PER_TIER, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, TARDOS_CASCADE_WEIGHTS,
    WatermarkSeedScope, apply_phase_coding_watermark, apply_so8_buyer_gauge_watermark,
    apply_sona_signed_permutation_gauge, apply_tardos_watermark_7680_envelopes,
    compute_emr_masked_tardos_envelopes, derive_so8_buyer_gauge, derive_sona_sign_gauge_128,
    derive_sona_strip_pair_perm_8, derive_watermark_seed_hmac_sha256,
    generate_tardos_codebook_7680, kautz_soa_byte_offset, mask_tardos_stage_latent_active_coords,
    sha256_digest, synthesize_dnam_preview,
};
use dnam_engine::schema::DnamError;
use dnam_engine::{DnamEngine, Tier};
use dnam_vm::SonaVm;
use dnam_vm::bin::{
    ARENA_TIER_BYTES, Arena0LiteWire, Arena1FullDeltaWire, Arena2ProDeltaWire,
    Arena3UltraDeltaWire, DNBN_FLAG_WET_POLARITY_INV, DnamBinBuildInput, DnamBinView,
    StripLStageWire, encode_dnam_bin,
};
use dnam_vm::math::DefaultMathBackend;
use zerocopy::byteorder::little_endian::{F32, F64};
use zerocopy::{FromBytes, IntoBytes};

use crate::proj::{DnamProjView, ProjChunkKind, export_runtime_dnam};
use crate::solver::{solve_uplo_u_cholesky_2ch, uplo_u_index, uplo_u_packed_len};

const MIN_MODAL_LOG2_FC: f32 = 3.33;
const MAX_MODAL_LOG2_FC: f32 = 14.30;

/// Buyer watermarking configuration for derived runtime `.dnam` marketplace builds
/// (`ref[sec.watermark.reciprocal-gauge]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuyerWatermarkConfig {
    /// Marketplace HKDF/HMAC-SHA256 root secret (`32 B`).
    pub marketplace_secret: [u8; 32],
    /// Creator model identifier string.
    pub model_id: String,
    /// Per-order license identifier string.
    pub license_id: String,
    /// Unique `16 B` buyer identifier (`non-zero` bytes normalized internally).
    pub buyer_id: [u8; 16],
}

impl BuyerWatermarkConfig {
    /// Constructs a [`BuyerWatermarkConfig`] binding `(marketplace_secret, model_id, license_id, buyer_id)`.
    #[must_use]
    pub fn new(
        marketplace_secret: [u8; 32],
        model_id: impl Into<String>,
        license_id: impl Into<String>,
        buyer_id: [u8; 16],
    ) -> Self {
        Self {
            marketplace_secret,
            model_id: model_id.into(),
            license_id: license_id.into(),
            buyer_id,
        }
    }
}

fn non_zero_16(digest: &[u8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    if out.iter().all(|&b| b == 0) {
        out[0] = 1;
    }
    out
}

fn build_watermark_scope(
    cfg: &BuyerWatermarkConfig,
) -> (WatermarkSeedScope, [u8; 32], [u8; 16], [u8; 16]) {
    let mut mkt_pk = cfg.marketplace_secret;
    if mkt_pk.iter().all(|&b| b == 0) {
        mkt_pk[0] = 1;
    }
    let model_hash = sha256_digest(cfg.model_id.as_bytes());
    let lic_hash = sha256_digest(cfg.license_id.as_bytes());
    let model_id_16 = non_zero_16(&model_hash);
    let lic_id_16 = non_zero_16(&lic_hash);
    let mut buyer_id_16 = cfg.buyer_id;
    if buyer_id_16.iter().all(|&b| b == 0) {
        buyer_id_16 = non_zero_16(&lic_hash[16..32]);
    }
    let mut manifest_sha = model_hash;
    manifest_sha[0] |= 1;
    let mut mkt_pk_bytes = Vec::with_capacity(COMPOSITE_SIG_PUBKEY_BYTES);
    let mut blk = mkt_pk;
    while mkt_pk_bytes.len() < COMPOSITE_SIG_PUBKEY_BYTES {
        blk = sha256_digest(&blk);
        let take = (COMPOSITE_SIG_PUBKEY_BYTES - mkt_pk_bytes.len()).min(blk.len());
        mkt_pk_bytes.extend_from_slice(&blk[..take]);
    }
    let scope = WatermarkSeedScope {
        sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        marketplace_pubkey: mkt_pk_bytes,
        watermark_key_id: model_id_16,
        creator_signed_manifest_sha256: manifest_sha,
        model_id: model_id_16,
        watermark_profile_sha256: [0x5A; 32],
        owning_tier: 0,
    };
    (scope, mkt_pk, lic_id_16, buyer_id_16)
}

#[inline]
fn map_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

fn derive_modal_kappa_32(seed: &[u8; 32]) -> Vec<f32> {
    let mut kappa_msg = b"DNAM-WM-KAPPA-V1:".to_vec();
    kappa_msg.extend_from_slice(seed);
    let kappa_dig = sha256_digest(&kappa_msg);

    let mut kappa = Vec::with_capacity(KAUTZ_TOTAL_CHANNELS);
    for idx in 0..KAUTZ_TOTAL_CHANNELS {
        let u = f32::from(kappa_dig[idx % 32]) / 255.0;
        kappa.push(0.985 + 0.030 * u);
    }
    kappa
}

/// Derives buyer-specific Layer-2 reciprocal strip modal `L`-stage scales (`32` channels, `[0.985, 1.015]`)
/// and a deterministic `4 × 4` orthogonal `SO(4)` `z_head[0..4]` gauge matrix.
#[must_use]
pub fn derive_buyer_gauge_params(cfg: &BuyerWatermarkConfig) -> (Vec<f32>, [[f32; 4]; 4]) {
    let seed = derive_buyer_phase_seed(cfg);
    let kappa = derive_modal_kappa_32(&seed);
    let q4 = dnam_engine::provenance::derive_so4_rotation_from_seed(&seed);
    (kappa, q4)
}

/// Derives buyer-specific Layer-2 reciprocal strip modal `L`-stage scales (`32` channels, `[0.985, 1.015]`)
/// and a deterministic continuous `8 × 8` orthogonal `SO(8)` `z_head[0..8]` buyer gauge matrix.
#[must_use]
pub fn derive_buyer_so8_gauge(cfg: &BuyerWatermarkConfig) -> (Vec<f32>, [[f32; 8]; 8]) {
    let seed = derive_buyer_phase_seed(cfg);
    let kappa = derive_modal_kappa_32(&seed);
    let q8 = derive_so8_buyer_gauge(&seed);
    (kappa, q8)
}

/// Derives the deterministic `32 B` Layer-2 buyer phase & `SONA v5.0` gauge seed.
#[must_use]
pub fn derive_buyer_phase_seed(cfg: &BuyerWatermarkConfig) -> [u8; 32] {
    let (scope, mkt_key, lic_16, buyer_16) = build_watermark_scope(cfg);
    derive_watermark_seed_hmac_sha256(&mkt_key, &scope, Some((&lic_16, &buyer_16)))
        .unwrap_or_else(|_| sha256_digest(&cfg.buyer_id))
}

/// Generates the Layer-1 Two-Seed Arcsine `TardosCodebook7680` (`c_max = 5`) for `cfg`.
#[must_use]
pub fn derive_buyer_tardos_codebook(
    cfg: &BuyerWatermarkConfig,
) -> dnam_engine::provenance::TardosCodebook7680 {
    let (scope, mkt_key, lic_16, buyer_16) = build_watermark_scope(cfg);
    generate_tardos_codebook_7680(&mkt_key, &scope, &lic_16, &buyer_16, 5)
        .expect("non-zero watermark scope IDs are always valid")
}

fn assemble_arena_bytes_from_view(bin_view: &DnamBinView<'_>) -> Vec<u8> {
    let mut arena = Vec::with_capacity(bin_view.retained_tier.arena_bytes());
    arena.extend_from_slice(bin_view.arena0.as_bytes());
    if let Some(a1) = bin_view.arena1 {
        arena.extend_from_slice(a1.as_bytes());
    }
    if let Some(a2) = bin_view.arena2 {
        arena.extend_from_slice(a2.as_bytes());
    }
    if let Some(a3) = bin_view.arena3 {
        arena.extend_from_slice(a3.as_bytes());
    }
    arena
}

fn reencode_dbin_with_mutated_arena(
    bin_view: &DnamBinView<'_>,
    arena: &[u8],
) -> Result<Vec<u8>, DnamError> {
    let a0 = Arena0LiteWire::ref_from_prefix(arena)
        .map_err(|_| DnamError::SchemaValidationError("invalid Arena0LiteWire".to_string()))?
        .0;
    let a1 = (arena.len() >= ARENA_TIER_BYTES[1])
        .then(|| {
            Arena1FullDeltaWire::ref_from_prefix(&arena[ARENA_TIER_BYTES[0]..]).map(|(w, _)| w)
        })
        .transpose()
        .map_err(|_| DnamError::SchemaValidationError("invalid Arena1FullDeltaWire".to_string()))?;
    let a2 = (arena.len() >= ARENA_TIER_BYTES[2])
        .then(|| Arena2ProDeltaWire::ref_from_prefix(&arena[ARENA_TIER_BYTES[1]..]).map(|(w, _)| w))
        .transpose()
        .map_err(|_| DnamError::SchemaValidationError("invalid Arena2ProDeltaWire".to_string()))?;
    let a3 = (arena.len() >= ARENA_TIER_BYTES[3])
        .then(|| {
            Arena3UltraDeltaWire::ref_from_prefix(&arena[ARENA_TIER_BYTES[2]..]).map(|(w, _)| w)
        })
        .transpose()
        .map_err(|_| {
            DnamError::SchemaValidationError("invalid Arena3UltraDeltaWire".to_string())
        })?;

    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: bin_view.header.reference_sample_rate_hz.get(),
        header_flags: bin_view.header.flags.get(),
        ext_ring_pow2_frames: bin_view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: bin_view.runtime_meta.ext_ring_lines,
        ext_ring_format: bin_view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: bin_view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: bin_view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: bin_view.runtime_meta.tail_time_ms.get(),
        switch_xfade_samples: bin_view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: bin_view.runtime_meta.content_hash_prefix,
        controls: bin_view.control_descriptors,
        tsyn: bin_view.tsyn_entries,
        arena0: a0,
        arena1: a1,
        arena2: a2,
        arena3: a3,
    })
    .map_err(map_err)
}

/// Extracts all present strip modal `L`-stage biquad pole log-frequencies (`log2_fc_hz`, up to `32` across
/// `Lite..Ultra`) from raw `Arena 0..3` bytes or a `.dnam-bin` (`"DNBN"`) buffer using `zerocopy`.
#[must_use]
pub fn extract_arena_pole_angles_32(arena_or_dbin: &[u8]) -> Vec<f32> {
    let assembled;
    let arena = if arena_or_dbin.starts_with(b"DNBN") {
        let Ok(view) = DnamBinView::parse(arena_or_dbin) else {
            return Vec::new();
        };
        assembled = assemble_arena_bytes_from_view(&view);
        &assembled[..]
    } else {
        arena_or_dbin
    };

    let mut freqs = Vec::with_capacity(KAUTZ_TOTAL_CHANNELS);
    for (t, &cap) in ARENA_TIER_BYTES.iter().enumerate() {
        if arena.len() < cap {
            break;
        }
        let blocks = STAGE3_KAUTZ_BLOCKS_PER_TIER[t];
        for blk in 0..blocks {
            let base = kautz_soa_byte_offset(t, blk);
            if let Ok((mw, _)) = StripLStageWire::ref_from_prefix(&arena[base..]) {
                for fc in &mw.log2_fc_hz {
                    freqs.push(fc.get());
                }
            }
        }
    }
    freqs
}

/// Compat alias delegating to [`extract_arena_pole_angles_32`].
#[must_use]
pub fn extract_arena_pole_angles_16(arena: &[u8]) -> Vec<f32> {
    extract_arena_pole_angles_32(arena)
}

/// Compat alias delegating to [`extract_arena_pole_angles_32`].
#[must_use]
pub fn extract_arena_pole_angles_34(arena: &[u8]) -> Vec<f32> {
    extract_arena_pole_angles_32(arena)
}

fn extract_gram_diag_256(stat_bytes: Option<&[u8]>) -> [f64; 256] {
    let mut diag = [1.0_f64; 256];
    let Some(raw) = stat_bytes else {
        return diag;
    };
    let n_pack = uplo_u_packed_len(256);
    if raw.len() < n_pack * 8 {
        return diag;
    }
    let Ok(words) = <[F64]>::ref_from_bytes(&raw[..n_pack * 8]) else {
        return diag;
    };
    for (i, dst) in diag.iter_mut().enumerate() {
        let v = words[uplo_u_index(i, i)].get();
        if v.is_finite() && v > 0.0 {
            *dst = v;
        }
    }
    diag
}

/// Exports a 3-layer buyer-watermarked SONA v5.0 runtime `.dnam` container:
/// - **Layer 2:** `0-ULP` signed-permutation strip-lane gauge (`128` lanes + `8` pair perms),
///   `0-ULP` `z_stage[0..16]` sign gauge, reciprocal strip modal `L`-stage + continuous `SO(8)`
///   `z_head` buyer gauge, and modal `log2_fc_hz` pole-frequency phase coding.
/// - **Layer 1:** Live-carrier `EMR`-masked Two-Seed Arcsine Tardos (`4,336` Role B carriers,
///   with active `g_strip` coordinates masked to preserve control fidelity).
pub fn export_runtime_dnam_watermarked(
    proj_bytes: &[u8],
    cfg: &BuyerWatermarkConfig,
    target_tier: Option<Tier>,
) -> Result<Vec<u8>, DnamError> {
    let crypto = DefaultCryptoProvider::default();
    let proj_view = DnamProjView::from_bytes(proj_bytes, &crypto)?;
    let master_dnam = export_runtime_dnam(proj_bytes, None)?;
    let rt_view = DnamContainerView::from_bytes(&master_dnam, &crypto)?;
    let dbin = extract_dnam_bin(&master_dnam)?;
    let bin_view = DnamBinView::parse(dbin).map_err(map_err)?;

    let master_arena = assemble_arena_bytes_from_view(&bin_view);
    let mut arena = master_arena.clone();

    let phase_seed = derive_buyer_phase_seed(cfg);
    // Apply Layer-2 pole-frequency phase coding in canonical master pole order BEFORE the 0-ULP
    // lane-pair permutation gauge so black-box audio pole identification matches each physical
    // resonator to its canonical master chip index across swapped and unswapped strips alike.
    apply_phase_coding_watermark(&mut arena, &phase_seed, PHASE_CODING_MAX_RAD)?;

    let signs_128 = derive_sona_sign_gauge_128(&phase_seed);
    let pair_perms_8 = derive_sona_strip_pair_perm_8(&phase_seed);
    apply_sona_signed_permutation_gauge(&mut arena, &signs_128, Some(&pair_perms_8))?;

    let (kappa, q_buyer_8x8) = derive_buyer_so8_gauge(cfg);
    apply_so8_buyer_gauge_watermark(&mut arena, &kappa, &q_buyer_8x8)?;

    let mut codebook = derive_buyer_tardos_codebook(cfg);
    let gram_diag_256 = extract_gram_diag_256(proj_view.chunk_slice(ProjChunkKind::Stat, 0));
    let mut envelopes: [f32; TARDOS_CASCADE_WEIGHTS] =
        compute_emr_masked_tardos_envelopes(&gram_diag_256, [1.0e-5, 1.0e-5]);
    mask_tardos_stage_latent_active_coords(&master_arena, &mut codebook, Some(&mut envelopes));
    apply_tardos_watermark_7680_envelopes(&mut arena, &codebook.chips, &envelopes)?;

    let wm_dbin = reencode_dbin_with_mutated_arena(&bin_view, &arena)?;
    let mut hdr = rt_view.header.clone();
    hdr.metadata.signatures = None;
    let mut out_dnam = build_dnam_container_from_dnam_bin(&mut hdr, &wm_dbin)?;
    if let Some(max_t) = target_tier
        && max_t.index() < bin_view.retained_tier.index()
    {
        out_dnam = strip_container_to_tier(&out_dnam, max_t)?;
    }
    Ok(out_dnam)
}

/// Synthesizes a stateless `< 0.1 ms` `Lite`-only `.dnam-prev` storefront preview container
/// directly from a `.dnam-proj` v5.0 vault (`REQ-8.7`, `ref[sec.preview.containment]`).
pub fn export_runtime_dnam_preview(
    proj_bytes: &[u8],
    session_seed: &[u8; 32],
) -> Result<Vec<u8>, DnamError> {
    let master_dnam = export_runtime_dnam(proj_bytes, None)?;
    synthesize_dnam_preview(&master_dnam, session_seed)
}

fn build_blackbox_probe_excitation(num_samples: usize) -> Vec<f32> {
    let mut x = vec![0.0_f32; num_samples];
    if num_samples > 48 {
        x[32] = 0.30;
    }
    let denom = num_samples.saturating_sub(16).max(1) as f64;
    for (t, dst) in x.iter_mut().enumerate().skip(16) {
        let tf = (t as f64) / 48_000.0;
        let mut s = 0.0_f64;
        for k in 0..64usize {
            let frac = (k as f64) / 63.0;
            let hz = 35.0 * (19_000.0_f64 / 35.0).powf(frac);
            s += (TAU * hz * tf + 0.37 * (k as f64)).sin();
        }
        let u = ((t - 16) as f64) / denom;
        let phase_chirp = TAU * (30.0 * tf + 0.5 * (18_000.0 - 30.0) * tf * u);
        let val = 0.032 * s + 0.12 * phase_chirp.sin();
        *dst = (*dst + (val as f32)).clamp(-0.85, 0.85);
    }
    x
}

fn render_probe_with_dbin(
    base_view: &DnamBinView<'_>,
    arena: &[u8],
    probe_x: &[f32],
    host_pol_sign: f32,
) -> Result<Vec<f32>, DnamError> {
    let dbin = reencode_dbin_with_mutated_arena(base_view, arena)?;
    let tier = base_view.retained_tier;
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(&dbin, tier, 48_000.0)
        .map_err(map_err)?;
    let mut out = Vec::with_capacity(probe_x.len());
    for &s in probe_x {
        out.push(host_pol_sign * vm.step_frame(s, s).map_err(map_err)?.0);
    }
    Ok(out)
}

/// Renders a deterministic broadband small-signal probe through a compiled runtime `.dnam`
/// container for black-box Layer-2 strip modal pole-frequency identification
/// (`ref[sec.watermark.reciprocal-gauge]`).
pub fn render_blackbox_probe_response(
    dnam_bytes: &[u8],
    num_samples: usize,
) -> Result<Vec<f32>, DnamError> {
    let dbin = extract_dnam_bin(dnam_bytes)?;
    let bin_view = DnamBinView::parse(dbin).map_err(map_err)?;
    let tier = bin_view.retained_tier;
    let mut eng = DnamEngine::<DefaultMathBackend>::from_bytes_owned(dnam_bytes, tier, 48_000)?;
    let probe_x = build_blackbox_probe_excitation(num_samples);
    let mut out = Vec::with_capacity(probe_x.len());
    for s in probe_x {
        out.push(eng.step_frame_sona(s, s, false)[0]);
    }
    Ok(out)
}

fn collect_strip_modal_slot_coordinates(tier: Tier) -> Vec<(usize, usize, usize)> {
    let mut coords = Vec::with_capacity(KAUTZ_TOTAL_CHANNELS);
    for (t, &blocks) in STAGE3_KAUTZ_BLOCKS_PER_TIER
        .iter()
        .enumerate()
        .take(tier.index() + 1)
    {
        for blk in 0..blocks {
            for lane in 0..4 {
                coords.push((t, blk, lane));
            }
        }
    }
    coords
}

#[inline]
const fn floor_f64_const(x: f64) -> f64 {
    let t = x as i64;
    if (t as f64) > x {
        (t - 1) as f64
    } else {
        t as f64
    }
}

#[inline]
fn snap_modal_log2_fc_guard_band(val: f32) -> f32 {
    const BIN_WIDTH: f64 = 0.01;
    let cell = f64::from(val) / BIN_WIDTH;
    let base = floor_f64_const(cell);
    let frac = cell - base;
    let snapped = if frac < 0.2 {
        ((base + 0.2) * BIN_WIDTH) as f32
    } else if frac > 0.8 {
        ((base + 0.8) * BIN_WIDTH) as f32
    } else {
        val
    };
    snapped.clamp(MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC)
}

/// Estimates all present strip modal `L`-stage pole log-frequencies (`log2_fc_hz`, `<= 32`) solely from
/// `suspect_probe_audio` against a guard-band carrier linearized Jacobian of `master_dnam`
/// (`ref[sec.watermark.reciprocal-gauge]`).
pub fn identify_pole_angles_blackbox_from_audio(
    master_dnam: &[u8],
    suspect_probe_audio: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), DnamError> {
    let master_view =
        DnamContainerView::from_bytes(master_dnam, &DefaultCryptoProvider::default())?;
    let master_dbin = extract_dnam_bin(master_dnam)?;
    let bin_view = DnamBinView::parse(master_dbin).map_err(map_err)?;
    let vm_wet_pol_inv = (bin_view.header.flags.get() & DNBN_FLAG_WET_POLARITY_INV) != 0;
    let host_pol_sign = if !vm_wet_pol_inv
        && master_view
            .header
            .io_config
            .capabilities
            .wet_polarity_inverted
    {
        -1.0_f32
    } else {
        1.0_f32
    };
    let master_arena = assemble_arena_bytes_from_view(&bin_view);
    let master_freqs = extract_arena_pole_angles_32(&master_arena);
    let m_cnt = master_freqs.len();
    if m_cnt == 0 || suspect_probe_audio.is_empty() {
        return Ok((master_freqs.clone(), master_freqs));
    }

    let n = suspect_probe_audio.len();
    let probe_x = build_blackbox_probe_excitation(n);
    let coords = collect_strip_modal_slot_coordinates(bin_view.retained_tier);

    let mut carrier_freqs = master_freqs.clone();
    let mut carrier_arena = master_arena;
    for (m, &(t, blk, lane)) in coords.iter().enumerate().take(m_cnt) {
        let fc = master_freqs[m];
        if (MIN_MODAL_LOG2_FC..=MAX_MODAL_LOG2_FC).contains(&fc) {
            let snapped = snap_modal_log2_fc_guard_band(fc);
            carrier_freqs[m] = snapped;
            let base = kautz_soa_byte_offset(t, blk);
            if let Ok((mw, _)) = StripLStageWire::mut_from_prefix(&mut carrier_arena[base..]) {
                mw.log2_fc_hz[lane] = F32::new(snapped);
            }
        }
    }
    let y_carrier = render_probe_with_dbin(&bin_view, &carrier_arena, &probe_x, host_pol_sign)?;

    const EPS_LOG2_FC: f32 = PHASE_CODING_MAX_RAD;
    let mut cols = Vec::with_capacity(m_cnt);
    for (m, &(t, blk, lane)) in coords.iter().enumerate().take(m_cnt) {
        if !(MIN_MODAL_LOG2_FC..=MAX_MODAL_LOG2_FC).contains(&master_freqs[m]) {
            cols.push(vec![0.0_f64; n]);
            continue;
        }
        let fc_c = carrier_freqs[m];
        let fc_p = (fc_c + EPS_LOG2_FC).clamp(MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
        let fc_n = (fc_c - EPS_LOG2_FC).clamp(MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
        let denom = f64::from(fc_p - fc_n).max(1.0e-6);
        let base = kautz_soa_byte_offset(t, blk);

        let mut pert_p = carrier_arena.clone();
        if let Ok((mw, _)) = StripLStageWire::mut_from_prefix(&mut pert_p[base..]) {
            mw.log2_fc_hz[lane] = F32::new(fc_p);
        }
        let y_p = render_probe_with_dbin(&bin_view, &pert_p, &probe_x, host_pol_sign)?;

        let mut pert_n = carrier_arena.clone();
        if let Ok((mw, _)) = StripLStageWire::mut_from_prefix(&mut pert_n[base..]) {
            mw.log2_fc_hz[lane] = F32::new(fc_n);
        }
        let y_n = render_probe_with_dbin(&bin_view, &pert_n, &probe_x, host_pol_sign)?;

        let col: Vec<f64> = y_p
            .iter()
            .zip(&y_n)
            .map(|(&yp, &yn)| (f64::from(yp) - f64::from(yn)) / denom)
            .collect();
        cols.push(col);
    }

    let col_norms: Vec<f64> = cols
        .iter()
        .map(|c| c.iter().map(|&v| v * v).sum::<f64>().sqrt())
        .collect();
    let max_norm = col_norms.iter().copied().fold(0.0_f64, f64::max);
    let res: Vec<f64> = suspect_probe_audio
        .iter()
        .zip(&y_carrier)
        .map(|(&ys, &yc)| f64::from(ys) - f64::from(yc))
        .collect();
    let mut active: Vec<bool> = col_norms
        .iter()
        .map(|&cn| cn > 1.0e-8 && cn > 1.0e-4 * max_norm)
        .collect();
    if active.iter().filter(|&&a| a).count() < 4 {
        active = col_norms.iter().map(|&cn| cn > 1.0e-8).collect();
    }

    let mut gram = vec![0.0_f64; uplo_u_packed_len(m_cnt)];
    let mut rhs = vec![[0.0_f64; 2]; m_cnt];
    for j in 0..m_cnt {
        if !active[j] {
            gram[uplo_u_index(j, j)] = 1.0;
            continue;
        }
        rhs[j][0] = cols[j].iter().zip(&res).map(|(&s, &r)| s * r).sum::<f64>() / col_norms[j];
        for i in 0..=j {
            if !active[i] {
                continue;
            }
            let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(&a, &b)| a * b).sum();
            gram[uplo_u_index(i, j)] = dot / (col_norms[i] * col_norms[j]);
        }
    }
    const DELTA_MIN: f64 = 0.15 * (PHASE_CODING_MAX_RAD as f64);
    const DELTA_MAX: f64 = 4.0 * (PHASE_CODING_MAX_RAD as f64);
    let mut est_freqs = master_freqs.clone();
    if let Ok(sol) = solve_uplo_u_cholesky_2ch(&gram, &rhs, 5.0e-3) {
        for (m, (dst, &[z, _])) in est_freqs.iter_mut().zip(&sol).enumerate() {
            if active[m] {
                let delta = z / col_norms[m];
                if delta.abs() >= DELTA_MIN && delta.abs() <= DELTA_MAX {
                    let mut est = (carrier_freqs[m] + (delta as f32))
                        .clamp(MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
                    if f64::from((est - master_freqs[m]).abs()) <= 1.5e-6 {
                        let nudge = 2.0e-6_f32 * (delta.signum() as f32);
                        est = (est + nudge).clamp(MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
                    }
                    *dst = est;
                }
            }
        }
    }
    Ok((master_freqs, est_freqs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj::bundle::build_dnam_proj_container_with_dnam_bin;
    use crate::proj::schema::DnamProjManifest;
    use dnam_engine::provenance::{score_phase_coding_blackbox, score_tardos_watermark_7680};
    use dnam_train::{SonaV5ModelF64, encode_v5_model_to_dnam_bin};

    fn build_modal_populated_v5_bin() -> Vec<u8> {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.g_di_lr = [0.25, 0.25];
        for (s_idx, strip) in model.strips.iter_mut().enumerate() {
            strip.w_in_mid = [0.60, 0.52, 0.45, 0.38];
            for (blk, &stage_idx) in [4_usize, 5_usize].iter().enumerate() {
                let ro_base = if blk == 0 { 8 } else { 16 };
                for lane in 0..4 {
                    let m = s_idx * 8 + blk * 4 + lane;
                    strip.stages_l[stage_idx].log2_fc_hz[lane] = 5.2 + 0.125 * (m as f64);
                    strip.stages_l[stage_idx].k[lane] = 0.22;
                    strip.stages_l[stage_idx].c_u[lane] = 0.35;
                    strip.stages_l[stage_idx].c_lp[lane] = 0.45;
                    strip.stages_l[stage_idx].c_bp[lane] = 0.30;
                    strip.post_s3_b_modal[blk * 4 + lane] = 1.0;
                    strip.w_ro_lr[0][ro_base + lane] = 0.16;
                    strip.w_ro_lr[1][ro_base + lane] = 0.16;
                    strip.w_ro_lr[0][ro_base + 4 + lane] = 0.09;
                    strip.w_ro_lr[1][ro_base + 4 + lane] = 0.09;
                }
            }
        }
        encode_v5_model_to_dnam_bin(&model, Tier::Ultra).expect("encode v5")
    }

    #[test]
    fn test_watermarked_export_tardos_and_blackbox_phase_recovery() {
        let dnam_bin = build_modal_populated_v5_bin();
        let mut manifest = DnamProjManifest::default_reference();
        let proj = build_dnam_proj_container_with_dnam_bin(&mut manifest, &[], &dnam_bin).unwrap();

        let cfg = BuyerWatermarkConfig::new([0x42; 32], "test_v5", "lic_01", [0x11; 16]);
        let inn = BuyerWatermarkConfig::new([0x42; 32], "test_v5", "lic_99", [0x99; 16]);
        let wm_dnam = export_runtime_dnam_watermarked(&proj, &cfg, Some(Tier::Ultra)).unwrap();
        let master_dnam = export_runtime_dnam(&proj, Some(Tier::Ultra)).unwrap();

        let wm_dbin = extract_dnam_bin(&wm_dnam).unwrap();
        let master_dbin = extract_dnam_bin(&master_dnam).unwrap();
        let wm_arena = assemble_arena_bytes_from_view(&DnamBinView::parse(wm_dbin).unwrap());
        let master_arena =
            assemble_arena_bytes_from_view(&DnamBinView::parse(master_dbin).unwrap());

        let code = derive_buyer_tardos_codebook(&cfg);
        let z_tardos =
            score_tardos_watermark_7680(&master_arena, &wm_arena, &code.accusation_weights)
                .unwrap();
        assert!(z_tardos > 15.0, "expected Tardos Z > 15, got {z_tardos}");

        let probe_audio = render_blackbox_probe_response(&wm_dnam, 2_048).unwrap();
        let (m_ang, s_ang) =
            identify_pole_angles_blackbox_from_audio(&master_dnam, &probe_audio).unwrap();
        assert_eq!(m_ang.len(), KAUTZ_TOTAL_CHANNELS);
        let z_bb =
            score_phase_coding_blackbox(&m_ang, &s_ang, &derive_buyer_phase_seed(&cfg)).unwrap();
        let z_inn =
            score_phase_coding_blackbox(&m_ang, &s_ang, &derive_buyer_phase_seed(&inn)).unwrap();
        assert!(
            z_bb >= 4.5,
            "expected Z >= 4.5 (32-pole max ~5.66), got {z_bb}"
        );
        assert!(z_inn.abs() < 3.0, "expected innocent |Z| < 3, got {z_inn}");

        let mut noisy_probe = probe_audio;
        for (i, y) in noisy_probe.iter_mut().enumerate() {
            *y += 0.0025_f32 * ((i as f32 * 0.713).sin() + 0.5 * (i as f32 * 1.917).cos());
        }
        let (m_noisy, s_noisy) =
            identify_pole_angles_blackbox_from_audio(&master_dnam, &noisy_probe).unwrap();
        let z_bb_noisy =
            score_phase_coding_blackbox(&m_noisy, &s_noisy, &derive_buyer_phase_seed(&cfg))
                .unwrap();
        let z_inn_noisy =
            score_phase_coding_blackbox(&m_noisy, &s_noisy, &derive_buyer_phase_seed(&inn))
                .unwrap();
        assert!(
            z_bb_noisy >= 3.85,
            "expected noisy -45 dBFS Z >= 3.85, got {z_bb_noisy}"
        );
        assert!(
            z_inn_noisy.abs() < 3.0,
            "expected noisy innocent |Z| < 3, got {z_inn_noisy}"
        );
    }

    #[test]
    fn test_watermarked_export_masks_active_g_strip_and_synthesizes_preview() {
        use dnam_engine::provenance::TARDOS_AFARS_SW_Z_HEAD_START;
        use dnam_kernels::f32_to_fp16;
        use dnam_vm::bin::{
            AfarsSpline1DTermWire, AfarsTargetId, AfarsTargetKind, ControlBusAfarsV5Wire,
        };
        use zerocopy::FromZeros;
        use zerocopy::byteorder::little_endian::U16;

        let base = build_modal_populated_v5_bin();
        let bv = DnamBinView::parse(&base).unwrap();
        let mut a0 = *bv.arena0;
        let active_val = U16::new(f32_to_fp16(0.25));
        let mut cb = ControlBusAfarsV5Wire::active_empty();
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap();
        cb.hdr.num_targets = 1;
        cb.target_ids[0] = U16::new(tid.0);
        cb.recompute_tier_target_ends().unwrap();
        cb.hdr.num_curves_1d = 1;
        cb.hdr.num_terms_1d = 1;
        cb.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            0,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        let mut term = AfarsSpline1DTermWire::new_zeroed();
        term.target_slot = 0;
        term.curve_idx = 0;
        term.y_knots_fp16[0] = active_val;
        term.y_knots_fp16[2] = active_val;
        cb.terms_1d[0] = term;
        cb.curve1d_z_head_fp16[0][1][0] = U16::new(f32_to_fp16(0.0));
        cb.curve1d_z_head_fp16[0][2][0] = U16::new(f32_to_fp16(0.125));
        a0.control_bus = cb;

        let mut arena = assemble_arena_bytes_from_view(&bv);
        arena[..ARENA_TIER_BYTES[0]].copy_from_slice(a0.as_bytes());
        let dnam_bin = reencode_dbin_with_mutated_arena(&bv, &arena).unwrap();

        let mut manifest = DnamProjManifest::default_reference();
        let proj = build_dnam_proj_container_with_dnam_bin(&mut manifest, &[], &dnam_bin).unwrap();
        let cfg = BuyerWatermarkConfig::new([0x42; 32], "test_v5_afars", "lic_02", [0x22; 16]);
        let wm_dnam = export_runtime_dnam_watermarked(&proj, &cfg, Some(Tier::Ultra)).unwrap();
        let master_dnam = export_runtime_dnam(&proj, Some(Tier::Ultra)).unwrap();
        let mv = DnamBinView::parse(extract_dnam_bin(&master_dnam).unwrap()).unwrap();
        let wv = DnamBinView::parse(extract_dnam_bin(&wm_dnam).unwrap()).unwrap();
        assert_eq!(
            wv.arena0.control_bus.terms_1d[0].y_knots_fp16[0],
            mv.arena0.control_bus.terms_1d[0].y_knots_fp16[0]
        );
        assert_eq!(
            wv.arena0.control_bus.curve1d_z_head_fp16[0][1][0],
            mv.arena0.control_bus.curve1d_z_head_fp16[0][1][0]
        );
        const { assert!(TARDOS_AFARS_SW_Z_HEAD_START > 0) };

        let prev = export_runtime_dnam_preview(&proj, &[0x77; 32]).unwrap();
        let prev_bin = extract_dnam_bin(&prev).unwrap();
        let pv = DnamBinView::parse(prev_bin).unwrap();
        assert_eq!(pv.retained_tier, Tier::Lite);
    }

    #[test]
    fn test_watermark_helpers_zero_ids_short_inputs_and_tier_strip() {
        assert_eq!(non_zero_16(&[0; 16])[0], 1);
        let zero_cfg = BuyerWatermarkConfig::new([0; 32], "m_z", "l_z", [0; 16]);
        let (kappa, q) = derive_buyer_gauge_params(&zero_cfg);
        assert_eq!(kappa.len(), KAUTZ_TOTAL_CHANNELS);
        assert!(q[0].iter().map(|v| v * v).sum::<f32>() > 0.99);
        let (_, q8) = derive_buyer_so8_gauge(&zero_cfg);
        assert!(q8[0].iter().map(|v| v * v).sum::<f32>() > 0.99);
        assert_eq!(
            derive_buyer_tardos_codebook(&zero_cfg)
                .accusation_weights
                .len(),
            7680
        );
        assert!(extract_arena_pole_angles_16(&[0; 8]).is_empty());
        assert!(extract_arena_pole_angles_34(b"DNBNbad").is_empty());
        assert_eq!(extract_gram_diag_256(None)[0], 1.0);
        assert_eq!(extract_gram_diag_256(Some(&[0; 16]))[0], 1.0);
        assert_eq!(floor_f64_const(-0.5), -1.0);
        assert!((snap_modal_log2_fc_guard_band(5.001) - 5.002).abs() < 1e-4);
        assert!((snap_modal_log2_fc_guard_band(5.009) - 5.008).abs() < 1e-4);

        let dnam_bin = build_modal_populated_v5_bin();
        let mut manifest = DnamProjManifest::default_reference();
        let proj = build_dnam_proj_container_with_dnam_bin(&mut manifest, &[], &dnam_bin).unwrap();
        let lite_wm = export_runtime_dnam_watermarked(&proj, &zero_cfg, Some(Tier::Lite)).unwrap();
        let lv = DnamBinView::parse(extract_dnam_bin(&lite_wm).unwrap()).unwrap();
        assert_eq!(lv.retained_tier, Tier::Lite);
        let (ma, ea) = identify_pole_angles_blackbox_from_audio(&lite_wm, &[]).unwrap();
        assert_eq!(ma.len(), 8);
        assert_eq!(ma, ea);
    }
}
