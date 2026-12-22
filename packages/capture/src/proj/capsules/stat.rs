#![forbid(unsafe_code)]
//! `SONA v5.0` Block-Triangular `STAT` (`uplo='U'`, `< 0.2 ms`) and Per-Stem `7,104 B` `"CTLC"`
//! (`< 2 ms`) Zero-WAV `AFARS` Vault Sufficiency Verifiers & Re-Solvers (`proj::capsules::stat`).
//!
//! Canonical References:
//! - `docs/specs/containers/project_container_format.md` (`ref[container.proj.stat-uplo-u]`)
//! - `docs/specs/training/iterative_resume_and_caching.md` (`ref[train.resume.two-tier-execution]`)

use dnam_engine::Tier;
use dnam_engine::schema::DnamError;
use dnam_train::{
    AfarsAssemblyConfig, AfarsAssemblyResult, AfarsControlMeta, AfarsCtlcCapsuleWire,
    BlockTriangularStatPayload, STAT_SONA_V5_BLOCK_DIMS, StatStemSufficientStats,
    apply_block_triangular_stat_to_model, decode_dnam_bin_to_v5_model, encode_v5_model_to_arenas,
    merge_stat_stems_and_solve, resolve_afars_from_vault_ctlc_zero_wav, stat_block_dims_for_tier,
    unpack_readout_weights_into_model, uplo_u_index, uplo_u_packed_len,
};
use dnam_vm::bin::{DnamBinBuildInput, DnamBinView, encode_dnam_bin};
use zerocopy::byteorder::little_endian::F64;
use zerocopy::{FromBytes, IntoBytes};

use super::verify_proj_stat_uplo_u;
use crate::proj::{
    PROJ_STAT_BYTES_FULL, PROJ_STAT_BYTES_LITE, PROJ_STAT_BYTES_PRO, PROJ_STAT_BYTES_ULTRA,
};

fn map_train_err(err: impl core::fmt::Display) -> DnamError {
    DnamError::SchemaValidationError(format!("{err}"))
}

/// Validates a single `64 B`-aligned `7,104 B` (`111 × 64 B`) `"CTLC"` per-stem `AFARS` pullback
/// sufficiency capsule (`ref[container.proj.stat-uplo-u]`), returning a zero-copy reference to
/// [`AfarsCtlcCapsuleWire`].
pub fn verify_proj_ctlc_chunk(bytes: &[u8]) -> Result<&AfarsCtlcCapsuleWire, DnamError> {
    AfarsCtlcCapsuleWire::parse_and_validate(bytes).map_err(map_train_err)
}

/// Validates a packed multi-record `64 B`-aligned `W_s × 7,104 B` (`W_s >= 1`) `"CTLC"` slice
/// (`W_s = 1` for stationary stems, `W_s = 5` merged canonical knots for symmetric V-fold sweeps),
/// returning a zero-copy slice `&[AfarsCtlcCapsuleWire]` (`ref[container.proj.stat-uplo-u]`).
pub fn verify_proj_ctlc_slice(bytes: &[u8]) -> Result<&[AfarsCtlcCapsuleWire], DnamError> {
    AfarsCtlcCapsuleWire::parse_and_validate_slice(bytes).map_err(map_train_err)
}

const fn tier_for_stat_dim(stat_dim: usize) -> Option<Tier> {
    match stat_dim {
        64 => Some(Tier::Lite),
        128 => Some(Tier::Full),
        192 => Some(Tier::Pro),
        256 => Some(Tier::Ultra),
        _ => None,
    }
}

const fn stat_dim_for_active_dim(active_dim: usize) -> Option<(Tier, usize, usize)> {
    match active_dim {
        30 => Some((Tier::Lite, 64, PROJ_STAT_BYTES_LITE)),
        58 => Some((Tier::Full, 128, PROJ_STAT_BYTES_FULL)),
        114 => Some((Tier::Pro, 192, PROJ_STAT_BYTES_PRO)),
        226 => Some((Tier::Ultra, 256, PROJ_STAT_BYTES_ULTRA)),
        _ => None,
    }
}

/// Packs a [`BlockTriangularStatPayload`] (`dim in {30, 58, 114, 226}`) into the canonical
/// `64 B`-aligned `uplo='U'` `STAT` chunk byte format (`PROJ_STAT_BYTES_{LITE,FULL,PRO,ULTRA}`).
///
/// Active columns `0..payload.dim` populate the contiguous leading `uplo='U'` prefix of `G_0` and
/// the leading `payload.dim` entries of stereo `C_0` (`rhs_l`, `rhs_r`), zero-padding unused
/// columns up to the fixed tier width `D_T in {64, 128, 192, 256}`.
pub fn pack_block_triangular_stat_uplo_u(
    payload: &BlockTriangularStatPayload,
) -> Result<Vec<u8>, DnamError> {
    payload.validate().map_err(map_train_err)?;
    let (_, stat_dim, total_bytes) = stat_dim_for_active_dim(payload.dim).ok_or_else(|| {
        DnamError::SchemaValidationError(format!(
            "unsupported BlockTriangularStatPayload active dim {} (expected 30, 58, 114, or 226)",
            payload.dim
        ))
    })?;

    let gram_packed_full = uplo_u_packed_len(stat_dim);
    let mut words = vec![F64::new(0.0); gram_packed_full + 2 * stat_dim];
    let active_packed = uplo_u_packed_len(payload.dim);
    for idx in 0..active_packed {
        let g_val = if payload.mono_shared_gram {
            payload.gram_l[idx]
        } else {
            0.5 * (payload.gram_l[idx] + payload.gram_r[idx])
        };
        words[idx] = F64::new(if g_val == 0.0 { 0.0 } else { g_val });
    }
    // Guarantee non-negative diagonal entries after any stereo symmetrization.
    for j in 0..payload.dim {
        let d_idx = uplo_u_index(j, j);
        let d_val = words[d_idx].get().max(0.0);
        words[d_idx] = F64::new(d_val);
    }
    for i in 0..payload.dim {
        let rl = payload.rhs_l[i];
        let rr = payload.rhs_r[i];
        words[gram_packed_full + i] = F64::new(if rl == 0.0 { 0.0 } else { rl });
        words[gram_packed_full + stat_dim + i] = F64::new(if rr == 0.0 { 0.0 } else { rr });
    }

    let out = words.as_bytes().to_vec();
    debug_assert_eq!(out.len(), total_bytes);
    let _ = verify_proj_stat_uplo_u(&out)?;
    Ok(out)
}

/// Unpacks a validated `STAT` `uplo='U'` chunk (`17,664..267,264 B`) into a
/// [`BlockTriangularStatPayload`] over the canonical SONA v5.0 nested blocks (`[30, 28, 56, 112]`).
pub fn unpack_block_triangular_stat_uplo_u(
    stat_bytes: &[u8],
) -> Result<(Tier, BlockTriangularStatPayload), DnamError> {
    let stat_dim = verify_proj_stat_uplo_u(stat_bytes)?;
    let tier = tier_for_stat_dim(stat_dim).ok_or_else(|| {
        DnamError::SchemaValidationError(format!("unsupported STAT dim {stat_dim}"))
    })?;
    let block_dims = stat_block_dims_for_tier(tier);
    let active_dim: usize = block_dims.iter().sum();
    let active_packed = uplo_u_packed_len(active_dim);
    let stat_packed = uplo_u_packed_len(stat_dim);

    let words = <[F64]>::ref_from_bytes(stat_bytes).map_err(|_| {
        DnamError::SchemaValidationError("STAT bytes not a multiple of 8 B".to_string())
    })?;
    let mut gram = Vec::with_capacity(active_packed);
    for w in &words[..active_packed] {
        gram.push(w.get());
    }
    let mut rhs_l = Vec::with_capacity(active_dim);
    let mut rhs_r = Vec::with_capacity(active_dim);
    for i in 0..active_dim {
        rhs_l.push(words[stat_packed + i].get());
        rhs_r.push(words[stat_packed + stat_dim + i].get());
    }

    let payload = BlockTriangularStatPayload {
        dim: active_dim,
        block_dims,
        gram_l: gram.clone(),
        gram_r: gram,
        rhs_l,
        rhs_r,
        input_digest_v3: [0_u8; 32],
        mono_shared_gram: true,
    };
    payload.validate().map_err(map_train_err)?;
    Ok((tier, payload))
}

fn reencode_dnam_bin_with_updated_arenas(
    orig_view: &DnamBinView<'_>,
    arena0: &dnam_vm::bin::Arena0LiteWire,
    arena1: Option<&dnam_vm::bin::Arena1FullDeltaWire>,
    arena2: Option<&dnam_vm::bin::Arena2ProDeltaWire>,
    arena3: Option<&dnam_vm::bin::Arena3UltraDeltaWire>,
) -> Result<Vec<u8>, DnamError> {
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: orig_view.header.reference_sample_rate_hz.get(),
        header_flags: orig_view.header.flags.get(),
        ext_ring_pow2_frames: orig_view.runtime_meta.ext_ring_pow2_frames,
        ext_ring_lines: orig_view.runtime_meta.ext_ring_lines,
        ext_ring_format: orig_view.runtime_meta.ext_ring_format,
        declared_max_delay_48k: orig_view.runtime_meta.declared_max_delay_48k.get(),
        dc_blocker_pole_5hz: orig_view.runtime_meta.dc_blocker_pole_5hz.get(),
        tail_time_ms: orig_view.runtime_meta.tail_time_ms.get(),
        switch_xfade_samples: orig_view.runtime_meta.switch_xfade_samples.get(),
        content_hash_prefix: orig_view.runtime_meta.content_hash_prefix,
        controls: orig_view.control_descriptors,
        tsyn: orig_view.tsyn_entries,
        arena0,
        arena1,
        arena2,
        arena3,
    })
    .map_err(map_train_err)
}

/// Re-solves nested stereo readouts from a cached `STAT` `uplo='U'` chunk in `< 0.2 ms` with
/// zero WAV access and zero lower-tier nonlinear strip mutation (`REQ-5.3`,
/// `ref[container.proj.stat-uplo-u]`).
pub fn resolve_proj_stat_zero_wav(
    stat_bytes: &[u8],
    dnam_bin_bytes: &[u8],
    ridge_rel: f64,
) -> Result<Vec<u8>, DnamError> {
    let (stat_tier, payload) = unpack_block_triangular_stat_uplo_u(stat_bytes)?;
    let view = DnamBinView::parse(dnam_bin_bytes).map_err(map_train_err)?;
    let solve_tier = stat_tier.min(view.retained_tier);
    let mut model = decode_dnam_bin_to_v5_model(dnam_bin_bytes).map_err(map_train_err)?;
    let _ = apply_block_triangular_stat_to_model(&mut model, &payload, solve_tier, ridge_rel)
        .map_err(map_train_err)?;
    let mut arenas = encode_v5_model_to_arenas(&model, view.retained_tier);
    // Preserve exact Arena 0 ControlBus GRA and lower-tier metadata bit-for-bit.
    arenas.arena0.control_bus = view.arena0.control_bus;
    reencode_dnam_bin_with_updated_arenas(
        &view,
        &arenas.arena0,
        view.arena1.map(|_| arenas.arena1.as_ref()),
        view.arena2.map(|_| arenas.arena2.as_ref()),
        view.arena3.map(|_| arenas.arena3.as_ref()),
    )
}

/// Merges multiple per-stem `STAT` chunks with updated `(weight, enabled)` toggles and solves
/// Block-Triangular stereo readouts in `< 0.2 ms` with zero WAV access (`REQ-5.3`).
pub fn resolve_proj_stat_stems_zero_wav(
    stems: &[(&[u8], f64, bool)],
    dnam_bin_bytes: &[u8],
    ridge_rel: f64,
) -> Result<(Vec<u8>, Vec<u8>), DnamError> {
    let mut parsed_stems = Vec::with_capacity(stems.len());
    let mut active_tier = Tier::Lite;
    for &(stat_bytes, weight, enabled) in stems {
        let (tier, payload) = unpack_block_triangular_stat_uplo_u(stat_bytes)?;
        if enabled && weight > 0.0 {
            active_tier = tier;
        }
        parsed_stems.push(StatStemSufficientStats {
            payload,
            weight,
            enabled,
        });
    }
    let (merged, wl, wr) =
        merge_stat_stems_and_solve(&parsed_stems, ridge_rel).map_err(map_train_err)?;
    let merged_bytes = pack_block_triangular_stat_uplo_u(&merged)?;
    let view = DnamBinView::parse(dnam_bin_bytes).map_err(map_train_err)?;
    let solve_tier = active_tier.min(view.retained_tier);
    let mut model = decode_dnam_bin_to_v5_model(dnam_bin_bytes).map_err(map_train_err)?;
    unpack_readout_weights_into_model(&mut model, solve_tier, &wl, &wr, 0);
    let mut arenas = encode_v5_model_to_arenas(&model, view.retained_tier);
    arenas.arena0.control_bus = view.arena0.control_bus;
    let updated_dbin = reencode_dnam_bin_with_updated_arenas(
        &view,
        &arenas.arena0,
        view.arena1.map(|_| arenas.arena1.as_ref()),
        view.arena2.map(|_| arenas.arena2.as_ref()),
        view.arena3.map(|_| arenas.arena3.as_ref()),
    )?;
    Ok((merged_bytes, updated_dbin))
}

/// Re-solves unified Arena 0 `ControlBusAfarsV5Wire` directly from cached `7,104 B` `"CTLC"`
/// Vault capsules under updated `(enabled, weight)` overrides in `< 2 ms` with **zero WAV access**
/// and **0-ULP** invariance on all nonlinear strip, `1x` `T` reflection, and `Op-T` arenas
/// (`REQ-5.3`, `ref[train.resume.two-tier-execution]`, `ref[container.proj.stat-uplo-u]`).
pub fn resolve_proj_ctlc_zero_wav(
    ctlc_chunks: &[(&[u8], bool, f64)],
    dnam_bin_bytes: &[u8],
    config: &AfarsAssemblyConfig,
) -> Result<(Vec<u8>, AfarsAssemblyResult), DnamError> {
    let view = DnamBinView::parse(dnam_bin_bytes).map_err(map_train_err)?;
    let mut capsules = Vec::with_capacity(ctlc_chunks.len());
    let mut overrides = Vec::with_capacity(ctlc_chunks.len());
    for &(raw, enabled, weight) in ctlc_chunks {
        let slice = verify_proj_ctlc_slice(raw)?;
        let stem_idx = slice[0].stem_index.get();
        overrides.push((stem_idx, enabled, weight.max(0.0)));
        for cap in slice {
            if cap.stem_index.get() != stem_idx {
                return Err(DnamError::SchemaValidationError(format!(
                    "packed CTLC chunk mixes stem_index {} and {}",
                    cap.stem_index.get(),
                    stem_idx
                )));
            }
            capsules.push(cap);
        }
    }
    let model = decode_dnam_bin_to_v5_model(dnam_bin_bytes).map_err(map_train_err)?;
    let meta = AfarsControlMeta::from_descriptors(view.control_descriptors);
    let mut resolve_cfg = *config;
    resolve_cfg.tier = view.retained_tier;
    // Persisted CTLC capsules are already origin-shifted relative to WGHT, keeping ReferencePivot
    // arenas 0-ULP invariant across Path-1 Studio stem toggles.
    resolve_cfg.enable_origin_shift = false;
    let resolved = resolve_afars_from_vault_ctlc_zero_wav(
        &model,
        &capsules,
        Some(&overrides),
        &meta,
        &[],
        &resolve_cfg,
    )
    .map_err(map_train_err)?;

    let mut arena0_updated = *view.arena0;
    arena0_updated.control_bus = *resolved.wire;
    if resolved.wire.is_active() {
        let f = arena0_updated.meta_and_pooled_pq.sona_meta_flags.get()
            | dnam_vm::bin::SONA_META_GRA_CONTROL_BUS;
        arena0_updated.meta_and_pooled_pq.sona_meta_flags =
            zerocopy::byteorder::little_endian::U32::new(f);
        let cf = arena0_updated.meta_and_pooled_pq.cell_desc.cell_flags.get()
            | dnam_vm::bin::SONA_META_GRA_CONTROL_BUS;
        arena0_updated.meta_and_pooled_pq.cell_desc.cell_flags =
            zerocopy::byteorder::little_endian::U32::new(cf);
    }
    let updated_dbin = reencode_dnam_bin_with_updated_arenas(
        &view,
        &arena0_updated,
        view.arena1,
        view.arena2,
        view.arena3,
    )?;
    Ok((updated_dbin, resolved))
}

const _: () = assert!(
    STAT_SONA_V5_BLOCK_DIMS[0]
        + STAT_SONA_V5_BLOCK_DIMS[1]
        + STAT_SONA_V5_BLOCK_DIMS[2]
        + STAT_SONA_V5_BLOCK_DIMS[3]
        == 226
);

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_train::{
        AfarsCtlcBuildInput, CTLC_FLAG_ENABLED, SonaV5ModelF64, compute_board_digest,
        encode_v5_model_to_dnam_bin,
    };
    use dnam_vm::bin::{AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, StripLParam};
    use std::time::Instant;

    fn make_synthetic_stat(
        dim: usize,
        block_dims: Vec<usize>,
        rhs_scale: f64,
    ) -> BlockTriangularStatPayload {
        let packed = uplo_u_packed_len(dim);
        let mut gram = vec![0.0_f64; packed];
        let mut rhs_l = vec![0.0_f64; dim];
        let mut rhs_r = vec![0.0_f64; dim];
        for j in 0..dim {
            gram[uplo_u_index(j, j)] = 2.0 + 0.01 * (j as f64);
            if j > 0 {
                gram[uplo_u_index(j - 1, j)] = 0.05;
            }
            rhs_l[j] = rhs_scale * ((j as f64 + 1.0) * 0.002);
            rhs_r[j] = -rhs_scale * ((j as f64 + 1.0) * 0.0015);
        }
        BlockTriangularStatPayload {
            dim,
            block_dims,
            gram_l: gram.clone(),
            gram_r: gram,
            rhs_l,
            rhs_r,
            input_digest_v3: [0_u8; 32],
            mono_shared_gram: true,
        }
    }

    #[test]
    fn test_stat_pack_unpack_and_zero_wav_resolve_preserves_nonlinear_strips() {
        let model = SonaV5ModelF64::new(48_000.0);
        let dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
        let orig_view = DnamBinView::parse(&dbin).unwrap();

        let stat_a = make_synthetic_stat(226, vec![30, 28, 56, 112], 1.0);
        let stat_b = make_synthetic_stat(226, vec![30, 28, 56, 112], 0.5);
        let bytes_a = pack_block_triangular_stat_uplo_u(&stat_a).unwrap();
        let bytes_b = pack_block_triangular_stat_uplo_u(&stat_b).unwrap();
        assert_eq!(bytes_a.len(), PROJ_STAT_BYTES_ULTRA);

        let (tier, unpacked) = unpack_block_triangular_stat_uplo_u(&bytes_a).unwrap();
        assert_eq!(tier, Tier::Ultra);
        assert_eq!(unpacked.dim, 226);
        assert_eq!(unpacked.rhs_l, stat_a.rhs_l);
        assert_eq!(unpacked.rhs_r, stat_a.rhs_r);

        let t0 = Instant::now();
        let updated = resolve_proj_stat_zero_wav(&bytes_a, &dbin, 1.0e-6).unwrap();
        let _elapsed = t0.elapsed();
        let upd_view = DnamBinView::parse(&updated).unwrap();
        assert_eq!(
            upd_view.arena0.strip_0.stages_l,
            orig_view.arena0.strip_0.stages_l
        );
        assert_eq!(
            upd_view.arena0.strip_0.stages_s,
            orig_view.arena0.strip_0.stages_s
        );
        assert_eq!(upd_view.arena0.control_bus, orig_view.arena0.control_bus);

        let (merged_bytes, updated_stems) = resolve_proj_stat_stems_zero_wav(
            &[(&bytes_a, 1.0, true), (&bytes_b, 0.5, false)],
            &dbin,
            1.0e-6,
        )
        .unwrap();
        assert_eq!(merged_bytes.len(), PROJ_STAT_BYTES_ULTRA);
        assert_eq!(updated_stems, updated);
    }

    #[test]
    fn test_ctlc_zero_wav_stem_toggle_preserves_reference_pivot_bit_exact() {
        let mut model = SonaV5ModelF64::new(48_000.0);
        model.controls = vec![
            dnam_vm::control::ControlClampDescriptor::range(0.0, 10.0, 5.0, 3, [0.0, -1.0, 1.0])
                .to_wire(),
        ];
        let dbin = encode_v5_model_to_dnam_bin(&model, Tier::Ultra).unwrap();
        let orig_view = DnamBinView::parse(&dbin).unwrap();
        let digest = compute_board_digest(&model, Tier::Ultra);
        let tids = [
            AfarsTargetId::encode(AfarsTargetKind::StripL {
                strip: 0,
                stage: 4,
                lane: 0,
                param: StripLParam::Log2Fc,
            })
            .unwrap(),
            AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap(),
        ];
        let mut u1 = [0.0_f32; 16];
        u1[0] = 1.0;
        let mut u2 = [0.0_f32; 16];
        u2[0] = -1.0;
        let row1 = [1.0_f32, 0.5];
        let row2 = [0.8_f32, 0.6];
        let g1 = AfarsCtlcCapsuleWire::from_components(&AfarsCtlcBuildInput {
            stem_index: 1,
            flags: CTLC_FLAG_ENABLED,
            num_controls: 1,
            active_tier: Tier::Ultra.index() as u8,
            switch_opts: [0; 16],
            u_norm: u1,
            stem_weight: 1.0,
            uatt_loss: 0.05,
            board_digest: digest,
            target_ids: &tids,
            theta_hat_delta: &[0.4, -0.25],
            z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; 8],
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; 8],
            hess_diag: &[4.0, 4.0],
            pullback_b_rows: &[&row1],
        })
        .unwrap();
        let g2 = AfarsCtlcCapsuleWire::from_components(&AfarsCtlcBuildInput {
            stem_index: 2,
            flags: CTLC_FLAG_ENABLED,
            num_controls: 1,
            active_tier: Tier::Ultra.index() as u8,
            switch_opts: [0; 16],
            u_norm: u2,
            stem_weight: 1.0,
            uatt_loss: 0.04,
            board_digest: digest,
            target_ids: &tids,
            theta_hat_delta: &[-0.35, 0.2],
            z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; 8],
            z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; 8],
            hess_diag: &[4.0, 4.0],
            pullback_b_rows: &[&row2],
        })
        .unwrap();

        let (updated_all, res_all) = resolve_proj_ctlc_zero_wav(
            &[(g1.as_bytes(), true, 1.0), (g2.as_bytes(), true, 1.0)],
            &dbin,
            &AfarsAssemblyConfig::default(),
        )
        .unwrap();
        assert_eq!(res_all.num_active_settings, 2);
        assert!(res_all.bibo_report.vm_report.is_bibo_safe);

        let (updated_toggled, res_toggled) = resolve_proj_ctlc_zero_wav(
            &[(g1.as_bytes(), true, 1.0), (g2.as_bytes(), false, 1.0)],
            &dbin,
            &AfarsAssemblyConfig::default(),
        )
        .unwrap();
        assert_eq!(res_toggled.num_active_settings, 1);
        assert_ne!(updated_all, updated_toggled);

        let view_toggled = DnamBinView::parse(&updated_toggled).unwrap();
        // 0-ULP bit-exact invariance on every non-ControlBus field across Arena 0..3.
        assert_eq!(view_toggled.arena0.strip_0, orig_view.arena0.strip_0);
        assert_eq!(
            view_toggled.arena0.reflections_lite,
            orig_view.arena0.reflections_lite
        );
        assert_eq!(
            view_toggled.arena0.transport_lite,
            orig_view.arena0.transport_lite
        );
        assert_eq!(view_toggled.arena1, orig_view.arena1);
        assert_eq!(view_toggled.arena2, orig_view.arena2);
        assert_eq!(view_toggled.arena3, orig_view.arena3);

        // Multi-record packed `W_s = 5` `"CTLC"` sweep chunk (`5 x 7,104 = 35,520 B`) roundtrip &
        // `0-ULP` reversible Studio stem toggle.
        let mut packed_sweep = Vec::with_capacity(5 * dnam_train::CTLC_WIRE_BYTES);
        for &u_val in &[-1.0_f32, -0.5, 0.0, 0.5, 1.0] {
            let mut u_arr = [0.0_f32; 16];
            u_arr[0] = u_val;
            let rec = AfarsCtlcCapsuleWire::from_components(&AfarsCtlcBuildInput {
                stem_index: 3,
                flags: CTLC_FLAG_ENABLED | dnam_train::CTLC_FLAG_MODE_A_SWEEP,
                num_controls: 1,
                active_tier: Tier::Ultra.index() as u8,
                switch_opts: [0; 16],
                u_norm: u_arr,
                stem_weight: 1.0,
                uatt_loss: 0.02,
                board_digest: digest,
                target_ids: &tids,
                theta_hat_delta: &[0.35 * f64::from(u_val), -0.2 * f64::from(u_val)],
                z_head_hat_per_strip: [[0.0; AFARS_Z_HEAD_DIM]; 8],
                z_head_prec: [[1.0; AFARS_Z_HEAD_DIM]; 8],
                hess_diag: &[4.0, 4.0],
                pullback_b_rows: &[&row1],
            })
            .unwrap();
            packed_sweep.extend_from_slice(rec.as_bytes());
        }
        assert_eq!(packed_sweep.len(), 5 * dnam_train::CTLC_WIRE_BYTES);
        let parsed_slice = verify_proj_ctlc_slice(&packed_sweep).unwrap();
        assert_eq!(parsed_slice.len(), 5);

        let (dbin_on_1, res_on_1) = resolve_proj_ctlc_zero_wav(
            &[(packed_sweep.as_slice(), true, 1.0)],
            &dbin,
            &AfarsAssemblyConfig::default(),
        )
        .unwrap();
        assert_eq!(res_on_1.num_active_settings, 5);
        let (dbin_off, res_off) = resolve_proj_ctlc_zero_wav(
            &[(packed_sweep.as_slice(), false, 1.0)],
            &dbin_on_1,
            &AfarsAssemblyConfig::default(),
        )
        .unwrap();
        assert_eq!(res_off.num_active_settings, 0);
        let (dbin_on_2, _) = resolve_proj_ctlc_zero_wav(
            &[(packed_sweep.as_slice(), true, 1.0)],
            &dbin_off,
            &AfarsAssemblyConfig::default(),
        )
        .unwrap();
        assert_eq!(
            dbin_on_1, dbin_on_2,
            "Path-1 zero-WAV packed CTLC disable -> re-enable must be 0-ULP reversible"
        );
    }
}
