//! Independent per-setting `P = 0` `AFARS` homotopy shard solver and `< 2 ms` closed-form
//! pullback-metric `"GRAS"` capsule assembly for the WebAssembly Worker Pool (`ADR-0030`,
//! `REQ-4.3`, `ref[container.proj.stat-uplo-u]`).

#![forbid(unsafe_code)]

use dnam_capture::solver::{
    AfarsAssemblyConfig, AfarsControlMeta, AfarsControlStem, AfarsGrasCapsuleWire,
    AfarsHomotopyConfig, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin,
    resolve_afars_from_vault_gras_zero_wav,
};
use dnam_train::{
    GRAS_MAX_CONTROLS, GRAS_WIRE_BYTES, compute_board_digest, solve_single_setting_with_carry,
};
use dnam_vm::Tier;
use dnam_vm::bin::{
    AFARS_MAX_TARGETS, AFARS_Z_HEAD_DIM, AfarsTargetId, AfarsTargetKind, DnamBinView, StripLParam,
    StripSParam,
};
use zerocopy::IntoBytes;

use crate::error::validation_err;

use super::{BOOSTER_SHARD_CHUNK_FRAMES, tier_from_u8_checked};

/// Bit 0 of `shard_flags`: setting is the declared `StarCenter` reference pivot.
pub const AFARS_SHARD_FLAG_STAR_CENTER: u32 = 1 << 0;
/// Bit 1 of `shard_flags`: setting originated from a synchronous `MODE_A_SWEEP` trajectory.
pub const AFARS_SHARD_FLAG_SWEEP: u32 = 1 << 1;
/// Bit 2 of `shard_flags`: discrete switch option differs from declared default.
pub const AFARS_SHARD_FLAG_SWITCH_FLIP: u32 = 1 << 2;

/// Configuration for one independent per-setting `P = 0` `AFARS` homotopy shard.
#[derive(Clone, Copy, Debug)]
pub struct AfarsSettingShardInput<'a> {
    /// Frozen SIMO Circuit-Union board `Theta_board` encoded as `.dnam-bin`.
    pub dbin_bytes: &'a [u8],
    /// Active target tier (`0=Lite..3=Ultra`).
    pub tier: u8,
    /// Stereo output flag.
    pub is_stereo: bool,
    /// Host `1x` sample rate in Hz (`44_100..=384_000`).
    pub sample_rate_hz: u32,
    /// Deterministic stem index matching `.dnam-proj` `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// Bitflags (`AFARS_SHARD_FLAG_*`).
    pub shard_flags: u32,
    /// Active control count (`0..=16`).
    pub num_controls: u8,
    /// Maximum `P = 0` quasi-Newton iterations for this setting (`1..=24`).
    pub max_iters: u8,
    /// Normalized continuous knob coordinates in `[-1, +1]` (`<= 16`).
    pub u_norm: &'a [f32],
    /// Discrete switch option indices (`<= 16`).
    pub switch_opts: &'a [u8],
    /// Optional explicit tier-sorted `AfarsTargetId` codes (empty => canonical defaults).
    pub target_ids: &'a [u16],
    /// Dry Left excitation (`1x` host rate, `>= 128` frames).
    pub dry_l: &'a [f32],
    /// Dry Right excitation (`1x` host rate, `>= 128` frames).
    pub dry_r: &'a [f32],
    /// Wet target Left response (`1x` host rate, `>= 128` frames).
    pub wet_l: &'a [f32],
    /// Wet target Right response (`1x` host rate, `>= 128` frames).
    pub wet_r: &'a [f32],
}

fn resolve_afars_target_registry(
    tier: Tier,
    raw_target_ids: &[u16],
) -> Result<(Vec<AfarsTargetId>, Vec<AfarsTargetKind>), String> {
    let mut entries: Vec<(u8, u16, AfarsTargetId, AfarsTargetKind)> = Vec::new();
    if raw_target_ids.is_empty() {
        let mut defaults = vec![
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 0,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripL {
                strip: 0,
                stage: 0,
                lane: 1,
                param: StripLParam::Log2Fc,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 0,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripS {
                strip: 0,
                cell: 0,
                lane: 1,
                param: StripSParam::Log2Drive,
            },
            AfarsTargetKind::StripLog2Gain { strip: 0 },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 1 },
        ];
        if tier >= Tier::Full {
            defaults.push(AfarsTargetKind::StripLog2Gain { strip: 1 });
        }
        for kind in defaults {
            if let Some(tid) = AfarsTargetId::encode(kind) {
                entries.push((tid.owner_tier(), tid.0, tid, kind));
            }
        }
    } else {
        if raw_target_ids.len() > AFARS_MAX_TARGETS {
            return Err(validation_err(format!(
                "AFARS target_ids length {} exceeds AFARS_MAX_TARGETS ({AFARS_MAX_TARGETS})",
                raw_target_ids.len()
            )));
        }
        for &raw in raw_target_ids {
            let tid = AfarsTargetId(raw);
            let kind = tid.decode().ok_or_else(|| {
                validation_err(format!("Invalid AfarsTargetId raw code: 0x{raw:04X}"))
            })?;
            entries.push((tid.owner_tier(), tid.0, tid, kind));
        }
    }
    entries.sort_by_key(|&(owner_tier, raw, _, _)| (owner_tier, raw));
    entries.dedup_by_key(|item| item.1);
    let ids = entries.iter().map(|e| e.2).collect();
    let kinds = entries.iter().map(|e| e.3).collect();
    Ok((ids, kinds))
}

/// Solves one independent per-setting `P = 0` `AFARS` homotopy shard on the frozen SIMO
/// Circuit-Union board `Theta_board` (`dbin_bytes`) and returns a validated `7,104 B`
/// (`111 x 64 B`) [`AfarsGrasCapsuleWire`] byte vector (`0-ULP` deterministic).
pub fn eval_afars_setting_shard_core(inp: &AfarsSettingShardInput<'_>) -> Result<Vec<u8>, String> {
    let tier_enum = tier_from_u8_checked(inp.tier)?;
    let n = inp
        .dry_l
        .len()
        .min(inp.dry_r.len())
        .min(inp.wet_l.len())
        .min(inp.wet_r.len())
        .min(BOOSTER_SHARD_CHUNK_FRAMES);
    if n < 128 {
        return Err(validation_err(format!(
            "eval_afars_setting_shard requires >= 128 audio frames, got {n}"
        )));
    }
    let _view = DnamBinView::parse(inp.dbin_bytes)
        .map_err(|e| validation_err(format!("failed to parse v5 .dnam-bin: {e:?}")))?;
    let board_model = decode_dnam_bin_to_v5_model(inp.dbin_bytes)
        .map_err(|e| validation_err(format!("failed to decode v5 .dnam-bin: {e}")))?;
    let board_digest = compute_board_digest(&board_model, tier_enum);
    let (target_ids, target_kinds) = resolve_afars_target_registry(tier_enum, inp.target_ids)?;

    let dry_l_f64: Vec<f64> = inp.dry_l[..n].iter().map(|&v| f64::from(v)).collect();
    let dry_r_f64: Vec<f64> = if inp.is_stereo {
        inp.dry_r[..n].iter().map(|&v| f64::from(v)).collect()
    } else {
        dry_l_f64.clone()
    };
    let wet_l_f64: Vec<f64> = inp.wet_l[..n].iter().map(|&v| f64::from(v)).collect();
    let wet_r_f64: Vec<f64> = if inp.is_stereo {
        inp.wet_r[..n].iter().map(|&v| f64::from(v)).collect()
    } else {
        wet_l_f64.clone()
    };

    let mut u_norm = [0.0_f32; GRAS_MAX_CONTROLS];
    for (i, &val) in inp.u_norm.iter().take(GRAS_MAX_CONTROLS).enumerate() {
        u_norm[i] = if val.is_finite() {
            val.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    let mut switch_opts = [0_u8; GRAS_MAX_CONTROLS];
    for (i, &opt) in inp.switch_opts.iter().take(GRAS_MAX_CONTROLS).enumerate() {
        switch_opts[i] = opt.min(15);
    }

    let is_star_center = (inp.shard_flags & AFARS_SHARD_FLAG_STAR_CENTER) != 0;
    let is_sweep = (inp.shard_flags & AFARS_SHARD_FLAG_SWEEP) != 0;
    let is_switch_flip = (inp.shard_flags & AFARS_SHARD_FLAG_SWITCH_FLIP) != 0;

    let stem = AfarsControlStem {
        stem_index: inp.stem_index,
        is_reference_pivot: is_star_center,
        is_sweep,
        enabled: true,
        stem_weight: 1.0,
        switch_opts,
        u_norm,
        dry_l: &dry_l_f64,
        dry_r: &dry_r_f64,
        target_l: &wet_l_f64,
        target_r: &wet_r_f64,
        sweep_windows: &[],
        freeze_hold_window: None,
    };

    let mut cfg = AfarsHomotopyConfig {
        tier: tier_enum,
        sample_rate_hz: f64::from(inp.sample_rate_hz.max(44_100)),
        oversample_factor: 1,
        warmup_frames: 64.min(n.saturating_sub(64)),
        is_stereo: inp.is_stereo,
        max_iters_per_setting: usize::from(inp.max_iters.clamp(1, 24)),
        max_eval_frames: n,
        ..AfarsHomotopyConfig::default()
    };
    cfg.uatt_weights.w_mse = 0.0;

    let zero_theta = vec![0.0_f64; target_ids.len()];
    let zero_z = [0.0_f64; AFARS_Z_HEAD_DIM];
    let (solved, _) = solve_single_setting_with_carry(
        &board_model,
        &stem,
        &target_ids,
        &target_kinds,
        &zero_theta,
        &zero_z,
        None,
        is_switch_flip,
        &cfg,
    )
    .map_err(|e| validation_err(format!("AFARS per-setting homotopy failed: {e}")))?;

    let eff_controls = if inp.num_controls > 0 {
        usize::from(inp.num_controls.min(GRAS_MAX_CONTROLS as u8))
    } else {
        inp.u_norm
            .len()
            .max(inp.switch_opts.len())
            .min(GRAS_MAX_CONTROLS)
    };
    let capsule = solved
        .to_gras_capsule(eff_controls, tier_enum, board_digest)
        .map_err(|e| validation_err(format!("GRAS capsule encode failed: {e}")))?;
    Ok(capsule.as_bytes().to_vec())
}

/// Assembles a validated, `< 1.5 µs` Bernstein-BIBO-certified `ControlBusAfarsV5Wire` directly
/// from canonically ordered packed `W_s x 7,104 B` `"GRAS"` pullback sufficiency capsules
/// (`byte_len >= 7,104 && byte_len % 7,104 == 0`), returning deterministic `.dnam-bin` bytes.
pub fn assemble_afars_from_gras_core(
    dbin_bytes: &[u8],
    tier: u8,
    num_controls: u8,
    switch_ctrl_mask: u16,
    gras_concat_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let tier_enum = tier_from_u8_checked(tier)?;
    if gras_concat_bytes.len() < GRAS_WIRE_BYTES
        || !gras_concat_bytes.len().is_multiple_of(GRAS_WIRE_BYTES)
    {
        return Err(validation_err(format!(
            "packed GRAS bytes must be a non-empty multiple of {GRAS_WIRE_BYTES} B, got {} B",
            gras_concat_bytes.len()
        )));
    }
    let view = DnamBinView::parse(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to parse v5 .dnam-bin: {e:?}")))?;
    let max_tier = view.retained_tier;
    let board_model = decode_dnam_bin_to_v5_model(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to decode v5 .dnam-bin: {e}")))?;

    let mut capsules: Vec<&AfarsGrasCapsuleWire> =
        Vec::with_capacity(gras_concat_bytes.len() / GRAS_WIRE_BYTES);
    for chunk in gras_concat_bytes.chunks_exact(GRAS_WIRE_BYTES) {
        let cap = AfarsGrasCapsuleWire::parse_and_validate(chunk)
            .map_err(|e| validation_err(format!("invalid GRAS capsule: {e}")))?;
        capsules.push(cap);
    }

    let meta = if !view.control_descriptors.is_empty() {
        AfarsControlMeta::from_descriptors(view.control_descriptors)
    } else {
        let inferred_p = capsules
            .first()
            .map_or(0, |c| usize::from(c.num_controls))
            .max(usize::from(num_controls))
            .min(GRAS_MAX_CONTROLS);
        AfarsControlMeta {
            num_controls: inferred_p,
            switch_ctrl_mask,
            ..AfarsControlMeta::default()
        }
    };

    let assembly = resolve_afars_from_vault_gras_zero_wav(
        &board_model,
        &capsules,
        None,
        &meta,
        &[],
        &AfarsAssemblyConfig {
            tier: tier_enum,
            verify_board_digest: true,
            enable_cliques: true,
            enable_origin_shift: true,
        },
    )
    .map_err(|e| validation_err(format!("AFARS GRAS assembly failed: {e}")))?;

    encode_v5_model_to_dnam_bin(&assembly.model, max_tier)
        .map_err(|e| validation_err(format!("failed to encode AFARS v5 .dnam-bin: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_engine::provenance::sha256_digest;
    use dnam_vm::bin::{DnamBinBuildInput, encode_dnam_bin};
    use zerocopy::byteorder::little_endian::{F32, U16};

    fn make_test_v5_dbin() -> Vec<u8> {
        let mut a0 = DnamBinBuildInput::default_arena0_lite();
        a0.meta_and_pooled_pq.g_di_lr = [F32::new(0.25), F32::new(0.25)];
        a0.strip_0.w_in_mid_fp16[0] = U16::new(dnam_vm::math::f32_to_fp16(0.8));
        a0.strip_0.w_ro_lr_f32[0][16] = F32::new(0.6);
        a0.strip_0.w_ro_lr_f32[1][16] = F32::new(0.6);
        encode_dnam_bin(&DnamBinBuildInput {
            reference_sample_rate_hz: 48_000,
            header_flags: 0,
            ext_ring_pow2_frames: 0,
            ext_ring_lines: 0,
            ext_ring_format: 0,
            declared_max_delay_48k: 128,
            dc_blocker_pole_5hz: 0.999_345_7,
            tail_time_ms: 100.0,
            switch_xfade_samples: 0,
            content_hash_prefix: [0; 8],
            controls: &[],
            tsyn: &[],
            arena0: &a0,
            arena1: None,
            arena2: None,
            arena3: None,
        })
        .expect("encode test v5 .dnam-bin")
    }

    #[test]
    fn test_afars_per_setting_homotopy_shards_zero_ulp_assembly_and_validation() {
        let dbin = make_test_v5_dbin();
        let n = 256_usize;
        let stems: Vec<(Vec<f32>, Vec<f32>)> = (0..4)
            .map(|s| {
                let freq = 0.04 + 0.015 * (s as f32);
                let dry: Vec<f32> = (0..n).map(|i| 0.3 * ((i as f32) * freq).sin()).collect();
                let gain = 0.65 + 0.1 * (s as f32);
                let wet: Vec<f32> = dry.iter().map(|&x| gain * x).collect();
                (dry, wet)
            })
            .collect();

        let u_vals = [0.0_f32, -1.0, 0.5, 1.0];
        let mut seq_gras = Vec::with_capacity(stems.len() * GRAS_WIRE_BYTES);
        for (idx, (dry, wet)) in stems.iter().enumerate() {
            let flags = if idx == 0 {
                AFARS_SHARD_FLAG_STAR_CENTER
            } else {
                0
            };
            let cap = eval_afars_setting_shard_core(&AfarsSettingShardInput {
                dbin_bytes: &dbin,
                tier: 0,
                is_stereo: true,
                sample_rate_hz: 48_000,
                stem_index: idx as u16,
                shard_flags: flags,
                num_controls: 1,
                max_iters: 2,
                u_norm: &[u_vals[idx]],
                switch_opts: &[],
                target_ids: &[],
                dry_l: dry,
                dry_r: dry,
                wet_l: wet,
                wet_r: wet,
            })
            .expect("afars shard");
            assert_eq!(cap.len(), GRAS_WIRE_BYTES);
            let parsed = AfarsGrasCapsuleWire::parse_and_validate(&cap).expect("valid GRAS");
            assert!(parsed.uatt_loss.get().is_finite());
            seq_gras.extend_from_slice(&cap);
        }
        assert!(
            seq_gras.len() >= GRAS_WIRE_BYTES && seq_gras.len().is_multiple_of(GRAS_WIRE_BYTES)
        );

        let rev_order = [3_usize, 1, 2, 0];
        let mut rev_slots: Vec<Option<Vec<u8>>> = vec![None; stems.len()];
        for &idx in &rev_order {
            let (dry, wet) = &stems[idx];
            let flags = if idx == 0 {
                AFARS_SHARD_FLAG_STAR_CENTER
            } else {
                0
            };
            rev_slots[idx] = Some(
                eval_afars_setting_shard_core(&AfarsSettingShardInput {
                    dbin_bytes: &dbin,
                    tier: 0,
                    is_stereo: true,
                    sample_rate_hz: 48_000,
                    stem_index: idx as u16,
                    shard_flags: flags,
                    num_controls: 1,
                    max_iters: 2,
                    u_norm: &[u_vals[idx]],
                    switch_opts: &[],
                    target_ids: &[],
                    dry_l: dry,
                    dry_r: dry,
                    wet_l: wet,
                    wet_r: wet,
                })
                .expect("rev afars shard"),
            );
        }
        let mut sharded_gras = Vec::with_capacity(stems.len() * GRAS_WIRE_BYTES);
        for slot in rev_slots {
            sharded_gras.extend_from_slice(&slot.unwrap());
        }
        assert_eq!(seq_gras, sharded_gras);

        let afars_seq =
            assemble_afars_from_gras_core(&dbin, 0, 1, 0, &seq_gras).expect("assemble AFARS seq");
        let afars_sharded = assemble_afars_from_gras_core(&dbin, 0, 1, 0, &sharded_gras)
            .expect("assemble AFARS sharded");
        assert_eq!(sha256_digest(&afars_seq), sha256_digest(&afars_sharded));
        assert_eq!(afars_seq, afars_sharded);

        // Reject invalid GRAS byte lengths (0 or non-multiple of 7,104 B)
        assert!(assemble_afars_from_gras_core(&dbin, 0, 1, 0, &[]).is_err());
        assert!(assemble_afars_from_gras_core(&dbin, 0, 1, 0, &[0_u8; 64]).is_err());
    }
}
