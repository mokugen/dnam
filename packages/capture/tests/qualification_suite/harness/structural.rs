#![forbid(unsafe_code)]
//! Per-container `< 20 ms` SONA v5.0 structural assertions:
//! 1. `REQ-5.5` `< 0.06 dB` (`40 Hz..20 kHz` `1e-6` linear small-signal broadband probe)
//!    single-weight `Live 2x <-> Master 4x` active-strip passband parity,
//! 2. `REQ-5.3` `< 0.2 ms` `STAT` & (`P > 0`) `< 10 ms` `GRAS` zero-WAV `.dnam-proj` v5.0
//!    vault stem-toggle re-solve (`0-ULP` lower-tier nonlinear strip preservation),
//! 3. Suite-agile PQC `DAU2` & `.dnam-proj` `AUTH` (`MLDSA87-ECDSA-P384-SHA384`) signature
//!    verification + `REQ-5.6` `Ultra -> Lite` tier slimming,
//! 4. 3-Phase `81`-row `GRA` BIBO convex-hull & extreme-corner stability (`P > 0`),
//! 5. `4CM` / `WDW` outer `HostShellPatchbay` `DirectDry` PDC-aligned center tap &
//!    `S_{ret->send} == 0` isolation (`n_out >= 2`, including `Chain-12`).

use std::sync::LazyLock;
use std::time::Instant;

#[path = "structural/bibo_and_clamps.rs"]
mod bibo_and_clamps;

use bibo_and_clamps::check_gra_bibo_81_and_corners;
use dnam_capture::proj::{
    DnamProjView, PROJ_FLAG_HAS_AUTH, PROJ_VERSION_MAJOR, ProjChunkKind,
    attach_proj_auth_signature, export_runtime_dnam, export_runtime_dnam_bin,
    export_runtime_dnam_with_crypto, resolve_proj_gras_zero_wav, resolve_proj_stat_stems_zero_wav,
    resolve_proj_stat_zero_wav, unpack_block_triangular_stat_uplo_u, verify_proj_gras_slice,
    verify_proj_stat_uplo_u,
};
use dnam_capture::solver::{
    REQ_5_5_LIVE_MASTER_PARITY_MAX_DB, measure_live_master_passband_parity_db,
};
use dnam_engine::container::{
    DnamContainerView, V4ContainerBuildSpec, build_v4_dnam_container_with_dbin,
    strip_container_to_tier,
};
use dnam_engine::engine::WdwDryTapMode;
use dnam_engine::provenance::{
    COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, Dau2Envelope, DefaultCryptoProvider,
    RustCryptoProvider, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384, VerificationStatus,
    build_creator_manifest_v2, build_plaintext_shared_v1_with_dbin, compute_plaintext_prefixes_v1,
    sha256_digest,
};
use dnam_engine::{DnamEngine, Tier};
use dnam_train::{AfarsAssemblyConfig, SonaV5ModelF64, apply_block_triangular_stat_to_model};
use dnam_vm::SonaVm;
use dnam_vm::bin::{ARENA_TIER_BYTES, DnamBinView, strip_dnam_bin_to_tier};
use dnam_vm::math::DefaultMathBackend;

use super::eval::ALL_TIERS;

const PQC_CREATOR_SEED: [u8; 32] = [0x5A; 32];

static PQC_CREATOR_PUBKEY: LazyLock<Vec<u8>> = LazyLock::new(|| {
    RustCryptoProvider::composite_pubkey_from_seed(&PQC_CREATOR_SEED)
        .expect("deterministic composite ML-DSA-87 + ECDSA-P384 pubkey")
});

const STAT_MAX_RESOLVE_MS: f64 = if cfg!(debug_assertions) { 10.0 } else { 0.20 };
const GRAS_MAX_RESOLVE_MS: f64 = if cfg!(debug_assertions) { 100.0 } else { 10.0 };

/// Summary of per-container SONA v5.0 structural invariant checks.
#[derive(Clone, Debug)]
pub(crate) struct ContainerStructuralReport {
    /// Measured `40 Hz..20 kHz` small-signal `Live 2x <-> Master 4x` passband parity `[Lite..Ultra]` in dB.
    pub live_master_parity_db: [f64; 4],
    /// True iff all tiers clear `REQ-5.5` `< 0.06 dB` active-strip passband parity.
    pub req_5_5_passband_parity_ok: bool,
    /// Measured zero-WAV `STAT` stem-toggle re-solve latency in milliseconds.
    pub stat_resolve_ms: f64,
    /// Measured zero-WAV `GRAS` stem-toggle re-solve latency in milliseconds (`Some` when `P > 0`).
    pub gras_resolve_ms: Option<f64>,
    /// True iff zero-WAV `STAT` (and `GRAS` when `P > 0`) re-solves pass latency & `0-ULP` strip locks.
    pub zero_wav_vault_ok: bool,
    /// True iff suite-agile PQC `.dnam-proj` `AUTH` and `.dnam` `DAU2` (+ `Lite` slimming) verify.
    pub pqc_auth_and_dau2_ok: bool,
    /// True iff `81`-row `GRA` BIBO convex-hull and extreme-corner zero-DC audits pass.
    pub gra_bibo_81_ok: bool,
    /// `Some(true)` when stereo `WDW` `s_cab + wet_delta` `0-ULP` partition & `4CM` isolation pass.
    pub wdw_4cm_partition_ok: Option<bool>,
    /// True iff all structural invariants pass (including strict `< 0.06 dB` `REQ-5.5` parity).
    pub passes: bool,
    /// True iff all non-passband container/vault/PQC/BIBO/WDW invariants pass.
    pub core_container_invariants_ok: bool,
    /// Diagnostic messages for any failed structural assertion.
    pub failure_reasons: Vec<String>,
}

fn build_small_signal_1e6_probe(num_frames: usize, dual_in: bool) -> Vec<[f32; 2]> {
    let mut prng = 0x55AA_1234_9E37_79B9_u64;
    let mut next_val = || -> f32 {
        prng = prng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((((prng >> 33) as f64) / ((1_u64 << 31) as f64) - 1.0) * 1.0e-6) as f32
    };
    (0..num_frames)
        .map(|_| {
            let l = next_val();
            let r = if dual_in { next_val() } else { l };
            [l, r]
        })
        .collect()
}

fn check_stat_and_gras_zero_wav(
    proj_view: &DnamProjView<'_>,
    dbin_bytes: &[u8],
    num_controls: usize,
    failures: &mut Vec<String>,
) -> (f64, Option<f64>, bool) {
    let mut ok = true;
    let orig_view = match DnamBinView::parse(dbin_bytes) {
        Ok(v) => v,
        Err(e) => {
            failures.push(format!("structural: DnamBinView parse failed: {e:?}"));
            return (f64::INFINITY, None, false);
        }
    };
    let Some(stat_bytes) = proj_view.chunk_slice(ProjChunkKind::Stat, 0) else {
        failures.push("structural: missing STAT chunk in .dnam-proj".to_string());
        return (f64::INFINITY, None, false);
    };
    if let Err(e) = verify_proj_stat_uplo_u(stat_bytes) {
        failures.push(format!("structural: STAT uplo='U' invalid: {e:?}"));
        return (f64::INFINITY, None, false);
    }

    let Ok((stat_tier, stat_payload)) = unpack_block_triangular_stat_uplo_u(stat_bytes) else {
        failures.push("structural: STAT uplo='U' unpack failed".to_string());
        return (f64::INFINITY, None, false);
    };
    let mut scratch_model = SonaV5ModelF64::new(48_000.0);
    // Warm caches once, then measure pure zero-WAV Block-Triangular STAT readout solve (best of 3).
    let _ =
        apply_block_triangular_stat_to_model(&mut scratch_model, &stat_payload, stat_tier, 1.0e-6);
    let mut stat_ms = f64::INFINITY;
    let mut stat_err = None;
    for _ in 0..3 {
        let t0 = Instant::now();
        match apply_block_triangular_stat_to_model(
            &mut scratch_model,
            &stat_payload,
            stat_tier,
            1.0e-6,
        ) {
            Ok(_) => {
                stat_ms = stat_ms.min(t0.elapsed().as_secs_f64() * 1_000.0);
            }
            Err(e) => {
                stat_err = Some(format!("{e}"));
                break;
            }
        }
    }
    if let Some(e) = stat_err {
        ok = false;
        failures.push(format!(
            "structural REQ-5.3: zero-WAV Block-Triangular STAT solve failed: {e}"
        ));
    } else if stat_ms >= STAT_MAX_RESOLVE_MS {
        ok = false;
        failures.push(format!(
            "structural REQ-5.3: zero-WAV STAT re-solve took {stat_ms:.3} ms >= {STAT_MAX_RESOLVE_MS:.2} ms"
        ));
    }

    let stat_res = resolve_proj_stat_zero_wav(stat_bytes, dbin_bytes, 1.0e-6);
    match stat_res {
        Ok(updated_dbin) => {
            match resolve_proj_stat_stems_zero_wav(
                &[(stat_bytes, 1.0, true), (stat_bytes, 0.5, false)],
                dbin_bytes,
                1.0e-6,
            ) {
                Ok((_, stem_toggled_dbin)) if stem_toggled_dbin == updated_dbin => {}
                Ok(_) => {
                    ok = false;
                    failures.push(
                        "structural REQ-5.3: muted second STAT stem altered ReferencePivot readout"
                            .to_string(),
                    );
                }
                Err(e) => {
                    ok = false;
                    failures.push(format!(
                        "structural REQ-5.3: STAT stem-toggle re-solve failed: {e:?}"
                    ));
                }
            }
            if let Ok(upd_view) = DnamBinView::parse(&updated_dbin) {
                let strips_locked = upd_view.arena0.strip_0.stages_l
                    == orig_view.arena0.strip_0.stages_l
                    && upd_view.arena0.strip_0.stages_m == orig_view.arena0.strip_0.stages_m
                    && upd_view.arena0.strip_0.stages_d == orig_view.arena0.strip_0.stages_d
                    && upd_view.arena0.strip_0.stages_s == orig_view.arena0.strip_0.stages_s
                    && upd_view.arena0.control_bus == orig_view.arena0.control_bus;
                if !strips_locked {
                    ok = false;
                    failures.push(
                        "structural REQ-5.3: zero-WAV STAT re-solve mutated locked nonlinear strip or ControlBus"
                            .to_string(),
                    );
                }
            } else {
                ok = false;
                failures.push("structural REQ-5.3: updated STAT .dnam-bin failed parse".into());
            }
        }
        Err(e) => {
            ok = false;
            failures.push(format!(
                "structural REQ-5.3: zero-WAV STAT re-solve failed: {e:?}"
            ));
        }
    }

    if num_controls == 0 {
        return (stat_ms, None, ok);
    }

    let gras_slices: Vec<(u32, &[u8])> = proj_view
        .directory
        .iter()
        .zip(&proj_view.chunk_slices)
        .filter_map(|(entry, &slice)| {
            (entry.kind() == Ok(ProjChunkKind::Gras)).then_some((entry.chunk_id, slice))
        })
        .collect();
    if gras_slices.is_empty() {
        ok = false;
        failures.push("structural REQ-5.3: P > 0 .dnam-proj missing GRAS vault summaries".into());
        return (stat_ms, None, ok);
    }
    for &(cid, raw) in &gras_slices {
        if let Err(e) = verify_proj_gras_slice(raw) {
            ok = false;
            failures.push(format!(
                "structural REQ-5.3: invalid packed GRAS chunk {cid}: {e:?}"
            ));
            return (stat_ms, None, ok);
        }
    }
    let star_chunk_id = proj_view
        .manifest
        .stems_registry
        .iter()
        .find(|s| s.enabled && s.is_reference_pivot)
        .map_or(0, |s| s.chunk_id);
    let toggle_target = gras_slices
        .iter()
        .rev()
        .find(|&&(cid, _)| cid != star_chunk_id)
        .map(|&(cid, _)| cid);
    let gras_inputs: Vec<(&[u8], bool, f64)> = gras_slices
        .iter()
        .map(|&(cid, raw)| (raw, Some(cid) != toggle_target, 1.0))
        .collect();

    let cfg = AfarsAssemblyConfig::default();
    let _ = resolve_proj_gras_zero_wav(&gras_inputs, dbin_bytes, &cfg);
    let t_g0 = Instant::now();
    let gras_res = resolve_proj_gras_zero_wav(&gras_inputs, dbin_bytes, &cfg);
    let gras_ms = t_g0.elapsed().as_secs_f64() * 1_000.0;
    match gras_res {
        Ok((updated_gras_dbin, resolved)) => {
            if gras_ms >= GRAS_MAX_RESOLVE_MS {
                ok = false;
                failures.push(format!(
                    "structural REQ-5.3: zero-WAV GRAS stem-toggle took {gras_ms:.3} ms >= {GRAS_MAX_RESOLVE_MS:.2} ms"
                ));
            }
            if !resolved.bibo_report.vm_report.is_bibo_safe {
                ok = false;
                failures.push(
                    "structural REQ-5.3: zero-WAV GRAS stem-toggle produced non-BIBO ControlBus"
                        .to_string(),
                );
            }
            if let Ok(upd_g_view) = DnamBinView::parse(&updated_gras_dbin) {
                let arenas_locked = upd_g_view.arena0.strip_0 == orig_view.arena0.strip_0
                    && upd_g_view.arena0.reflections_lite == orig_view.arena0.reflections_lite
                    && upd_g_view.arena0.transport_lite == orig_view.arena0.transport_lite
                    && upd_g_view.arena1 == orig_view.arena1
                    && upd_g_view.arena2 == orig_view.arena2
                    && upd_g_view.arena3 == orig_view.arena3;
                if !arenas_locked {
                    ok = false;
                    failures.push(
                        "structural REQ-5.3: zero-WAV GRAS stem-toggle mutated lower-tier strip/acoustic/transport arenas"
                            .to_string(),
                    );
                }
                // Verify 0-ULP reversible toggle (all-enabled -> disable -> all-enabled bit-exact).
                let all_enabled: Vec<(&[u8], bool, f64)> = gras_slices
                    .iter()
                    .map(|&(_, raw)| (raw, true, 1.0))
                    .collect();
                if let (Ok((en_a, _)), Ok((en_b, _))) = (
                    resolve_proj_gras_zero_wav(&all_enabled, dbin_bytes, &cfg),
                    resolve_proj_gras_zero_wav(&all_enabled, &updated_gras_dbin, &cfg),
                ) && en_a != en_b
                {
                    ok = false;
                    failures.push(
                        "structural REQ-5.3: zero-WAV GRAS disable -> re-enable was not 0-ULP reversible"
                            .to_string(),
                    );
                }
            } else {
                ok = false;
                failures.push("structural REQ-5.3: updated GRAS .dnam-bin failed parse".into());
            }
        }
        Err(e) => {
            ok = false;
            failures.push(format!(
                "structural REQ-5.3: zero-WAV GRAS stem-toggle failed: {e:?}"
            ));
        }
    }
    (stat_ms, Some(gras_ms), ok)
}

fn check_pqc_auth_and_dau2(
    proj_bytes: &[u8],
    proj_view: &DnamProjView<'_>,
    dbin_bytes: &[u8],
    failures: &mut Vec<String>,
) -> bool {
    let crypto = RustCryptoProvider::default();
    let pk = PQC_CREATOR_PUBKEY.as_slice();

    // 1. Suite-agile PQC .dnam-proj AUTH signature & Lite runtime export.
    let signed_proj = match attach_proj_auth_signature(
        proj_bytes,
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        pk,
        |msg| RustCryptoProvider::composite_sign(&PQC_CREATOR_SEED, msg),
        &crypto,
    ) {
        Ok(b) => b,
        Err(e) => {
            failures.push(format!("structural PQC AUTH sign failed: {e:?}"));
            return false;
        }
    };
    let signed_view = match DnamProjView::from_bytes(&signed_proj, &crypto) {
        Ok(v) => v,
        Err(e) => {
            failures.push(format!("structural PQC AUTH verify failed: {e:?}"));
            return false;
        }
    };
    if (signed_view.preamble.lifecycle_flags & PROJ_FLAG_HAS_AUTH) == 0
        || signed_view
            .auth_record
            .as_ref()
            .is_none_or(|r| r.sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384)
    {
        failures.push("structural PQC AUTH record missing or wrong suite ID".to_string());
        return false;
    }
    if let Err(e) = export_runtime_dnam_with_crypto(&signed_proj, Some(Tier::Lite), &crypto) {
        failures.push(format!(
            "structural PQC AUTH -> Lite runtime export failed: {e:?}"
        ));
        return false;
    }

    // 2. Suite-agile PQC DAU2 runtime .dnam signature + REQ-5.6 Ultra -> Lite stripping.
    let Ok(dbin_view) = DnamBinView::parse(dbin_bytes) else {
        failures.push("structural PQC DAU2: DnamBinView parse failed".to_string());
        return false;
    };
    let prefix_len = dbin_view.header.arena0_offset.get() as usize;
    if dbin_bytes.len() < prefix_len + ARENA_TIER_BYTES[3] {
        failures.push("structural PQC DAU2: expected Ultra 4-tier .dnam-bin".to_string());
        return false;
    }
    let dbin_prefix = &dbin_bytes[..prefix_len];
    let t0 = &dbin_bytes[prefix_len..prefix_len + ARENA_TIER_BYTES[0]];
    let t1 = &dbin_bytes[prefix_len + ARENA_TIER_BYTES[0]..prefix_len + ARENA_TIER_BYTES[1]];
    let t2 = &dbin_bytes[prefix_len + ARENA_TIER_BYTES[1]..prefix_len + ARENA_TIER_BYTES[2]];
    let t3 = &dbin_bytes[prefix_len + ARENA_TIER_BYTES[2]..prefix_len + ARENA_TIER_BYTES[3]];
    let Ok(hdr_json) = proj_view.manifest.base.to_json_vec() else {
        failures.push("structural PQC DAU2: header JSON encode failed".to_string());
        return false;
    };
    let hdr_sha = sha256_digest(&hdr_json);
    let probe_env_len = Dau2Envelope {
        creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        auth_kind: 0,
        creator_pubkey: vec![0_u8; COMPOSITE_SIG_PUBKEY_BYTES],
        creator_max_tier: 3,
        master_prefixes: vec![[0_u8; 32]; 4],
        creator_signature: vec![0_u8; COMPOSITE_SIG_BYTES],
        buyer_sig_suite_id: None,
        marketplace_pubkey: None,
        policy_bytes: Vec::new(),
        buyer_max_tier: None,
        buyer_prefixes: Vec::new(),
        marketplace_signature: None,
    }
    .to_bytes()
    .expect("probe DAU2 len")
    .len();
    let Ok(probe_dnam) = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        header_bytes: &hdr_json,
        shared_bytes: &[],
        auth_bytes: &vec![0_u8; probe_env_len],
        dbin_prefix_bytes: dbin_prefix,
        tier_slices: &[t0, t1, t2, t3],
        mutable_frame_bytes: None,
        auth_kind: 0,
        protection_profile: 0,
    }) else {
        failures.push("structural PQC DAU2: probe container build failed".to_string());
        return false;
    };
    let shared_v1 = build_plaintext_shared_v1_with_dbin(
        &probe_dnam[..64],
        &probe_dnam[64..192],
        &[],
        dbin_prefix,
    );
    let Ok(master_prefixes) = compute_plaintext_prefixes_v1(
        b"DNAM-MASTER-PREFIX-V1",
        &hdr_sha,
        &shared_v1,
        &[t0, t1, t2, t3],
    ) else {
        failures.push("structural PQC DAU2: prefix digest computation failed".to_string());
        return false;
    };
    let Ok(creator_msg) = build_creator_manifest_v2(
        SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        pk,
        &hdr_sha,
        &master_prefixes,
    ) else {
        failures.push("structural PQC DAU2: creator manifest v2 failed".to_string());
        return false;
    };
    let Ok(creator_signature) = RustCryptoProvider::composite_sign(&PQC_CREATOR_SEED, &creator_msg)
    else {
        failures.push("structural PQC DAU2: composite_sign failed".to_string());
        return false;
    };
    let Ok(dau2_bytes) = (Dau2Envelope {
        creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
        auth_kind: 0,
        creator_pubkey: pk.to_vec(),
        creator_max_tier: 3,
        master_prefixes,
        creator_signature,
        buyer_sig_suite_id: None,
        marketplace_pubkey: None,
        policy_bytes: Vec::new(),
        buyer_max_tier: None,
        buyer_prefixes: Vec::new(),
        marketplace_signature: None,
    })
    .to_bytes() else {
        failures.push("structural PQC DAU2: envelope serialize failed".to_string());
        return false;
    };
    let Ok(signed_ultra) = build_v4_dnam_container_with_dbin(&V4ContainerBuildSpec {
        header_bytes: &hdr_json,
        shared_bytes: &[],
        auth_bytes: &dau2_bytes,
        dbin_prefix_bytes: dbin_prefix,
        tier_slices: &[t0, t1, t2, t3],
        mutable_frame_bytes: None,
        auth_kind: 0,
        protection_profile: 0,
    }) else {
        failures.push("structural PQC DAU2: signed container build failed".to_string());
        return false;
    };
    let Ok(ultra_view) = DnamContainerView::from_bytes(&signed_ultra, &crypto) else {
        failures.push("structural PQC DAU2: Ultra signature verification failed".to_string());
        return false;
    };
    if !matches!(
        ultra_view.verification_status,
        VerificationStatus::CreatorVerified { .. }
    ) {
        failures.push(format!(
            "structural PQC DAU2: expected CreatorVerified on Ultra, got {:?}",
            ultra_view.verification_status
        ));
        return false;
    }
    let Ok(slim_lite) = strip_container_to_tier(&signed_ultra, Tier::Lite) else {
        failures.push("structural PQC DAU2: REQ-5.6 strip_container_to_tier Lite failed".into());
        return false;
    };
    let Ok(lite_view) = DnamContainerView::from_bytes(&slim_lite, &crypto) else {
        failures
            .push("structural PQC DAU2: REQ-5.6 slimmed Lite DAU2 verification failed".to_string());
        return false;
    };
    if !matches!(
        lite_view.verification_status,
        VerificationStatus::CreatorVerified { .. }
    ) || lite_view.preamble.highest_tier() != Tier::Lite
    {
        failures.push("structural PQC DAU2: slimmed Lite container lost CreatorVerified".into());
        return false;
    }
    true
}

fn check_wdw_and_4cm_partition(
    proj_bytes: &[u8],
    dbin_bytes: &[u8],
    single_input: bool,
    star_ctrls: &[f32],
    failures: &mut Vec<String>,
) -> bool {
    for &tier in &ALL_TIERS {
        let Ok(stripped_dbin) = strip_dnam_bin_to_tier(dbin_bytes, tier) else {
            failures.push(format!("structural WDW: strip dbin {tier:?} failed"));
            return false;
        };
        let Ok(bin_view) = DnamBinView::parse(stripped_dbin) else {
            failures.push(format!("structural WDW: parse dbin {tier:?} failed"));
            return false;
        };
        let Ok(mut vm) =
            SonaVm::<DefaultMathBackend>::from_view_owned(&bin_view, tier, 48_000.0, false)
        else {
            failures.push(format!("structural WDW: SonaVm load {tier:?} failed"));
            return false;
        };
        for (p, &v) in star_ctrls.iter().enumerate() {
            let _ = vm.set_control_physical(p, v);
        }
        for n in 0..64 {
            let il = 0.35 * ((n as f32) * 0.19).sin();
            let ir = -0.28 * ((n as f32) * 0.11).cos();
            let Ok((full_l, full_r)) = vm.step_frame(il, ir) else {
                failures.push(format!("structural WDW: vm.step_frame {tier:?} failed"));
                return false;
            };
            if !full_l.is_finite() || !full_r.is_finite() {
                failures.push(format!(
                    "structural WDW: non-finite vm.step_frame output on {tier:?} frame {n}"
                ));
                return false;
            }
        }

        let Ok(tier_dnam) = export_runtime_dnam(proj_bytes, Some(tier)) else {
            failures.push(format!("structural WDW/4CM: export {tier:?} failed"));
            return false;
        };
        let Ok(mut eng) =
            DnamEngine::<DefaultMathBackend>::from_bytes_owned(&tier_dnam, tier, 48_000)
        else {
            failures.push(format!("structural WDW/4CM: engine load {tier:?} failed"));
            return false;
        };
        eng.reset_to_dc_equilibrium();
        for (p, &v) in star_ctrls.iter().enumerate() {
            eng.set_control_immediate(p, v);
        }
        eng.set_wdw_mode(WdwDryTapMode::DirectDry);
        eng.set_wdw_enabled(true);
        let pdc = eng.latency_samples();
        let in_l: [f32; 64] = core::array::from_fn(|i| 0.3 * ((i as f32) * 0.17).sin());
        let in_r: [f32; 64] = core::array::from_fn(|i| -0.25 * ((i as f32) * 0.13).cos());
        let (mut wl, mut wr, mut dc) = ([0.0_f32; 64], [0.0_f32; 64], [0.0_f32; 64]);
        eng.process_block_wdw(&in_l, &in_r, &mut wl, &mut wr, &mut dc);
        if wl.iter().chain(&wr).chain(&dc).any(|v| !v.is_finite()) {
            failures.push(format!(
                "structural WDW: non-finite process_block_wdw output on {tier:?}"
            ));
            return false;
        }
        for i in 0..64 {
            let expected_dc = if i < pdc {
                0.0
            } else if single_input {
                in_l[i - pdc]
            } else {
                0.5 * (in_l[i - pdc] + in_r[i - pdc])
            };
            if (dc[i] - expected_dc).abs() > 1.0e-6 {
                failures.push(format!(
                    "structural WDW: DirectDry center tap mismatch on {tier:?} frame {i} (pdc={pdc}): got {}, expected {expected_dc}",
                    dc[i]
                ));
                return false;
            }
        }

        // 4CM return-to-send structural isolation (`S_{ret->send} == 0`).
        eng.set_wdw_enabled(false);
        eng.reset_to_dc_equilibrium();
        let zeros = [0.0_f32; 32];
        let ret_sig: [f32; 32] = core::array::from_fn(|i| 0.25 * ((i as f32) * 0.23).sin());
        let (mut ml, mut mr, mut sl, mut sr) =
            ([0.0_f32; 32], [0.0_f32; 32], [1.0_f32; 32], [1.0_f32; 32]);
        eng.process_block_4cm(
            &zeros, &zeros, &ret_sig, &ret_sig, &mut ml, &mut mr, &mut sl, &mut sr,
        );
        if sl.iter().any(|&v| v.to_bits() != 0.0_f32.to_bits())
            || sr.iter().any(|&v| v.to_bits() != 0.0_f32.to_bits())
        {
            failures.push(format!(
                "structural 4CM: non-zero S_{{ret->send}} feedthrough on {tier:?}"
            ));
            return false;
        }
    }
    true
}

/// Runs all `< 20 ms` SONA v5.0 per-container structural assertions on `proj_bytes`.
pub(crate) fn verify_sona_v5_container_structural_invariants(
    proj_bytes: &[u8],
    num_controls: usize,
    n_out: usize,
    star_ctrls: &[f32],
) -> ContainerStructuralReport {
    let mut failures = Vec::new();
    let crypto = DefaultCryptoProvider::default();
    let proj_view = match DnamProjView::from_bytes(proj_bytes, &crypto) {
        Ok(v) => v,
        Err(e) => {
            failures.push(format!("structural: .dnam-proj v5.0 parse failed: {e:?}"));
            return ContainerStructuralReport {
                live_master_parity_db: [f64::INFINITY; 4],
                req_5_5_passband_parity_ok: false,
                stat_resolve_ms: f64::INFINITY,
                gras_resolve_ms: None,
                zero_wav_vault_ok: false,
                pqc_auth_and_dau2_ok: false,
                gra_bibo_81_ok: false,
                wdw_4cm_partition_ok: None,
                passes: false,
                core_container_invariants_ok: false,
                failure_reasons: failures,
            };
        }
    };
    if proj_view.preamble.version_major != PROJ_VERSION_MAJOR {
        failures.push(format!(
            "structural: expected .dnam-proj v{}, got v{}",
            PROJ_VERSION_MAJOR, proj_view.preamble.version_major
        ));
    }

    let dbin_bytes = match export_runtime_dnam_bin(proj_bytes, Some(Tier::Ultra)) {
        Ok(b) => b,
        Err(e) => {
            failures.push(format!("structural: export_runtime_dnam_bin failed: {e:?}"));
            Vec::new()
        }
    };

    // 1. REQ-5.5 < 0.06 dB (40 Hz..20 kHz 1e-6 small-signal broadband probe) Live <-> Master parity.
    let mono_out = proj_view.manifest.base.io_config.output_mode == "mono";
    let dual_in = proj_view.manifest.base.io_config.inputs >= 2;
    let probe_lr = build_small_signal_1e6_probe(4_096, dual_in);
    let mut live_master_parity_db = [f64::INFINITY; 4];
    let mut req_5_5_passband_parity_ok = !dbin_bytes.is_empty();
    if !dbin_bytes.is_empty() {
        for (idx, &tier) in ALL_TIERS.iter().enumerate() {
            match measure_live_master_passband_parity_db(
                &dbin_bytes,
                tier,
                &probe_lr,
                mono_out,
                dual_in,
            ) {
                Ok(db) if db.is_finite() && db >= 0.0 => {
                    live_master_parity_db[idx] = db;
                    if db >= REQ_5_5_LIVE_MASTER_PARITY_MAX_DB {
                        req_5_5_passband_parity_ok = false;
                    }
                }
                Ok(db) => {
                    live_master_parity_db[idx] = db;
                    req_5_5_passband_parity_ok = false;
                }
                Err(_) => {
                    req_5_5_passband_parity_ok = false;
                }
            }
        }
    }

    // 2. REQ-5.3 < 0.2 ms STAT & (P > 0) < 10 ms GRAS zero-WAV stem-toggle re-solve.
    let (stat_resolve_ms, gras_resolve_ms, zero_wav_vault_ok) =
        check_stat_and_gras_zero_wav(&proj_view, &dbin_bytes, num_controls, &mut failures);

    // 3. Suite-agile PQC DAU2 & .dnam-proj AUTH verification.
    let pqc_auth_and_dau2_ok =
        check_pqc_auth_and_dau2(proj_bytes, &proj_view, &dbin_bytes, &mut failures);

    // 4. 3-Phase 81-row GRA BIBO convex-hull & corner + [CLAMP-CORNER] clamping safety.
    let gra_bibo_81_ok =
        check_gra_bibo_81_and_corners(proj_bytes, &dbin_bytes, num_controls, &mut failures);

    // 5. Stereo WDW DirectDry PDC-aligned center tap & 4CM S_{ret->send} == 0 isolation.
    let single_input = proj_view.manifest.base.io_config.inputs == 1;
    let wdw_4cm_partition_ok = (n_out >= 2).then(|| {
        check_wdw_and_4cm_partition(
            proj_bytes,
            &dbin_bytes,
            single_input,
            star_ctrls,
            &mut failures,
        )
    });

    let core_container_invariants_ok = failures.is_empty()
        && zero_wav_vault_ok
        && pqc_auth_and_dau2_ok
        && gra_bibo_81_ok
        && wdw_4cm_partition_ok.unwrap_or(true);
    if !req_5_5_passband_parity_ok {
        failures.push(format!(
            "structural REQ-5.5: Live 2x <-> Master 4x 40Hz..20kHz 1e-6 passband parity {:?} dB >= {:.2} dB",
            live_master_parity_db, REQ_5_5_LIVE_MASTER_PARITY_MAX_DB
        ));
    }
    let passes = core_container_invariants_ok && req_5_5_passband_parity_ok;

    ContainerStructuralReport {
        live_master_parity_db,
        req_5_5_passband_parity_ok,
        stat_resolve_ms,
        gras_resolve_ms,
        zero_wav_vault_ok,
        pqc_auth_and_dau2_ok,
        gra_bibo_81_ok,
        wdw_4cm_partition_ok,
        passes,
        core_container_invariants_ok,
        failure_reasons: failures,
    }
}
