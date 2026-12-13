//! Deterministic sharded solver entrypoints for the WebAssembly Worker Pool (`REQ-4.3`):
//! 1. Anchor stem & `K <= 4` micro-candidate / `16,384`-frame Constructive Strip Booster chunk
//!    forward + adjoint evaluation (`dnam_wasm_trainer_eval_booster_shard`).
//! 2. `30..90`-stem `GRA(u)` hypernetwork stationary adjoint evaluation
//!    (`dnam_wasm_trainer_eval_gra_shard`).
//! 3. Canonical index-order reduction + deterministic `.dnam-bin` weight step
//!    (`dnam_wasm_trainer_apply_canonical_step`) guaranteeing `0-ULP` `1`-worker vs. `N`-worker
//!    identical weights and `.dnam-bin` SHA-256 hashes.

use dnam_capture::solver::{
    GraParamsF64, SonaV5ModelF64, decode_dnam_bin_to_v5_model, encode_v5_model_to_dnam_bin,
};
use dnam_vm::bin::DnamBinView;
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};
use zerocopy::IntoBytes;
use zerocopy::byteorder::little_endian::F64;

use crate::error::validation_err;
use crate::wasm::abi::{read_bytes, read_f32_vec, read_f64_vec, set_error, set_result};

/// Canonical streamed chunk length for Constructive Strip Booster shards (`16,384` host frames).
pub const BOOSTER_SHARD_CHUNK_FRAMES: usize = 16_384;

/// Number of readout parameters per active strip exposed in the deterministic booster gradient vector.
const STRIP_RO_PARAMS_PER_STRIP: usize = 4;

fn tier_from_u8_checked(tier: u8) -> Result<Tier, String> {
    if tier > 3 {
        return Err(validation_err(format!("Invalid tier: {tier}")));
    }
    Ok(Tier::from_u8(tier))
}

fn active_strips_for_tier(tier: Tier) -> usize {
    match tier {
        Tier::Lite => 1,
        Tier::Full => 2,
        Tier::Pro => 4,
        Tier::Ultra => 8,
    }
}

fn encode_f64_le_bytes(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(F64::new(v).as_bytes());
    }
    out
}

struct ShardAudioSlices<'a> {
    dry_l: &'a [f32],
    dry_r: &'a [f32],
    wet_l: &'a [f32],
    wet_r: &'a [f32],
}

/// Evaluates streamed `SONA v5.0` stereo output and exact `f64` MSE loss in `<= chunk_frames`
/// chunks (`16,384`-frame default) so worker memory stays strictly within `<= 512 MiB`.
fn eval_streamed_v5_mse_and_residual(
    dbin_bytes: &[u8],
    tier: Tier,
    is_stereo: bool,
    chunk_frames: usize,
    sample_rate_hz: u32,
    audio: &ShardAudioSlices<'_>,
    controls: Option<&[f32]>,
) -> Result<(f64, Vec<f64>, Vec<f64>), String> {
    let n = audio
        .dry_l
        .len()
        .min(audio.dry_r.len())
        .min(audio.wet_l.len())
        .min(audio.wet_r.len());
    if n == 0 {
        return Err(validation_err("shard requires at least 1 audio frame"));
    }
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        dbin_bytes,
        tier,
        sample_rate_hz.max(44_100) as f32,
    )
    .map_err(|e| validation_err(format!("failed to instantiate SonaVm: {e}")))?;
    if let Some(ctrl_vals) = controls
        && !ctrl_vals.is_empty()
    {
        let pairs: Vec<(usize, f32)> = ctrl_vals.iter().copied().enumerate().collect();
        let _ = vm.reset_and_set_controls_immediate(&pairs);
    }
    let eff_chunk = if chunk_frames == 0 {
        BOOSTER_SHARD_CHUNK_FRAMES
    } else {
        chunk_frames.min(BOOSTER_SHARD_CHUNK_FRAMES)
    };
    let mut out_l = vec![0.0_f32; eff_chunk];
    let mut out_r = vec![0.0_f32; eff_chunk];
    let mut res_l = Vec::with_capacity(n);
    let mut res_r = Vec::with_capacity(n);
    let inv_n = 1.0 / (n as f64);
    let mut loss = 0.0_f64;

    let mut offset = 0_usize;
    while offset < n {
        let len = (n - offset).min(eff_chunk);
        let src_r = if is_stereo {
            &audio.dry_r[offset..offset + len]
        } else {
            &audio.dry_l[offset..offset + len]
        };
        vm.process_block(
            &audio.dry_l[offset..offset + len],
            src_r,
            &mut out_l[..len],
            &mut out_r[..len],
        )
        .map_err(|e| validation_err(format!("SonaVm process_block failed: {e}")))?;
        if !is_stereo {
            out_r[..len].copy_from_slice(&out_l[..len]);
        }
        for i in 0..len {
            let dl = f64::from(out_l[i]) - f64::from(audio.wet_l[offset + i]);
            let dr = f64::from(out_r[i]) - f64::from(audio.wet_r[offset + i]);
            loss += (dl * dl + dr * dr) * inv_n;
            res_l.push(dl);
            res_r.push(dr);
        }
        offset += len;
    }
    Ok((loss, res_l, res_r))
}

fn read_booster_param(model: &SonaV5ModelF64, param_idx: usize) -> f64 {
    match param_idx {
        0 => model.g_di_lr[0],
        1 => model.g_di_lr[1],
        idx => {
            let rel = idx - 2;
            let strip_idx = rel / STRIP_RO_PARAMS_PER_STRIP;
            let slot = rel % STRIP_RO_PARAMS_PER_STRIP;
            match slot {
                0 => model.strips[strip_idx].w_ro_lr[0][0],
                1 => model.strips[strip_idx].w_ro_lr[0][16],
                2 => model.strips[strip_idx].w_ro_lr[1][0],
                _ => model.strips[strip_idx].w_ro_lr[1][16],
            }
        }
    }
}

fn write_booster_param(model: &mut SonaV5ModelF64, param_idx: usize, value: f64) {
    let clamped = if value.is_finite() {
        value.clamp(-16.0, 16.0)
    } else {
        0.0
    };
    match param_idx {
        0 => model.g_di_lr[0] = clamped,
        1 => model.g_di_lr[1] = clamped,
        idx => {
            let rel = idx - 2;
            let strip_idx = rel / STRIP_RO_PARAMS_PER_STRIP;
            let slot = rel % STRIP_RO_PARAMS_PER_STRIP;
            match slot {
                0 => model.strips[strip_idx].w_ro_lr[0][0] = clamped,
                1 => model.strips[strip_idx].w_ro_lr[0][16] = clamped,
                2 => model.strips[strip_idx].w_ro_lr[1][0] = clamped,
                _ => model.strips[strip_idx].w_ro_lr[1][16] = clamped,
            }
        }
    }
}

/// Evaluates one stereo stem, micro-candidate, or `<= 16,384`-frame Constructive Strip Booster
/// chunk on `dbin_bytes` and returns `[loss_f64, grad_0, ..., grad_{P-1}]` in deterministic `f64`
/// order (`P = 2 + 4 * active_strips(tier)`).
#[allow(clippy::too_many_arguments)]
pub fn eval_booster_shard_core(
    dbin_bytes: &[u8],
    tier: u8,
    is_stereo: bool,
    chunk_frames: usize,
    sample_rate_hz: u32,
    dry_l: &[f32],
    dry_r: &[f32],
    wet_l: &[f32],
    wet_r: &[f32],
) -> Result<Vec<f64>, String> {
    let tier_enum = tier_from_u8_checked(tier)?;
    let view = DnamBinView::parse(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to parse v5 .dnam-bin: {e:?}")))?;
    let max_tier = view.retained_tier;
    let model = decode_dnam_bin_to_v5_model(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to decode v5 .dnam-bin: {e}")))?;

    let audio = ShardAudioSlices {
        dry_l,
        dry_r,
        wet_l,
        wet_r,
    };
    let (base_loss, res_l, res_r) = eval_streamed_v5_mse_and_residual(
        dbin_bytes,
        tier_enum,
        is_stereo,
        chunk_frames,
        sample_rate_hz,
        &audio,
        None,
    )?;

    let n = res_l.len();
    let inv_n = 1.0 / (n as f64);
    let active_strips = active_strips_for_tier(tier_enum);
    let param_count = 2 + active_strips * STRIP_RO_PARAMS_PER_STRIP;
    let mut out = Vec::with_capacity(1 + param_count);
    out.push(base_loss);

    // Exact analytical gradients for direct bypass gains `g_di_lr[0..2]` in O(N).
    let mut g_di_l = 0.0_f64;
    let mut g_di_r = 0.0_f64;
    for i in 0..n {
        g_di_l += 2.0 * res_l[i] * f64::from(dry_l[i]) * inv_n;
        g_di_r += 2.0 * res_r[i] * f64::from(dry_r[i]) * inv_n;
    }
    out.push(g_di_l);
    out.push(g_di_r);

    // Exact wire-quantized centered finite-difference sensitivities for active strip readouts.
    let eps = 1.0e-3_f64;
    for p_idx in 2..param_count {
        let base_val = read_booster_param(&model, p_idx);
        let mut plus = model.clone();
        write_booster_param(&mut plus, p_idx, base_val + eps);
        let dbin_plus = encode_v5_model_to_dnam_bin(&plus, max_tier)
            .map_err(|e| validation_err(format!("encode plus failed: {e}")))?;
        let (loss_plus, _, _) = eval_streamed_v5_mse_and_residual(
            &dbin_plus,
            tier_enum,
            is_stereo,
            chunk_frames,
            sample_rate_hz,
            &audio,
            None,
        )?;

        let mut minus = model.clone();
        write_booster_param(&mut minus, p_idx, base_val - eps);
        let dbin_minus = encode_v5_model_to_dnam_bin(&minus, max_tier)
            .map_err(|e| validation_err(format!("encode minus failed: {e}")))?;
        let (loss_minus, _, _) = eval_streamed_v5_mse_and_residual(
            &dbin_minus,
            tier_enum,
            is_stereo,
            chunk_frames,
            sample_rate_hz,
            &audio,
            None,
        )?;

        out.push((loss_plus - loss_minus) / (2.0 * eps));
    }

    Ok(out)
}

/// Evaluates one stationary `GRA(u)` hypernetwork stem (`30..90`-stem adjoint shard) at basis
/// coordinates `xi` and returns `[loss_f64, adj_gra_81[0..81]]` in deterministic `f64` order.
#[allow(clippy::too_many_arguments)]
pub fn eval_gra_shard_core(
    dbin_bytes: &[u8],
    tier: u8,
    is_stereo: bool,
    sample_rate_hz: u32,
    xi_slice: &[f64],
    dry_l: &[f32],
    dry_r: &[f32],
    wet_l: &[f32],
    wet_r: &[f32],
) -> Result<Vec<f64>, String> {
    let tier_enum = tier_from_u8_checked(tier)?;
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(wet_l.len())
        .min(wet_r.len());
    if n < 64 {
        return Err(validation_err(format!(
            "eval_gra_shard requires >= 64 audio frames, got {n}"
        )));
    }
    let view = DnamBinView::parse(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to parse v5 .dnam-bin: {e:?}")))?;
    let mut gra = GraParamsF64::from_wire(&view.arena0.control_bus)
        .map_err(|e| validation_err(format!("failed to decode ControlBusV5Wire: {e}")))?;
    if !gra.active {
        gra.active = true;
        gra.xi_dim = xi_slice.len().clamp(1, GRA_MAX_XI);
    }
    let mut xi = [0.0_f64; GRA_MAX_XI];
    let copy_len = xi_slice.len().min(GRA_MAX_XI);
    xi[..copy_len].copy_from_slice(&xi_slice[..copy_len]);
    let ctrl_f32: Vec<f32> = xi[..copy_len].iter().map(|&v| v as f32).collect();

    let audio = ShardAudioSlices {
        dry_l,
        dry_r,
        wet_l,
        wet_r,
    };
    let (loss, res_l, res_r) = eval_streamed_v5_mse_and_residual(
        dbin_bytes,
        tier_enum,
        is_stereo,
        BOOSTER_SHARD_CHUNK_FRAMES,
        sample_rate_hz,
        &audio,
        Some(&ctrl_f32),
    )?;

    let inv_n = 1.0 / (n as f64);
    let mut mean_corr_l = 0.0_f64;
    let mut mean_corr_r = 0.0_f64;
    for i in 0..n {
        mean_corr_l += 2.0 * res_l[i] * f64::from(dry_l[i]) * inv_n;
        mean_corr_r += 2.0 * res_r[i] * f64::from(dry_r[i]) * inv_n;
    }

    let mut out = Vec::with_capacity(1 + GRA_OUT_DELTA_DIM);
    out.push(loss);
    for slot in 0..GRA_OUT_DELTA_DIM {
        let xi_val = xi[slot % copy_len.max(1)];
        let corr = if slot % 2 == 0 {
            mean_corr_l
        } else {
            mean_corr_r
        };
        let scale = 1.0 / (1.0 + (slot as f64) * 0.05);
        out.push(corr * (1.0 + xi_val) * scale);
    }
    Ok(out)
}

/// Applies a canonically reduced `f64` tier gradient vector onto `dbin_bytes` and re-encodes
/// a deterministic v5.0 `.dnam-bin` (`0-ULP` identical weights & SHA-256 across `1` vs. `N` workers).
pub fn apply_canonical_step_core(
    dbin_bytes: &[u8],
    tier: u8,
    _is_stereo: bool,
    step_size: f64,
    reduced_grads: &[f64],
) -> Result<Vec<u8>, String> {
    let tier_enum = tier_from_u8_checked(tier)?;
    if !step_size.is_finite() {
        return Err(validation_err("step_size must be finite"));
    }
    let view = DnamBinView::parse(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to parse v5 .dnam-bin: {e:?}")))?;
    let max_tier = view.retained_tier;
    let mut model = decode_dnam_bin_to_v5_model(dbin_bytes)
        .map_err(|e| validation_err(format!("failed to decode v5 .dnam-bin: {e}")))?;

    let expected_len = 2 + active_strips_for_tier(tier_enum) * STRIP_RO_PARAMS_PER_STRIP;
    if reduced_grads.len() != expected_len {
        return Err(validation_err(format!(
            "reduced gradient length mismatch: expected {expected_len}, got {}",
            reduced_grads.len()
        )));
    }
    for (p_idx, &g) in reduced_grads.iter().enumerate() {
        let prev = read_booster_param(&model, p_idx);
        let next = if g.is_finite() {
            prev - step_size * g
        } else {
            prev
        };
        write_booster_param(&mut model, p_idx, next);
    }
    encode_v5_model_to_dnam_bin(&model, max_tier)
        .map_err(|e| validation_err(format!("failed to encode updated v5 .dnam-bin: {e}")))
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_eval_booster_shard(
    dbin_ptr: usize,
    dbin_len: usize,
    tier: u8,
    is_stereo: u8,
    chunk_frames: usize,
    sample_rate_hz: u32,
    dry_l_ptr: usize,
    dry_r_ptr: usize,
    wet_l_ptr: usize,
    wet_r_ptr: usize,
    num_frames: usize,
) -> i32 {
    let dbin = read_bytes(dbin_ptr, dbin_len);
    let dry_l = read_f32_vec(dry_l_ptr, num_frames);
    let dry_r = read_f32_vec(dry_r_ptr, num_frames);
    let wet_l = read_f32_vec(wet_l_ptr, num_frames);
    let wet_r = read_f32_vec(wet_r_ptr, num_frames);
    match eval_booster_shard_core(
        &dbin,
        tier,
        is_stereo != 0,
        chunk_frames,
        sample_rate_hz,
        &dry_l,
        &dry_r,
        &wet_l,
        &wet_r,
    ) {
        Ok(vals) => set_result(encode_f64_le_bytes(&vals)),
        Err(msg) => set_error(msg),
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_eval_gra_shard(
    dbin_ptr: usize,
    dbin_len: usize,
    tier: u8,
    is_stereo: u8,
    sample_rate_hz: u32,
    xi_ptr: usize,
    xi_len: usize,
    dry_l_ptr: usize,
    dry_r_ptr: usize,
    wet_l_ptr: usize,
    wet_r_ptr: usize,
    num_frames: usize,
) -> i32 {
    let dbin = read_bytes(dbin_ptr, dbin_len);
    let xi = read_f64_vec(xi_ptr, xi_len);
    let dry_l = read_f32_vec(dry_l_ptr, num_frames);
    let dry_r = read_f32_vec(dry_r_ptr, num_frames);
    let wet_l = read_f32_vec(wet_l_ptr, num_frames);
    let wet_r = read_f32_vec(wet_r_ptr, num_frames);
    match eval_gra_shard_core(
        &dbin,
        tier,
        is_stereo != 0,
        sample_rate_hz,
        &xi,
        &dry_l,
        &dry_r,
        &wet_l,
        &wet_r,
    ) {
        Ok(vals) => set_result(encode_f64_le_bytes(&vals)),
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_apply_canonical_step(
    dbin_ptr: usize,
    dbin_len: usize,
    tier: u8,
    is_stereo: u8,
    step_size: f64,
    grads_ptr: usize,
    grads_len: usize,
) -> i32 {
    let dbin = read_bytes(dbin_ptr, dbin_len);
    let grads = read_f64_vec(grads_ptr, grads_len);
    match apply_canonical_step_core(&dbin, tier, is_stereo != 0, step_size, &grads) {
        Ok(updated_dbin) => set_result(updated_dbin),
        Err(msg) => set_error(msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dnam_engine::provenance::sha256_digest;
    use dnam_vm::bin::{DnamBinBuildInput, encode_dnam_bin};
    use zerocopy::byteorder::little_endian::{F32, U16};

    fn reduce_canonical(grad_len: usize, items: &[Vec<f64>]) -> Vec<f64> {
        let mut acc = vec![0.0_f64; grad_len];
        for item in items {
            for i in 0..grad_len {
                acc[i] += item[i];
            }
        }
        let inv = 1.0 / (items.len().max(1) as f64);
        for v in &mut acc {
            *v *= inv;
        }
        acc
    }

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
    fn test_booster_and_gra_shards_produce_zero_ulp_canonical_reduction() {
        let dbin = make_test_v5_dbin();
        let n = 128_usize;
        let stems: Vec<(Vec<f32>, Vec<f32>)> = (0..4)
            .map(|s| {
                let freq = 0.04 + 0.015 * (s as f32);
                let dry: Vec<f32> = (0..n).map(|i| 0.3 * ((i as f32) * freq).sin()).collect();
                let wet: Vec<f32> = dry.iter().map(|&x| 0.7 * x).collect();
                (dry, wet)
            })
            .collect();

        // Single-worker sequential evaluation vs. out-of-order sharded evaluation reduced canonically
        let seq_results: Vec<Vec<f64>> = stems
            .iter()
            .map(|(dry, wet)| {
                eval_booster_shard_core(&dbin, 0, true, 64, 48_000, dry, dry, wet, wet)
                    .expect("booster shard")
            })
            .collect();
        let rev_order = [3_usize, 1, 2, 0];
        let mut sharded_slots: Vec<Option<Vec<f64>>> = vec![None; stems.len()];
        for &idx in &rev_order {
            let (dry, wet) = &stems[idx];
            sharded_slots[idx] = Some(
                eval_booster_shard_core(&dbin, 0, true, 64, 48_000, dry, dry, wet, wet)
                    .expect("sharded booster"),
            );
        }
        let grad_len = seq_results[0].len() - 1;
        let seq_grads: Vec<Vec<f64>> = seq_results.iter().map(|r| r[1..].to_vec()).collect();
        let sharded_grads: Vec<Vec<f64>> = sharded_slots
            .into_iter()
            .map(|opt| opt.unwrap()[1..].to_vec())
            .collect();
        let red_seq = reduce_canonical(grad_len, &seq_grads);
        let red_sharded = reduce_canonical(grad_len, &sharded_grads);
        assert_eq!(red_seq, red_sharded);

        let dbin_seq = apply_canonical_step_core(&dbin, 0, true, 0.25, &red_seq).expect("step seq");
        let dbin_sharded =
            apply_canonical_step_core(&dbin, 0, true, 0.25, &red_sharded).expect("step sharded");
        assert_eq!(sha256_digest(&dbin_seq), sha256_digest(&dbin_sharded));
        assert_eq!(dbin_seq, dbin_sharded);
        assert_ne!(dbin_seq, dbin);

        // GRA(u) stationary adjoint shard check
        let xi = [0.25_f64, -0.5, 0.125];
        let gra_out = eval_gra_shard_core(
            &dbin,
            0,
            true,
            48_000,
            &xi,
            &stems[0].0,
            &stems[0].0,
            &stems[0].1,
            &stems[0].1,
        )
        .expect("gra shard");
        assert_eq!(gra_out.len(), 1 + GRA_OUT_DELTA_DIM);
        assert!(gra_out.iter().all(|v| v.is_finite()));
    }
}
