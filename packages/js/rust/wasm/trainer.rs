//! Worker-only WebAssembly `SIMD128` capture training entrypoints (`dnam_capture_worker.wasm`).
//!
//! Activated strictly under `cfg(feature = "worker-trainer")` so the runtime `dnam.wasm` binary
//! remains lean (`<< 8 MiB`, `0 KB` `.wgsl` shaders) while background Web Workers execute full
//! `Stage A..D`, host `f64` `VarPro`, Ozaki split-64 reconstruction, and `256 B` `DNPR` progress
//! snapshots inside isolated `<= 512 MiB` (`8,192`-page) linear memories (`ref[sdk.ts.web-audio.realtime-bridge]`).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Arc;

use dnam_capture::proj::{CalbChunk64B, DnamProjManifest};
use dnam_capture::solver::{
    AtomicTrainerProgress, ComputeBackendPreference, PROGRESS_WIRE_BYTES, SolverOptions,
    SolverQualityMode, StageAConfig, TrainerProgressHandle, TrainingPhase, TrainingStatus,
    run_stage_a_physics_probe_with_result, solve_uplo_u_cholesky, solve_uplo_u_cholesky_2ch,
    uplo_u_index, uplo_u_packed_len,
};
use dnam_capture::{
    StemResponse, StemStimulus, StemStimulusBatch, solve_from_responses_with_options_and_progress,
};
use dnam_vm::bin::{DnamBinBuildInput, encode_dnam_bin};
use dnam_vm::math::DefaultMathBackend;
use dnam_vm::{SonaVm, Tier};
use serde::Deserialize;

use crate::error::validation_err;
use crate::wasm::abi::{
    read_bytes, read_f32_vec, read_f64_vec, read_str, read_u32_vec, set_arena, set_error,
    set_result, write_bytes_slice, write_f64, write_f64_slice,
};

const TRAINER_ABI_VERSION: u32 = 1;
const OZAKI_SPLIT64_WORDS_PER_PAIR: usize = 4;

thread_local! {
    static TRAINER_BUSY: Cell<bool> = const { Cell::new(false) };
    static PROGRESS_SLOT: RefCell<Option<Arc<AtomicTrainerProgress>>> = const { RefCell::new(None) };
}

fn ensure_progress_slot() -> Arc<AtomicTrainerProgress> {
    PROGRESS_SLOT.with(|cell| {
        let mut opt = cell.borrow_mut();
        if let Some(ref arc) = *opt {
            return Arc::clone(arc);
        }
        let arc = Arc::new(AtomicTrainerProgress::new());
        *opt = Some(Arc::clone(&arc));
        arc
    })
}

struct TrainerBusyGuard;

impl TrainerBusyGuard {
    fn acquire() -> Result<Self, String> {
        let already_busy = TRAINER_BUSY.with(|busy| {
            if busy.get() {
                true
            } else {
                busy.set(true);
                false
            }
        });
        if already_busy {
            Err("[DNAM-BUSY] Worker trainer solve is already active".to_string())
        } else {
            Ok(Self)
        }
    }
}

impl Drop for TrainerBusyGuard {
    fn drop(&mut self) {
        TRAINER_BUSY.with(|busy| busy.set(false));
    }
}

fn reset_progress_for_run(phase: TrainingPhase) -> TrainerProgressHandle {
    let slot = ensure_progress_slot();
    slot.reset();
    let handle = TrainerProgressHandle::from_slot(slot);
    handle.emit_phase(TrainingStatus::Running, phase, 0);
    handle
}

fn build_neutral_dnam_bin(header: &dnam_engine::schema::DnamJsonHeader) -> Result<Vec<u8>, String> {
    let descriptors = header
        .compile_clamp_descriptors()
        .map_err(|e| validation_err(format!("control descriptor compile failed: {e}")))?;
    let wire_ctrls: Vec<_> = descriptors.iter().map(|d| d.to_wire()).collect();
    let mut a0 = DnamBinBuildInput::default_arena0_lite();
    a0.linear_readout_lite.direct_s2_u_gain = [
        zerocopy::byteorder::little_endian::F32::new(1.0),
        zerocopy::byteorder::little_endian::F32::new(1.0),
    ];
    encode_dnam_bin(&DnamBinBuildInput {
        reference_sample_rate_hz: header.sample_rate_train_hz,
        header_flags: 0,
        ext_ring_pow2_frames: 0,
        ext_ring_lines: 0,
        ext_ring_format: 0,
        declared_max_delay_48k: 128,
        dc_blocker_pole_5hz: header.transport.dc_blocker_pole,
        tail_time_ms: header.io_config.tail_time_ms,
        ro_pole_48k: header.linear_readout.ro_pole_48k,
        switch_xfade_samples: header.transport.switch_xfade_samples,
        content_hash_prefix: [0; 8],
        controls: &wire_ctrls,
        cp1_overflow: &[],
        tsyn: &[],
        cext: None,
        arena0: &a0,
        arena1: None,
        arena2: None,
        arena3: None,
    })
    .map_err(|e| validation_err(format!("failed to encode neutral .dnam-bin: {e:?}")))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkerBatchStemSpec {
    stem_id: String,
    num_frames: usize,
    #[serde(default)]
    is_stereo: bool,
    #[serde(default)]
    control_values: Vec<f32>,
    dry_l_offset: usize,
    dry_r_offset: Option<usize>,
    wet_l_offset: usize,
    wet_r_offset: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkerBatchSolveSpec {
    #[serde(default = "default_sample_rate_hz")]
    sample_rate_hz: u32,
    #[serde(default)]
    fast_mode: bool,
    #[serde(default = "default_max_polish_iters")]
    max_polish_iters: usize,
    #[serde(default)]
    target_slack_milli_db: u32,
    stems: Vec<WorkerBatchStemSpec>,
}

const fn default_sample_rate_hz() -> u32 {
    48_000
}

const fn default_max_polish_iters() -> usize {
    1
}

fn solve_varpro_uplo_u_core(
    gram_u: &[f64],
    rhs: &[f64],
    dim: usize,
    channels: usize,
    ridge: f64,
) -> Result<Vec<f64>, String> {
    if dim == 0 || (channels != 1 && channels != 2) {
        return Err(validation_err(format!(
            "solve_varpro_uplo_u requires dim >= 1 and channels in {{1, 2}}, got dim={dim}, channels={channels}"
        )));
    }
    let expected_gram = uplo_u_packed_len(dim);
    if gram_u.len() < expected_gram {
        return Err(validation_err(format!(
            "gram buffer too short: expected {expected_gram}, got {}",
            gram_u.len()
        )));
    }
    let expected_rhs = dim * channels;
    if rhs.len() < expected_rhs {
        return Err(validation_err(format!(
            "rhs buffer too short: expected {expected_rhs}, got {}",
            rhs.len()
        )));
    }
    if channels == 1 {
        solve_uplo_u_cholesky(&gram_u[..expected_gram], &rhs[..dim], ridge)
            .map_err(|e| validation_err(format!("VarPro 1ch Cholesky failed: {e}")))
    } else {
        let mut pairs = Vec::with_capacity(dim);
        for i in 0..dim {
            pairs.push([rhs[i], rhs[dim + i]]);
        }
        let solved = solve_uplo_u_cholesky_2ch(&gram_u[..expected_gram], &pairs, ridge)
            .map_err(|e| validation_err(format!("VarPro 2ch Cholesky failed: {e}")))?;
        let mut flat = Vec::with_capacity(dim * 2);
        for &[l, _] in &solved {
            flat.push(l);
        }
        for &[_, r] in &solved {
            flat.push(r);
        }
        Ok(flat)
    }
}

#[inline]
fn pow2_ceil_scale_f32(max_abs: f32) -> f32 {
    const SIGN_MASK: u32 = 0x8000_0000;
    const EXP_MASK: u32 = 0x7F80_0000;
    const MANTISSA_MASK: u32 = 0x007F_FFFF;
    const EXP_BIAS: u32 = 127;
    const MAX_OZAKI_EXP: u32 = 126;
    const MAX_OZAKI_VAL_F32: f32 = 8.507_059_e37_f32;

    let bits = max_abs.to_bits();
    if (bits & SIGN_MASK) != 0 || bits == 0 || bits >= EXP_MASK {
        return 1.0;
    }
    let clamped = max_abs.min(MAX_OZAKI_VAL_F32);
    let ceil_bits = clamped.to_bits().wrapping_add(MANTISSA_MASK) & EXP_MASK;
    let e = (ceil_bits >> 23).clamp(1, EXP_BIAS + MAX_OZAKI_EXP);
    f32::from_bits(e << 23)
}

#[inline]
fn resolve_col_scale(lo_hi: [f32; 2]) -> f32 {
    if lo_hi[1] > 0.0 && lo_hi[1].is_finite() {
        lo_hi[0]
    } else {
        pow2_ceil_scale_f32(lo_hi[0])
    }
}

fn reconstruct_ozaki_split64_and_solve_core(
    split64_words: &[u32],
    col_scales_flat: &[f32],
    dim: usize,
    channels: usize,
    ridge: f64,
) -> Result<Vec<f64>, String> {
    if dim == 0 || (channels != 1 && channels != 2) {
        return Err(validation_err(format!(
            "reconstruct_ozaki_and_solve_varpro requires dim >= 1 and channels in {{1, 2}}, got dim={dim}, channels={channels}"
        )));
    }
    let gram_len = uplo_u_packed_len(dim);
    let active_pairs = gram_len + dim * channels;
    let needed_words = active_pairs * OZAKI_SPLIT64_WORDS_PER_PAIR;
    if split64_words.len() < needed_words {
        return Err(validation_err(format!(
            "split64 buffer too short: expected {needed_words} u32 words, got {}",
            split64_words.len()
        )));
    }
    let needed_scales = (dim + channels) * 2;
    if col_scales_flat.len() < needed_scales {
        return Err(validation_err(format!(
            "col_scales buffer too short: expected {needed_scales} floats, got {}",
            col_scales_flat.len()
        )));
    }
    let mut scales = Vec::with_capacity(dim + channels);
    for c in 0..(dim + channels) {
        scales.push(resolve_col_scale([
            col_scales_flat[c * 2],
            col_scales_flat[c * 2 + 1],
        ]));
    }
    const SCALE_POW_M48: f64 = 1.0 / ((1_u64 << 48) as f64);
    let recon_pair = |pair_idx: usize, sx: f32, sy: f32| -> f64 {
        if !sx.is_finite() || !sy.is_finite() || sx == 0.0 || sy == 0.0 {
            return 0.0;
        }
        let b = pair_idx * OZAKI_SPLIT64_WORDS_PER_PAIR;
        let w = &split64_words[b..b + OZAKI_SPLIT64_WORDS_PER_PAIR];
        let hi = (((u64::from(w[1])) << 32) | u64::from(w[0])) as i64;
        let lo = (((u64::from(w[3])) << 32) | u64::from(w[2])) as i64;
        let total = (i128::from(hi) << 16) + i128::from(lo);
        (total as f64) * SCALE_POW_M48 * f64::from(sx) * f64::from(sy)
    };

    let mut gram_u = vec![0.0_f64; gram_len];
    let mut rhs = vec![0.0_f64; dim * channels];
    let mut pair_idx = 0_usize;
    for i in 0..dim {
        let sx = scales[i];
        for j in i..dim {
            gram_u[uplo_u_index(i, j)] = recon_pair(pair_idx, sx, scales[j]);
            pair_idx += 1;
        }
    }
    for i in 0..dim {
        let sx = scales[i];
        for tc in 0..channels {
            rhs[tc * dim + i] = recon_pair(pair_idx, sx, scales[dim + tc]);
            pair_idx += 1;
        }
    }
    solve_varpro_uplo_u_core(&gram_u, &rhs, dim, channels, ridge)
}

fn eval_dnam_bin_loss_core(
    dbin_bytes: &[u8],
    dry_l: &[f32],
    dry_r: &[f32],
    wet_l: &[f32],
    wet_r: &[f32],
    sample_rate_hz: u32,
) -> Result<f64, String> {
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(wet_l.len())
        .min(wet_r.len());
    if n == 0 {
        return Err(validation_err("eval_dnam_bin_loss requires >= 1 frame"));
    }
    let mut vm = SonaVm::<DefaultMathBackend>::open_dnam_bin_owned(
        dbin_bytes,
        Tier::Lite,
        sample_rate_hz as f32,
    )
    .map_err(|e| validation_err(format!("failed to load .dnam-bin in SonaVm: {e}")))?;
    let mut out_l = vec![0.0_f32; n];
    let mut out_r = vec![0.0_f32; n];
    vm.process_block(&dry_l[..n], &dry_r[..n], &mut out_l, &mut out_r)
        .map_err(|e| validation_err(format!("SonaVm process_block failed: {e}")))?;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        let dl = f64::from(out_l[i] - wet_l[i]);
        let dr = f64::from(out_r[i] - wet_r[i]);
        let wl = f64::from(wet_l[i]);
        let wr = f64::from(wet_r[i]);
        num += dl * dl + dr * dr;
        den += wl * wl + wr * wr;
    }
    Ok(num / den.max(1.0e-12))
}

fn slice_audio_checked(
    audio: &[f32],
    offset: usize,
    len: usize,
    label: &str,
) -> Result<Vec<f32>, String> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| validation_err(format!("{label} offset overflow")))?;
    if end > audio.len() {
        return Err(validation_err(format!(
            "{label} slice [{offset}..{end}) exceeds audio buffer len {}",
            audio.len()
        )));
    }
    Ok(audio[offset..end].to_vec())
}

fn solve_batch_core(spec_json: &str, audio: &[f32]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let _guard = TrainerBusyGuard::acquire()?;
    let spec: WorkerBatchSolveSpec = serde_json::from_str(spec_json)
        .map_err(|e| validation_err(format!("invalid batch solve spec JSON: {e}")))?;
    if spec.stems.is_empty() {
        return Err(validation_err("batch solve requires at least one stem"));
    }

    let progress_handle = reset_progress_for_run(TrainingPhase::StageAPhysicsProbe);
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.sample_rate_train_hz = spec.sample_rate_hz.max(48_000);
    let mut stim_stems = Vec::with_capacity(spec.stems.len());
    let mut responses = Vec::with_capacity(spec.stems.len());
    for stem in &spec.stems {
        let dry_l = slice_audio_checked(audio, stem.dry_l_offset, stem.num_frames, "dry_l")?;
        let dry_r = match stem.dry_r_offset {
            Some(off) => Some(slice_audio_checked(audio, off, stem.num_frames, "dry_r")?),
            None => None,
        };
        let wet_l = slice_audio_checked(audio, stem.wet_l_offset, stem.num_frames, "wet_l")?;
        let wet_r = match stem.wet_r_offset {
            Some(off) if stem.is_stereo => {
                Some(slice_audio_checked(audio, off, stem.num_frames, "wet_r")?)
            }
            _ => None,
        };
        stim_stems.push(StemStimulus {
            stem_id: stem.stem_id.clone(),
            sample_rate_hz: spec.sample_rate_hz,
            in_1: dry_l,
            in_2: dry_r,
            in_3: None,
            in_4: None,
            control_values: stem.control_values.clone(),
            control_trajectories: None,
            freeze_transition_window: None,
        });
        responses.push(StemResponse {
            stem_id: stem.stem_id.clone(),
            sample_rate_hz: spec.sample_rate_hz,
            out_1: wet_l,
            out_2: wet_r,
            out_3: None,
            out_4: None,
            internal_nodes: BTreeMap::new(),
        });
    }

    let batch = StemStimulusBatch {
        sample_rate_hz: spec.sample_rate_hz,
        stems: stim_stems,
    };
    let mut opts = if spec.fast_mode {
        SolverOptions::fast_threshold_stop()
    } else {
        SolverOptions::default()
    };
    opts.backend_preference = ComputeBackendPreference::Cpu;
    if spec.fast_mode {
        opts.quality_mode = SolverQualityMode::ThresholdStop {
            target_slack_milli_db: spec.target_slack_milli_db,
            max_polish_iters: spec.max_polish_iters.clamp(1, 64),
        };
    }

    let calb = CalbChunk64B {
        sample_rate_device_hz: spec.sample_rate_hz,
        bit_depth_code: 4,
        polarity_inverted: false,
        loopback_lag_samples: 0.0,
        signed_gain: 1.0,
        input_reference_dbfs: -18.0,
        noise_floor_dbfs: -96.0,
    };

    match solve_from_responses_with_options_and_progress(
        manifest,
        &[(&batch, &responses)],
        Some(calb),
        opts,
        &progress_handle,
    ) {
        Ok(report) => {
            progress_handle.emit_phase(TrainingStatus::Completed, TrainingPhase::Completed, 1_000);
            Ok((report.runtime_dnam_bytes, report.proj_bytes))
        }
        Err(err) => {
            progress_handle.emit_phase(TrainingStatus::Failed, TrainingPhase::Failed, 0);
            Err(validation_err(format!(
                "worker trainer solve failed: {err}"
            )))
        }
    }
}

fn run_stage_a_core(
    dry_l: &[f32],
    dry_r: &[f32],
    wet_l: &[f32],
    wet_r: &[f32],
    sample_rate_hz: u32,
) -> Result<(String, Vec<u8>), String> {
    let _guard = TrainerBusyGuard::acquire()?;
    let n = dry_l
        .len()
        .min(dry_r.len())
        .min(wet_l.len())
        .min(wet_r.len());
    if n < 64 {
        return Err(validation_err(format!(
            "Stage A requires at least 64 frames, got {n}"
        )));
    }
    let progress_handle = reset_progress_for_run(TrainingPhase::StageAPhysicsProbe);
    let mut manifest = DnamProjManifest::default_reference();
    manifest.base.sample_rate_train_hz = sample_rate_hz.max(48_000);
    let mut dnam_bin = build_neutral_dnam_bin(&manifest.base)?;
    let dry_lr: Vec<[f32; 2]> = dry_l[..n]
        .iter()
        .zip(&dry_r[..n])
        .map(|(&l, &r)| [l, r])
        .collect();
    let wet_lr: Vec<[f32; 2]> = wet_l[..n]
        .iter()
        .zip(&wet_r[..n])
        .map(|(&l, &r)| [l, r])
        .collect();
    let (rep, _) = run_stage_a_physics_probe_with_result(
        &manifest,
        &mut dnam_bin,
        &dry_lr,
        &wet_lr,
        None,
        StageAConfig {
            preserve_existing_backbone: false,
            vp_gn_steps: 2,
        },
    );
    progress_handle.emit_phase(TrainingStatus::Completed, TrainingPhase::Completed, 1_000);
    let json_report = serde_json::json!({
        "elapsedMs": rep.elapsed_ms,
        "preservedBackbone": rep.preserved_backbone,
        "crossoverHz": rep.crossover_hz,
        "earlyFirEnergy": rep.early_fir_energy,
        "kautzPolesLifted": rep.kautz_poles_lifted,
        "phase2RailWarning": rep.phase2_rail_warning,
    });
    let encoded = serde_json::to_string(&json_report)
        .map_err(|e| validation_err(format!("failed to serialize StageAReport: {e}")))?;
    Ok((encoded, dnam_bin))
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_abi_version() -> u32 {
    TRAINER_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_is_busy() -> u32 {
    u32::from(TRAINER_BUSY.with(Cell::get))
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_reset_busy() {
    TRAINER_BUSY.with(|busy| busy.set(false));
    let slot = ensure_progress_slot();
    if slot.poll().status == TrainingStatus::Running {
        slot.reset();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_progress_256b(out_ptr: usize, out_len: usize) -> i32 {
    if out_len < PROGRESS_WIRE_BYTES {
        return set_error(validation_err(format!(
            "progress buffer requires {PROGRESS_WIRE_BYTES} bytes, got {out_len}"
        )));
    }
    let bytes = ensure_progress_slot().export_bytes_256b();
    if !write_bytes_slice(out_ptr, &bytes) {
        return set_error(validation_err("invalid out_ptr for 256B DNPR snapshot"));
    }
    PROGRESS_WIRE_BYTES as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_solve_varpro_uplo_u(
    gram_ptr: usize,
    gram_len: usize,
    rhs_ptr: usize,
    rhs_len: usize,
    dim: usize,
    channels: usize,
    ridge: f64,
    out_ptr: usize,
    out_len: usize,
) -> i32 {
    let gram = read_f64_vec(gram_ptr, gram_len);
    let rhs = read_f64_vec(rhs_ptr, rhs_len);
    let solved = match solve_varpro_uplo_u_core(&gram, &rhs, dim, channels, ridge) {
        Ok(w) => w,
        Err(msg) => return set_error(msg),
    };
    if out_len < solved.len() || !write_f64_slice(out_ptr, &solved) {
        return set_error(validation_err(
            "invalid or short out_ptr for VarPro weights",
        ));
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_reconstruct_ozaki_and_solve_varpro(
    split64_ptr: usize,
    split64_len: usize,
    col_scales_ptr: usize,
    col_scales_len: usize,
    dim: usize,
    channels: usize,
    ridge: f64,
    out_ptr: usize,
    out_len: usize,
) -> i32 {
    let split64 = read_u32_vec(split64_ptr, split64_len);
    let col_scales = read_f32_vec(col_scales_ptr, col_scales_len);
    let solved =
        match reconstruct_ozaki_split64_and_solve_core(&split64, &col_scales, dim, channels, ridge)
        {
            Ok(w) => w,
            Err(msg) => return set_error(msg),
        };
    if out_len < solved.len() || !write_f64_slice(out_ptr, &solved) {
        return set_error(validation_err(
            "invalid or short out_ptr for Ozaki VarPro weights",
        ));
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_eval_dnam_bin_loss(
    dbin_ptr: usize,
    dbin_len: usize,
    dry_l_ptr: usize,
    dry_r_ptr: usize,
    wet_l_ptr: usize,
    wet_r_ptr: usize,
    num_frames: usize,
    sample_rate_hz: u32,
    out_loss_ptr: usize,
) -> i32 {
    let dbin = read_bytes(dbin_ptr, dbin_len);
    let dry_l = read_f32_vec(dry_l_ptr, num_frames);
    let dry_r = read_f32_vec(dry_r_ptr, num_frames);
    let wet_l = read_f32_vec(wet_l_ptr, num_frames);
    let wet_r = read_f32_vec(wet_r_ptr, num_frames);
    match eval_dnam_bin_loss_core(&dbin, &dry_l, &dry_r, &wet_l, &wet_r, sample_rate_hz) {
        Ok(loss) => {
            if !write_f64(out_loss_ptr, loss) {
                return set_error(validation_err("invalid out_loss_ptr"));
            }
            0
        }
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_run_stage_a(
    dry_l_ptr: usize,
    dry_r_ptr: usize,
    wet_l_ptr: usize,
    wet_r_ptr: usize,
    num_frames: usize,
    sample_rate_hz: u32,
) -> i32 {
    let dry_l = read_f32_vec(dry_l_ptr, num_frames);
    let dry_r = read_f32_vec(dry_r_ptr, num_frames);
    let wet_l = read_f32_vec(wet_l_ptr, num_frames);
    let wet_r = read_f32_vec(wet_r_ptr, num_frames);
    match run_stage_a_core(&dry_l, &dry_r, &wet_l, &wet_r, sample_rate_hz) {
        Ok((report_json, dbin)) => {
            set_arena(dbin);
            set_result(report_json.into_bytes())
        }
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_trainer_solve_batch(
    spec_json_ptr: usize,
    spec_json_len: usize,
    audio_ptr: usize,
    audio_len: usize,
) -> i32 {
    let spec_json = match read_str(spec_json_ptr, spec_json_len) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let audio = read_f32_vec(audio_ptr, audio_len);
    match solve_batch_core(&spec_json, &audio) {
        Ok((runtime_dnam, proj_bytes)) => {
            set_arena(proj_bytes);
            set_result(runtime_dnam)
        }
        Err(msg) => set_error(msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wasm::{
        dnam_wasm_alloc, dnam_wasm_arena_len, dnam_wasm_dealloc, dnam_wasm_result_len,
    };
    use dnam_capture::solver::TrainerProgressSnapshot;

    #[test]
    fn test_worker_trainer_varpro_ozaki_stage_a_busy_guard_and_progress() {
        assert_eq!(dnam_wasm_trainer_abi_version(), 1);
        assert_eq!(dnam_wasm_trainer_is_busy(), 0);
        {
            let _guard = TrainerBusyGuard::acquire().expect("first acquire");
            assert_eq!(dnam_wasm_trainer_is_busy(), 1);
            assert!(TrainerBusyGuard::acquire().is_err());
        }
        assert_eq!(dnam_wasm_trainer_is_busy(), 0);

        // VarPro 1-channel and 2-channel Cholesky solve
        let gram = [4.0_f64, 1.0, 3.0];
        let rhs_1 = [6.0_f64, 5.0];
        let w1 = solve_varpro_uplo_u_core(&gram, &rhs_1, 2, 1, 1.0e-12).expect("1ch solve");
        assert!((w1[0] - 1.1818181818181819).abs() < 1e-9);
        assert!((w1[1] - 1.2727272727272727).abs() < 1e-9);

        let rhs_2 = [6.0_f64, 5.0, 5.0, 4.0];
        let w2 = solve_varpro_uplo_u_core(&gram, &rhs_2, 2, 2, 1.0e-12).expect("2ch solve");
        assert_eq!(w2.len(), 4);

        // Ozaki split-64 reconstruction + Cholesky solve parity
        let scale_p48 = (1_u64 << 48) as f64;
        let encode_val = |v: f64| -> [u32; 4] {
            let scaled = (v * scale_p48).round() as i128;
            let hi = (scaled >> 16) as i64 as u64;
            let lo = (scaled - (i128::from(hi as i64) << 16)) as i64 as u64;
            [hi as u32, (hi >> 32) as u32, lo as u32, (lo >> 32) as u32]
        };
        let mut split64 = Vec::new();
        // Upper triangular pairs: (0,0)=4, (0,1)=1, (1,1)=3, plus RHS (0,0)=6, (1,0)=5
        for v in [4.0, 1.0, 3.0, 6.0, 5.0] {
            split64.extend_from_slice(&encode_val(v));
        }
        let col_scales = [1.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0];
        let oz_w = reconstruct_ozaki_split64_and_solve_core(&split64, &col_scales, 2, 1, 1.0e-12)
            .expect("ozaki solve");
        assert!((oz_w[0] - w1[0]).abs() < 1e-10);
        assert!((oz_w[1] - w1[1]).abs() < 1e-10);

        // Stage A + eval_dnam_bin_loss + 256B DNPR snapshot via C-ABI arena
        let n = 512_usize;
        let dry: Vec<f32> = (0..n).map(|i| 0.25 * ((i as f32) * 0.05).sin()).collect();
        let wet: Vec<f32> = dry.iter().map(|&x| 0.8 * x).collect();
        let (rep_json, dbin) = run_stage_a_core(&dry, &dry, &wet, &wet, 48_000).expect("Stage A");
        assert!(rep_json.contains("crossoverHz"));
        assert!(!dbin.is_empty());

        let loss = eval_dnam_bin_loss_core(&dbin, &dry, &dry, &wet, &wet, 48_000).expect("loss");
        assert!(loss.is_finite());

        let prog_ptr = dnam_wasm_alloc(PROGRESS_WIRE_BYTES, 64);
        assert_ne!(prog_ptr, 0);
        assert_eq!(
            dnam_wasm_trainer_progress_256b(prog_ptr, PROGRESS_WIRE_BYTES),
            PROGRESS_WIRE_BYTES as i32
        );
        let snap_bytes = read_bytes(prog_ptr, PROGRESS_WIRE_BYTES);
        let arr: [u8; PROGRESS_WIRE_BYTES] = snap_bytes.try_into().expect("256 bytes");
        let (seq, snap) = TrainerProgressSnapshot::from_bytes_256b(&arr).expect("valid DNPR");
        assert_eq!(seq % 2, 0);
        assert_eq!(snap.status, TrainingStatus::Completed);
        dnam_wasm_dealloc(prog_ptr, PROGRESS_WIRE_BYTES, 64);

        // Verify dnam_wasm_trainer_run_stage_a C-ABI populates result + arena
        let dry_ptr = dnam_wasm_alloc(n * 4, 64);
        let wet_ptr = dnam_wasm_alloc(n * 4, 64);
        assert!(crate::wasm::abi::write_f32_slice(dry_ptr, &dry));
        assert!(crate::wasm::abi::write_f32_slice(wet_ptr, &wet));
        assert_eq!(
            dnam_wasm_trainer_run_stage_a(dry_ptr, dry_ptr, wet_ptr, wet_ptr, n, 48_000),
            0
        );
        assert!(dnam_wasm_result_len() > 0);
        assert!(dnam_wasm_arena_len() > 0);
        dnam_wasm_dealloc(dry_ptr, n * 4, 64);
        dnam_wasm_dealloc(wet_ptr, n * 4, 64);
    }
}
