//! Target-agnostic `EngineCore` wrapping [`DnamHostHandle`] with zero duplicated DSP,
//! ZOH, SPSC control ingress, or Seqlock telemetry logic (`ref[sdk.ts.runtime.dual-target-drivers]`,
//! `ref[sdk.ts.engine.zero-copy-and-async]`, `ref[dsp.ctrl.op-m.spsc-ingress]`,
//! `ref[arch.telemetry.seqlock-publication]`).

use std::sync::{Arc, RwLock, RwLockReadGuard};

use dnam_engine::host::DnamHostHandle;
use dnam_engine::schema::TempoSubdivision;
use dnam_engine::{DynamicDnamEngine, Tier};
use dnam_vm::control::TransportJumpPolicy;
use dnam_vm::graph::RenderMode;
use dnam_vm::math::{BackendKind, detect_best_backend};

use crate::core::container::build_crypto_provider;
use crate::error::{control_err, format_tagged_dnam_error, validation_err};

/// Parses a backend string (`"auto"`, `"scalar"`, `"neon"`, `"arm-sve2"`, `"arm-sme"`, `"x86-simd"`, `"wasm-simd128"`)
/// into a [`BackendKind`].
pub fn parse_backend_kind(backend: &str) -> Result<BackendKind, String> {
    match backend.to_ascii_lowercase().as_str() {
        "auto" | "native" => Ok(detect_best_backend()),
        "scalar" => Ok(BackendKind::Scalar),
        "neon" | "arm_neon" | "arm-neon" | "arm64_neon" => Ok(BackendKind::Neon),
        "arm_sve2" | "arm-sve2" | "armsve2" | "sve2" => Ok(BackendKind::ArmSve2),
        "arm_sme" | "arm-sme" | "armsme" | "sme" => Ok(BackendKind::ArmSme),
        "x86_sse2" | "x86-sse2" | "sse2" => Ok(BackendKind::X86Sse2),
        "x86_sse42" | "x86-sse42" | "sse42" | "sse4.2" => Ok(BackendKind::X86Sse42),
        "x86_avx2_fma" | "x86-avx2-fma" | "avx2" => Ok(BackendKind::X86Avx2Fma),
        "x86_simd" | "x86-simd" => Ok(BackendKind::X86Simd),
        "wasm_simd128" | "wasm-simd128" | "wasm" => Ok(BackendKind::WasmSimd128),
        other => Err(validation_err(format!("Unknown backend kind: '{other}'"))),
    }
}

/// Converts a [`BackendKind`] into its canonical kebab-case TypeScript union label.
pub const fn backend_kind_str(kind: BackendKind) -> &'static str {
    match kind {
        BackendKind::Scalar => "scalar",
        BackendKind::Neon | BackendKind::ArmNeon | BackendKind::ArmSve2 => "neon",
        BackendKind::ArmSme => "arm-sme",
        BackendKind::X86Simd
        | BackendKind::X86Avx2Fma
        | BackendKind::X86Sse42
        | BackendKind::X86Sse2 => "x86-simd",
        BackendKind::WasmSimd128 => "wasm-simd128",
    }
}

/// Converts a [`BackendKind`] into a compact numeric code (`0..=4`) for C-ABI / WASM transport.
pub const fn backend_kind_code(kind: BackendKind) -> u8 {
    match kind {
        BackendKind::Scalar => 0,
        BackendKind::Neon | BackendKind::ArmNeon | BackendKind::ArmSve2 => 1,
        BackendKind::ArmSme => 2,
        BackendKind::X86Simd
        | BackendKind::X86Avx2Fma
        | BackendKind::X86Sse42
        | BackendKind::X86Sse2 => 3,
        BackendKind::WasmSimd128 => 4,
    }
}

/// Decodes a numeric backend code (`0..=4`, or `255` for `"auto"`) into a [`BackendKind`].
pub fn backend_kind_from_code(code: u8) -> Result<BackendKind, String> {
    match code {
        0 => Ok(BackendKind::Scalar),
        1 => Ok(BackendKind::Neon),
        2 => Ok(BackendKind::ArmSme),
        3 => Ok(BackendKind::X86Simd),
        4 => Ok(BackendKind::WasmSimd128),
        255 => Ok(detect_best_backend()),
        other => Err(validation_err(format!("Unknown backend code: {other}"))),
    }
}

pub fn parse_subdivision_opt(
    subdivision: Option<&str>,
) -> Result<Option<TempoSubdivision>, String> {
    match subdivision {
        None | Some("") => Ok(None),
        Some(s) => TempoSubdivision::from_str_label(s)
            .map(Some)
            .ok_or_else(|| validation_err(format!("Unknown tempo subdivision '{s}'"))),
    }
}

pub fn parse_jump_policy(policy: Option<&str>) -> Result<TransportJumpPolicy, String> {
    match policy.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("smooth") | Some("smooth_relock") => {
            Ok(TransportJumpPolicy::SmoothRelock)
        }
        Some("immediate") | Some("immediate_phase_lock") => {
            Ok(TransportJumpPolicy::ImmediatePhaseLock)
        }
        Some(other) => Err(validation_err(format!(
            "Unknown transport jump policy '{other}'"
        ))),
    }
}

/// Number of `f64` elements written by [`EngineCore::telemetry_into_f64`].
pub const TELEMETRY_F64_LEN: usize = 58;

/// Container verification and decryption credentials forwarded from `ModelLoadOptions`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ContainerAuthTrustOptions<'a> {
    pub device_id_hash: Option<&'a str>,
    pub device_secret_32: Option<&'a [u8]>,
    pub trusted_marketplace_pubkey_hex: Option<&'a str>,
}

impl ContainerAuthTrustOptions<'_> {
    #[inline]
    pub const fn is_present(&self) -> bool {
        matches!(self.device_id_hash, Some(s) if !s.is_empty())
            || matches!(self.device_secret_32, Some(s) if !s.is_empty())
            || matches!(self.trusted_marketplace_pubkey_hex, Some(s) if !s.is_empty())
    }
}

/// Parameters for instantiating [`EngineCore`] across N-API and WASM drivers.
#[derive(Debug, Clone, Copy)]
pub struct EngineCreateParams<'a> {
    pub container_bytes: &'a [u8],
    pub tier: u8,
    pub sample_rate_hz: u32,
    pub backend: BackendKind,
    pub max_supported_tier: Option<u8>,
    pub offline_bounce: bool,
    pub maximize_tier_on_bounce: bool,
    pub auth: ContainerAuthTrustOptions<'a>,
}

/// Target-agnostic Rust engine wrapper delegating 100% of DSP, ZOH rescaling, control clamping,
/// preset loading, tempo synchronization, lock-free SPSC control ingress, and wait-free Seqlock
/// telemetry to [`DnamHostHandle`].
#[derive(Debug, Clone)]
pub struct EngineCore {
    pub(crate) host: Arc<RwLock<DnamHostHandle>>,
}

impl EngineCore {
    #[inline]
    fn host(&self) -> RwLockReadGuard<'_, DnamHostHandle> {
        self.host.read().unwrap_or_else(|p| p.into_inner())
    }

    pub fn new(params: EngineCreateParams<'_>) -> Result<Self, String> {
        if params.tier > 3 {
            return Err(validation_err(format!("Invalid tier: {}", params.tier)));
        }
        if let Some(max_t) = params.max_supported_tier
            && max_t > 3
        {
            return Err(validation_err(format!("Invalid maxSupportedTier: {max_t}")));
        }
        let crypto = build_crypto_provider(
            params.auth.device_id_hash,
            params.auth.device_secret_32,
            params.auth.trusted_marketplace_pubkey_hex,
        )?;
        let mut inner = DynamicDnamEngine::from_bytes_owned_with_backend_and_crypto(
            params.container_bytes,
            Tier::from_u8(params.tier),
            params.sample_rate_hz,
            params.backend,
            &crypto,
        )
        .map_err(|e| format_tagged_dnam_error(&e))?;
        if let Some(max_t) = params.max_supported_tier {
            inner.set_max_supported_tier(Tier::from_u8(max_t));
        }
        inner.set_maximize_tier_on_bounce(params.maximize_tier_on_bounce);
        if params.offline_bounce {
            inner.set_offline_bounce(true);
        }
        Ok(Self {
            host: Arc::new(RwLock::new(DnamHostHandle::new(inner))),
        })
    }

    pub fn reload(
        &self,
        container_bytes: &[u8],
        tier: Option<u8>,
        sample_rate_hz: Option<u32>,
        auth: ContainerAuthTrustOptions<'_>,
    ) -> Result<(), String> {
        if let Some(t) = tier
            && t > 3
        {
            return Err(validation_err(format!("Invalid tier: {t}")));
        }
        if !auth.is_present() {
            let host = self.host();
            let target_tier = tier.map_or_else(|| host.tier(), Tier::from_u8);
            let target_sr = sample_rate_hz.unwrap_or_else(|| host.sample_rate_hz());
            return host
                .reload_model_in_place_owned(container_bytes, target_tier, target_sr)
                .map_err(|e| format_tagged_dnam_error(&e));
        }
        let (max_sup, backend, cur_tier, cur_sr, offline_bounce, maximize_tier_on_bounce) = {
            let host = self.host();
            (
                host.max_supported_tier(),
                host.backend_kind(),
                host.tier(),
                host.sample_rate_hz(),
                host.offline_bounce(),
                host.maximize_tier_on_bounce(),
            )
        };
        let target_tier = tier.map_or(cur_tier, Tier::from_u8).min(max_sup);
        let target_sr = sample_rate_hz.unwrap_or(cur_sr);
        let crypto = build_crypto_provider(
            auth.device_id_hash,
            auth.device_secret_32,
            auth.trusted_marketplace_pubkey_hex,
        )?;
        let mut next_engine = DynamicDnamEngine::from_bytes_owned_with_backend_and_crypto(
            container_bytes,
            target_tier,
            target_sr,
            backend,
            &crypto,
        )
        .map_err(|e| format_tagged_dnam_error(&e))?;
        next_engine.set_max_supported_tier(max_sup);
        next_engine.set_maximize_tier_on_bounce(maximize_tier_on_bounce);
        if offline_bounce {
            next_engine.set_offline_bounce(true);
        }
        let next_host = DnamHostHandle::new(next_engine);
        let mut guard = self.host.write().unwrap_or_else(|p| p.into_inner());
        *guard = next_host;
        Ok(())
    }

    #[inline]
    pub fn backend_kind(&self) -> BackendKind {
        self.host().backend_kind()
    }

    #[inline]
    pub fn tier(&self) -> u8 {
        self.host().tier() as u8
    }

    #[inline]
    pub fn set_tier(&self, tier: u8) -> Result<(), String> {
        if tier > 3 {
            return Err(validation_err(format!("Invalid tier: {tier}")));
        }
        self.host().set_tier(Tier::from_u8(tier));
        Ok(())
    }

    #[inline]
    pub fn max_supported_tier(&self) -> u8 {
        self.host().max_supported_tier() as u8
    }

    #[inline]
    pub fn set_max_supported_tier(&self, tier: u8) -> Result<(), String> {
        if tier > 3 {
            return Err(validation_err(format!("Invalid tier: {tier}")));
        }
        self.host().set_max_supported_tier(Tier::from_u8(tier));
        Ok(())
    }

    #[inline]
    pub fn max_available_tier(&self) -> u8 {
        self.host().max_available_tier() as u8
    }

    #[inline]
    pub fn effective_tier(&self) -> u8 {
        self.host().effective_tier() as u8
    }

    #[inline]
    pub fn sample_rate_hz(&self) -> u32 {
        self.host().sample_rate_hz()
    }

    #[inline]
    pub fn set_sample_rate(&self, sample_rate_hz: u32) -> Result<(), String> {
        self.host()
            .set_sample_rate(sample_rate_hz)
            .map_err(|e| format_tagged_dnam_error(&e))
    }

    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.host().latency_samples()
    }

    #[inline]
    pub fn offline_bounce(&self) -> bool {
        self.host().offline_bounce()
    }

    #[inline]
    pub fn set_offline_bounce(&self, enabled: bool) {
        self.host().set_offline_bounce(enabled);
    }

    #[inline]
    pub fn maximize_tier_on_bounce(&self) -> bool {
        self.host().maximize_tier_on_bounce()
    }

    #[inline]
    pub fn set_maximize_tier_on_bounce(&self, enabled: bool) {
        self.host().set_maximize_tier_on_bounce(enabled);
    }

    #[inline]
    pub fn num_controls(&self) -> usize {
        self.host().num_controls()
    }

    #[inline]
    pub fn raw_control_values(&self) -> Vec<f32> {
        self.host().raw_control_values()
    }

    #[inline]
    pub fn clamped_control_values(&self) -> Vec<f32> {
        self.host().clamped_control_values()
    }

    pub fn clamped_control_value(&self, ctrl_idx: usize) -> Result<f32, String> {
        let host = self.host();
        host.clamped_control_value(ctrl_idx).ok_or_else(|| {
            control_err(format!(
                "parameter index {ctrl_idx} out of bounds (num_controls={})",
                host.num_controls()
            ))
        })
    }

    pub fn set_control_value(&self, ctrl_idx: usize, value: f32) -> Result<(), String> {
        let host = self.host();
        let num_controls = host.num_controls();
        if ctrl_idx >= num_controls {
            return Err(control_err(format!(
                "parameter index {ctrl_idx} out of bounds (num_controls={num_controls})"
            )));
        }
        host.set_control_value(ctrl_idx, value);
        Ok(())
    }

    pub fn set_control_immediate(&self, ctrl_idx: usize, value: f32) -> Result<(), String> {
        let host = self.host();
        let num_controls = host.num_controls();
        if ctrl_idx >= num_controls {
            return Err(control_err(format!(
                "parameter index {ctrl_idx} out of bounds (num_controls={num_controls})"
            )));
        }
        host.set_control_immediate(ctrl_idx, value);
        Ok(())
    }

    pub fn set_controls_immediate_batch(&self, updates: &[(usize, f32)]) -> Result<(), String> {
        let host = self.host();
        let num_controls = host.num_controls();
        for &(ctrl_idx, _) in updates {
            if ctrl_idx >= num_controls {
                return Err(control_err(format!(
                    "parameter index {ctrl_idx} out of bounds (num_controls={num_controls})"
                )));
            }
        }
        if !updates.is_empty() {
            host.set_controls_immediate_batch(updates);
        }
        Ok(())
    }

    #[inline]
    pub fn reset_controls_to_defaults(&self) {
        self.host().reset_controls_to_defaults();
    }

    #[inline]
    pub fn reset_to_dc_equilibrium(&self) {
        self.host().reset_to_dc_equilibrium();
    }

    #[inline]
    pub fn bypass_state(&self) -> (bool, bool) {
        self.host().bypass_state()
    }

    #[inline]
    pub fn set_bypass(&self, bypassed: bool, trails: bool) {
        self.host().set_bypass(bypassed, trails);
    }

    #[inline]
    pub fn stereo_width(&self) -> f32 {
        self.host().stereo_width()
    }

    #[inline]
    pub fn set_stereo_width(&self, width: f32) {
        self.host().set_stereo_width(width);
    }

    #[inline]
    pub fn configure_host_mix_and_leveling(
        &self,
        blend_wet: f32,
        output_gain_db: f32,
        apply_unity_leveling: bool,
    ) {
        self.host().configure_host_mix_and_leveling(
            blend_wet,
            output_gain_db,
            apply_unity_leveling,
        );
    }

    #[inline]
    pub fn current_bpm(&self) -> f32 {
        self.host().current_bpm()
    }

    pub fn sync_tempo(
        &self,
        bpm: f32,
        subdivision: Option<&str>,
        fold_octave: bool,
    ) -> Result<usize, String> {
        let sub = parse_subdivision_opt(subdivision)?;
        Ok(self.host().sync_tempo(bpm, sub, fold_octave))
    }

    pub fn register_tap_tempo(
        &self,
        subdivision: Option<&str>,
        fold_octave: bool,
    ) -> Result<(f32, usize), String> {
        let sub = parse_subdivision_opt(subdivision)?;
        Ok(self.host().register_tap_tempo(sub, fold_octave))
    }

    pub fn sync_transport_beat_phase(
        &self,
        beat_pos: f64,
        bpm: f32,
        subdivision_override: Option<&str>,
        phase_offset_q32: u32,
        jump_policy: Option<&str>,
    ) -> Result<u32, String> {
        let sub = parse_subdivision_opt(subdivision_override)?;
        let policy = parse_jump_policy(jump_policy)?;
        Ok(self
            .host()
            .sync_transport_beat_phase(beat_pos, bpm, sub, phase_offset_q32, policy))
    }

    pub fn apply_preset(&self, preset_id: &str) -> Result<(), String> {
        self.host()
            .apply_preset(preset_id)
            .map_err(|e| control_err(format!("{e}")))
    }

    #[inline]
    pub fn process_stereo_in_place(
        &self,
        left_io: &mut [f32],
        right_io: &mut [f32],
    ) -> Result<(), String> {
        if left_io.len() != right_io.len() {
            return Err(validation_err(
                "left and right buffers must have identical length",
            ));
        }
        self.host().process_block_in_place(left_io, right_io);
        Ok(())
    }

    pub fn process_stereo(
        &self,
        left_in: &[f32],
        right_in: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
        block_size: Option<usize>,
    ) -> Result<(), String> {
        let n = left_in.len();
        if right_in.len() != n || left_out.len() != n || right_out.len() != n {
            return Err(validation_err(
                "leftIn, rightIn, leftOut, and rightOut must have identical length",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        self.host()
            .process_block_chunked(left_in, right_in, left_out, right_out, block_size);
        Ok(())
    }

    pub fn process_mono_to_stereo(
        &self,
        mono_in: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
        block_size: Option<usize>,
    ) -> Result<(), String> {
        let n = mono_in.len();
        if left_out.len() != n || right_out.len() != n {
            return Err(validation_err(
                "monoIn, leftOut, and rightOut must have identical length",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        self.host()
            .process_mono_to_stereo_chunked(mono_in, left_out, right_out, block_size);
        Ok(())
    }

    pub fn process_mono(
        &self,
        mono_in: &[f32],
        mono_out: &mut [f32],
        block_size: Option<usize>,
    ) -> Result<(), String> {
        let n = mono_in.len();
        if mono_out.len() != n {
            return Err(validation_err(
                "monoIn and monoOut must have identical length",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        self.host()
            .process_mono_chunked(mono_in, mono_out, block_size);
        Ok(())
    }

    pub fn render_offline_bounce(
        &self,
        left_in: &[f32],
        right_in: &[f32],
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) -> Result<(), String> {
        let n = left_in.len();
        if right_in.len() != n || left_out.len() != n || right_out.len() != n {
            return Err(validation_err(
                "leftIn, rightIn, leftOut, and rightOut must have identical length",
            ));
        }
        self.host()
            .render_offline_bounce(left_in, right_in, left_out, right_out);
        Ok(())
    }

    /// Writes `58` `f64` telemetry & v4.0 ZOH values directly into `out` wait-free with zero heap allocations.
    #[inline]
    pub fn telemetry_into_f64(&self, out: &mut [f64; TELEMETRY_F64_LEN]) {
        let rec = self.host().telemetry_record();
        let snap = rec.snapshot;
        let zoh = rec.zoh;
        out[0] = f64::from(snap.active_tier);
        out[1] = f64::from(backend_kind_code(rec.backend_kind));
        out[2] = f64::from(rec.sample_rate_hz);
        out[3] = f64::from(snap.stereo_out);
        out[4] = f64::from(snap.bypassed);
        out[5] = f64::from(u8::from(rec.trails_enabled));
        out[6] = if matches!(zoh.render_mode, RenderMode::Master) {
            1.0
        } else {
            0.0
        };
        out[7] = f64::from(u8::from(rec.offline_bounce));
        out[8] = f64::from(rec.stereo_width);
        out[9] = f64::from(rec.current_bpm);
        out[10] = f64::from(snap.active_clamp_mask);
        out[11] = f64::from(snap.control_decimation_host);
        out[12] = f64::from(snap.max_op_n_drive);
        out[13] = f64::from(snap.max_pole_radius);
        out[14] = f64::from(snap.max_effective_loop_gain);
        out[15] = f64::from(snap.tail_time_ms);
        for i in 0..4 {
            out[16 + i] = f64::from(snap.z_head[i]);
            out[20 + i] = f64::from(snap.env_states[i]);
        }
        for i in 0..8 {
            out[24 + i] = f64::from(snap.lfo_harmonics[i]);
        }
        for i in 0..16 {
            out[32 + i] = f64::from(snap.clamped_controls[i]);
        }
        out[48] = f64::from(snap.saturation_flags);
        out[49] = zoh.f_s_vm;
        out[50] = zoh.rho_vm;
        out[51] = zoh.m_core as f64;
        out[52] = zoh.os_latency_samples as f64;
        out[53] = zoh.f_s_core;
        out[54] = zoh.rho_core;
        out[55] = zoh.k_ctrl as f64;
        out[56] = f64::from(zoh.inv_k_ctrl_f32);
        out[57] = rec.latency_samples as f64;
    }
}
