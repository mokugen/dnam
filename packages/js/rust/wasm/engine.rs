//! WASM `EngineCore` lifecycle and zero-copy real-time audio processing exports
//! (`ref[sdk.ts.engine.zero-copy-and-async]`, `ref[sdk.ts.runtime.zero-unsafe]`,
//! `ref[sdk.ts.web-audio.realtime-bridge]`).

use crate::core::engine::{
    ContainerAuthTrustOptions, EngineCore, EngineCreateParams, TELEMETRY_F64_LEN,
    backend_kind_code, backend_kind_from_code,
};
use crate::error::validation_err;
use crate::wasm::abi::{
    insert_engine, read_bytes, read_f32_vec, read_opt_bytes, read_opt_str, read_str, read_struct,
    read_u32_vec, remove_engine, set_error, with_engine, with_engine_mut, with_f32_1_in_1_out,
    with_f32_1_in_2_out, with_f32_2_in_2_out, with_f32_2_mut, with_f32_mut, with_f64_mut,
    write_f32,
};

#[derive(
    Debug,
    Clone,
    Copy,
    zerocopy::FromBytes,
    zerocopy::KnownLayout,
    zerocopy::Immutable,
    zerocopy::Unaligned,
)]
#[repr(C)]
struct WasmEngineCreateArgs {
    container_ptr: zerocopy::little_endian::U32,
    container_len: zerocopy::little_endian::U32,
    sample_rate_hz: zerocopy::little_endian::U32,
    device_id_ptr: zerocopy::little_endian::U32,
    device_id_len: zerocopy::little_endian::U32,
    device_secret_ptr: zerocopy::little_endian::U32,
    device_secret_len: zerocopy::little_endian::U32,
    marketplace_pk_ptr: zerocopy::little_endian::U32,
    marketplace_pk_len: zerocopy::little_endian::U32,
    max_supported_tier: zerocopy::little_endian::I32,
    tier: u8,
    backend_code: u8,
    offline_bounce: u8,
    maximize_tier_on_bounce: u8,
}

const _: () = assert!(core::mem::size_of::<WasmEngineCreateArgs>() == 44);
const _: () = assert!(core::mem::offset_of!(WasmEngineCreateArgs, max_supported_tier) == 36);
const _: () = assert!(core::mem::offset_of!(WasmEngineCreateArgs, tier) == 40);
const _: () = assert!(core::mem::offset_of!(WasmEngineCreateArgs, maximize_tier_on_bounce) == 43);

#[derive(
    Debug,
    Clone,
    Copy,
    zerocopy::FromBytes,
    zerocopy::KnownLayout,
    zerocopy::Immutable,
    zerocopy::Unaligned,
)]
#[repr(C)]
struct WasmEngineReloadArgs {
    container_ptr: zerocopy::little_endian::U32,
    container_len: zerocopy::little_endian::U32,
    sample_rate_hz: zerocopy::little_endian::U32,
    tier: zerocopy::little_endian::I32,
    device_id_ptr: zerocopy::little_endian::U32,
    device_id_len: zerocopy::little_endian::U32,
    device_secret_ptr: zerocopy::little_endian::U32,
    device_secret_len: zerocopy::little_endian::U32,
    marketplace_pk_ptr: zerocopy::little_endian::U32,
    marketplace_pk_len: zerocopy::little_endian::U32,
}

const _: () = assert!(core::mem::size_of::<WasmEngineReloadArgs>() == 40);
const _: () = assert!(core::mem::offset_of!(WasmEngineReloadArgs, tier) == 12);
const _: () = assert!(core::mem::offset_of!(WasmEngineReloadArgs, marketplace_pk_len) == 36);

#[derive(
    Debug,
    Clone,
    Copy,
    zerocopy::FromBytes,
    zerocopy::KnownLayout,
    zerocopy::Immutable,
    zerocopy::Unaligned,
)]
#[repr(C)]
struct WasmTransportBeatPhaseArgs {
    beat_pos: zerocopy::little_endian::F64,
    bpm: zerocopy::little_endian::F32,
    phase_offset_q32: zerocopy::little_endian::U32,
}

const _: () = assert!(core::mem::size_of::<WasmTransportBeatPhaseArgs>() == 16);
const _: () = assert!(core::mem::offset_of!(WasmTransportBeatPhaseArgs, beat_pos) == 0);
const _: () = assert!(core::mem::offset_of!(WasmTransportBeatPhaseArgs, bpm) == 8);
const _: () = assert!(core::mem::offset_of!(WasmTransportBeatPhaseArgs, phase_offset_q32) == 12);

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_create(args_ptr: usize) -> u32 {
    let Some(args) = read_struct::<WasmEngineCreateArgs>(args_ptr) else {
        set_error("[DNAM-VALIDATION] invalid engine create args pointer".to_string());
        return 0;
    };
    let backend = match backend_kind_from_code(args.backend_code) {
        Ok(b) => b,
        Err(msg) => {
            set_error(msg);
            return 0;
        }
    };
    let bytes = read_bytes(
        args.container_ptr.get() as usize,
        args.container_len.get() as usize,
    );
    let id_opt = match read_opt_str(
        args.device_id_ptr.get() as usize,
        args.device_id_len.get() as usize,
    ) {
        Ok(s) => s,
        Err(msg) => {
            set_error(msg);
            return 0;
        }
    };
    let mut sec_opt = read_opt_bytes(
        args.device_secret_ptr.get() as usize,
        args.device_secret_len.get() as usize,
    );
    let mkt_opt = match read_opt_str(
        args.marketplace_pk_ptr.get() as usize,
        args.marketplace_pk_len.get() as usize,
    ) {
        Ok(s) => s,
        Err(msg) => {
            if let Some(ref mut sec) = sec_opt {
                sec.fill(0);
            }
            set_error(msg);
            return 0;
        }
    };
    let max_sup = args.max_supported_tier.get();
    let max_tier = if max_sup >= 0 {
        Some(max_sup as u8)
    } else {
        None
    };
    let res = EngineCore::new(EngineCreateParams {
        container_bytes: &bytes,
        tier: args.tier,
        sample_rate_hz: args.sample_rate_hz.get(),
        backend,
        max_supported_tier: max_tier,
        offline_bounce: args.offline_bounce != 0,
        maximize_tier_on_bounce: args.maximize_tier_on_bounce != 0,
        auth: ContainerAuthTrustOptions {
            device_id_hash: id_opt.as_deref(),
            device_secret_32: sec_opt.as_deref(),
            trusted_marketplace_pubkey_hex: mkt_opt.as_deref(),
        },
    });
    if let Some(ref mut sec) = sec_opt {
        sec.fill(0);
    }
    match res {
        Ok(engine) => insert_engine(engine),
        Err(msg) => {
            set_error(msg);
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_free(handle: u32) {
    remove_engine(handle);
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_reload(handle: u32, args_ptr: usize) -> i32 {
    let Some(args) = read_struct::<WasmEngineReloadArgs>(args_ptr) else {
        return set_error("[DNAM-VALIDATION] invalid engine reload args pointer".to_string());
    };
    let bytes = read_bytes(
        args.container_ptr.get() as usize,
        args.container_len.get() as usize,
    );
    let id_opt = match read_opt_str(
        args.device_id_ptr.get() as usize,
        args.device_id_len.get() as usize,
    ) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let mut sec_opt = read_opt_bytes(
        args.device_secret_ptr.get() as usize,
        args.device_secret_len.get() as usize,
    );
    let mkt_opt = match read_opt_str(
        args.marketplace_pk_ptr.get() as usize,
        args.marketplace_pk_len.get() as usize,
    ) {
        Ok(s) => s,
        Err(msg) => {
            if let Some(ref mut sec) = sec_opt {
                sec.fill(0);
            }
            return set_error(msg);
        }
    };
    let tier_val = args.tier.get();
    let tier_opt = if tier_val >= 0 {
        Some(tier_val as u8)
    } else {
        None
    };
    let sr_val = args.sample_rate_hz.get();
    let sr_opt = if sr_val > 0 { Some(sr_val) } else { None };
    let res_opt = with_engine_mut(handle, |engine| {
        engine.reload(
            &bytes,
            tier_opt,
            sr_opt,
            ContainerAuthTrustOptions {
                device_id_hash: id_opt.as_deref(),
                device_secret_32: sec_opt.as_deref(),
                trusted_marketplace_pubkey_hex: mkt_opt.as_deref(),
            },
        )
    });
    if let Some(ref mut sec) = sec_opt {
        sec.fill(0);
    }
    let Some(res) = res_opt else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_backend_code(handle: u32) -> u8 {
    with_engine(handle, |engine| backend_kind_code(engine.backend_kind())).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_tier(handle: u32) -> u8 {
    with_engine(handle, EngineCore::tier).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_tier(handle: u32, tier: u8) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| engine.set_tier(tier)) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_max_supported_tier(handle: u32) -> u8 {
    with_engine(handle, EngineCore::max_supported_tier).unwrap_or(3)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_max_supported_tier(handle: u32, tier: u8) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| engine.set_max_supported_tier(tier)) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_max_available_tier(handle: u32) -> u8 {
    with_engine(handle, EngineCore::max_available_tier).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_effective_tier(handle: u32) -> u8 {
    with_engine(handle, EngineCore::effective_tier).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_sample_rate(handle: u32) -> u32 {
    with_engine(handle, EngineCore::sample_rate_hz).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_sample_rate(handle: u32, sample_rate_hz: u32) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| engine.set_sample_rate(sample_rate_hz)) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_latency_samples(handle: u32) -> u32 {
    with_engine(handle, |engine| engine.latency_samples() as u32).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_offline_bounce(handle: u32) -> u8 {
    with_engine(handle, |engine| u8::from(engine.offline_bounce())).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_offline_bounce(handle: u32, enabled: u8) {
    let _ = with_engine_mut(handle, |engine| engine.set_offline_bounce(enabled != 0));
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_maximize_tier_on_bounce(handle: u32) -> u8 {
    with_engine(handle, |engine| u8::from(engine.maximize_tier_on_bounce())).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_maximize_tier_on_bounce(handle: u32, enabled: u8) {
    let _ = with_engine_mut(handle, |engine| {
        engine.set_maximize_tier_on_bounce(enabled != 0);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_num_controls(handle: u32) -> u32 {
    with_engine(handle, |engine| engine.num_controls() as u32).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_raw_controls_into(
    handle: u32,
    out_ptr: usize,
    len: usize,
) -> i32 {
    let Some(ok) = with_engine(handle, |engine| {
        let src = engine.raw_control_values();
        with_f32_mut(out_ptr, len, |out| {
            let n = src.len().min(out.len());
            out[..n].copy_from_slice(&src[..n]);
        })
        .is_some()
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    if ok {
        0
    } else {
        set_error("[DNAM-VALIDATION] invalid out_ptr".to_string())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_clamped_controls_into(
    handle: u32,
    out_ptr: usize,
    len: usize,
) -> i32 {
    let Some(ok) = with_engine(handle, |engine| {
        let src = engine.clamped_control_values();
        with_f32_mut(out_ptr, len, |out| {
            let n = src.len().min(out.len());
            out[..n].copy_from_slice(&src[..n]);
        })
        .is_some()
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    if ok {
        0
    } else {
        set_error("[DNAM-VALIDATION] invalid out_ptr".to_string())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_clamped_control_value(
    handle: u32,
    ctrl_idx: usize,
    out_ptr: usize,
) -> i32 {
    if out_ptr == 0 {
        return set_error("[DNAM-VALIDATION] null pointer".to_string());
    }
    let Some(res) = with_engine(handle, |engine| engine.clamped_control_value(ctrl_idx)) else {
        return set_error("[DNAM-VALIDATION] null pointer".to_string());
    };
    match res {
        Ok(v) => {
            if !write_f32(out_ptr, v) {
                return set_error("[DNAM-VALIDATION] invalid out_ptr".to_string());
            }
            0
        }
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_control_value(
    handle: u32,
    ctrl_idx: usize,
    value: f32,
) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| engine.set_control_value(ctrl_idx, value))
    else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_control_immediate(
    handle: u32,
    ctrl_idx: usize,
    value: f32,
) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| {
        engine.set_control_immediate(ctrl_idx, value)
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_controls_immediate_batch(
    handle: u32,
    indices_ptr: usize,
    values_ptr: usize,
    len: usize,
) -> i32 {
    let indices = read_u32_vec(indices_ptr, len);
    let values = read_f32_vec(values_ptr, len);
    let pairs: Vec<(usize, f32)> = indices
        .into_iter()
        .zip(values)
        .map(|(i, v)| (i as usize, v))
        .collect();
    let Some(res) = with_engine_mut(handle, |engine| engine.set_controls_immediate_batch(&pairs))
    else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_reset_controls_to_defaults(handle: u32) {
    let _ = with_engine(handle, EngineCore::reset_controls_to_defaults);
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_reset(handle: u32) {
    let _ = with_engine(handle, EngineCore::reset_to_dc_equilibrium);
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_bypass_state(handle: u32) -> u8 {
    with_engine(handle, |engine| {
        let (b, t) = engine.bypass_state();
        u8::from(b) | (u8::from(t) << 1)
    })
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_bypass(handle: u32, bypassed: u8, trails: u8) {
    let _ = with_engine_mut(handle, |engine| {
        engine.set_bypass(bypassed != 0, trails != 0);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_stereo_width(handle: u32) -> f32 {
    with_engine(handle, EngineCore::stereo_width).unwrap_or(1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_set_stereo_width(handle: u32, width: f32) {
    let _ = with_engine_mut(handle, |engine| engine.set_stereo_width(width));
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_configure_host_mix(
    handle: u32,
    blend_wet: f32,
    output_gain_db: f32,
    apply_unity_leveling: u8,
) {
    let _ = with_engine_mut(handle, |engine| {
        engine.configure_host_mix_and_leveling(
            blend_wet,
            output_gain_db,
            apply_unity_leveling != 0,
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_current_bpm(handle: u32) -> f32 {
    with_engine(handle, EngineCore::current_bpm).unwrap_or(120.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_sync_tempo(
    handle: u32,
    bpm: f32,
    sub_ptr: usize,
    sub_len: usize,
    fold_octave: u8,
) -> i32 {
    let sub_opt = match read_opt_str(sub_ptr, sub_len) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let Some(res) = with_engine_mut(handle, |engine| {
        engine.sync_tempo(bpm, sub_opt.as_deref(), fold_octave != 0)
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(c) => c as i32,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_register_tap_tempo(
    handle: u32,
    sub_ptr: usize,
    sub_len: usize,
    fold_octave: u8,
    out_bpm_ptr: usize,
) -> i32 {
    if out_bpm_ptr == 0 {
        return set_error("[DNAM-VALIDATION] null pointer".to_string());
    }
    let sub_opt = match read_opt_str(sub_ptr, sub_len) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let Some(res) = with_engine_mut(handle, |engine| {
        engine.register_tap_tempo(sub_opt.as_deref(), fold_octave != 0)
    }) else {
        return set_error("[DNAM-VALIDATION] null pointer".to_string());
    };
    match res {
        Ok((bpm, count)) => {
            if !write_f32(out_bpm_ptr, bpm) {
                return set_error("[DNAM-VALIDATION] invalid out_bpm_ptr".to_string());
            }
            count as i32
        }
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_sync_transport_beat_phase(
    handle: u32,
    args_ptr: usize,
    sub_ptr: usize,
    sub_len: usize,
    policy_ptr: usize,
    policy_len: usize,
) -> i32 {
    let Some(args) = read_struct::<WasmTransportBeatPhaseArgs>(args_ptr) else {
        return set_error("[DNAM-VALIDATION] invalid transport sync args pointer".to_string());
    };
    let sub_opt = match read_opt_str(sub_ptr, sub_len) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let policy_opt = match read_opt_str(policy_ptr, policy_len) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let Some(res) = with_engine_mut(handle, |engine| {
        engine.sync_transport_beat_phase(
            args.beat_pos.get(),
            args.bpm.get(),
            sub_opt.as_deref(),
            args.phase_offset_q32.get(),
            policy_opt.as_deref(),
        )
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(q32) => {
            let bytes = q32.to_le_bytes();
            crate::wasm::abi::set_result(bytes.to_vec())
        }
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_apply_preset(
    handle: u32,
    preset_ptr: usize,
    preset_len: usize,
) -> i32 {
    let preset_id = match read_str(preset_ptr, preset_len) {
        Ok(s) => s,
        Err(msg) => return set_error(msg),
    };
    let Some(res) = with_engine_mut(handle, |engine| engine.apply_preset(&preset_id)) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_process_stereo_in_place(
    handle: u32,
    left_io_ptr: usize,
    right_io_ptr: usize,
    num_samples: usize,
) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| {
        with_f32_2_mut(
            left_io_ptr,
            right_io_ptr,
            num_samples,
            |left_io, right_io| engine.process_stereo_in_place(left_io, right_io),
        )
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    let Some(res) = res else {
        return set_error("[DNAM-VALIDATION] invalid audio buffer pointers".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_process_stereo(
    handle: u32,
    left_in_ptr: usize,
    right_in_ptr: usize,
    left_out_ptr: usize,
    right_out_ptr: usize,
    num_samples: usize,
    block_size: usize,
) -> i32 {
    let bs = if block_size > 0 {
        Some(block_size)
    } else {
        None
    };
    let Some(res) = with_engine_mut(handle, |engine| {
        with_f32_2_in_2_out(
            left_in_ptr,
            right_in_ptr,
            left_out_ptr,
            right_out_ptr,
            num_samples,
            |left_in, right_in, left_out, right_out| {
                engine.process_stereo(left_in, right_in, left_out, right_out, bs)
            },
        )
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    let Some(res) = res else {
        return set_error("[DNAM-VALIDATION] invalid audio buffer pointers".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_process_mono_to_stereo(
    handle: u32,
    mono_in_ptr: usize,
    left_out_ptr: usize,
    right_out_ptr: usize,
    num_samples: usize,
    block_size: usize,
) -> i32 {
    let bs = if block_size > 0 {
        Some(block_size)
    } else {
        None
    };
    let Some(res) = with_engine_mut(handle, |engine| {
        with_f32_1_in_2_out(
            mono_in_ptr,
            left_out_ptr,
            right_out_ptr,
            num_samples,
            |mono_in, left_out, right_out| {
                engine.process_mono_to_stereo(mono_in, left_out, right_out, bs)
            },
        )
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    let Some(res) = res else {
        return set_error("[DNAM-VALIDATION] invalid audio buffer pointers".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_process_mono(
    handle: u32,
    mono_in_ptr: usize,
    mono_out_ptr: usize,
    num_samples: usize,
    block_size: usize,
) -> i32 {
    let bs = if block_size > 0 {
        Some(block_size)
    } else {
        None
    };
    let Some(res) = with_engine_mut(handle, |engine| {
        with_f32_1_in_1_out(
            mono_in_ptr,
            mono_out_ptr,
            num_samples,
            |mono_in, mono_out| engine.process_mono(mono_in, mono_out, bs),
        )
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    let Some(res) = res else {
        return set_error("[DNAM-VALIDATION] invalid audio buffer pointers".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_render_offline_bounce(
    handle: u32,
    left_in_ptr: usize,
    right_in_ptr: usize,
    left_out_ptr: usize,
    right_out_ptr: usize,
    num_samples: usize,
) -> i32 {
    let Some(res) = with_engine_mut(handle, |engine| {
        with_f32_2_in_2_out(
            left_in_ptr,
            right_in_ptr,
            left_out_ptr,
            right_out_ptr,
            num_samples,
            |left_in, right_in, left_out, right_out| {
                engine.render_offline_bounce(left_in, right_in, left_out, right_out)
            },
        )
    }) else {
        return set_error("[DNAM-VALIDATION] null EngineCore pointer".to_string());
    };
    let Some(res) = res else {
        return set_error("[DNAM-VALIDATION] invalid audio buffer pointers".to_string());
    };
    match res {
        Ok(()) => 0,
        Err(msg) => set_error(msg),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dnam_wasm_engine_telemetry_into(
    handle: u32,
    out_ptr: usize,
    out_len: usize,
) -> i32 {
    if out_ptr == 0 {
        return set_error("[DNAM-VALIDATION] null pointer".to_string());
    }
    if out_len < TELEMETRY_F64_LEN {
        return set_error(validation_err(format!(
            "telemetry_into requires {TELEMETRY_F64_LEN} f64 slots, got {out_len}"
        )));
    }
    let Some(ok) = with_engine(handle, |engine| {
        with_f64_mut(out_ptr, TELEMETRY_F64_LEN, |out_slice| {
            let Ok(out_arr) = <&mut [f64; TELEMETRY_F64_LEN]>::try_from(out_slice) else {
                return false;
            };
            engine.telemetry_into_f64(out_arr);
            true
        })
        .unwrap_or(false)
    }) else {
        return set_error("[DNAM-VALIDATION] null pointer".to_string());
    };
    if ok {
        0
    } else {
        set_error(validation_err("telemetry_into length mismatch"))
    }
}
