/**
 * Raw `dnam_capture_worker.wasm` C-ABI export signature and UTF-8 helpers for
 * `packages/js/src/trainer/cpu-fallback.ts`. Zero `node:*` imports.
 *
 * @module
 */

const UTF8_ENCODER = typeof TextEncoder !== "undefined" ? new TextEncoder() : undefined;
const UTF8_DECODER = typeof TextDecoder !== "undefined" ? new TextDecoder() : undefined;

export function encodeUtf8(str: string): Uint8Array {
  return UTF8_ENCODER ? UTF8_ENCODER.encode(str) : Uint8Array.from(str, (c) => c.charCodeAt(0));
}

export function decodeUtf8(bytes: Uint8Array): string {
  if (!UTF8_DECODER) {
    let out = "";
    for (let i = 0; i < bytes.length; i += 1) {
      out += String.fromCharCode(bytes[i] ?? 0);
    }
    return out;
  }
  return UTF8_DECODER.decode(bytes);
}

export interface RawWorkerTrainerExports extends WebAssembly.Exports {
  readonly memory: WebAssembly.Memory;
  dnam_wasm_alloc(size: number, align: number): number;
  dnam_wasm_dealloc(ptr: number, size: number, align: number): void;
  dnam_wasm_last_error_ptr(): number;
  dnam_wasm_last_error_len(): number;
  dnam_wasm_result_ptr(): number;
  dnam_wasm_result_len(): number;
  dnam_wasm_arena_ptr(): number;
  dnam_wasm_arena_len(): number;

  dnam_wasm_trainer_abi_version(): number;
  dnam_wasm_trainer_is_busy(): number;
  dnam_wasm_trainer_reset_busy(): void;
  dnam_wasm_trainer_progress_256b(outPtr: number, outLen: number): number;
  dnam_wasm_trainer_solve_varpro_uplo_u(
    gramPtr: number,
    gramLen: number,
    rhsPtr: number,
    rhsLen: number,
    dim: number,
    channels: number,
    ridge: number,
    outPtr: number,
    outLen: number,
  ): number;
  dnam_wasm_trainer_reconstruct_ozaki_and_solve_varpro(
    split64Ptr: number,
    split64Len: number,
    colScalesPtr: number,
    colScalesLen: number,
    dim: number,
    channels: number,
    ridge: number,
    outPtr: number,
    outLen: number,
  ): number;
  dnam_wasm_trainer_eval_dnam_bin_loss(
    dbinPtr: number,
    dbinLen: number,
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
    sampleRateHz: number,
    outLossPtr: number,
  ): number;
  dnam_wasm_trainer_run_stage_a(
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
    sampleRateHz: number,
  ): number;
  dnam_wasm_trainer_solve_batch(
    specJsonPtr: number,
    specJsonLen: number,
    audioPtr: number,
    audioLen: number,
  ): number;
  dnam_wasm_trainer_eval_booster_shard(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    isStereo: number,
    chunkFrames: number,
    sampleRateHz: number,
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
  ): number;
  dnam_wasm_trainer_eval_afars_setting_shard(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    isStereo: number,
    sampleRateHz: number,
    stemIndex: number,
    shardFlags: number,
    numControls: number,
    maxIters: number,
    uNormPtr: number,
    uNormLen: number,
    switchOptsPtr: number,
    switchOptsLen: number,
    targetIdsPtr: number,
    targetIdsLen: number,
    dryLPtr: number,
    dryRPtr: number,
    wetLPtr: number,
    wetRPtr: number,
    numFrames: number,
  ): number;
  dnam_wasm_trainer_assemble_afars_from_ctlc(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    numControls: number,
    switchCtrlMask: number,
    ctlcPtr: number,
    ctlcLen: number,
  ): number;
  dnam_wasm_trainer_apply_canonical_step(
    dbinPtr: number,
    dbinLen: number,
    tier: number,
    isStereo: number,
    stepSize: number,
    gradsPtr: number,
    gradsLen: number,
  ): number;
}
