/**
 * Unit tests for `src/trainer/shared-progress.ts` (`SharedArrayBuffer` arena layout,
 * `256 B` `DNPR` seqlock reader/writer, and `crossOriginIsolated` capability detection).
 */

import { describe, expect, it } from "vitest";
import {
  computeSharedArenaLayout,
  createSharedArenaViews,
  DNPR_MAGIC,
  DNPR_WIRE_BYTES,
  DNPR_WIRE_WORDS,
  DNPR_WORD_MAGIC,
  DNPR_WORD_SEQ,
  decodeSimpleProgress256b,
  encodeSimpleProgress256b,
  isSharedTrainerMemorySupported,
  readTrainerProgressSeqlock,
  writeTrainerProgressSeqlock,
} from "./shared-progress.js";

describe("trainer/shared-progress SAB arena & DNPR seqlock", () => {
  it("detects crossOriginIsolated shared memory support accurately", () => {
    const g = globalThis as Record<string, unknown>;
    const prev = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = false;
      expect(isSharedTrainerMemorySupported()).toBe(false);

      g["crossOriginIsolated"] = true;
      expect(isSharedTrainerMemorySupported()).toBe(true);
    } finally {
      g["crossOriginIsolated"] = prev;
    }
  });

  it("encodes, writes, reads, and validates 256 B DNPR seqlock snapshots", () => {
    const packet = encodeSimpleProgress256b({
      seq: 10,
      statusCode: 1,
      phaseCode: 3,
      activeTierCode: 2,
      progressPermille: 455,
      step: 12,
      totalSteps: 40,
      stageStep: 3,
      stageTotalSteps: 6,
      bestLoss: 0.0125,
    });
    expect(packet.byteLength).toBe(DNPR_WIRE_BYTES);

    const decoded = decodeSimpleProgress256b(packet);
    expect(decoded).not.toBeNull();
    expect(decoded?.statusCode).toBe(1);
    expect(decoded?.phaseCode).toBe(3);
    expect(decoded?.activeTierCode).toBe(2);
    expect(decoded?.progressPermille).toBe(455);
    expect(decoded?.step).toBe(12);
    expect(decoded?.totalSteps).toBe(40);
    expect(decoded?.bestLoss).toBeCloseTo(0.0125, 5);

    expect(decodeSimpleProgress256b(packet.subarray(0, 64))).toBeNull();
    const oddPacket = packet.slice();
    oddPacket[0] = 3;
    expect(decodeSimpleProgress256b(oddPacket)).toBeNull();

    const sabWords = new Int32Array(new SharedArrayBuffer(DNPR_WIRE_BYTES));
    writeTrainerProgressSeqlock(sabWords, packet);
    const readBack = readTrainerProgressSeqlock(sabWords);
    expect(readBack).not.toBeNull();
    if (readBack) {
      const parsed = decodeSimpleProgress256b(readBack);
      expect(parsed?.progressPermille).toBe(455);
    }

    // Odd sequence rejects torn read; bad magic rejects uninitialized read.
    Atomics.store(sabWords, DNPR_WORD_SEQ, 7);
    expect(readTrainerProgressSeqlock(sabWords)).toBeNull();

    Atomics.store(sabWords, DNPR_WORD_SEQ, 8);
    Atomics.store(sabWords, DNPR_WORD_MAGIC, DNPR_MAGIC ^ 1);
    expect(readTrainerProgressSeqlock(sabWords)).toBeNull();
    expect(readTrainerProgressSeqlock(new Int32Array(4))).toBeNull();
    expect(DNPR_WIRE_WORDS).toBe(64);
  });

  it("computes 64 B-aligned shared arena offsets and binds typed views", () => {
    const layout = computeSharedArenaLayout(1024, 16, 2048);
    expect(layout.ctrlOffset % 64).toBe(0);
    expect(layout.dnprOffset % 64).toBe(0);
    expect(layout.resultsOffset % 64).toBe(0);
    expect(layout.dryLOffset % 64).toBe(0);
    expect(layout.dbinPayloadsOffset % 64).toBe(0);
    expect(layout.totalBytes % 64).toBe(0);

    const g = globalThis as Record<string, unknown>;
    const prev = g["crossOriginIsolated"];
    try {
      g["crossOriginIsolated"] = true;
      const views = createSharedArenaViews(1024, 16, 2048);
      expect(views.buffer).toBeInstanceOf(SharedArrayBuffer);
      expect(views.results.length).toBe(16);
      expect(views.dryL.length).toBe(1024);

      g["crossOriginIsolated"] = false;
      const fallbackViews = createSharedArenaViews(512, 8, 1024);
      expect(fallbackViews.buffer).toBeInstanceOf(ArrayBuffer);
    } finally {
      g["crossOriginIsolated"] = prev;
    }
  });
});
