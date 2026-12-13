/**
 * Tests for `Engine` audio processing, topologies, `processAsync`, `render`, `bounce`,
 * `stream` (`TransformStream`), and `bypass` state scopes.
 */

import "../node.js";

import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { DnamError, isDnamError } from "../errors.js";
import { withDriver } from "../internal/native/load.js";
import { loadNodeDriverSync, loadNodeWasmDriverSync } from "../internal/native/napi.js";
import { Model } from "../model/model.js";

describe("Engine real-time processing, scopes, async & streaming", () => {
  it.each(["napi", "wasm"] as const)(
    "processes all 4 I/O topologies, in-place buffers, presets, bypass scopes, and telemetry on %s",
    (driverKind) => {
      // verify[sdk.ts.engine.zero-copy-and-async]
      // verify[sdk.ts.engine.streaming-and-render]
      // verify[sdk.ts.api.disposable-scopes]
      const driver = driverKind === "napi" ? loadNodeDriverSync() : loadNodeWasmDriverSync();
      withDriver(driver, () => {
        // 1. 2->2 stereo model
        using stereoModel = Model.reference({
          inputs: 2,
          outputMode: "stereo",
        });
        using engine = stereoModel.createEngine({ sampleRate: 48_000, tier: "full" });
        expect(engine.model).toBe(stereoModel);
        expect(engine.presets.has("warm_slapback")).toBe(true);
        expect(engine.backend.length).toBeGreaterThan(0);
        expect(engine.tier).toBe("full");
        expect(engine.effectiveTier).toBe("full");
        expect(engine.maxAvailableTier).toBe("ultra");
        expect(engine.inputChannels).toBe(2);
        expect(engine.outputChannels).toBe(2);
        expect(engine.latencySamples).toBe(20);

        engine.offlineBounce = true;
        expect(engine.offlineBounce).toBe(true);
        expect(engine.latencySamples).toBe(38);
        engine.offlineBounce = false;
        expect(engine.offlineBounce).toBe(false);
        expect(engine.latencySamples).toBe(20);

        // Verify SONA v5.0 PDC table across 44.1..384 kHz (Live: 20/20/3, Master: 38/32/3)
        for (const [sr, livePdc, masterPdc] of [
          [44_100, 20, 38],
          [48_000, 20, 38],
          [96_000, 20, 38],
          [176_400, 20, 32],
          [192_000, 20, 32],
          [352_800, 3, 3],
          [384_000, 3, 3],
        ] as const) {
          engine.sampleRate = sr;
          engine.offlineBounce = false;
          expect(engine.latencySamples).toBe(livePdc);
          engine.offlineBounce = true;
          expect(engine.latencySamples).toBe(masterPdc);
        }
        engine.offlineBounce = false;
        engine.sampleRate = 48_000;

        engine.maximizeTierOnBounce = false;
        expect(engine.maximizeTierOnBounce).toBe(false);
        engine.maximizeTierOnBounce = true;
        expect(engine.maximizeTierOnBounce).toBe(true);

        engine.maxSupportedTier = "lite";
        expect(engine.maxSupportedTier).toBe("lite");
        expect(engine.effectiveTier).toBe("lite");
        engine.maxSupportedTier = "ultra";
        engine.tier = "full";
        expect(engine.effectiveTier).toBe("full");
        engine.sampleRate = 44_100;
        expect(engine.sampleRate).toBe(44_100);
        engine.sampleRate = 48_000;
        engine.reset();

        const inL = new Float32Array(128).fill(0.25);
        const inR = new Float32Array(128).fill(-0.25);
        const [outL, outR] = engine.process([inL, inR]);
        expect(outL?.length).toBe(128);
        expect(outR?.length).toBe(128);

        // Pre-allocated output buffer (zero-allocation path) & validation checks
        const preL = new Float32Array(128);
        const preR = new Float32Array(128);
        const returned = engine.process([inL, inR], { output: [preL, preR] });
        expect(returned[0]).toBe(preL);
        expect(returned[1]).toBe(preR);
        expect(engine.process(new Float32Array(0))[0]?.length).toBe(0);
        expect(() => engine.process([inL, inR], { output: [preL] })).toThrow(DnamError);
        expect(() =>
          engine.process([inL, inR], { output: [new Float32Array(4), new Float32Array(4)] }),
        ).toThrow(DnamError);

        // In-place stereo processing (`leftOut === leftIn && rightOut === rightIn`)
        const inplaceL = inL.slice();
        const inplaceR = inR.slice();
        engine.process([inplaceL, inplaceR], { output: [inplaceL, inplaceR] });

        // Mono input to stereo model (`1->2`)
        const [m2sL, m2sR] = engine.process(inL);
        expect(m2sL?.length).toBe(128);
        expect(m2sR?.length).toBe(128);

        // Presets, host mix, width
        engine.applyPreset("warm_slapback");
        expect(engine.parameters.get("boost").value).toBe("on");
        expect(() => engine.applyPreset("unknown_preset")).toThrow(DnamError);
        engine.configureHostMix({ blendWet: 0.8, outputGainDb: 0.0, applyUnityLeveling: true });
        engine.stereoWidth = 0.5;
        expect(engine.stereoWidth).toBeCloseTo(0.5, 5);

        // Scoped bypass (`using` + `withBypass`)
        expect(engine.isBypassed).toBe(false);
        {
          using _scope = engine.bypass({ trails: false });
          expect(engine.isBypassed).toBe(true);
          expect(engine.trailsEnabled).toBe(false);
        }
        expect(engine.isBypassed).toBe(false);

        engine.withBypass({ trails: true }, () => {
          expect(engine.isBypassed).toBe(true);
          expect(engine.trailsEnabled).toBe(true);
        });
        expect(engine.isBypassed).toBe(false);

        // 1->1 and 2->1 mono output topologies
        using monoModel = Model.reference({ inputs: 1, outputMode: "mono" });
        using monoEngine = monoModel.createEngine();
        expect(monoEngine.outputChannels).toBe(1);
        const [monoOut1] = monoEngine.process(inL);
        expect(monoOut1?.length).toBe(128);
        const [monoOut2] = monoEngine.process([inL, inR]);
        expect(monoOut2?.length).toBe(128);

        // Offline render & 4x bounce
        const bounced = engine.bounce([inL, inR], { maxTier: true });
        expect(bounced.length).toBe(2);
        expect(bounced[0]?.length).toBe(128);
        const renderedOversampled = engine.render([inL, inR], { oversample: 4, maxTier: false });
        expect(renderedOversampled[0]?.length).toBe(128);

        engine.setBypass(true, { trails: true });
        expect(engine.isBypassed).toBe(true);
        engine.setBypass(false);
        expect(engine.isBypassed).toBe(false);

        const q32ImmediateEighth = engine.syncTransportBeatPhase({
          beatPos: 0.25,
          bpm: 120,
          subdivision: "1/8",
          phaseOffsetQ32: 0,
          jumpPolicy: "immediate",
        });
        expect(q32ImmediateEighth).toBe(0x8000_0000);

        const q32ImmediateOffset = engine.syncTransportBeatPhase({
          beatPos: 0.5,
          bpm: 120,
          subdivision: "1/4",
          phaseOffsetQ32: 0x4000_0000,
          jumpPolicy: "immediate",
        });
        expect(q32ImmediateOffset).toBe(0xc000_0000);

        const q32Smooth = engine.syncTransportBeatPhase({
          beatPos: 0.25,
          bpm: 120,
          subdivision: "1/8",
          phaseOffsetQ32: 0,
          jumpPolicy: "smooth",
        });
        expect(Number.isInteger(q32Smooth)).toBe(true);
        expect(q32Smooth).toBeGreaterThanOrEqual(0);
        expect(q32Smooth).toBeLessThanOrEqual(0xffff_ffff);

        expect(() =>
          engine.syncTransportBeatPhase({
            beatPos: 0.5,
            bpm: 120,
            jumpPolicy: "invalid_policy" as unknown as "smooth",
          }),
        ).toThrow(DnamError);

        const rendered = engine.render([inL, inR], {
          sampleRate: 96_000,
          blockSize: 64,
          reset: true,
        });
        expect(rendered[0]?.length).toBe(128);
        expect(engine.sampleRate).toBe(96_000);

        // Telemetry snapshot
        const snap = engine.telemetry();
        expect(Object.isFrozen(snap)).toBe(true);
        expect(snap.sampleRateHz).toBe(96_000);
        expect(snap.renderMode).toBe("live");
        expect(snap.offlineBounce).toBe(false);
        expect(snap.fsVm).toBe(96_000);
        expect(snap.rhoVm).toBeCloseTo(0.5, 5);
        expect(snap.mCore).toBe(2);
        expect(snap.osLatencySamples).toBe(20);
        expect(snap.fsCore).toBe(192_000);
        expect(snap.kCtrl).toBe(32);
        expect(snap.invKCtrlF32).toBeCloseTo(1 / 32, 5);
        expect(snap.latencySamples).toBe(20);

        // Reload in place
        engine.reload(stereoModel, { tier: "lite", sampleRate: 48_000 });
        expect(engine.tier).toBe("lite");
        expect(engine.sampleRate).toBe(48_000);
      });
    },
  );

  it("executes processAsync on the worker pool, enforces ERR_DNAM_BUSY on concurrent calls, and streams via TransformStream", async () => {
    // verify[sdk.ts.engine.zero-copy-and-async]
    // verify[sdk.ts.engine.streaming-and-render]
    // verify[dsp.ctrl.op-m.spsc-ingress]
    // verify[arch.telemetry.seqlock-publication]
    using model = Model.reference();
    using engine = model.createEngine({ sampleRate: 48_000, tier: "ultra" });
    const inL = new Float32Array(32_768).fill(0.1);
    const inR = new Float32Array(32_768).fill(-0.1);

    const promise = engine.processAsync([inL, inR], { blockSize: 256 });
    let busyErr: unknown;
    try {
      engine.process([inL, inR]);
    } catch (err) {
      busyErr = err;
    }
    expect(isDnamError(busyErr, "ERR_DNAM_BUSY")).toBe(true);

    // Control mutations and wait-free telemetry succeed concurrently without ERR_DNAM_BUSY
    engine.parameters.get("gain").value = 7.5;
    expect(engine.parameters.get("gain").value).toBeCloseTo(7.5, 5);
    engine.applyPreset("warm_slapback");
    expect(engine.tempo.sync({ bpm: 132, subdivision: "1/8" })).toBeGreaterThanOrEqual(1);
    const midTelemetry = engine.telemetry();
    expect(midTelemetry.sampleRateHz).toBe(48_000);
    expect(midTelemetry.currentBpm).toBeCloseTo(132, 4);

    const [asyncL, asyncR] = await promise;
    expect(asyncL?.length).toBe(32_768);
    expect(asyncR?.length).toBe(32_768);

    // Also test processAsync with output buffers & mono model on WASM driver
    const wasmDriver = loadNodeWasmDriverSync();
    await withDriver(wasmDriver, async () => {
      using wasmModel = Model.reference();
      using wasmEngine = wasmModel.createEngine({ sampleRate: 48_000, tier: "lite" });
      const outA = new Float32Array(128);
      const outB = new Float32Array(128);
      const wasmPromise = wasmEngine.processAsync(
        [new Float32Array(128).fill(0.1), new Float32Array(128).fill(-0.1)],
        { output: [outA, outB] },
      );
      wasmEngine.parameters.get("gain").value = 6.5;
      expect(wasmEngine.parameters.get("gain").value).toBeCloseTo(6.5, 4);
      expect(wasmEngine.telemetry().sampleRateHz).toBe(48_000);
      expect(() => wasmEngine.process([new Float32Array(16), new Float32Array(16)])).toThrowError(
        /ERR_DNAM_BUSY|busy/i,
      );
      const [wL, wR] = await wasmPromise;
      expect(wL).toBe(outA);
      expect(wR).toBe(outB);

      using monoWasmModel = Model.reference({ inputs: 1, outputMode: "mono" });
      using monoWasmEngine = monoWasmModel.createEngine();
      const [monoAsync] = await monoWasmEngine.processAsync(new Float32Array(64).fill(0.1));
      expect(monoAsync?.length).toBe(64);
    });

    // AbortSignal support
    const abortCtrl = new AbortController();
    abortCtrl.abort();
    await expect(engine.processAsync([inL, inR], { signal: abortCtrl.signal })).rejects.toThrow();

    // TransformStream
    const chunksIn: Float32Array[][] = [
      [new Float32Array(64).fill(0.1), new Float32Array(64).fill(0.1)],
      [new Float32Array(64).fill(0.2), new Float32Array(64).fill(0.2)],
    ];
    const chunksOut: Float32Array[][] = [];
    const readable = new ReadableStream<Float32Array[]>({
      start(controller) {
        for (const c of chunksIn) {
          controller.enqueue(c);
        }
        controller.close();
      },
    });
    const writable = new WritableStream<Float32Array[]>({
      write(chunk) {
        chunksOut.push(chunk);
      },
    });
    await readable.pipeThrough(engine.stream({ blockSize: 32 })).pipeTo(writable);
    expect(chunksOut.length).toBe(2);
    expect(chunksOut[0]?.[0]?.length).toBe(64);
  });

  it("property: fast-check verifies bounded stereo processing stability, zero-allocation output parity, and telemetry across arbitrary inputs", () => {
    // verify[sdk.ts.engine.zero-copy-and-async]
    // verify[sdk.ts.engine.behavioral-parity]
    using model = Model.reference({ inputs: 2, outputMode: "stereo" });
    using engine = model.createEngine({ sampleRate: 48_000, tier: "lite" });

    fc.assert(
      fc.property(
        fc.array(fc.float({ min: -1.0, max: 1.0, noNaN: true }), { minLength: 16, maxLength: 64 }),
        fc.constantFrom("lite", "full", "pro", "ultra"),
        fc.double({ min: 0.0, max: 1.0, noNaN: true }),
        fc.double({ min: 0.0, max: 9.5, noNaN: true }),
        (samples, tier, width, gain) => {
          const n = samples.length;
          const inL = new Float32Array(samples);
          const inR = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            inR[i] = -(inL[i] ?? 0) * 0.8;
          }

          engine.tier = tier;
          engine.reset();
          engine.stereoWidth = width;
          engine.parameters.get("gain").setValue(gain, { immediate: true });
          const [allocL, allocR] = engine.process([inL, inR]);

          engine.tier = tier;
          engine.reset();
          engine.stereoWidth = width;
          engine.parameters.get("gain").setValue(gain, { immediate: true });
          const preL = new Float32Array(n);
          const preR = new Float32Array(n);
          engine.process([inL, inR], { output: [preL, preR] });

          expect(preL).toEqual(allocL);
          expect(preR).toEqual(allocR);
          for (let i = 0; i < n; i++) {
            expect(Number.isFinite(preL[i])).toBe(true);
            expect(Number.isFinite(preR[i])).toBe(true);
          }
          expect(engine.telemetry().overflowFlags.nonFiniteSanitized).toBe(false);
        },
      ),
      { numRuns: 25 },
    );
  });

  it.each(["napi", "wasm"] as const)(
    "enforces processAsync input snapshot soundness under concurrent JS-thread mutation, positional out overload, and ArrayBuffer transfer on %s",
    async (driverKind) => {
      // verify[sdk.ts.runtime.zero-unsafe]
      // verify[sdk.ts.engine.zero-copy-and-async]
      const driver = driverKind === "napi" ? loadNodeDriverSync() : loadNodeWasmDriverSync();
      await withDriver(driver, async () => {
        using model = Model.reference({ inputs: 2, outputMode: "stereo" });
        using engine = model.createEngine({ sampleRate: 48_000, tier: "lite" });

        const n = 512;
        const origL = new Float32Array(n);
        const origR = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          origL[i] = Math.sin((2 * Math.PI * i) / 64) * 0.4;
          origR[i] = Math.cos((2 * Math.PI * i) / 64) * 0.3;
        }

        engine.reset();
        const [refL, refR] = engine.process([origL, origR]);

        // 1. Concurrent JS-thread mutation of input buffers while processAsync(input, out) is in flight
        engine.reset();
        const mutL = origL.slice();
        const mutR = origR.slice();
        const posOutL = new Float32Array(n);
        const posOutR = new Float32Array(n);
        const inFlight = engine.processAsync([mutL, mutR], [posOutL, posOutR]);
        // Immediately clobber caller's input Float32Arrays on the JS main thread while worker runs
        mutL.fill(999.0);
        mutR.fill(-999.0);
        const returnedOut = await inFlight;
        expect(returnedOut[0]).toBe(posOutL);
        expect(returnedOut[1]).toBe(posOutR);
        expect(posOutL).toEqual(refL);
        expect(posOutR).toEqual(refR);

        // 2. Options { transfer: true } detaches separate input ArrayBuffers and matches reference
        engine.reset();
        const xferL = origL.slice();
        const xferR = origR.slice();
        const xferPromise = engine.processAsync([xferL, xferR], { transfer: true });
        expect(xferL.buffer.detached).toBe(true);
        expect(xferR.buffer.detached).toBe(true);
        expect(xferL.length).toBe(0);
        expect(xferR.length).toBe(0);
        const [xferOutL, xferOutR] = await xferPromise;
        expect(xferOutL).toEqual(refL);
        expect(xferOutR).toEqual(refR);

        // 3. Options { transfer: true } with shared underlying ArrayBuffer (leftIn.buffer === rightIn.buffer)
        engine.reset();
        const sharedBuf = new ArrayBuffer(n * 2 * 4);
        const sharedL = new Float32Array(sharedBuf, 0, n);
        const sharedR = new Float32Array(sharedBuf, n * 4, n);
        sharedL.set(origL);
        sharedR.set(origR);
        const [sharedOutL, sharedOutR] = await engine.processAsync([sharedL, sharedR], {
          transfer: true,
        });
        expect(sharedBuf.detached).toBe(true);
        expect(sharedOutL).toEqual(refL);
        expect(sharedOutR).toEqual(refR);

        // 4. Options { transfer: false } preserves input ArrayBuffers
        engine.reset();
        const keepL = origL.slice();
        const keepR = origR.slice();
        const [keepOutL, keepOutR] = await engine.processAsync([keepL, keepR], {
          transfer: false,
        });
        expect(keepL.buffer.detached).toBe(false);
        expect(keepR.buffer.detached).toBe(false);
        expect(keepOutL).toEqual(refL);
        expect(keepOutR).toEqual(refR);

        // 5. Validation errors for invalid positional `out` channel count or frame length
        await expect(engine.processAsync([origL, origR], [new Float32Array(n)])).rejects.toThrow(
          DnamError,
        );
        await expect(
          engine.processAsync([origL, origR], [new Float32Array(n - 1), new Float32Array(n - 1)]),
        ).rejects.toThrow(DnamError);

        // 6. Pre-dispatch rejection (`ERR_DNAM_BUSY`) with `{ transfer: true }` must NOT detach caller buffers
        engine.reset();
        const busyFirst = engine.processAsync([origL, origR]);
        const busyInL = origL.slice();
        const busyInR = origR.slice();
        await expect(
          engine.processAsync([busyInL, busyInR], { transfer: true }),
        ).rejects.toMatchObject({ code: "ERR_DNAM_BUSY" });
        expect(busyInL.buffer.detached).toBe(false);
        expect(busyInR.buffer.detached).toBe(false);
        await busyFirst;

        // 7. In-place / output-aliased `{ output: [inL, inR], transfer: true }` preserves output ArrayBuffers
        engine.reset();
        const inplaceL = origL.slice();
        const inplaceR = origR.slice();
        const [ipOutL, ipOutR] = await engine.processAsync([inplaceL, inplaceR], {
          output: [inplaceL, inplaceR],
          transfer: true,
        });
        expect(ipOutL).toBe(inplaceL);
        expect(ipOutR).toBe(inplaceR);
        expect(inplaceL.buffer.detached).toBe(false);
        expect(inplaceR.buffer.detached).toBe(false);
        expect(inplaceL).toEqual(refL);
        expect(inplaceR).toEqual(refR);

        // 8. Mono model positional `out` overload (`1 -> 1`) and stereo-to-mono (`2 -> 1`) parity
        using monoModel = Model.reference({ inputs: 1, outputMode: "mono" });
        using monoEngine = monoModel.createEngine({ sampleRate: 48_000, tier: "lite" });
        const [monoRef] = monoEngine.process(origL);
        monoEngine.reset();
        const monoOut = new Float32Array(n);
        const [monoRes] = await monoEngine.processAsync(origL, [monoOut]);
        expect(monoRes).toBe(monoOut);
        expect(monoOut).toEqual(monoRef);

        using stereoToMonoModel = Model.reference({ inputs: 2, outputMode: "mono" });
        using stereoToMonoEngine = stereoToMonoModel.createEngine({
          sampleRate: 48_000,
          tier: "lite",
        });
        const [s2mRef] = stereoToMonoEngine.process([origL, origR]);
        stereoToMonoEngine.reset();
        const [s2mAsync] = await stereoToMonoEngine.processAsync([origL, origR]);
        expect(s2mAsync).toEqual(s2mRef);
      });
    },
  );

  it("property: fast-check verifies processAsync soundness under concurrent input mutation and transfer across arbitrary buffers", async () => {
    // verify[sdk.ts.runtime.zero-unsafe]
    using model = Model.reference({ inputs: 2, outputMode: "stereo" });
    using engine = model.createEngine({ sampleRate: 48_000, tier: "lite" });

    await fc.assert(
      fc.asyncProperty(
        fc.array(fc.float({ min: -1.0, max: 1.0, noNaN: true }), { minLength: 16, maxLength: 64 }),
        fc.boolean(),
        async (samples, useTransfer) => {
          const n = samples.length;
          const origL = new Float32Array(samples);
          const origR = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            origR[i] = -(origL[i] ?? 0) * 0.5;
          }

          engine.reset();
          const [syncL, syncR] = engine.process([origL, origR]);

          engine.reset();
          const asyncInL = origL.slice();
          const asyncInR = origR.slice();
          if (useTransfer) {
            const [outL, outR] = await engine.processAsync([asyncInL, asyncInR], {
              transfer: true,
            });
            expect(asyncInL.buffer.detached).toBe(true);
            expect(asyncInR.buffer.detached).toBe(true);
            expect(outL).toEqual(syncL);
            expect(outR).toEqual(syncR);
          } else {
            const outL = new Float32Array(n);
            const outR = new Float32Array(n);
            const p = engine.processAsync([asyncInL, asyncInR], [outL, outR]);
            asyncInL.fill(42.0);
            asyncInR.fill(-42.0);
            await p;
            expect(outL).toEqual(syncL);
            expect(outR).toEqual(syncR);
          }
        },
      ),
      { numRuns: 20 },
    );
  });
});
