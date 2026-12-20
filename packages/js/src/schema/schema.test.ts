/**
 * Tests for `@dnam-project/dnam/schema` camelCase codec, RFC 8785 JCS round-trip parity against
 * Rust `DnamJsonHeader`, and exhaustive `DnamError` variant mapping.
 */

import "../node.js";

import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { DnamError, type ErrorCode, fromNativeError, isDnamError } from "../errors.js";
import { withDriver } from "../internal/native/load.js";
import {
  getTestingBindings,
  loadNodeDriverSync,
  loadNodeWasmDriverSync,
} from "../internal/native/napi.js";
import { immutableHeaderSha256 } from "../provenance/verify.js";
import { camelToWireObject, wireToCamelObject } from "./case-codec.js";
import {
  canonicalJson,
  DEFAULT_ALLPASS_DELAYS,
  decodeHeader,
  encodeHeader,
  headerToJcs,
  parseSchemaVersion,
  type TierFidelityProfile,
} from "./index.js";

describe("schema & error parity", () => {
  it.each(["default", "full"] as const)(
    "round-trips Rust %s DnamJsonHeader through camelCase ModelHeader to byte-identical JCS",
    (kind) => {
      // verify[sdk.ts.schema.camel-case-codec-parity]
      // verify[sdk.ts.api.resources-and-data]
      const testing = getTestingBindings();
      const rustJson = testing.testingReferenceHeaderJson(kind);
      const header = decodeHeader(rustJson);

      expect(Object.isFrozen(header)).toBe(true);
      expect(Object.isFrozen(header.metadata)).toBe(true);
      expect(Object.isFrozen(header.ioConfig)).toBe(true);

      expect(header.slimmableTiers.lite.strips).toBe(1);
      expect(header.slimmableTiers.lite.stereoLanes).toBe(8);
      expect(header.slimmableTiers.lite.varproCols).toBe(30);
      expect(header.slimmableTiers.lite.coupledBiquadsPerCh).toBe(24);
      expect(header.slimmableTiers.lite.tReflectionTaps).toBe(16);
      expect(header.slimmableTiers.lite.transportLines).toBe(4);
      expect(header.slimmableTiers.lite.arenaEndByteOffset).toBe(15_552);
      expect(header.slimmableTiers.full.varproCols).toBe(58);
      expect(header.slimmableTiers.full.arenaEndByteOffset).toBe(18_624);
      expect(header.slimmableTiers.pro.varproCols).toBe(114);
      expect(header.slimmableTiers.pro.arenaEndByteOffset).toBe(24_320);
      expect(header.slimmableTiers.ultra.varproCols).toBe(226);
      expect(header.slimmableTiers.ultra.coupledBiquadsPerCh).toBe(192);
      expect(header.slimmableTiers.ultra.tReflectionTaps).toBe(64);
      expect(header.slimmableTiers.ultra.transportLines).toBe(16);
      expect(header.slimmableTiers.ultra.arenaEndByteOffset).toBe(35_264);

      expect(header.controlBus).toEqual({
        envelopes: 4,
        lfoOscillators: 4,
        maxTargets: 128,
        maxSwitchRows: 9,
        maxCurves1d: 20,
        maxTerms1d: 128,
        maxCliques: 4,
        maxCliqueTerms: 32,
        maxDynTerms: 80,
        zHeadModes: 8,
        kCtrl44k148k: 16,
        microRampFrames: 4,
      });

      const reencodedJson = encodeHeader(header);
      const rustJcs = canonicalJson(rustJson);
      const tsJcs = headerToJcs(header);
      expect(tsJcs).toBe(rustJcs);

      const rustImmutableJcs = canonicalJson(rustJson, { projectImmutable: true });
      const tsImmutableJcs = headerToJcs(header, { projectImmutable: true });
      expect(tsImmutableJcs).toBe(rustImmutableJcs);

      expect(immutableHeaderSha256(header)).toBe(immutableHeaderSha256(rustJson));
      expect(decodeHeader(reencodedJson)).toEqual(header);

      // Also verify JCS canonicalization via WASM driver matches
      const wasmDriver = loadNodeWasmDriverSync();
      withDriver(wasmDriver, () => {
        expect(wasmDriver.canonicalizeJcs(reencodedJson, false, false)).toBe(rustJcs);
        expect(wasmDriver.canonicalizeJcs(reencodedJson, true, false)).toBe(rustImmutableJcs);
        expect(immutableHeaderSha256(header)).toBe(immutableHeaderSha256(rustJson));
      });
    },
  );

  it("maps every Rust DnamError variant exhaustively to its exact ErrorCode", () => {
    // verify[sdk.ts.errors.coded-error]
    const testing = getTestingBindings();
    const expectedCodes: Readonly<Record<string, ErrorCode>> = {
      BufferTooSmall: "ERR_DNAM_CONTAINER",
      InvalidMagic: "ERR_DNAM_CONTAINER",
      UnsupportedVersion: "ERR_DNAM_CONTAINER",
      HeaderCapacityExceeded: "ERR_DNAM_CONTAINER",
      Crc32cMismatch: "ERR_DNAM_CONTAINER",
      InvalidSampleRate: "ERR_DNAM_SAMPLE_RATE",
      InvalidControlIndex: "ERR_DNAM_PARAMETER",
      CryptoVerificationFailed: "ERR_DNAM_PROVENANCE",
      EncryptedArenaRequiresDeviceKey: "ERR_DNAM_PROVENANCE",
      PreviewContainerRejected: "ERR_DNAM_PROVENANCE",
      UnalignedOffset: "ERR_DNAM_VALIDATION",
      InvalidJsonHeader: "ERR_DNAM_VALIDATION",
      SchemaValidationError: "ERR_DNAM_VALIDATION",
    };

    const variantNames = testing.testingErrorVariantNames();
    expect(new Set(variantNames)).toEqual(new Set(Object.keys(expectedCodes)));

    for (const name of variantNames) {
      const expectedCode = expectedCodes[name];
      let caught: unknown;
      try {
        testing.testingRaiseErrorVariant(name);
      } catch (err) {
        caught = fromNativeError(err);
      }
      expect(isDnamError(caught, expectedCode)).toBe(true);
      if (isDnamError(caught)) {
        expect(caught.message.startsWith("[DNAM-")).toBe(false);
        expect(Object.isFrozen(caught.detail)).toBe(true);
      }
    }

    expect(isDnamError(new Error("plain"))).toBe(false);
    const paramErr = new DnamError("ERR_DNAM_PARAMETER", "bad knob", { parameterId: "gain" });
    expect(isDnamError(paramErr, "ERR_DNAM_PARAMETER")).toBe(true);
    expect(isDnamError(paramErr, "ERR_DNAM_CONTAINER")).toBe(false);
    expect(fromNativeError(paramErr)).toBe(paramErr);
  });

  it("validates SchemaVersion and canonical JCS via native Rust serde on both N-API and WASM drivers", () => {
    // verify[sdk.ts.schema.camel-case-codec-parity]
    // verify[sdk.ts.api.literal-unions-and-options]
    for (const driver of [loadNodeDriverSync(), loadNodeWasmDriverSync()]) {
      withDriver(driver, () => {
        const v50 = parseSchemaVersion("5.0.0");
        expect(v50.semver).toBe("5.0.0");
        expect(v50.isSupported).toBe(true);
        expect(parseSchemaVersion("5.0").semver).toBe("5.0.0");
        expect(parseSchemaVersion("1.1.0").isSupported).toBe(false);
        expect(parseSchemaVersion("2.0.0").isSupported).toBe(false);
        expect(parseSchemaVersion("3.0.0").isSupported).toBe(false);
        expect(parseSchemaVersion("4.0.0").isSupported).toBe(false);
        expect(() => parseSchemaVersion("bad")).toThrow(DnamError);
        expect(() => parseSchemaVersion("1.x.0")).toThrow(DnamError);

        expect(() => decodeHeader("{bad json")).toThrow(DnamError);
        expect(() => decodeHeader({ unknownField: 123 })).toThrow(DnamError);
        const legacyRefJson = getTestingBindings().testingReferenceHeaderJson("default");
        for (const retiredTierField of [
          "validation_esr_db",
          "early_fir_taps",
          "er_sparse_taps",
          "kautz_modes",
          "feature_bus_dim",
          "tiles",
          "channels",
          "tank_lines",
          "head_svd_rank",
        ]) {
          const legacyRef = JSON.parse(legacyRefJson) as {
            slimmable_tiers: { lite: Record<string, unknown> };
          };
          legacyRef.slimmable_tiers.lite[retiredTierField] = 8;
          expect(() => decodeHeader(legacyRef)).toThrow(DnamError);
        }
        for (const retiredRootField of ["modal_convolver", "linear_readout"]) {
          const legacyRoot = JSON.parse(legacyRefJson) as Record<string, unknown>;
          legacyRoot[retiredRootField] = {};
          expect(() => decodeHeader(legacyRoot)).toThrow(DnamError);
        }
        for (const retiredControlBusField of [
          "gra_hidden_dim",
          "entmax_prototypes",
          "head_trust_region_radius",
          "fm_interaction_rank",
          "modulation_bus_dim",
        ]) {
          const legacyBus = JSON.parse(legacyRefJson) as {
            control_bus: Record<string, unknown>;
          };
          legacyBus.control_bus[retiredControlBusField] = 8;
          expect(() => decodeHeader(legacyBus)).toThrow(DnamError);
        }

        // Canonical JCS edge cases & DEFAULT_ALLPASS_DELAYS
        expect(canonicalJson({ b: -0, a: [true, false, null] })).toBe(
          '{"a":[true,false,null],"b":0}',
        );
        expect(() => canonicalJson(Number.NaN)).toThrow(DnamError);
        expect(DEFAULT_ALLPASS_DELAYS).toHaveLength(16);
      });
    }
  });

  it("preserves Rust <-> TS <-> WASM JCS parity for omitted and populated TierFidelityProfile", () => {
    // verify[sdk.ts.schema.camel-case-codec-parity]
    // verify[qual.advisory.non-blocking]
    const testing = getTestingBindings();
    const referenceJson = testing.testingReferenceHeaderJson("default");
    const sampleProfile: TierFidelityProfile = {
      schemaVersion: 1,
      tone: {
        ltasMaxDb: 1.35,
        zoneWorstDb: 2.1,
        zoneRmsDb: [1.8, 2.1, 0.4, 0.5],
        worstErbHz: 2800,
      },
      waveshape: {
        harmFineDb: 1.9,
        skewAmpErr: 0.73,
        skewSlopeErr: 0.21,
      },
      dynamics: {
        envRmsDb: 0.9,
        crestErrDb: 0.45,
      },
      modulationAm: {
        amSlowDb: 0.3,
        amRoughDb: 1.8,
      },
      pitchMotion: {
        fmVibCents: 22,
        fmDetuneCents: 1.5,
        spin2dDb: 0.12,
      },
      stereo: {
        icErr: 0.04,
        tailIcErr: 0.17,
        ipdErr: 0.03,
        ildStatDb: 0.2,
        ildModDb: 5.6,
      },
      phaseLockDb: -120,
      artifacts: {
        subsonicDb: 0,
        aliasZwickerDb: 13.4,
        aliasPeakHz: 7300,
        ultrasonicDb: 0,
      },
      repeatability: {
        phaseCoherence: 0.12,
        envRepeatDb: 1.4,
      },
      meetsReferenceProfile: false,
    };

    const jcsOmittedByDriver: string[] = [];
    const jcsPopulatedByDriver: string[] = [];
    for (const driver of [loadNodeDriverSync(), loadNodeWasmDriverSync()]) {
      withDriver(driver, () => {
        const omittedHeader = decodeHeader(referenceJson);
        expect(omittedHeader.slimmableTiers.lite.fidelityProfile).toBeNull();
        const omittedWire = encodeHeader(omittedHeader);
        expect(omittedWire).not.toContain("fidelity_profile");
        const omittedJcs = headerToJcs(omittedHeader, { projectImmutable: true });
        expect(omittedJcs).toBe(canonicalJson(referenceJson, { projectImmutable: true }));
        expect(immutableHeaderSha256(omittedHeader)).toBe(immutableHeaderSha256(referenceJson));
        jcsOmittedByDriver.push(omittedJcs);

        const populatedHeader = {
          ...omittedHeader,
          slimmableTiers: {
            ...omittedHeader.slimmableTiers,
            lite: {
              ...omittedHeader.slimmableTiers.lite,
              fidelityProfile: sampleProfile,
            },
          },
        };
        const populatedWire = encodeHeader(populatedHeader);
        expect(populatedWire).toContain('"spin_2d_db"');
        expect(populatedWire).toContain('"meets_reference_profile":false');
        const decodedPopulated = decodeHeader(populatedWire);
        expect(decodedPopulated.slimmableTiers.lite.fidelityProfile).toEqual(sampleProfile);
        expect(decodedPopulated.slimmableTiers.full.fidelityProfile).toBeNull();
        const populatedJcs = headerToJcs(decodedPopulated, { projectImmutable: true });
        expect(populatedJcs).toBe(canonicalJson(populatedWire, { projectImmutable: true }));
        expect(immutableHeaderSha256(decodedPopulated)).toBe(immutableHeaderSha256(populatedWire));
        jcsPopulatedByDriver.push(populatedJcs);
      });
    }
    expect(jcsOmittedByDriver[0]).toBe(jcsOmittedByDriver[1]);
    expect(jcsPopulatedByDriver[0]).toBe(jcsPopulatedByDriver[1]);
    expect(jcsPopulatedByDriver[0]).not.toBe(jcsOmittedByDriver[0]);
  });

  it("property: fast-check verifies camelCase/snakeCase codec, SchemaVersion, and JCS header roundtrips", () => {
    // verify[sdk.ts.schema.camel-case-codec-parity]
    const baseHeader = decodeHeader(getTestingBindings().testingReferenceHeaderJson("default"));

    fc.assert(
      fc.property(
        fc.string({ minLength: 1, maxLength: 32 }),
        fc.string({ minLength: 1, maxLength: 24 }),
        fc.constant(48_000),
        (name, author, sampleRateTrainHz) => {
          const modified: typeof baseHeader = {
            ...baseHeader,
            sampleRateTrainHz,
            metadata: {
              ...baseHeader.metadata,
              name,
              author,
            },
          };
          const wireJson = encodeHeader(modified);
          const roundtripped = decodeHeader(wireJson);
          expect(roundtripped).toEqual(modified);
          expect(headerToJcs(roundtripped)).toBe(canonicalJson(wireJson));
          expect(immutableHeaderSha256(roundtripped)).toBe(immutableHeaderSha256(wireJson));
        },
      ),
      { numRuns: 30 },
    );

    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 5 }),
        fc.integer({ min: 0, max: 5 }),
        fc.integer({ min: 0, max: 20 }),
        (major, minor, patch) => {
          const v = parseSchemaVersion(`${String(major)}.${String(minor)}.${String(patch)}`);
          expect(v.major).toBe(major);
          expect(v.minor).toBe(minor);
          expect(v.patch).toBe(patch);
          expect(v.isSupported).toBe(major === 5 && minor === 0);
        },
      ),
      { numRuns: 40 },
    );

    fc.assert(
      fc.property(
        fc.dictionary(
          fc.constantFrom("gain_db", "delay_ms", "user_key"),
          fc.double({ min: -100, max: 100, noNaN: true }),
        ),
        (controlsDict) => {
          const raw = {
            sample_rate_train_hz: 48_000,
            presets: [{ preset_id: "p1", name: "P1", controls: controlsDict }],
          };
          const camel = wireToCamelObject(raw);
          const backToSnake = camelToWireObject(camel);
          expect(backToSnake).toEqual(raw);
        },
      ),
      { numRuns: 30 },
    );
  });
});
