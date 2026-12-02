/**
 * Top-level `.dnam` `ModelHeader` interface, `SchemaVersion`, and bijective
 * `decodeHeader` / `encodeHeader` functions backed by native Rust `serde` validation
 * (`ref[sdk.ts.schema.camel-case-codec-parity]`).
 *
 * Zero runtime JS dependencies (`0 KB` validator bundle).
 *
 * @module
 */

import { DnamError } from "../errors.js";
import { deepFreeze } from "../internal/freeze.js";
import { getActiveDriver } from "../internal/native/load.js";
import { canonicalJson } from "./canonical-json.js";
import { camelToWireObject, pruneRustSkipSerializingIf, wireToCamelObject } from "./case-codec.js";
import type { IoConfig, SlimmableTiersConfig } from "./io.js";
import type { ParameterDescriptor, Preset } from "./parameters.js";
import type { ModelMetadata } from "./signatures.js";
import type {
  ControlBusConfig,
  DelayHistoryEntry,
  LinearReadoutConfig,
  ModalConvolverConfig,
  TensorSliceEntry,
  TransportConfig,
} from "./stages.js";

/**
 * Parsed semantic version (`major.minor.patch`) of the `.dnam` container schema.
 */
export interface SchemaVersion {
  readonly major: number;
  readonly minor: number;
  readonly patch: number;
  readonly semver: string;
  readonly isSupported: boolean;
}

/**
 * Parses a semantic version string (`"major.minor.patch"` or `"major.minor"`) by delegating
 * directly to `dnam_engine::schema::SchemaVersion::parse` in Rust.
 */
export function parseSchemaVersion(versionStr: string): SchemaVersion {
  const [major, minor, patch, isSupported] = getActiveDriver().parseSchemaVersion(versionStr);
  return Object.freeze({
    major,
    minor,
    patch,
    semver: `${String(major)}.${String(minor)}.${String(patch)}`,
    isSupported,
  });
}

/**
 * Validated, deeply frozen camelCase `.dnam` JSON header (`ModelHeader`).
 */
export interface ModelHeader {
  readonly version: string;
  readonly containerKind: "dnam" | "preview" | string;
  readonly architecture: string;
  readonly sampleRateTrainHz: number;
  readonly metadata: ModelMetadata;
  readonly userMetadata: Readonly<Record<string, unknown>>;
  readonly stemUserMetadata: Readonly<Record<string, unknown>>;
  readonly ioConfig: IoConfig;
  readonly slimmableTiers: SlimmableTiersConfig;
  readonly controlsSchema: readonly ParameterDescriptor[];
  readonly presets: readonly Preset[];
  readonly controlBus: ControlBusConfig;
  readonly modalConvolver: ModalConvolverConfig;
  readonly linearReadout: LinearReadoutConfig;
  readonly transport: TransportConfig;
  readonly delayHistories: readonly DelayHistoryEntry[];
  readonly tensorDirectory: Readonly<Record<string, TensorSliceEntry>>;
}

function setDefaultIfMissing(rec: Record<string, unknown>, key: string, value: unknown): void {
  if (!(key in rec)) {
    rec[key] = value;
  }
}

function normalizeMetadataCamel(meta: unknown): void {
  if (meta === null || typeof meta !== "object") {
    return;
  }
  const mRec = meta as Record<string, unknown>;
  setDefaultIfMissing(mRec, "distributionPolicy", null);
  const sigs = mRec["signatures"];
  if (sigs === null || typeof sigs !== "object") {
    return;
  }
  const sigsRec = sigs as Record<string, unknown>;
  setDefaultIfMissing(sigsRec, "tierArenaSha256", null);
  const rcpt = sigsRec["marketplaceReceipt"];
  if (rcpt !== null && typeof rcpt === "object") {
    setDefaultIfMissing(rcpt as Record<string, unknown>, "buyerTierArenaSha256", null);
  }
}

function normalizeCalibrationCamel(calRec: Record<string, unknown>): void {
  setDefaultIfMissing(calRec, "lobattoPhysicalAnchors", null);
  setDefaultIfMissing(calRec, "conditionalPhysicalAnchors", []);
  setDefaultIfMissing(calRec, "tempoSyncDefaultSubdivision", null);
}

function normalizeControlsCamel(ctrls: unknown): void {
  if (!Array.isArray(ctrls)) {
    return;
  }
  for (const ctrl of ctrls) {
    if (ctrl === null || typeof ctrl !== "object") {
      continue;
    }
    const cRec = ctrl as Record<string, unknown>;
    setDefaultIfMissing(cRec, "conditionalBounds", []);
    setDefaultIfMissing(cRec, "representedSwitchOptions", null);
    if (!("calibration" in cRec) || cRec["calibration"] === null) {
      cRec["calibration"] = null;
    } else if (typeof cRec["calibration"] === "object") {
      normalizeCalibrationCamel(cRec["calibration"] as Record<string, unknown>);
    }
  }
}

function normalizeOptionalNullableFields(camel: Record<string, unknown>): void {
  setDefaultIfMissing(camel, "stemUserMetadata", {});
  setDefaultIfMissing(camel, "delayHistories", []);
  normalizeMetadataCamel(camel["metadata"]);
  normalizeControlsCamel(camel["controlsSchema"]);
  const tiers = camel["slimmableTiers"];
  if (tiers !== null && typeof tiers === "object") {
    const tiersRec = tiers as Record<string, unknown>;
    for (const tierKey of ["lite", "full", "pro", "ultra"]) {
      const tierObj = tiersRec[tierKey];
      if (tierObj !== null && typeof tierObj === "object") {
        setDefaultIfMissing(tierObj as Record<string, unknown>, "fidelityProfile", null);
      }
    }
  }
  const tdir = camel["tensorDirectory"];
  if (tdir !== null && typeof tdir === "object") {
    for (const sl of Object.values(tdir as Record<string, unknown>)) {
      if (sl !== null && typeof sl === "object") {
        const slRec = sl as Record<string, unknown>;
        for (const ok of ["packing", "featureDim", "packedLen", "shape"]) {
          setDefaultIfMissing(slRec, ok, null);
        }
      }
    }
  }
}

/**
 * Decodes a snake_case `.dnam` wire JSON string (or camelCase/snake_case object) into a
 * native-`serde`-validated, deeply frozen camelCase `ModelHeader`
 * (`ref[sdk.ts.schema.camel-case-codec-parity]`).
 *
 * @example
 * ```ts
 * const header = decodeHeader(wireJsonString);
 * console.log(header.metadata.name, header.ioConfig.outputMode);
 * ```
 */
export function decodeHeader(wireJsonOrObject: string | Record<string, unknown>): ModelHeader {
  let wireJson: string;
  if (typeof wireJsonOrObject === "string") {
    wireJson = wireJsonOrObject;
  } else if (wireJsonOrObject !== null && typeof wireJsonOrObject === "object") {
    const wireObj = camelToWireObject(wireJsonOrObject) as Record<string, unknown>;
    pruneRustSkipSerializingIf(wireObj);
    wireJson = JSON.stringify(wireObj);
  } else {
    throw new DnamError("ERR_DNAM_VALIDATION", "Expected JSON string or object for decodeHeader");
  }

  const normalizedWireJson = getActiveDriver().validateAndNormalizeHeader(wireJson);
  const parsedWire = JSON.parse(normalizedWireJson) as Record<string, unknown>;
  const camelObj = wireToCamelObject(parsedWire) as Record<string, unknown>;
  normalizeOptionalNullableFields(camelObj);
  return deepFreeze(camelObj as unknown as ModelHeader);
}

/**
 * Validates and encodes a camelCase `ModelHeader` into its canonical snake_case `.dnam` wire
 * JSON string via native Rust `serde` (`ref[sdk.ts.schema.camel-case-codec-parity]`).
 */
export function encodeHeader(header: ModelHeader): string {
  const wireObj = camelToWireObject(header) as Record<string, unknown>;
  pruneRustSkipSerializingIf(wireObj);
  return getActiveDriver().validateAndNormalizeHeader(JSON.stringify(wireObj));
}

/**
 * Serializes a `ModelHeader` (or wire JSON string) to canonical RFC 8785 JCS UTF-8 text
 * (`ref[sec.jcs.immutable-header-digest]`).
 */
export function headerToJcs(
  headerOrWireJson: ModelHeader | string,
  options?: { readonly projectImmutable?: boolean },
): string {
  const wireJson =
    typeof headerOrWireJson === "string" ? headerOrWireJson : encodeHeader(headerOrWireJson);
  return canonicalJson(wireJson, options);
}
