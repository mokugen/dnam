/**
 * Curated exports for `@dnam-project/dnam/schema` (`ref[sdk.ts.layout.curated-exports]`,
 * `ref[sdk.ts.schema.camel-case-codec-parity]`).
 *
 * @module
 */

export {
  type CanonicalJsonOptions,
  canonicalJson,
} from "./canonical-json.js";
export {
  camelToSnakeKey,
  camelToWireObject,
  pruneRustSkipSerializingIf,
  snakeToCamelKey,
  wireToCamelObject,
} from "./case-codec.js";
export {
  type FidelityAdvisoryCallout,
  type FidelityAdvisoryReport,
  type FidelityAdvisorySeverity,
  fidelityAdvisorySeverities,
  type TierArtifactsFidelity,
  type TierDynamicsFidelity,
  type TierFidelityProfile,
  type TierModulationAmFidelity,
  type TierPitchMotionFidelity,
  type TierRepeatabilityFidelity,
  type TierStereoFidelity,
  type TierToneFidelity,
  type TierWaveshapeFidelity,
} from "./fidelity.js";
export {
  decodeHeader,
  encodeHeader,
  headerToJcs,
  type ModelHeader,
  parseSchemaVersion,
  type SchemaVersion,
} from "./header.js";
export {
  type BlendMode,
  blendModes,
  type IoConfig,
  type LevelingConfig,
  type LevelingMetric,
  levelingMetrics,
  type ModelCapabilities,
  type SlimmableTiersConfig,
  type TierProfile,
} from "./io.js";
export {
  type CalibrationRole,
  type ConditionalSelector,
  calibrationRoles,
  type ParameterCalibration,
  type ParameterDescriptor,
  type ParameterKind,
  type ParameterUiHints,
  type Preset,
  parameterKinds,
  type StructuredConditionalBound,
  type StructuredConditionalCurve,
} from "./parameters.js";
export type {
  AuthorizedDevice,
  CreatorSignature,
  DatasetProvenance,
  DistributionPolicy,
  MarketplaceReceipt,
  ModelMetadata,
  ModelSignatures,
  OemDeviceCertificate,
  RoyaltySplit,
} from "./signatures.js";
export {
  type ControlBusConfig,
  DEFAULT_ALLPASS_DELAYS,
  type DelayHistoryEntry,
  type LinearReadoutConfig,
  type ModalConvolverConfig,
  type TensorSliceEntry,
  type TransportConfig,
} from "./stages.js";
