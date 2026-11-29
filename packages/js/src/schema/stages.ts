/**
 * SONA v4.0 Control-Bus, Modal Convolver, Linear Readout, Transport, Delay History, and Tensor
 * Directory interfaces (`ref[sdk.ts.schema.camel-case-codec-parity]`).
 *
 * Zero runtime JS dependencies; validated by native Rust `serde` (`dnam_engine::schema`).
 *
 * @module
 */

/**
 * Control-Bus v4 (`GRA`) configuration (`header.controlBus`).
 */
export interface ControlBusConfig {
  readonly envelopes: number;
  readonly lfoOscillators: number;
  readonly fmInteractionRank: number;
  readonly graHiddenDim: number;
  readonly entmaxPrototypes: number;
  readonly modulationBusDim: number;
  readonly kCtrl44k148k: number;
  readonly microRampFrames: number;
  readonly headTrustRegionRadius: number;
}

/**
 * Early FIR + Orthonormal Kautz Modal Bank convolver configuration (`header.modalConvolver`).
 */
export interface ModalConvolverConfig {
  readonly firTaps: number;
  readonly erSparseTaps: number;
  readonly voicingMorphBases: number;
  readonly kautzModals: number;
  readonly perBankKautzOnset: boolean;
}

/**
 * Learned 48 kHz linear readout leak pole configuration (`header.linearReadout`).
 */
export interface LinearReadoutConfig {
  readonly roPole48k: number;
}

/**
 * Default 16 coprime Schroeder all-pass delay lengths in samples.
 */
export const DEFAULT_ALLPASS_DELAYS: readonly number[] = Object.freeze([
  19, 31, 47, 73, 103, 139, 179, 223, 29, 53, 83, 113, 151, 191, 233, 251,
]);

/**
 * Symmetric coercive `Op-T` Transport configuration (`header.transport`).
 */
export interface TransportConfig {
  readonly delayStorage: string;
  readonly interp: string;
  readonly inlineQuad0Frames: number;
  readonly tzfReferenceTapSamples: number;
  readonly switchXfadeSamples: number;
  readonly allpassDelaysSamples: readonly number[];
  readonly dcBlockerPole: number;
  readonly loopCeiling: number;
  readonly rampRateMaxHz: number;
  readonly sigmaSatCeiling: number;
}

/**
 * Non-RT delay-history buffer capacity declaration (`header.delayHistories[*]`).
 */
export interface DelayHistoryEntry {
  readonly id: string;
  readonly owner: string;
  readonly kind: string;
  readonly introducedTier: string;
  readonly sampleFormat: string;
  readonly referenceSamples: Readonly<Record<string, string>>;
}

/**
 * Tensor slice descriptor in `header.tensorDirectory`.
 */
export interface TensorSliceEntry {
  readonly arena: number;
  readonly dtype: string;
  readonly packing: string | null;
  readonly featureDim: number | null;
  readonly packedLen: number | null;
  readonly shape: readonly number[] | null;
  readonly byteOffset: number;
  readonly byteLength: number;
}
