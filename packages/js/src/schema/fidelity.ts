/**
 * Non-blocking `8-Domain UATT` perceptual fidelity telemetry (`TierFidelityProfile`) and
 * progressive plain-English creator advisory interfaces (`FidelityAdvisoryReport`)
 * (`ref[sdk.ts.schema.camel-case-codec-parity]`, `ref[qual.advisory.non-blocking]`).
 *
 * @module
 */

/** Domain 1 spectral balance across `Zone 0..3` input levels. */
export interface TierToneFidelity {
  readonly ltasMaxDb: number;
  readonly zoneWorstDb: number;
  readonly zoneRmsDb: readonly [number, number, number, number];
  readonly worstErbHz: number;
}

/** Domain 2 narrowband harmonics and `5-View` signed waveform asymmetry. */
export interface TierWaveshapeFidelity {
  readonly harmFineDb: number;
  readonly skewAmpErr: number;
  readonly skewSlopeErr: number;
}

/** Domain 3 ERBlet dynamics envelope and Zone-3 peak crest factor. */
export interface TierDynamicsFidelity {
  readonly envRmsDb: number;
  readonly crestErrDb: number;
}

/** Domain 4 amplitude modulation and fuzz sputter texture. */
export interface TierModulationAmFidelity {
  readonly amSlowDb: number;
  readonly amRoughDb: number;
}

/** Domain 5 pitch, static detune, and spectral sweep motion (`Spin ±`). */
export interface TierPitchMotionFidelity {
  readonly fmVibCents: number;
  readonly fmDetuneCents: number;
  readonly spin2dDb: number;
}

/** Domain 6 stereo spatial field (`IC`, Zone-0 `Tail_IC`, `IPD/ITD`, `ILD`, `ILD_mod`). */
export interface TierStereoFidelity {
  readonly icErr: number;
  readonly tailIcErr: number;
  readonly ipdErr: number;
  readonly ildStatDb: number;
  readonly ildModDb: number;
}

/** Domain 8 out-of-band and Zwicker-masked aliasing artifacts. */
export interface TierArtifactsFidelity {
  readonly subsonicDb: number;
  readonly aliasZwickerDb: number;
  readonly aliasPeakHz: number;
  readonly ultrasonicDb: number;
}

/** Label-free `R = 3` hardware repeatability baseline. */
export interface TierRepeatabilityFidelity {
  readonly phaseCoherence: number;
  readonly envRepeatDb: number;
}

/**
 * Canonical `.dnam` JCS `TierFidelityProfile` (`schema_version = 1`).
 *
 * Informational telemetry only — `meetsReferenceProfile === false` never blocks signing,
 * container loading, or publishing.
 */
export interface TierFidelityProfile {
  readonly schemaVersion: number;
  readonly tone: TierToneFidelity;
  readonly waveshape: TierWaveshapeFidelity;
  readonly dynamics: TierDynamicsFidelity;
  readonly modulationAm: TierModulationAmFidelity;
  readonly pitchMotion: TierPitchMotionFidelity;
  readonly stereo: TierStereoFidelity;
  readonly phaseLockDb: number;
  readonly artifacts: TierArtifactsFidelity;
  readonly repeatability: TierRepeatabilityFidelity;
  readonly meetsReferenceProfile: boolean;
}

/** Non-blocking creator advisory callout severities (`"info" | "notice" | "advisory"`). */
export const fidelityAdvisorySeverities = ["info", "notice", "advisory"] as const;

/** Non-blocking creator advisory callout severity union. */
export type FidelityAdvisorySeverity = (typeof fidelityAdvisorySeverities)[number];

/** Plain-English creator advisory callout emitted for a diverged perceptual domain. */
export interface FidelityAdvisoryCallout {
  readonly domain: string;
  readonly severity: FidelityAdvisorySeverity;
  readonly title: string;
  readonly message: string;
  readonly metricValue: number;
  readonly referenceValue: number;
  readonly actionHint?: string | null;
}

/**
 * Non-blocking progressive plain-English creator advisory report (`schema_version = 1`,
 * `ref[qual.advisory.non-blocking]`).
 */
export interface FidelityAdvisoryReport {
  readonly schemaVersion: number;
  readonly meetsReferenceProfile: boolean;
  readonly hasHardwareRepeatabilityNotice?: boolean | null;
  readonly callouts: readonly FidelityAdvisoryCallout[];
  readonly domains?: TierFidelityProfile | null;
}
