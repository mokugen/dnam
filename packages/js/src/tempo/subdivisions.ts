/**
 * Musical tempo subdivision types, ZOH rescaling parameters, and calibration inversion results
 * (`ref[sdk.ts.model.containers-and-gram]`, `ref[dsp.tempo.physical-inversion]`).
 *
 * @module
 */

import type { RenderMode } from "../types.js";

/**
 * SONA v4.0 Two-Domain Zero-Order Hold (ZOH) sample-rate rescaled parameters (`ref[dsp.zoh.ctrl-stride]`).
 */
export interface ZohParams {
  readonly referenceRateHz: number;
  readonly sampleRateHostHz: number;
  readonly renderMode: RenderMode;
  readonly fsVm: number;
  readonly rhoVm: number;
  readonly mCore: number;
  readonly osLatencySamples: number;
  readonly fsCore: number;
  readonly rhoCore: number;
  readonly kCtrl: number;
  readonly invKCtrlF32: number;
}

/**
 * Result of `subdivisionPhase(...)` (`Q0.32` phase and unit phasor `[cosPhi, sinPhi]`).
 */
export interface SubdivisionPhaseResult {
  readonly phaseQ32: number;
  readonly cosPhi: number;
  readonly sinPhi: number;
}

/**
 * Result of 32-step binary-search physical tempo calibration inversion (`invertTempoCalibration`).
 */
export interface TempoCalibrationResult {
  readonly physicalF32: number;
  readonly normalizedF32: number;
  readonly realizedValue: number;
  readonly residual: number;
  readonly searchSteps: number;
}
