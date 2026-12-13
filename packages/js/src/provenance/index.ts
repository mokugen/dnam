/**
 * Curated exports for `@dnam-project/dnam/provenance` (`ADR-0031`,
 * `ref[sdk.ts.layout.curated-exports]`, `ref[sdk.ts.provenance.security-and-drm]`).
 *
 * @module
 */

export {
  buildDme1Header,
  buildDmu1Frame,
  type Dau2EnvelopeSpec,
  type DecodedDau2Envelope,
  decodeDau2,
  encodeDau2,
  encodeHpkeSlots,
  encodeRecipientKeyIds,
  encodeRecordDirectory,
  type HpkeSlotEntry,
  parseDme1Plaintext,
  parseDmu1Frame,
  parseHpkeSlots,
  parseRecipientKeyIds,
  parseRecordDirectory,
} from "./dau2.js";
export {
  bytesToHex,
  compositePublicKey,
  compositeSign,
  hexToBytes,
  hmacSha256Hex,
  hybridKemPublicKey,
  SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
  SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
  SUITE_SIG_SLH_DSA_SHAKE_192S,
  sha256Hex,
  slhDsa192sPublicKey,
  slhDsa192sSign,
} from "./keys.js";
export {
  computePreviewWindow,
  type PreviewSwitchSpec,
  validatePreviewSwitchOptions,
} from "./preview.js";
export {
  chacha20XorArena,
  type SealOptions,
  seal,
  type UnsealOptions,
  unseal,
  type WrappedDeviceCek,
  wrapDeviceCek,
} from "./seal.js";
export {
  buildCreatorSigningMessage,
  buildMarketplaceSigningMessage,
  buildOemCertV3SigningMessage,
  signCreatorHeader,
  signDeviceCertificate,
  signMarketplaceReceipt,
  validateRoyaltySplits,
  verifyDeviceCertificate,
} from "./sign.js";
export {
  type AnticloneAction,
  enforcePolicy,
  evaluateAnticlonePolicy,
  immutableHeaderSha256,
  type VerificationResult,
  type VerifyOptions,
  verify,
} from "./verify.js";
export {
  applyGaugeWatermark,
  applyTardosWatermark,
  deriveWatermarkSeed,
  extractCabinetFingerprint,
  extractStructuralHash,
  generateTardosCode,
  scoreTardosWatermark,
  structuralCosineSimilarity,
  type WatermarkSeedSpec,
} from "./watermark.js";
