/**
 * Model metadata, dataset provenance, distribution policy, suite-agile post-quantum signatures
 * (RFC 10073 `MLDSA87-ECDSA-P384-SHA384`), marketplace receipts, and `SLH-DSA-SHAKE-192s` OEM
 * device certificates (`ADR-0031`, `ref[sdk.ts.schema.camel-case-codec-parity]`,
 * `ref[sdk.ts.provenance.security-and-drm]`).
 *
 * Zero runtime JS dependencies; validated by native Rust `serde` (`dnam_engine::schema`).
 *
 * @module
 */

import type { ProtectionProfile } from "../types.js";

/**
 * Creator-signed distribution and OEM hardware exclusivity policy (`metadata.distributionPolicy`).
 */
export interface DistributionPolicy {
  readonly allowedProtectionProfiles: readonly ProtectionProfile[];
  readonly allowedOemVendors: readonly string[];
}

/**
 * Factory-provisioned V3 OEM hardware attestation certificate binding a device's `1,665 B`
 * hybrid `ML-KEM-1024 + P-384` recipient public key to the manufacturer's `48 B`
 * `SLH-DSA-SHAKE-192s` root CA key (`OemDeviceCertificate`).
 */
export interface OemDeviceCertificate {
  readonly sigSuiteId: number;
  readonly kemSuiteId: number;
  readonly oemVendor: string;
  readonly modelCode: string;
  readonly deviceIdHash: string;
  readonly recipientPubkey: string;
  readonly assurance?: number | null;
  readonly attestationPolicySha256?: string | null;
  readonly attestationEvidenceSha256?: string | null;
  readonly oemSig: string;
}

/**
 * Content-addressable dataset and recipe provenance (`metadata.provenance`).
 */
export interface DatasetProvenance {
  readonly datasetManifestSha256: string;
  readonly configRecipeSha256: string | null;
  readonly epochsTrained: number;
}

/**
 * Creator RFC 10073 `MLDSA87-ECDSA-P384-SHA384` composite signature block
 * (`signatures.creatorSignature`).
 */
export interface CreatorSignature {
  readonly signerId: string;
  readonly sigSuiteId: number;
  readonly pubkey: string;
  readonly sig: string;
}

/**
 * Authorized OEM hardware device entry inside `MarketplaceReceipt`.
 */
export interface AuthorizedDevice {
  readonly oemVendor: string;
  readonly modelCode: string;
  readonly deviceIdHash: string;
  readonly deviceHpkeEnc?: string | null;
  readonly wrappedCek?: string | null;
}

/**
 * Multi-creator royalty split entry (`10,000 bps = 100%`).
 */
export interface RoyaltySplit {
  readonly recipientId: string;
  readonly role: string;
  readonly shareBps: number;
}

/**
 * Marketplace download receipt (`MarketplaceReceipt`).
 */
export interface MarketplaceReceipt {
  readonly marketplaceId: string;
  readonly licenseId: string;
  readonly buyerHash: string;
  readonly licenseTier: string;
  readonly issuedAt: string;
  readonly buyerArenaSha256: string;
  readonly buyerTierArenaSha256: readonly [string, string, string, string] | null;
  readonly encryptionMode: string;
  readonly kemSuiteId?: number | null;
  readonly arenaNonce96: string | null;
  readonly authorizedDevices: readonly AuthorizedDevice[];
  readonly royaltySplits: readonly RoyaltySplit[];
  readonly sigSuiteId: number;
  readonly receiptSig: string;
}

/**
 * Split-payload suite-agile post-quantum creator signature and optional marketplace receipt
 * (`metadata.signatures`).
 */
export interface ModelSignatures {
  readonly immutableHeaderSha256: string;
  readonly masterArenaSha256: string;
  readonly tierArenaSha256: readonly [string, string, string, string] | null;
  readonly creatorSignature: CreatorSignature;
  readonly marketplaceReceipt: MarketplaceReceipt | null;
}

/**
 * Model identity, calibration, dataset provenance, and cryptographic signatures (`header.metadata`).
 */
export interface ModelMetadata {
  readonly name: string;
  readonly author: string | null;
  readonly description: string | null;
  readonly license: string | null;
  readonly createdAt: string;
  readonly inputReferenceDbfs: number;
  readonly provenance: DatasetProvenance;
  readonly distributionPolicy: DistributionPolicy | null;
  readonly signatures: ModelSignatures | null;
}
