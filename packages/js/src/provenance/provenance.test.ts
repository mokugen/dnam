/**
 * Tests for `@dnam-project/dnam/provenance` (`verify`, `signCreatorHeader`,
 * `signMarketplaceReceipt`, `seal`, `unseal`, `encodeDau2`/`decodeDau2`, `DME1`, `DMU1`,
 * suite-agile PQC keys, preview containment, and dual-mechanism buyer watermarking) across both
 * `NapiDriver` and `WasmDriver`.
 */

import "../node.js";

import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { Engine } from "../engine/engine.js";
import { DnamError } from "../errors.js";
import { withDriver } from "../internal/native/load.js";
import { loadNodeDriverSync, loadNodeWasmDriverSync } from "../internal/native/napi.js";
import { Model } from "../model/model.js";
import {
  applyGaugeWatermark,
  applyTardosWatermark,
  buildCreatorSigningMessage,
  buildDme1Header,
  buildDmu1Frame,
  buildMarketplaceSigningMessage,
  buildOemCertV3SigningMessage,
  bytesToHex,
  chacha20XorArena,
  compositePublicKey,
  compositeSign,
  computePreviewWindow,
  decodeDau2,
  deriveWatermarkSeed,
  encodeDau2,
  encodeHpkeSlots,
  encodeRecipientKeyIds,
  encodeRecordDirectory,
  enforcePolicy,
  evaluateAnticlonePolicy,
  extractCabinetFingerprint,
  extractStructuralHash,
  generateTardosCode,
  hexToBytes,
  hmacSha256Hex,
  hybridKemPublicKey,
  immutableHeaderSha256,
  parseDme1Plaintext,
  parseDmu1Frame,
  parseHpkeSlots,
  parseRecipientKeyIds,
  parseRecordDirectory,
  SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
  SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
  scoreTardosWatermark,
  seal,
  sha256Hex,
  signCreatorHeader,
  signDeviceCertificate,
  signMarketplaceReceipt,
  slhDsa192sPublicKey,
  slhDsa192sSign,
  structuralCosineSimilarity,
  unseal,
  validatePreviewSwitchOptions,
  validateRoyaltySplits,
  verify,
  verifyDeviceCertificate,
  wrapDeviceCek,
} from "./index.js";

describe("Provenance, Sealing, Envelopes & Watermarking", () => {
  it.each(["napi", "wasm"] as const)(
    "signs, verifies, seals/unseals, and watermarks models identically on %s driver",
    (driverKind) => {
      // verify[sdk.ts.provenance.security-and-drm]
      const driver = driverKind === "napi" ? loadNodeDriverSync() : loadNodeWasmDriverSync();
      withDriver(driver, () => {
        using baseModel = Model.reference();
        const unsignedStatus = verify(baseModel);
        expect(unsignedStatus.status).toBe("unsigned");

        const creatorSeed = new Uint8Array(32).fill(0x11);
        const mktSeed = new Uint8Array(32).fill(0x22);
        const oemSeed = new Uint8Array(32).fill(0x33);
        const deviceSecret = new Uint8Array(32).fill(0x44);
        const ephSecret = new Uint8Array(32).fill(0x55);
        const cek = new Uint8Array(32).fill(0x66);
        const nonce12 = new Uint8Array(12).fill(0x77);

        expect(bytesToHex(hexToBytes("deadbeef"))).toBe("deadbeef");
        expect(sha256Hex(creatorSeed)).toHaveLength(64);
        expect(hmacSha256Hex(creatorSeed, mktSeed)).toHaveLength(64);
        expect(compositeSign(creatorSeed, new Uint8Array([1, 2, 3]))).toHaveLength(4723 * 2);
        expect(slhDsa192sSign(oemSeed, new Uint8Array([1, 2, 3]))).toHaveLength(16224 * 2);

        const mktPubkeyHex = compositePublicKey(mktSeed);
        const oemPubkeyHex = slhDsa192sPublicKey(oemSeed);
        const devicePubkeyHex = hybridKemPublicKey(deviceSecret);
        const devicePubkeyBytes = hexToBytes(devicePubkeyHex);
        const deviceIdHash = "aa".repeat(16);

        expect(mktPubkeyHex).toHaveLength(2689 * 2);
        expect(oemPubkeyHex).toHaveLength(48 * 2);
        expect(devicePubkeyHex).toHaveLength(1665 * 2);

        // 1. Creator RFC 10073 composite signing & verification
        const creatorSignedHdr = signCreatorHeader({
          header: baseModel.header,
          masterArena: baseModel.arenaBytes,
          creatorSeed,
          signerId: "did:web:dnam.audio:creators:alice",
          includeTierPrefixes: true,
        });
        expect(immutableHeaderSha256(creatorSignedHdr)).toBe(
          immutableHeaderSha256(baseModel.header),
        );
        using creatorSignedModel = Model.build(creatorSignedHdr, baseModel.arenaBytes, {
          hasSignatures: true,
        });
        const creatorRes = verify(creatorSignedModel);
        expect(creatorRes.status).toBe("creator_verified");
        if (creatorRes.status === "creator_verified") {
          expect(creatorRes.sigSuiteId).toBe(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384);
          expect(creatorRes.pubkey).toHaveLength(2689 * 2);
        }
        expect(verify(creatorSignedHdr, { arenaBytes: baseModel.arenaBytes }).status).toBe(
          "creator_verified",
        );

        // 2. Dual-mechanism buyer watermarking + structural hash
        const kappa64 = new Float32Array(64).fill(1.0);
        const qIdentity4x4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        const gaugeArena = applyGaugeWatermark({
          arenaBytes: baseModel.arenaBytes,
          kappa64,
          qBuyer4x4: qIdentity4x4,
        });
        const tardosCode = generateTardosCode({
          marketplaceSecret: mktSeed,
          modelId: "model-01",
          licenseId: "lic-01",
        });
        expect(tardosCode.length).toBe(7680);
        const buyerArena = applyTardosWatermark({
          arenaBytes: gaugeArena,
          code7680: tardosCode,
          epsilon: 1e-3,
        });
        const zScore = scoreTardosWatermark({
          masterArena: baseModel.arenaBytes,
          suspectArena: buyerArena,
          code7680: tardosCode,
        });
        expect(zScore).toBeGreaterThan(10.0);

        const hashMaster = extractStructuralHash(baseModel);
        const hashGauge = extractStructuralHash(gaugeArena);
        expect(hashMaster.length).toBe(224);
        expect(structuralCosineSimilarity(hashMaster, hashGauge)).toBeCloseTo(1.0, 6);

        const cabinetFp = extractCabinetFingerprint({
          earlyFirBytes: new Uint8Array(256),
          kautzModalBytes: new Uint8Array(2_624),
          addedModes: 8,
        });
        expect(cabinetFp.length).toBe(120);

        const wmSeedHex = deriveWatermarkSeed({
          key32: mktSeed,
          marketplacePubkey: hexToBytes(mktPubkeyHex),
          watermarkKeyId16: new Uint8Array(16).fill(1),
          creatorSignedManifestSha25632: new Uint8Array(32).fill(2),
          modelId16: new Uint8Array(16).fill(3),
          watermarkProfileSha25632: new Uint8Array(32).fill(4),
          owningTier: 1,
          licenseId16: new Uint8Array(16).fill(5),
          buyerId16: new Uint8Array(16).fill(6),
        });
        expect(wmSeedHex).toHaveLength(64);

        // 3. Marketplace receipt signing & verification
        const splits = [
          { recipientId: "alice", role: "amp_capture", shareBps: 7_000 },
          { recipientId: "bob", role: "ir_cabinet", shareBps: 3_000 },
        ] as const;
        validateRoyaltySplits("commercial_studio", splits);

        const mktHdr = signMarketplaceReceipt({
          header: creatorSignedHdr,
          buyerArena,
          marketplaceSeed: mktSeed,
          marketplaceId: "dnam.store",
          licenseId: "0192f6c0-0000-7000-8000-000000000001",
          buyerHash: "bb".repeat(32),
          licenseTier: "commercial_studio",
          royaltySplits: splits,
          includeBuyerTierPrefixes: true,
        });
        using mktModel = Model.build(mktHdr, buyerArena, {
          hasSignatures: true,
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        const mktRes = verify(mktModel, {
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        expect(mktRes.status).toBe("marketplace_verified");

        using mktLite = mktModel.withMaxTier("lite");
        expect(mktLite.maxTier).toBe("lite");
        expect(mktLite.tierArenas.full).toBeUndefined();
        expect(verify(mktLite, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );

        using mktEdited = mktModel.withHeader((hdr) => ({
          ...hdr,
          userMetadata: { note: "updated" },
        }));
        expect(mktEdited.header.userMetadata["note"]).toBe("updated");
        expect(verify(mktEdited, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );

        using mktReloaded = Model.from(mktModel.toBytes(), {
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        using mktReloadedLite = mktReloaded.withMaxTier("lite");
        using mktReloadedEdited = mktReloaded.withHeader((hdr) => ({
          ...hdr,
          userMetadata: { note: "reloaded" },
        }));
        expect(verify(mktReloadedLite, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );
        expect(
          verify(mktReloadedEdited, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status,
        ).toBe("marketplace_verified");
        expect(mktReloadedEdited.header.userMetadata["note"]).toBe("reloaded");

        const wrongMktPubkeyHex = "00".repeat(2689);
        expect(() =>
          mktModel.withMaxTier("lite", { trustedMarketplacePubkeyHex: wrongMktPubkeyHex }),
        ).toThrow(DnamError);
        expect(() =>
          mktModel.withHeader((hdr) => ({ ...hdr, userMetadata: { note: "bad" } }), {
            trustedMarketplacePubkeyHex: wrongMktPubkeyHex,
          }),
        ).toThrow(DnamError);

        const creatorMsg = buildCreatorSigningMessage("11".repeat(32), "22".repeat(32));
        expect(creatorMsg.byteLength).toBeGreaterThan(64);
        const mktReceipt = mktHdr.metadata.signatures?.marketplaceReceipt;
        expect(mktReceipt).toBeDefined();
        if (mktReceipt) {
          const mktMsg = buildMarketplaceSigningMessage(
            "11".repeat(32),
            "22".repeat(32),
            mktReceipt,
          );
          expect(mktMsg.byteLength).toBeGreaterThan(64);
        }

        // 4. SLH-DSA-SHAKE-192s OEM Device Certificate + ML-KEM-1024 + P-384 .dnam-seal (DNSL)
        const cert = signDeviceCertificate({
          oemSeed,
          oemVendor: "darkglass",
          modelCode: "anagram_rk3582",
          deviceIdHash,
          recipientPubkey: devicePubkeyBytes,
        });
        expect(verifyDeviceCertificate(cert, oemPubkeyHex)).toBe(devicePubkeyHex);

        const certV3Msg = buildOemCertV3SigningMessage({
          oemVendor: "darkglass",
          modelCode: "anagram_rk3582",
          deviceIdHash16: hexToBytes(deviceIdHash),
          recipientPubkey: devicePubkeyBytes,
          issuerPubkeySlhDsa: hexToBytes(oemPubkeyHex),
        });
        expect(certV3Msg.byteLength).toBeGreaterThan(64);

        const wrapped = wrapDeviceCek({
          ephemeralSecret: ephSecret,
          deviceRecipientPubkey: devicePubkeyBytes,
          deviceIdHash,
          cek,
        });
        expect(wrapped.deviceHpkeEncHex).toHaveLength(1665 * 2);
        expect(wrapped.wrappedCekHex).toHaveLength(96);

        const xored = chacha20XorArena({
          arenaBytes: new Uint8Array(128).fill(0x42),
          key: cek,
          nonce12,
        });
        const unxored = chacha20XorArena({
          arenaBytes: xored,
          key: cek,
          nonce12,
        });
        expect(unxored).toEqual(new Uint8Array(128).fill(0x42));

        const sealedBytes = seal(mktModel, {
          recipientCertificates: [cert],
          trustedOemPubkeysHex: { darkglass: oemPubkeyHex },
          marketplaceSeed: mktSeed,
          ephemeralSecret: ephSecret,
          cek,
          nonce12,
        });
        expect(new TextDecoder().decode(sealedBytes.subarray(0, 4))).toBe("DNSL");

        using unsealedModel = unseal(sealedBytes, {
          deviceIdHash,
          deviceSecret,
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        expect(unsealedModel.name).toBe(mktModel.name);

        using unsealedLite = unsealedModel.withMaxTier("lite");
        using unsealedEdited = unsealedModel.withHeader((hdr) => ({
          ...hdr,
          userMetadata: { note: "unsealed_edit" },
        }));
        expect(verify(unsealedLite, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );
        expect(verify(unsealedEdited, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );
        expect(unsealedEdited.header.userMetadata["note"]).toBe("unsealed_edit");

        // 4b. Device-allowlisted encrypted-arena Model (mlkem1024_p384_chacha20_arena)
        const encHdr = signMarketplaceReceipt({
          header: creatorSignedHdr,
          buyerArena,
          marketplaceSeed: mktSeed,
          marketplaceId: "dnam.store",
          licenseId: "0192f6c0-0000-7000-8000-000000000002",
          buyerHash: "bb".repeat(32),
          licenseTier: "commercial_studio",
          encryptionMode: "mlkem1024_p384_chacha20_arena",
          kemSuiteId: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
          arenaNonce96: bytesToHex(nonce12),
          authorizedDevices: [
            {
              oemVendor: "darkglass",
              modelCode: "anagram_rk3582",
              deviceIdHash,
              deviceHpkeEnc: wrapped.deviceHpkeEncHex,
              wrappedCek: wrapped.wrappedCekHex,
            },
          ],
          royaltySplits: splits,
          includeBuyerTierPrefixes: true,
        });
        const encryptedArenaBytes = chacha20XorArena({
          arenaBytes: buyerArena,
          key: cek,
          nonce12,
        });
        const localSecretCopy = deviceSecret.slice();
        const encModel = Model.build(encHdr, buyerArena, {
          encryptedArenaBytes,
          hasSignatures: true,
          deviceIdHash,
          deviceSecret: localSecretCopy,
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        localSecretCopy.fill(0);

        expect(encModel.protectionProfile).toBe("device_allowlisted");
        using encLite = encModel.withMaxTier("lite");
        using encEdited = encModel.withHeader((hdr) => ({
          ...hdr,
          userMetadata: { note: "enc_edit" },
        }));
        expect(encLite.maxTier).toBe("lite");
        expect(encLite.tierArenas.full).toBeUndefined();
        expect(encEdited.header.userMetadata["note"]).toBe("enc_edit");
        expect(verify(encLite, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );
        expect(verify(encEdited, { trustedMarketplacePubkeyHex: mktPubkeyHex }).status).toBe(
          "marketplace_verified",
        );

        expect(() =>
          encModel.withMaxTier("lite", { deviceSecret: new Uint8Array(32).fill(0x99) }),
        ).toThrow(DnamError);

        encModel.dispose();
        expect(() => encModel.withMaxTier("lite")).toThrow(DnamError);

        // 5. Policy, Anti-cloning gate, DAU2/DME1/DMU1, HPKE slots, Record Dir, Preview containment
        enforcePolicy(baseModel, "open");
        expect(
          evaluateAnticlonePolicy({
            fingerprintMatched: true,
            buyerWatermarkIdentified: true,
            independentDeviceSourceEvidence: true,
          }),
        ).toBe("revoke_identified_device_future_licensing_only");

        const dau2Wire = encodeDau2({
          authKind: 0,
          creatorSigSuiteId: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
          creatorPubkeyHex: compositePublicKey(creatorSeed),
          creatorMaxTier: 3,
          masterPrefixesHex: ["11".repeat(32), "22".repeat(32), "33".repeat(32), "44".repeat(32)],
          creatorSignatureHex: "55".repeat(4723),
        });
        const dau2Decoded = decodeDau2(dau2Wire);
        expect(dau2Decoded.authKind).toBe(0);
        expect(dau2Decoded.creatorSigSuiteId).toBe(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384);
        expect(dau2Decoded.creatorMaxTier).toBe(3);

        const dme1Hdr = buildDme1Header({
          profile: 1,
          recipientCount: 1,
          ciphertextLength: 2048,
        });
        expect(dme1Hdr.byteLength).toBe(20);

        const dmu1Frame = buildDmu1Frame({ presets: [] }, 256);
        expect(parseDmu1Frame(dmu1Frame)).toEqual({ presets: [] });

        const keyIds = encodeRecipientKeyIds(["aa".repeat(32)]);
        expect(parseRecipientKeyIds(keyIds)).toEqual(["aa".repeat(32)]);

        const hpkeSlot = {
          kemSuiteId: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
          encHex: "bb".repeat(1665),
          wrappedCekAndTagHex: "cc".repeat(48),
        };
        const slots = encodeHpkeSlots([hpkeSlot]);
        expect(parseHpkeSlots(slots, 1)).toEqual([hpkeSlot]);

        const recDir = encodeRecordDirectory(0, [
          [4096, 10752],
          [14848, 4096],
        ]);
        expect(parseRecordDirectory(recDir, 0)).toEqual([
          [4096, 10752],
          [14848, 4096],
        ]);

        const [wLo, wHi] = computePreviewWindow({
          anchor: 0.5,
          delta: 0.1,
          safeBounds: [0.0, 1.0],
        });
        expect(wLo).toBeCloseTo(0.4, 6);
        expect(wHi).toBeCloseTo(0.6, 6);

        expect(
          validatePreviewSwitchOptions({
            preset: "off",
            alternative: "on",
            observed: ["off", "on"],
            active: ["off", "on"],
            safe: ["off", "on"],
          }),
        ).toEqual(["off", "on"]);

        // Rejects .dnam-prev (DNPR) container with ERR_DNAM_PROVENANCE
        const dnprBytes = new Uint8Array(64);
        dnprBytes.set([0x44, 0x4e, 0x50, 0x52], 0); // "DNPR"
        expect(() => Model.from(dnprBytes)).toThrow(DnamError);

        // parseDme1Plaintext validation
        expect(() => parseDme1Plaintext(new Uint8Array([1, 2, 3]), ["aa".repeat(32)])).toThrow(
          DnamError,
        );
      });
    },
    30_000,
  );

  it.each(["napi", "wasm"] as const)(
    "forwards Model #loadOptions into createEngine, new Engine, and Engine.reload on %s driver",
    (driverKind) => {
      // verify[sdk.ts.provenance.security-and-drm]
      const driver = driverKind === "napi" ? loadNodeDriverSync() : loadNodeWasmDriverSync();
      withDriver(driver, () => {
        using baseModel = Model.reference();
        const creatorSeed = new Uint8Array(32).fill(0x11);
        const mktSeed = new Uint8Array(32).fill(0x22);
        const oemSeed = new Uint8Array(32).fill(0x33);
        const deviceSecret = new Uint8Array(32).fill(0x44);
        const ephSecret = new Uint8Array(32).fill(0x55);
        const cek = new Uint8Array(32).fill(0x66);
        const nonce12 = new Uint8Array(12).fill(0x77);
        const mktPubkeyHex = compositePublicKey(mktSeed);
        const oemPubkeyHex = slhDsa192sPublicKey(oemSeed);
        const devicePubkeyBytes = hexToBytes(hybridKemPublicKey(deviceSecret));
        const deviceIdHash = "aa".repeat(16);

        const creatorSignedHdr = signCreatorHeader({
          header: baseModel.header,
          masterArena: baseModel.arenaBytes,
          creatorSeed,
          signerId: "did:web:dnam.audio:creators:alice",
          includeTierPrefixes: true,
        });
        const buyerArena = applyTardosWatermark({
          arenaBytes: baseModel.arenaBytes,
          code7680: generateTardosCode({
            marketplaceSecret: mktSeed,
            modelId: "model-engine-01",
            licenseId: "lic-engine-01",
          }),
          epsilon: 1e-4,
        });
        const splits = [
          { recipientId: "alice", role: "amp_capture", shareBps: 7_000 },
          { recipientId: "bob", role: "ir_cabinet", shareBps: 3_000 },
        ] as const;

        const mktHdr = signMarketplaceReceipt({
          header: creatorSignedHdr,
          buyerArena,
          marketplaceSeed: mktSeed,
          marketplaceId: "dnam.store",
          licenseId: "0192f6c0-0000-7000-8000-000000000003",
          buyerHash: "bb".repeat(32),
          licenseTier: "commercial_studio",
          royaltySplits: splits,
          includeBuyerTierPrefixes: true,
        });
        using mktModel = Model.build(mktHdr, buyerArena, {
          hasSignatures: true,
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        using mktLite = mktModel.withMaxTier("lite");

        const cert = signDeviceCertificate({
          oemSeed,
          oemVendor: "darkglass",
          modelCode: "anagram_rk3582",
          deviceIdHash,
          recipientPubkey: devicePubkeyBytes,
        });
        const sealedBytes = seal(mktModel, {
          recipientCertificates: [cert],
          trustedOemPubkeysHex: { darkglass: oemPubkeyHex },
          marketplaceSeed: mktSeed,
          ephemeralSecret: ephSecret,
          cek,
          nonce12,
        });
        using unsealedModel = unseal(sealedBytes, {
          deviceIdHash,
          deviceSecret,
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });

        const wrapped = wrapDeviceCek({
          ephemeralSecret: ephSecret,
          deviceRecipientPubkey: devicePubkeyBytes,
          deviceIdHash,
          cek,
        });
        const encHdr = signMarketplaceReceipt({
          header: creatorSignedHdr,
          buyerArena,
          marketplaceSeed: mktSeed,
          marketplaceId: "dnam.store",
          licenseId: "0192f6c0-0000-7000-8000-000000000004",
          buyerHash: "bb".repeat(32),
          licenseTier: "commercial_studio",
          encryptionMode: "mlkem1024_p384_chacha20_arena",
          kemSuiteId: SUITE_HPKE_MLKEM1024_P384_SHAKE256_CHACHA20POLY1305,
          arenaNonce96: bytesToHex(nonce12),
          authorizedDevices: [
            {
              oemVendor: "darkglass",
              modelCode: "anagram_rk3582",
              deviceIdHash,
              deviceHpkeEnc: wrapped.deviceHpkeEncHex,
              wrappedCek: wrapped.wrappedCekHex,
            },
          ],
          royaltySplits: splits,
          includeBuyerTierPrefixes: true,
        });
        const encryptedArenaBytes = chacha20XorArena({
          arenaBytes: buyerArena,
          key: cek,
          nonce12,
        });
        const secretCopy = deviceSecret.slice();
        using encModel = Model.build(encHdr, buyerArena, {
          encryptedArenaBytes,
          hasSignatures: true,
          deviceIdHash,
          deviceSecret: secretCopy,
          trustedMarketplacePubkeyHex: mktPubkeyHex,
        });
        secretCopy.fill(0);

        const inL = new Float32Array(128);
        const inR = new Float32Array(128);
        for (let i = 0; i < 128; i++) {
          inL[i] = Math.sin(i * 0.13) * 0.25;
          inR[i] = Math.cos(i * 0.09) * 0.25;
        }
        const maxAudioDiff = (a: readonly Float32Array[], b: readonly Float32Array[]): number => {
          let peak = 0;
          for (let ch = 0; ch < 2; ch++) {
            const ca = a[ch];
            const cb = b[ch];
            if (!ca || !cb) {
              continue;
            }
            for (let i = 0; i < ca.length; i++) {
              peak = Math.max(peak, Math.abs((ca[i] ?? 0) - (cb[i] ?? 0)));
            }
          }
          return peak;
        };

        using mktEngine = mktModel.createEngine({ tier: "lite", sampleRate: 48_000 });
        using directEngine = new Engine(mktModel, { tier: "lite", sampleRate: 48_000 });
        using mktLiteEngine = mktLite.createEngine({ tier: "lite", sampleRate: 48_000 });
        using unsealedEngine = unsealedModel.createEngine({ tier: "lite", sampleRate: 48_000 });
        using encEngine = encModel.createEngine({ tier: "lite", sampleRate: 48_000 });

        const refOut = mktEngine.process([inL, inR]);
        expect(maxAudioDiff(refOut, directEngine.process([inL, inR]))).toBe(0);
        expect(maxAudioDiff(refOut, mktLiteEngine.process([inL, inR]))).toBe(0);
        expect(maxAudioDiff(refOut, unsealedEngine.process([inL, inR]))).toBe(0);
        expect(maxAudioDiff(refOut, encEngine.process([inL, inR]))).toBe(0);

        using unsignedModel = Model.from(baseModel.toBytes());
        using reloadedEngine = unsignedModel.createEngine({ tier: "lite", sampleRate: 48_000 });
        reloadedEngine.reload(mktLite, { tier: "lite", sampleRate: 48_000 });
        expect(maxAudioDiff(refOut, reloadedEngine.process([inL, inR]))).toBe(0);

        reloadedEngine.reload(encModel, { tier: "lite", sampleRate: 48_000 });
        expect(maxAudioDiff(refOut, reloadedEngine.process([inL, inR]))).toBe(0);

        // Fail-closed on wrong trust / wrong deviceSecret overrides
        const wrongMktPubkeyHex = "00".repeat(2689);
        expect(() =>
          mktModel.createEngine({ tier: "lite", trustedMarketplacePubkeyHex: wrongMktPubkeyHex }),
        ).toThrow(DnamError);
        expect(() =>
          encModel.createEngine({ tier: "lite", deviceSecret: new Uint8Array(32).fill(0x99) }),
        ).toThrow(DnamError);
        expect(() =>
          reloadedEngine.reload(mktLite, { trustedMarketplacePubkeyHex: wrongMktPubkeyHex }),
        ).toThrow(DnamError);
        expect(() =>
          reloadedEngine.reload(encModel, { deviceSecret: new Uint8Array(32).fill(0x99) }),
        ).toThrow(DnamError);
      });
    },
    30_000,
  );

  it("property: fast-check verifies ChaCha20 arena involution, DAU2/RecordDirectory wire roundtrips, and preview window containment", () => {
    // verify[sdk.ts.provenance.security-and-drm]
    const creatorPubHex = compositePublicKey(new Uint8Array(32).fill(0x11));

    fc.assert(
      fc.property(
        fc.uint8Array({ minLength: 64, maxLength: 64 }),
        fc.uint8Array({ minLength: 32, maxLength: 32 }),
        fc.uint8Array({ minLength: 12, maxLength: 12 }),
        (arena, key, nonce) => {
          const hex = bytesToHex(arena);
          expect(hexToBytes(hex)).toEqual(arena);

          const cipher = chacha20XorArena({ arenaBytes: arena, key, nonce12: nonce });
          const plain = chacha20XorArena({ arenaBytes: cipher, key, nonce12: nonce });
          expect(plain).toEqual(arena);
        },
      ),
      { numRuns: 40 },
    );

    fc.assert(
      fc.property(
        fc.integer({ min: 0, max: 3 }),
        fc.integer({ min: 1, max: 64 }),
        (tierIdx, trailerBlocks) => {
          const allPrefixes = ["11".repeat(32), "22".repeat(32), "33".repeat(32), "44".repeat(32)];
          const dau2 = encodeDau2({
            authKind: 0,
            creatorSigSuiteId: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            creatorPubkeyHex: creatorPubHex,
            creatorMaxTier: tierIdx,
            masterPrefixesHex: allPrefixes.slice(0, tierIdx + 1),
            creatorSignatureHex: "55".repeat(4723),
          });
          const decoded = decodeDau2(dau2);
          expect(decoded.creatorMaxTier).toBe(tierIdx);
          expect(decoded.creatorPubkeyHex).toBe(creatorPubHex);

          const trailerLen = trailerBlocks * 64;
          const records: readonly (readonly [number, number])[] = [
            [4096, 10752],
            [14848, trailerLen],
          ];
          const dirBytes = encodeRecordDirectory(0, records);
          expect(parseRecordDirectory(dirBytes, 0)).toEqual(records);
        },
      ),
      { numRuns: 30 },
    );

    fc.assert(
      fc.property(
        fc.double({ min: 0.0, max: 1.0, noNaN: true }),
        fc.double({ min: 0.01, max: 0.15, noNaN: true }),
        (anchor, delta) => {
          const safeBounds = [0.0, 1.0] as const;
          const [lo, hi] = computePreviewWindow({ anchor, delta, safeBounds });
          expect(lo).toBeGreaterThanOrEqual(safeBounds[0] - 1e-6);
          expect(hi).toBeLessThanOrEqual(safeBounds[1] + 1e-6);
          expect(lo).toBeLessThan(hi);
        },
      ),
      { numRuns: 50 },
    );
  });
});
