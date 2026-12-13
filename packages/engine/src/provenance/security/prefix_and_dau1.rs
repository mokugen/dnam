//! Prefix Lists, Two-Certificate Suite-Agile PQC Delegation & Open `DAU2` / Protected `DAI2`
//! Envelopes (`ADR-0031`).
//!
//! Canonical Reference: `docs/specs/security/provenance_and_enclave_drm.md`
//! (`ref[sec.sig.prefix-delegation]`, `ref[sec.sig.dau1-envelope]`, `ref[sec.sig.offline-auth]`,
//! `ref[sec.sig.suite-agile-pqc]`).

use alloc::vec::Vec;
use core::mem::{align_of, offset_of, size_of};

use zerocopy::byteorder::little_endian::{U16, U32};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::container::encode_domain_field;
use crate::provenance::pqc::{
    COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    validate_sig_suite_lengths,
};
use crate::provenance::sha256::sha256_digest;
use crate::schema::{DnamError, SchemaOptionExt, reject_if};

/// Fixed 12-byte suite-agile creator preamble wire header for `DAU2` and `DAI2` envelopes
/// (`ref[sec.sig.dau1-envelope]`, `ref[sec.sig.suite-agile-pqc]`,
/// `ref[sdk.rust.zerocopy-wire-structs]`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Dau2CreatorPreambleWire {
    /// Envelope magic (`b"DAU2"` or `b"DAI2"`).
    pub magic: [u8; 4],
    /// Creator signature suite identifier (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
    pub sig_suite_id: U16,
    /// `DAU2`: `0` (creator-only) or `1` (creator + marketplace); `DAI2`: strictly `1`.
    pub auth_kind: u8,
    /// Creator issued maximum tier (`0..=3`).
    pub creator_max_tier: u8,
    /// Creator public key byte length `K` (`2,689` for suite `0x0002`).
    pub pubkey_len: U16,
    /// Creator signature byte length `S` (`4,723` for suite `0x0002`).
    pub sig_len: U16,
}

const _: () = assert!(size_of::<Dau2CreatorPreambleWire>() == 12);
const _: () = assert!(align_of::<Dau2CreatorPreambleWire>() == 1);
const _: () = assert!(offset_of!(Dau2CreatorPreambleWire, sig_suite_id) == 4);
const _: () = assert!(offset_of!(Dau2CreatorPreambleWire, auth_kind) == 6);
const _: () = assert!(offset_of!(Dau2CreatorPreambleWire, creator_max_tier) == 7);
const _: () = assert!(offset_of!(Dau2CreatorPreambleWire, pubkey_len) == 8);
const _: () = assert!(offset_of!(Dau2CreatorPreambleWire, sig_len) == 10);

/// Fixed 12-byte suite-agile marketplace header in `auth_kind == 1` `DAU2` and `DAI2` envelopes
/// (`ref[sec.sig.dau1-envelope]`, `ref[sec.sig.suite-agile-pqc]`,
/// `ref[sdk.rust.zerocopy-wire-structs]`).
#[repr(C)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, FromBytes, IntoBytes, KnownLayout, Immutable, Unaligned,
)]
pub struct Dau2BuyerHeaderWire {
    /// Marketplace signature suite identifier (`SUITE_SIG_MLDSA87_ECDSA_P384_SHA384 = 0x0002`).
    pub sig_suite_id: U16,
    /// Marketplace public key byte length `K_b` (`2,689` for suite `0x0002`).
    pub pubkey_len: U16,
    /// Marketplace signature byte length `S_b` (`4,723` for suite `0x0002`).
    pub sig_len: U16,
    /// Reserved zero field (`0`).
    pub reserved: U16,
    /// Canonical UTF-8 RFC 8785 JCS license policy byte length `P`.
    pub policy_len: U32,
}

const _: () = assert!(size_of::<Dau2BuyerHeaderWire>() == 12);
const _: () = assert!(align_of::<Dau2BuyerHeaderWire>() == 1);
const _: () = assert!(offset_of!(Dau2BuyerHeaderWire, pubkey_len) == 2);
const _: () = assert!(offset_of!(Dau2BuyerHeaderWire, sig_len) == 4);
const _: () = assert!(offset_of!(Dau2BuyerHeaderWire, reserved) == 6);
const _: () = assert!(offset_of!(Dau2BuyerHeaderWire, policy_len) == 8);

/// Computes `HMAC-SHA256(key, message)` (`ref[sec.watermark.seed-derivation]`).
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256_digest(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner_in = Vec::with_capacity(64 + message.len());
    inner_in.extend_from_slice(&ipad);
    inner_in.extend_from_slice(message);
    let inner_hash = sha256_digest(&inner_in);

    let mut outer_in = [0u8; 96];
    outer_in[..64].copy_from_slice(&opad);
    outer_in[64..96].copy_from_slice(&inner_hash);
    sha256_digest(&outer_in)
}

/// Encodes an ordered prefix digest list `L = u8(count) || (u8(tier) || digest[32])*`
/// (`1 <= count <= 4`, `ref[sec.sig.prefix-delegation]`).
pub fn encode_prefix_list(prefixes: &[[u8; 32]]) -> Result<Vec<u8>, DnamError> {
    reject_if(
        prefixes.is_empty() || prefixes.len() > 4,
        "invalid prefix list count",
    )?;
    let mut out = Vec::with_capacity(1 + 33 * prefixes.len());
    out.push(prefixes.len() as u8);
    for (tier, digest) in prefixes.iter().enumerate() {
        out.push(tier as u8);
        out.extend_from_slice(digest);
    }
    Ok(out)
}

/// Parses and validates an ordered prefix digest list `L` for `expected_max_tier` (`0..=3`,
/// `ref[sec.sig.prefix-delegation]`).
pub fn parse_prefix_list(data: &[u8], expected_max_tier: u8) -> Result<Vec<[u8; 32]>, DnamError> {
    reject_if(expected_max_tier > 3, "invalid expected_max_tier")?;
    let count = (expected_max_tier as usize) + 1;
    reject_if(
        data.len() != 1 + 33 * count || data[0] != (count as u8),
        "invalid prefix list length or count",
    )?;
    let mut out = Vec::with_capacity(count);
    for tier in 0..count {
        let off = 1 + 33 * tier;
        reject_if(data[off] != (tier as u8), "unordered prefix tier index")?;
        let mut d = [0u8; 32];
        d.copy_from_slice(&data[off + 1..off + 33]);
        out.push(d);
    }
    Ok(out)
}

/// Builds the `"DNAM-PLAINTEXT-SHARED-V1"` shared plaintext framing (`ref[sec.sig.prefix-delegation]`).
pub fn build_plaintext_shared_v1(
    preamble: &[u8],
    directory: &[u8],
    shared_binary: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&encode_domain_field("domain", b"DNAM-PLAINTEXT-SHARED-V1"));
    out.extend_from_slice(&encode_domain_field("preamble", preamble));
    out.extend_from_slice(&encode_domain_field("directory", directory));
    out.extend_from_slice(&encode_domain_field("shared_model_binary", shared_binary));
    out
}

/// Builds `"DNAM-PLAINTEXT-SHARED-V1"` shared plaintext framing with an optional embedded
/// Layer 0 `.dnam-bin` prefix (`ref[sec.sig.prefix-delegation]`).
pub fn build_plaintext_shared_v1_with_dbin(
    preamble: &[u8],
    directory: &[u8],
    shared_binary: &[u8],
    dbin_prefix: &[u8],
) -> Vec<u8> {
    let mut out = build_plaintext_shared_v1(preamble, directory, shared_binary);
    if !dbin_prefix.is_empty() {
        out.extend_from_slice(&encode_domain_field("dbin_prefix", dbin_prefix));
    }
    out
}

/// Computes the cumulative per-tier plaintext prefix digests under `domain`
/// (`b"DNAM-MASTER-PREFIX-V1"` or `b"DNAM-BUYER-PREFIX-V1"`, `ref[sec.sig.prefix-delegation]`).
pub fn compute_plaintext_prefixes_v1(
    domain: &[u8],
    header_sha256: &[u8; 32],
    shared_model_data: &[u8],
    tiers: &[&[u8]],
) -> Result<Vec<[u8; 32]>, DnamError> {
    reject_if(tiers.is_empty() || tiers.len() > 4, "invalid tier count")?;
    let labels = ["tier_lite", "tier_full", "tier_pro", "tier_ultra"];
    let mut base = Vec::new();
    base.extend_from_slice(&encode_domain_field("domain", domain));
    base.extend_from_slice(&encode_domain_field(
        "immutable_header_sha256",
        header_sha256,
    ));
    base.extend_from_slice(&encode_domain_field("shared_model_data", shared_model_data));

    let mut out = Vec::with_capacity(tiers.len());
    for idx in 0..tiers.len() {
        base.extend_from_slice(&encode_domain_field(labels[idx], tiers[idx]));
        out.push(sha256_digest(&base));
    }
    Ok(out)
}

/// Computes the cumulative per-tier ciphertext prefix digests under `"DNAM-CIPHERTEXT-PREFIX-V1"`
/// (`ref[sec.sig.prefix-delegation]`).
pub fn compute_ciphertext_prefixes_v1(
    record_context_sha256: &[u8; 32],
    shared_ct_and_pad: &[u8],
    tier_cts_and_pads: &[&[u8]],
) -> Result<Vec<[u8; 32]>, DnamError> {
    reject_if(
        tier_cts_and_pads.is_empty() || tier_cts_and_pads.len() > 4,
        "invalid tier count",
    )?;
    let labels = ["tier_lite", "tier_full", "tier_pro", "tier_ultra"];
    let mut base = Vec::new();
    base.extend_from_slice(&encode_domain_field("domain", b"DNAM-CIPHERTEXT-PREFIX-V1"));
    base.extend_from_slice(&encode_domain_field(
        "record_context_sha256",
        record_context_sha256,
    ));
    base.extend_from_slice(&encode_domain_field("shared", shared_ct_and_pad));

    let mut out = Vec::with_capacity(tier_cts_and_pads.len());
    for idx in 0..tier_cts_and_pads.len() {
        base.extend_from_slice(&encode_domain_field(labels[idx], tier_cts_and_pads[idx]));
        out.push(sha256_digest(&base));
    }
    Ok(out)
}

/// Parsed Open Suite-Agile `DAU2` Authentication Envelope (`ref[sec.sig.dau1-envelope]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dau2Envelope {
    pub creator_sig_suite_id: u16,
    pub auth_kind: u8,
    pub creator_pubkey: Vec<u8>,
    pub creator_max_tier: u8,
    pub master_prefixes: Vec<[u8; 32]>,
    pub creator_signature: Vec<u8>,
    pub buyer_sig_suite_id: Option<u16>,
    pub marketplace_pubkey: Option<Vec<u8>>,
    pub policy_bytes: Vec<u8>,
    pub buyer_max_tier: Option<u8>,
    pub buyer_prefixes: Vec<[u8; 32]>,
    pub marketplace_signature: Option<Vec<u8>>,
}

impl Dau2Envelope {
    /// Serializes `self` into the canonical suite-agile `DAU2` binary wire envelope.
    pub fn to_bytes(&self) -> Result<Vec<u8>, DnamError> {
        reject_if(
            self.auth_kind > 1
                || self.creator_max_tier > 3
                || self.master_prefixes.len() != (self.creator_max_tier as usize + 1),
            "invalid DAU2 creator fields",
        )?;
        validate_sig_suite_lengths(
            self.creator_sig_suite_id,
            self.creator_pubkey.len(),
            self.creator_signature.len(),
        )?;
        reject_if(
            self.creator_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            "DAU2 requires SUITE_SIG_MLDSA87_ECDSA_P384_SHA384",
        )?;
        let l_master = encode_prefix_list(&self.master_prefixes)?;
        let header = Dau2CreatorPreambleWire {
            magic: *b"DAU2",
            sig_suite_id: U16::new(self.creator_sig_suite_id),
            auth_kind: self.auth_kind,
            creator_max_tier: self.creator_max_tier,
            pubkey_len: U16::new(self.creator_pubkey.len() as u16),
            sig_len: U16::new(self.creator_signature.len() as u16),
        };
        let mut out = Vec::new();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.creator_pubkey);
        out.extend_from_slice(&l_master);
        out.extend_from_slice(&self.creator_signature);

        if self.auth_kind == 1 {
            let b_suite = self
                .buyer_sig_suite_id
                .or_schema_err("missing DAU2 buyer_sig_suite_id")?;
            let m_pub = self
                .marketplace_pubkey
                .as_ref()
                .or_schema_err("missing DAU2 marketplace_pubkey")?;
            let b_max = self
                .buyer_max_tier
                .or_schema_err("missing DAU2 buyer_max_tier")?;
            let m_sig = self
                .marketplace_signature
                .as_ref()
                .or_schema_err("missing DAU2 marketplace_signature")?;
            validate_sig_suite_lengths(b_suite, m_pub.len(), m_sig.len())?;
            reject_if(
                b_suite != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                "DAU2 buyer section requires SUITE_SIG_MLDSA87_ECDSA_P384_SHA384",
            )?;
            let policy_len = u32::try_from(self.policy_bytes.len())
                .ok()
                .or_schema_err("DAU2 policy_bytes length overflow")?;
            reject_if(
                b_max > self.creator_max_tier || self.buyer_prefixes.len() != (b_max as usize + 1),
                "invalid DAU2 buyer tier fields",
            )?;
            let l_buyer = encode_prefix_list(&self.buyer_prefixes)?;
            let buyer_hdr = Dau2BuyerHeaderWire {
                sig_suite_id: U16::new(b_suite),
                pubkey_len: U16::new(m_pub.len() as u16),
                sig_len: U16::new(m_sig.len() as u16),
                reserved: U16::new(0),
                policy_len: U32::new(policy_len),
            };
            out.extend_from_slice(buyer_hdr.as_bytes());
            out.extend_from_slice(m_pub);
            out.extend_from_slice(&self.policy_bytes);
            out.push(b_max);
            out.extend_from_slice(&l_buyer);
            out.extend_from_slice(m_sig);
        }
        Ok(out)
    }

    /// Parses and validates a suite-agile `DAU2` binary wire envelope (`ref[sec.sig.dau1-envelope]`).
    pub fn from_bytes(data: &[u8]) -> Result<Self, DnamError> {
        let (header, rest) = Dau2CreatorPreambleWire::read_from_prefix(data)
            .ok()
            .or_schema_err("invalid DAU2 header")?;
        let creator_sig_suite_id = header.sig_suite_id.get();
        let k_len = header.pubkey_len.get() as usize;
        let s_len = header.sig_len.get() as usize;
        reject_if(
            &header.magic != b"DAU2"
                || header.auth_kind > 1
                || header.creator_max_tier > 3
                || creator_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            "invalid DAU2 header",
        )?;
        validate_sig_suite_lengths(creator_sig_suite_id, k_len, s_len)?;
        let nc = (header.creator_max_tier as usize) + 1;
        let l_master_len = 1 + 33 * nc;
        let creator_body_len = k_len
            .checked_add(l_master_len)
            .and_then(|v| v.checked_add(s_len))
            .or_schema_err("DAU2 creator section overflow")?;
        reject_if(
            rest.len() < creator_body_len,
            "truncated DAU2 creator section",
        )?;
        let creator_pubkey = rest[..k_len].to_vec();
        let master_prefixes =
            parse_prefix_list(&rest[k_len..k_len + l_master_len], header.creator_max_tier)?;
        let creator_signature = rest[k_len + l_master_len..creator_body_len].to_vec();
        let tail = &rest[creator_body_len..];

        if header.auth_kind == 0 {
            reject_if(
                !tail.is_empty(),
                "trailing bytes in auth_kind=0 DAU2 envelope",
            )?;
            return Ok(Self {
                creator_sig_suite_id,
                auth_kind: 0,
                creator_pubkey,
                creator_max_tier: header.creator_max_tier,
                master_prefixes,
                creator_signature,
                buyer_sig_suite_id: None,
                marketplace_pubkey: None,
                policy_bytes: Vec::new(),
                buyer_max_tier: None,
                buyer_prefixes: Vec::new(),
                marketplace_signature: None,
            });
        }

        let (buyer_hdr, after_buyer_hdr) = Dau2BuyerHeaderWire::read_from_prefix(tail)
            .ok()
            .or_schema_err("truncated DAU2 marketplace header")?;
        let buyer_sig_suite_id = buyer_hdr.sig_suite_id.get();
        let kb_len = buyer_hdr.pubkey_len.get() as usize;
        let sb_len = buyer_hdr.sig_len.get() as usize;
        reject_if(
            buyer_hdr.reserved.get() != 0
                || buyer_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            "invalid DAU2 marketplace header",
        )?;
        validate_sig_suite_lengths(buyer_sig_suite_id, kb_len, sb_len)?;
        let p_len = buyer_hdr.policy_len.get() as usize;
        let pk_and_policy = kb_len
            .checked_add(p_len)
            .or_schema_err("DAU2 buyer policy overflow")?;
        reject_if(
            after_buyer_hdr.len() < pk_and_policy + 1,
            "truncated DAU2 buyer policy",
        )?;
        let marketplace_pubkey = after_buyer_hdr[..kb_len].to_vec();
        let policy_bytes = after_buyer_hdr[kb_len..pk_and_policy].to_vec();
        let buyer_max_tier = after_buyer_hdr[pk_and_policy];
        reject_if(
            buyer_max_tier > header.creator_max_tier,
            "buyer_max_tier exceeds creator_max_tier",
        )?;
        let nb = (buyer_max_tier as usize) + 1;
        let l_buyer_len = 1 + 33 * nb;
        let after_max = &after_buyer_hdr[pk_and_policy + 1..];
        reject_if(
            after_max.len() != l_buyer_len + sb_len,
            "invalid DAU2 buyer section length",
        )?;
        let buyer_prefixes = parse_prefix_list(&after_max[..l_buyer_len], buyer_max_tier)?;
        let marketplace_signature = after_max[l_buyer_len..].to_vec();

        Ok(Self {
            creator_sig_suite_id,
            auth_kind: 1,
            creator_pubkey,
            creator_max_tier: header.creator_max_tier,
            master_prefixes,
            creator_signature,
            buyer_sig_suite_id: Some(buyer_sig_suite_id),
            marketplace_pubkey: Some(marketplace_pubkey),
            policy_bytes,
            buyer_max_tier: Some(buyer_max_tier),
            buyer_prefixes,
            marketplace_signature: Some(marketplace_signature),
        })
    }
}

/// Parsed Protected Suite-Agile `DAI2` Inner Authentication Envelope
/// (`ref[sec.drm.protected-inner-framing]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dai2Envelope {
    pub creator_sig_suite_id: u16,
    pub creator_pubkey: Vec<u8>,
    pub creator_max_tier: u8,
    pub master_prefixes: Vec<[u8; 32]>,
    pub creator_signature: Vec<u8>,
    pub buyer_sig_suite_id: u16,
    pub marketplace_pubkey: Vec<u8>,
    pub policy_bytes: Vec<u8>,
    pub buyer_max_tier: u8,
    pub buyer_prefixes: Vec<[u8; 32]>,
    pub inner_ciphertext_prefixes: Vec<[u8; 32]>,
    pub marketplace_signature: Vec<u8>,
}

impl Dai2Envelope {
    /// Exact serialized byte length of a `SUITE_SIG_MLDSA87_ECDSA_P384_SHA384` `DAI2` envelope.
    pub const fn wire_byte_len(
        creator_max_tier: u8,
        buyer_max_tier: u8,
        policy_len: usize,
    ) -> usize {
        let nc = (creator_max_tier as usize) + 1;
        let nb = (buyer_max_tier as usize) + 1;
        size_of::<Dau2CreatorPreambleWire>()
            + COMPOSITE_SIG_PUBKEY_BYTES
            + (1 + 33 * nc)
            + COMPOSITE_SIG_BYTES
            + size_of::<Dau2BuyerHeaderWire>()
            + COMPOSITE_SIG_PUBKEY_BYTES
            + policy_len
            + 1
            + (1 + 33 * nb)
            + (1 + 33 * nb)
            + COMPOSITE_SIG_BYTES
    }

    /// Serializes `self` into the canonical suite-agile `DAI2` wire envelope.
    pub fn to_bytes(&self) -> Result<Vec<u8>, DnamError> {
        reject_if(
            self.creator_max_tier > 3
                || self.buyer_max_tier > self.creator_max_tier
                || self.master_prefixes.len() != (self.creator_max_tier as usize + 1)
                || self.buyer_prefixes.len() != (self.buyer_max_tier as usize + 1)
                || self.inner_ciphertext_prefixes.len() != (self.buyer_max_tier as usize + 1)
                || self.creator_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384
                || self.buyer_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            "invalid DAI2 fields",
        )?;
        validate_sig_suite_lengths(
            self.creator_sig_suite_id,
            self.creator_pubkey.len(),
            self.creator_signature.len(),
        )?;
        validate_sig_suite_lengths(
            self.buyer_sig_suite_id,
            self.marketplace_pubkey.len(),
            self.marketplace_signature.len(),
        )?;
        let policy_len = u32::try_from(self.policy_bytes.len())
            .ok()
            .or_schema_err("DAI2 policy_bytes length overflow")?;
        let header = Dau2CreatorPreambleWire {
            magic: *b"DAI2",
            sig_suite_id: U16::new(self.creator_sig_suite_id),
            auth_kind: 1,
            creator_max_tier: self.creator_max_tier,
            pubkey_len: U16::new(self.creator_pubkey.len() as u16),
            sig_len: U16::new(self.creator_signature.len() as u16),
        };
        let buyer_hdr = Dau2BuyerHeaderWire {
            sig_suite_id: U16::new(self.buyer_sig_suite_id),
            pubkey_len: U16::new(self.marketplace_pubkey.len() as u16),
            sig_len: U16::new(self.marketplace_signature.len() as u16),
            reserved: U16::new(0),
            policy_len: U32::new(policy_len),
        };
        let mut out = Vec::with_capacity(Self::wire_byte_len(
            self.creator_max_tier,
            self.buyer_max_tier,
            self.policy_bytes.len(),
        ));
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.creator_pubkey);
        out.extend_from_slice(&encode_prefix_list(&self.master_prefixes)?);
        out.extend_from_slice(&self.creator_signature);
        out.extend_from_slice(buyer_hdr.as_bytes());
        out.extend_from_slice(&self.marketplace_pubkey);
        out.extend_from_slice(&self.policy_bytes);
        out.push(self.buyer_max_tier);
        out.extend_from_slice(&encode_prefix_list(&self.buyer_prefixes)?);
        out.extend_from_slice(&encode_prefix_list(&self.inner_ciphertext_prefixes)?);
        out.extend_from_slice(&self.marketplace_signature);
        Ok(out)
    }

    /// Parses and validates a canonical `DAI2` binary wire envelope (`ref[sec.drm.protected-inner-framing]`).
    pub fn from_bytes(data: &[u8]) -> Result<Self, DnamError> {
        let (header, rest) = Dau2CreatorPreambleWire::read_from_prefix(data)
            .ok()
            .or_schema_err("invalid DAI2 header")?;
        let creator_sig_suite_id = header.sig_suite_id.get();
        let k_len = header.pubkey_len.get() as usize;
        let s_len = header.sig_len.get() as usize;
        reject_if(
            &header.magic != b"DAI2"
                || header.auth_kind != 1
                || header.creator_max_tier > 3
                || creator_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            "invalid DAI2 header",
        )?;
        validate_sig_suite_lengths(creator_sig_suite_id, k_len, s_len)?;
        let nc = (header.creator_max_tier as usize) + 1;
        let l_master_len = 1 + 33 * nc;
        let creator_body_len = k_len
            .checked_add(l_master_len)
            .and_then(|v| v.checked_add(s_len))
            .or_schema_err("DAI2 creator section overflow")?;
        reject_if(
            rest.len() < creator_body_len,
            "truncated DAI2 creator section",
        )?;
        let creator_pubkey = rest[..k_len].to_vec();
        let master_prefixes =
            parse_prefix_list(&rest[k_len..k_len + l_master_len], header.creator_max_tier)?;
        let creator_signature = rest[k_len + l_master_len..creator_body_len].to_vec();
        let tail = &rest[creator_body_len..];

        let (buyer_hdr, after_buyer_hdr) = Dau2BuyerHeaderWire::read_from_prefix(tail)
            .ok()
            .or_schema_err("truncated DAI2 marketplace header")?;
        let buyer_sig_suite_id = buyer_hdr.sig_suite_id.get();
        let kb_len = buyer_hdr.pubkey_len.get() as usize;
        let sb_len = buyer_hdr.sig_len.get() as usize;
        reject_if(
            buyer_hdr.reserved.get() != 0
                || buyer_sig_suite_id != SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            "invalid DAI2 marketplace header",
        )?;
        validate_sig_suite_lengths(buyer_sig_suite_id, kb_len, sb_len)?;
        let p_len = buyer_hdr.policy_len.get() as usize;
        let pk_and_policy = kb_len
            .checked_add(p_len)
            .or_schema_err("DAI2 policy length overflow")?;
        reject_if(
            after_buyer_hdr.len() < pk_and_policy + 1,
            "truncated DAI2 policy",
        )?;
        let marketplace_pubkey = after_buyer_hdr[..kb_len].to_vec();
        let policy_bytes = after_buyer_hdr[kb_len..pk_and_policy].to_vec();
        let buyer_max_tier = after_buyer_hdr[pk_and_policy];
        reject_if(
            buyer_max_tier > header.creator_max_tier,
            "DAI2 buyer_max_tier exceeds creator_max_tier",
        )?;
        let nb = (buyer_max_tier as usize) + 1;
        let l_buyer_len = 1 + 33 * nb;
        let after_max = &after_buyer_hdr[pk_and_policy + 1..];
        let expected_tail = l_buyer_len
            .checked_mul(2)
            .and_then(|v| v.checked_add(sb_len))
            .or_schema_err("DAI2 buyer section overflow")?;
        reject_if(
            after_max.len() != expected_tail,
            "invalid DAI2 buyer section length",
        )?;
        let buyer_prefixes = parse_prefix_list(&after_max[..l_buyer_len], buyer_max_tier)?;
        let inner_ciphertext_prefixes =
            parse_prefix_list(&after_max[l_buyer_len..2 * l_buyer_len], buyer_max_tier)?;
        let marketplace_signature = after_max[2 * l_buyer_len..].to_vec();

        Ok(Self {
            creator_sig_suite_id,
            creator_pubkey,
            creator_max_tier: header.creator_max_tier,
            master_prefixes,
            creator_signature,
            buyer_sig_suite_id,
            marketplace_pubkey,
            policy_bytes,
            buyer_max_tier,
            buyer_prefixes,
            inner_ciphertext_prefixes,
            marketplace_signature,
        })
    }
}

#[cfg(test)]
mod spec_tests {
    use crate::provenance::pqc::{
        COMPOSITE_SIG_BYTES, COMPOSITE_SIG_PUBKEY_BYTES, SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
    };
    use crate::provenance::security::Dai2Envelope;
    use crate::provenance::{
        Dau2Envelope, WatermarkSeedScope, build_buyer_receipt_v2, build_creator_manifest_v2,
        build_plaintext_shared_v1, build_plaintext_shared_v1_with_dbin, build_record_nonce_v1,
        compute_ciphertext_prefixes_v1, compute_creator_signed_manifest_sha256,
        compute_immutable_header_sha256, compute_license_policy_sha256,
        compute_plaintext_prefixes_v1, derive_watermark_seed_hmac_sha256, encode_prefix_list,
        enforce_distribution_policy, parse_prefix_list,
    };
    use crate::schema::{DistributionPolicy, DnamJsonHeader, DnamProtectionProfile};
    use alloc::{string::ToString, vec, vec::Vec};
    use proptest::prelude::*;
    use serde_json::json;

    /// verify[sec.taxonomy.overview]
    /// verify[sec.jcs.immutable-header-digest]
    /// verify[sec.policy.distribution-policy]
    /// verify[sec.drm.protection-profiles]
    #[test]
    fn test_security_taxonomy_jcs_digest_and_distribution_policy() {
        assert_eq!(DnamProtectionProfile::Open as u8, 0);
        assert_eq!(DnamProtectionProfile::DeviceAllowlisted as u8, 1);
        assert_eq!(DnamProtectionProfile::EnclaveSealed as u8, 2);

        let mut header = DnamJsonHeader::default_reference();
        let d0 = compute_immutable_header_sha256(&header).unwrap();
        header
            .user_metadata
            .insert("custom".to_string(), json!("value"));
        let d1 = compute_immutable_header_sha256(&header).unwrap();
        assert_eq!(d0, d1);

        header.metadata.distribution_policy = Some(DistributionPolicy {
            allowed_protection_profiles: vec![DnamProtectionProfile::EnclaveSealed],
            allowed_oem_vendors: vec!["darkglass:anagram_rk3582".to_string()],
        });
        assert!(enforce_distribution_policy(&header, DnamProtectionProfile::Open).is_err());
        assert!(
            enforce_distribution_policy(&header, DnamProtectionProfile::DeviceAllowlisted).is_err()
        );
    }

    /// verify[sec.sig.prefix-delegation]
    /// verify[sec.sig.dau1-envelope]
    /// verify[sec.sig.offline-auth]
    #[test]
    fn test_prefix_delegation_dau2_envelope_and_offline_auth() {
        let shared = build_plaintext_shared_v1(&[0x11; 64], &[0x22; 128], &[0x33; 64]);
        let header_sha = [0x44u8; 32];
        let tiers: [&[u8]; 4] = [&[1; 64], &[2; 64], &[3; 64], &[4; 64]];
        let master_prefixes =
            compute_plaintext_prefixes_v1(b"DNAM-MASTER-PREFIX-V1", &header_sha, &shared, &tiers)
                .unwrap();
        assert_eq!(master_prefixes.len(), 4);

        let encoded_list = encode_prefix_list(&master_prefixes).unwrap();
        assert_eq!(encoded_list.len(), 1 + 33 * 4);
        assert_eq!(
            parse_prefix_list(&encoded_list, 3).unwrap(),
            master_prefixes
        );

        let creator_pk = vec![0x55u8; COMPOSITE_SIG_PUBKEY_BYTES];
        let creator_sig = vec![0x66u8; COMPOSITE_SIG_BYTES];
        let creator_msg = build_creator_manifest_v2(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            &creator_pk,
            &header_sha,
            &master_prefixes,
        )
        .unwrap();
        let creator_id = compute_creator_signed_manifest_sha256(&creator_msg, &creator_sig);

        let policy_bytes = b"tier=pro;offline=forever";
        let policy_sha = compute_license_policy_sha256(policy_bytes);
        let buyer_prefixes = compute_plaintext_prefixes_v1(
            b"DNAM-BUYER-PREFIX-V1",
            &header_sha,
            &shared,
            &tiers[..3],
        )
        .unwrap();
        let market_pk = vec![0x77u8; COMPOSITE_SIG_PUBKEY_BYTES];
        let market_sig = vec![0x88u8; COMPOSITE_SIG_BYTES];
        let buyer_msg = build_buyer_receipt_v2(
            SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            &market_pk,
            &creator_id,
            &policy_sha,
            0,
            &buyer_prefixes,
            None,
            &[],
        )
        .unwrap();
        assert!(!buyer_msg.is_empty());

        let dau0 = Dau2Envelope {
            creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            auth_kind: 0,
            creator_pubkey: creator_pk.clone(),
            creator_max_tier: 3,
            master_prefixes: master_prefixes.clone(),
            creator_signature: creator_sig.clone(),
            buyer_sig_suite_id: None,
            marketplace_pubkey: None,
            policy_bytes: Vec::new(),
            buyer_max_tier: None,
            buyer_prefixes: Vec::new(),
            marketplace_signature: None,
        };
        let dau0_bytes = dau0.to_bytes().unwrap();
        assert_eq!(
            dau0_bytes.len(),
            12 + COMPOSITE_SIG_PUBKEY_BYTES + (1 + 33 * 4) + COMPOSITE_SIG_BYTES
        );
        assert_eq!(Dau2Envelope::from_bytes(&dau0_bytes).unwrap(), dau0);

        let dau1 = Dau2Envelope {
            creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            auth_kind: 1,
            creator_pubkey: creator_pk.clone(),
            creator_max_tier: 3,
            master_prefixes: master_prefixes.clone(),
            creator_signature: creator_sig.clone(),
            buyer_sig_suite_id: Some(SUITE_SIG_MLDSA87_ECDSA_P384_SHA384),
            marketplace_pubkey: Some(market_pk.clone()),
            policy_bytes: policy_bytes.to_vec(),
            buyer_max_tier: Some(2),
            buyer_prefixes: buyer_prefixes.clone(),
            marketplace_signature: Some(market_sig.clone()),
        };
        let dau1_bytes = dau1.to_bytes().unwrap();
        assert_eq!(Dau2Envelope::from_bytes(&dau1_bytes).unwrap(), dau1);

        let inner_ct_prefixes =
            compute_ciphertext_prefixes_v1(&[0x99u8; 32], &[0xAA; 64], &tiers[..3]).unwrap();
        let dai2 = Dai2Envelope {
            creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            creator_pubkey: creator_pk,
            creator_max_tier: 3,
            master_prefixes,
            creator_signature: creator_sig,
            buyer_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
            marketplace_pubkey: market_pk,
            policy_bytes: policy_bytes.to_vec(),
            buyer_max_tier: 2,
            buyer_prefixes,
            inner_ciphertext_prefixes: inner_ct_prefixes,
            marketplace_signature: market_sig,
        };
        let dai2_bytes = dai2.to_bytes().unwrap();
        assert_eq!(
            dai2_bytes.len(),
            Dai2Envelope::wire_byte_len(3, 2, policy_bytes.len())
        );
        assert_eq!(Dai2Envelope::from_bytes(&dai2_bytes).unwrap(), dai2);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(16))]

        /// verify[sec.sig.prefix-delegation]
        /// verify[sec.drm.hpke-record-encryption]
        /// verify[sec.watermark.seed-derivation]
        #[test]
        fn prop_dau2_roundtrip_hpke_nonce_and_watermark_domain_separation(
            pk_fill in any::<u8>(),
            hdr_sha in prop::array::uniform32(any::<u8>()),
            shared_bytes in prop::collection::vec(any::<u8>(), 1..128),
            record_id in 0u8..5u8,
            wm_key in prop::array::uniform32(any::<u8>()),
            owning_tier in 0u8..=3u8,
        ) {
            let t0 = [0xAAu8; 64];
            let pfxs = compute_plaintext_prefixes_v1(
                b"DNAM-MASTER-PREFIX-V1",
                &hdr_sha,
                &shared_bytes,
                &[&t0],
            ).unwrap();
            let creator_pk = vec![pk_fill; COMPOSITE_SIG_PUBKEY_BYTES];
            let dau = Dau2Envelope {
                creator_sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                auth_kind: 0,
                creator_pubkey: creator_pk.clone(),
                creator_max_tier: 0,
                master_prefixes: pfxs,
                creator_signature: vec![0x55u8; COMPOSITE_SIG_BYTES],
                buyer_sig_suite_id: None,
                marketplace_pubkey: None,
                policy_bytes: Vec::new(),
                buyer_max_tier: None,
                buyer_prefixes: Vec::new(),
                marketplace_signature: None,
            };
            let wire = dau.to_bytes().unwrap();
            prop_assert_eq!(Dau2Envelope::from_bytes(&wire).unwrap(), dau);

            let n1 = build_record_nonce_v1(record_id as u32).unwrap();
            let n2 = build_record_nonce_v1(((record_id as u32) + 1) % 5).unwrap();
            prop_assert_ne!(n1, n2);

            let scope = WatermarkSeedScope {
                sig_suite_id: SUITE_SIG_MLDSA87_ECDSA_P384_SHA384,
                marketplace_pubkey: creator_pk,
                watermark_key_id: [1u8; 16],
                creator_signed_manifest_sha256: hdr_sha,
                model_id: [2u8; 16],
                watermark_profile_sha256: hdr_sha,
                owning_tier,
            };
            let s_shared = derive_watermark_seed_hmac_sha256(&wm_key, &scope, None).unwrap();
            let s_buyer = derive_watermark_seed_hmac_sha256(
                &wm_key,
                &scope,
                Some((&[3u8; 16], &[4u8; 16])),
            ).unwrap();
            prop_assert_ne!(s_shared, s_buyer);

            let empty_framed = build_plaintext_shared_v1_with_dbin(b"pre", b"dir", b"shr", &[]);
            prop_assert_eq!(empty_framed, build_plaintext_shared_v1(b"pre", b"dir", b"shr"));
            let dbin_framed = build_plaintext_shared_v1_with_dbin(b"pre", b"dir", &[], &[0xAB; 64]);
            prop_assert_ne!(dbin_framed, build_plaintext_shared_v1(b"pre", b"dir", &[]));
        }
    }
}
