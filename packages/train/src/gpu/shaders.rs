//! Embedded AOT-compiled SONA v5.0 WGSL compute shaders, zero-`serde` `manifest.json`
//! verification (`sha2::Sha256` + `<= 4,096 B` strict workgroup SRAM checks), and browser WebGPU
//! `enable subgroups;` helper (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use sha2::{Digest, Sha256};

use super::abi::{
    INNER_OPT_SRAM_BYTES, MAX_WORKGROUP_SRAM_BYTES, OZAKI_GRAM_SRAM_BYTES,
    READOUT_DOWNSAMPLE_SRAM_BYTES, STRIP_DS_SRAM_BYTES, STRIP_LM_SRAM_BYTES,
};
use crate::error::TrainError;

/// Canonical checked-in WGSL manifest JSON emitted by `tools/sona-shaders`.
pub const MANIFEST_JSON: &str = include_str!("../../../../tools/sona-shaders/wgsl/manifest.json");

const PORTABLE_STRIP_LM_FWD: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/strip_lm_fwd_256.wgsl");
const PORTABLE_STRIP_LM_ADJ: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/strip_lm_adj_256.wgsl");
const PORTABLE_STRIP_DS_FWD: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/strip_ds_fwd_256.wgsl");
const PORTABLE_STRIP_DS_ADJ: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/strip_ds_adj_256.wgsl");
const PORTABLE_READOUT_DOWNSAMPLE: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/readout_downsample_256.wgsl");
const PORTABLE_OZAKI: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/ozaki_gram_rhs_i32.wgsl");
const PORTABLE_INNER_OPT: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/inner_opt_step.wgsl");

const SUBGROUPS_STRIP_LM_FWD: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/strip_lm_fwd_256.wgsl");
const SUBGROUPS_STRIP_LM_ADJ: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/strip_lm_adj_256.wgsl");
const SUBGROUPS_STRIP_DS_FWD: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/strip_ds_fwd_256.wgsl");
const SUBGROUPS_STRIP_DS_ADJ: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/strip_ds_adj_256.wgsl");
const SUBGROUPS_READOUT_DOWNSAMPLE: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/readout_downsample_256.wgsl");
const SUBGROUPS_OZAKI: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/ozaki_gram_rhs_i32.wgsl");
const SUBGROUPS_INNER_OPT: &str =
    include_str!("../../../../tools/sona-shaders/wgsl/subgroups/inner_opt_step.wgsl");

/// Identifier for all seven canonical 32-bit SONA v5.0 GPU/CPU compute kernels (`<= 4,096 B` SRAM).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelId {
    /// Fused `L + M` forward scan (`4,096 B` SRAM).
    StripLmFwd256,
    /// Fused `L + M` 3-pass reverse BPTT adjoint scan (`4,096 B` SRAM).
    StripLmAdj256,
    /// Fused `D + S` forward scan (`2,064 B` SRAM).
    StripDsFwd256,
    /// Fused `D + S` 3-pass reverse BPTT adjoint scan (`2,064 B` SRAM).
    StripDsAdj256,
    /// Pre-downsample `W_ro * Phi` contraction, `Phi` assembly, and FIR-transpose adjoint (`2,560 B` SRAM).
    ReadoutDownsample256,
    /// Integer `i32` Ozaki `(2^8, 2^16, 2^24)` Gram and RHS contraction (`4,096 B` SRAM).
    OzakiGramRhsI32,
    /// Multi-candidate `(1, num_candidates, 1)` strided AdamW / L-SSBroyden inner step (`2,560 B` SRAM).
    InnerOptStep,
}

impl KernelId {
    /// Ordered slice of all seven canonical SONA v5.0 compute kernels.
    pub const ALL: [Self; 7] = [
        Self::StripLmFwd256,
        Self::StripLmAdj256,
        Self::StripDsFwd256,
        Self::StripDsAdj256,
        Self::ReadoutDownsample256,
        Self::OzakiGramRhsI32,
        Self::InnerOptStep,
    ];

    /// WGSL compute entry point name matching `manifest.json`.
    #[inline]
    #[must_use]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::StripLmFwd256 => "strip_lm_fwd_256",
            Self::StripLmAdj256 => "strip_lm_adj_256",
            Self::StripDsFwd256 => "strip_ds_fwd_256",
            Self::StripDsAdj256 => "strip_ds_adj_256",
            Self::ReadoutDownsample256 => "readout_downsample_256",
            Self::OzakiGramRhsI32 => "ozaki_gram_rhs_i32",
            Self::InnerOptStep => "inner_opt_step",
        }
    }

    /// Expected per-workgroup shared memory footprint in bytes (`<= 4,096 B`).
    #[inline]
    #[must_use]
    pub const fn expected_sram_bytes(self) -> usize {
        match self {
            Self::StripLmFwd256 | Self::StripLmAdj256 => STRIP_LM_SRAM_BYTES,
            Self::StripDsFwd256 | Self::StripDsAdj256 => STRIP_DS_SRAM_BYTES,
            Self::ReadoutDownsample256 => READOUT_DOWNSAMPLE_SRAM_BYTES,
            Self::OzakiGramRhsI32 => OZAKI_GRAM_SRAM_BYTES as usize,
            Self::InnerOptStep => INNER_OPT_SRAM_BYTES as usize,
        }
    }
}

/// Target WGSL shader compilation variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderVariant {
    /// Strict baseline WebGPU shared-memory reductions without subgroup ops.
    Portable,
    /// Hardware subgroup reductions (requiring `wgpu::Features::SUBGROUP` / browser `subgroups`).
    Subgroups,
}

impl ShaderVariant {
    /// Human-readable variant identifier matching `manifest.json` keys.
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Subgroups => "subgroups",
        }
    }
}

/// Returns the checked-in embedded WGSL source for `(id, variant)`.
#[inline]
#[must_use]
pub const fn embedded_wgsl(id: KernelId, variant: ShaderVariant) -> &'static str {
    match (variant, id) {
        (ShaderVariant::Portable, KernelId::StripLmFwd256) => PORTABLE_STRIP_LM_FWD,
        (ShaderVariant::Portable, KernelId::StripLmAdj256) => PORTABLE_STRIP_LM_ADJ,
        (ShaderVariant::Portable, KernelId::StripDsFwd256) => PORTABLE_STRIP_DS_FWD,
        (ShaderVariant::Portable, KernelId::StripDsAdj256) => PORTABLE_STRIP_DS_ADJ,
        (ShaderVariant::Portable, KernelId::ReadoutDownsample256) => PORTABLE_READOUT_DOWNSAMPLE,
        (ShaderVariant::Portable, KernelId::OzakiGramRhsI32) => PORTABLE_OZAKI,
        (ShaderVariant::Portable, KernelId::InnerOptStep) => PORTABLE_INNER_OPT,
        (ShaderVariant::Subgroups, KernelId::StripLmFwd256) => SUBGROUPS_STRIP_LM_FWD,
        (ShaderVariant::Subgroups, KernelId::StripLmAdj256) => SUBGROUPS_STRIP_LM_ADJ,
        (ShaderVariant::Subgroups, KernelId::StripDsFwd256) => SUBGROUPS_STRIP_DS_FWD,
        (ShaderVariant::Subgroups, KernelId::StripDsAdj256) => SUBGROUPS_STRIP_DS_ADJ,
        (ShaderVariant::Subgroups, KernelId::ReadoutDownsample256) => SUBGROUPS_READOUT_DOWNSAMPLE,
        (ShaderVariant::Subgroups, KernelId::OzakiGramRhsI32) => SUBGROUPS_OZAKI,
        (ShaderVariant::Subgroups, KernelId::InnerOptStep) => SUBGROUPS_INNER_OPT,
    }
}

/// Prepares WGSL source for browser `navigator.gpu` WebGPU execution by prepending `enable subgroups;`
/// only when targeting [`ShaderVariant::Subgroups`] and missing an explicit directive.
#[must_use]
pub fn prepare_for_browser_webgpu(wgsl: &str, variant: ShaderVariant) -> String {
    if matches!(variant, ShaderVariant::Subgroups)
        && wgsl.contains("subgroup")
        && !wgsl.contains("enable subgroups;")
    {
        let mut out = String::with_capacity("enable subgroups;\n".len() + wgsl.len());
        out.push_str("enable subgroups;\n");
        out.push_str(wgsl);
        out
    } else {
        wgsl.to_owned()
    }
}

fn extract_section<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let key_pos = json.find(&needle)?;
    let rest = &json[key_pos + needle.len()..];
    let arr_start = rest.find('[')?;
    let bytes = rest.as_bytes();
    let mut depth = 0_i32;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate().skip(arr_start) {
        if escaped {
            escaped = false;
            continue;
        }
        if in_str {
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[arr_start..=idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_json_str_field<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let after = obj[pos + pat.len()..].trim_start();
    let after_colon = after.strip_prefix(':')?.trim_start();
    let body = after_colon.strip_prefix('"')?;
    let end = body.find('"')?;
    Some(&body[..end])
}

fn find_json_usize_field(obj: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let after = obj[pos + pat.len()..].trim_start();
    let after_colon = after.strip_prefix(':')?.trim_start();
    let digits: String = after_colon
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn decode_hex_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0_u8; 32];
    for i in 0..32 {
        let pair = core::str::from_utf8(&bytes[i * 2..i * 2 + 2]).ok()?;
        out[i] = u8::from_str_radix(pair, 16).ok()?;
    }
    Some(out)
}

fn split_entry_objects(section: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = section.as_bytes();
    let mut depth = 0_i32;
    let mut start = None;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'{' => {
                if depth == 0 {
                    start = Some(idx);
                }
                depth += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0
                    && let Some(s) = start.take()
                {
                    out.push(&section[s..=idx]);
                }
            }
            _ => {}
        }
    }
    out
}

/// Verifies all 14 embedded SONA v5.0 `.wgsl` shader sources against `manifest_json`
/// (`sha2::Sha256` digest equality and `workgroup_sram_bytes <= 4,096 B`).
pub fn verify_manifest_digests(manifest_json: &str) -> Result<(), TrainError> {
    for variant in [ShaderVariant::Portable, ShaderVariant::Subgroups] {
        let section =
            extract_section(manifest_json, variant.label()).ok_or(TrainError::KernelMismatch {
                context: "wgsl_manifest",
                detail: "missing portable or subgroups array section",
            })?;
        let entries = split_entry_objects(section);
        for id in KernelId::ALL {
            let entry_name = id.entry_point();
            let obj = entries
                .iter()
                .copied()
                .find(|e| find_json_str_field(e, "name") == Some(entry_name))
                .ok_or(TrainError::KernelMismatch {
                    context: entry_name,
                    detail: "missing kernel entry in wgsl manifest",
                })?;

            let sram = find_json_usize_field(obj, "workgroup_sram_bytes").ok_or(
                TrainError::KernelMismatch {
                    context: entry_name,
                    detail: "missing workgroup_sram_bytes in manifest",
                },
            )?;
            if sram > MAX_WORKGROUP_SRAM_BYTES || sram != id.expected_sram_bytes() {
                return Err(TrainError::KernelMismatch {
                    context: entry_name,
                    detail: "workgroup_sram_bytes violates manifest/ABI bound",
                });
            }

            let expected_hex =
                find_json_str_field(obj, "sha256").ok_or(TrainError::KernelMismatch {
                    context: entry_name,
                    detail: "missing sha256 field in manifest",
                })?;
            let expected = decode_hex_32(expected_hex).ok_or(TrainError::KernelMismatch {
                context: entry_name,
                detail: "invalid hex sha256 digest in manifest",
            })?;
            let actual: [u8; 32] = Sha256::digest(embedded_wgsl(id, variant).as_bytes()).into();
            if actual != expected {
                return Err(TrainError::ShaderManifestMismatch {
                    kernel: entry_name,
                    expected,
                    actual,
                });
            }
        }
    }
    Ok(())
}

/// Verifies all 14 embedded `.wgsl` shaders against `tools/sona-shaders/wgsl/manifest.json`.
pub fn verify_embedded_shader_digests() -> Result<(), TrainError> {
    verify_manifest_digests(MANIFEST_JSON)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_manifest_digests_and_browser_webgpu_prefix() {
        // verify[train.pipeline.webgpu-scans-and-ozaki]
        verify_embedded_shader_digests().expect("checked-in WGSL manifest must verify cleanly");

        let sub_ozaki = embedded_wgsl(KernelId::OzakiGramRhsI32, ShaderVariant::Subgroups);
        let browser_sub = prepare_for_browser_webgpu(sub_ozaki, ShaderVariant::Subgroups);
        assert!(browser_sub.starts_with("enable subgroups;\n"));
        let browser_sub_idem = prepare_for_browser_webgpu(&browser_sub, ShaderVariant::Subgroups);
        assert_eq!(browser_sub, browser_sub_idem);

        let sub_lm = embedded_wgsl(KernelId::StripLmFwd256, ShaderVariant::Subgroups);
        assert_eq!(
            prepare_for_browser_webgpu(sub_lm, ShaderVariant::Subgroups),
            sub_lm
        );
        let port_wgsl = embedded_wgsl(KernelId::OzakiGramRhsI32, ShaderVariant::Portable);
        assert_eq!(
            prepare_for_browser_webgpu(port_wgsl, ShaderVariant::Portable),
            port_wgsl
        );

        assert_eq!(
            verify_manifest_digests("{}"),
            Err(TrainError::KernelMismatch {
                context: "wgsl_manifest",
                detail: "missing portable or subgroups array section",
            })
        );
        let sha_key = "\"sha256\": \"";
        let first_sha_idx = MANIFEST_JSON
            .find(sha_key)
            .expect("manifest must contain strip_lm_fwd_256 sha256")
            + sha_key.len();
        let first_sha6 = &MANIFEST_JSON[first_sha_idx..first_sha_idx + 6];
        let replacement_hex = if first_sha6 == "000000" {
            "111111"
        } else {
            "000000"
        };
        let tampered = MANIFEST_JSON.replacen(first_sha6, replacement_hex, 1);
        assert!(matches!(
            verify_manifest_digests(&tampered),
            Err(TrainError::ShaderManifestMismatch {
                kernel: "strip_lm_fwd_256",
                ..
            })
        ));
        let bad_hex = MANIFEST_JSON.replacen(&format!("\"{first_sha6}"), "\"zzzzzz", 1);
        assert!(matches!(
            verify_manifest_digests(&bad_hex),
            Err(TrainError::KernelMismatch {
                detail: "invalid hex sha256 digest in manifest",
                ..
            })
        ));
        let bad_sram = MANIFEST_JSON.replacen("4096", "99999", 1);
        assert!(matches!(
            verify_manifest_digests(&bad_sram),
            Err(TrainError::KernelMismatch {
                detail: "workgroup_sram_bytes violates manifest/ABI bound",
                ..
            })
        ));
        let no_sram = MANIFEST_JSON.replacen("\"workgroup_sram_bytes\": 4096", "\"other\": 1", 1);
        assert!(matches!(
            verify_manifest_digests(&no_sram),
            Err(TrainError::KernelMismatch {
                detail: "missing workgroup_sram_bytes in manifest",
                ..
            })
        ));
        let no_kernel = MANIFEST_JSON.replacen("strip_lm_fwd_256", "unknown_kernel", 1);
        assert!(matches!(
            verify_manifest_digests(&no_kernel),
            Err(TrainError::KernelMismatch {
                detail: "missing kernel entry in wgsl manifest",
                ..
            })
        ));
    }
}
