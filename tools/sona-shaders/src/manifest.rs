#![forbid(unsafe_code)]

//! Canonical 7-kernel SONA v5.0 registry, expected binding ABI specs, browser WebGPU preparation,
//! and JSON manifest types (`ADR-0030`, `ref[train.pipeline.webgpu-scans-and-ozaki]`).

use crate::abi::{UNIFORM_STRUCT_BYTES, WORKGROUP_SIZE};
use serde::{Deserialize, Serialize};

/// Current manifest schema version emitted by `sona-shaders-gen`.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Target triple passed to `spirv-builder`.
pub const SHADER_TARGET_TRIPLE: &str = "spirv-unknown-naga-wgsl";

/// Canonical identifiers of all seven 32-bit SONA v5.0 WebGPU compute kernels (`<= 4,096 B` SRAM).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelId {
    StripLmFwd256,
    StripLmAdj256,
    StripDsFwd256,
    StripDsAdj256,
    ReadoutDownsample256,
    OzakiGramRhsI32,
    InnerOptStep,
}

impl KernelId {
    /// Returns the WGSL entry point and file stem for this kernel.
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

    /// Looks up the canonical [`ExpectedKernelSpec`] for this kernel.
    #[must_use]
    pub const fn expected_spec(self) -> &'static ExpectedKernelSpec {
        match self {
            Self::StripLmFwd256 => &EXPECTED_KERNELS[0],
            Self::StripLmAdj256 => &EXPECTED_KERNELS[1],
            Self::StripDsFwd256 => &EXPECTED_KERNELS[2],
            Self::StripDsAdj256 => &EXPECTED_KERNELS[3],
            Self::ReadoutDownsample256 => &EXPECTED_KERNELS[4],
            Self::OzakiGramRhsI32 => &EXPECTED_KERNELS[5],
            Self::InnerOptStep => &EXPECTED_KERNELS[6],
        }
    }
}

/// Binding access class expected in WGSL `@group(0) @binding(N)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingAccess {
    Uniform,
    StorageRead,
    StorageReadWrite,
}

/// Expected binding declaration for a compute kernel.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BindingSpec {
    pub binding: u32,
    pub name: &'static str,
    pub access: BindingAccess,
}

/// Static ABI contract verified by [`crate::validate::validate_kernel_wgsl`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExpectedKernelSpec {
    pub id: KernelId,
    pub entry_point: &'static str,
    pub workgroup_size: [u32; 3],
    pub uniform_bytes: u32,
    pub bindings: &'static [BindingSpec],
}

const STRIP_LM_FWD_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "inputs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 2,
        name: "mod_inputs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "stage_params",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "tile_checkpoints",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 5,
        name: "outputs",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 6,
        name: "aux_outputs",
        access: BindingAccess::StorageReadWrite,
    },
];

const STRIP_LM_ADJ_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "inputs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 2,
        name: "mod_inputs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "stage_params",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "tile_checkpoints",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 5,
        name: "upstream_adjs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 6,
        name: "downstream_adjs",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 7,
        name: "param_grads",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 8,
        name: "tile_adj_boundaries",
        access: BindingAccess::StorageReadWrite,
    },
];

const STRIP_DS_FWD_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "inputs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 2,
        name: "p_carrier",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "cell_params",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "tile_checkpoints",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 5,
        name: "y_s_outputs",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 6,
        name: "e_outputs",
        access: BindingAccess::StorageReadWrite,
    },
];

const STRIP_DS_ADJ_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "inputs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 2,
        name: "p_carrier",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "cell_params",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "tile_checkpoints",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 5,
        name: "upstream_adjs",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 6,
        name: "downstream_adjs",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 7,
        name: "param_grads",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 8,
        name: "tile_adj_boundaries",
        access: BindingAccess::StorageReadWrite,
    },
];

const READOUT_DOWNSAMPLE_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "l2_taps",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 2,
        name: "l4_taps",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "l5_taps",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "readout_params",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 5,
        name: "dry_or_upstream_adj",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 6,
        name: "primary_out",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 7,
        name: "s_core_or_l5_adj_out",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 8,
        name: "weight_grads",
        access: BindingAccess::StorageReadWrite,
    },
];

const OZAKI_GRAM_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "features",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 2,
        name: "targets",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "col_scales",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "ozaki_buckets",
        access: BindingAccess::StorageReadWrite,
    },
];

const INNER_OPT_BINDINGS: &[BindingSpec] = &[
    BindingSpec {
        binding: 0,
        name: "uniforms",
        access: BindingAccess::Uniform,
    },
    BindingSpec {
        binding: 1,
        name: "theta_candidates",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 2,
        name: "grad_candidates",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 3,
        name: "param_bounds_and_ste_mask",
        access: BindingAccess::StorageRead,
    },
    BindingSpec {
        binding: 4,
        name: "adamw_m_v_or_lbfgs",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 5,
        name: "search_dir",
        access: BindingAccess::StorageReadWrite,
    },
    BindingSpec {
        binding: 6,
        name: "diag_precond",
        access: BindingAccess::StorageRead,
    },
];

/// Canonical specification table for all seven SONA v5.0 WebGPU compute kernels.
pub const EXPECTED_KERNELS: [ExpectedKernelSpec; 7] = [
    ExpectedKernelSpec {
        id: KernelId::StripLmFwd256,
        entry_point: KernelId::StripLmFwd256.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: STRIP_LM_FWD_BINDINGS,
    },
    ExpectedKernelSpec {
        id: KernelId::StripLmAdj256,
        entry_point: KernelId::StripLmAdj256.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: STRIP_LM_ADJ_BINDINGS,
    },
    ExpectedKernelSpec {
        id: KernelId::StripDsFwd256,
        entry_point: KernelId::StripDsFwd256.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: STRIP_DS_FWD_BINDINGS,
    },
    ExpectedKernelSpec {
        id: KernelId::StripDsAdj256,
        entry_point: KernelId::StripDsAdj256.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: STRIP_DS_ADJ_BINDINGS,
    },
    ExpectedKernelSpec {
        id: KernelId::ReadoutDownsample256,
        entry_point: KernelId::ReadoutDownsample256.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: READOUT_DOWNSAMPLE_BINDINGS,
    },
    ExpectedKernelSpec {
        id: KernelId::OzakiGramRhsI32,
        entry_point: KernelId::OzakiGramRhsI32.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: OZAKI_GRAM_BINDINGS,
    },
    ExpectedKernelSpec {
        id: KernelId::InnerOptStep,
        entry_point: KernelId::InnerOptStep.entry_point(),
        workgroup_size: [WORKGROUP_SIZE, 1, 1],
        uniform_bytes: UNIFORM_STRUCT_BYTES as u32,
        bindings: INNER_OPT_BINDINGS,
    },
];

const _: () = assert!(EXPECTED_KERNELS.len() == 7);

/// Binding record persisted into `wgsl/manifest.json`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BindingRecord {
    pub group: u32,
    pub binding: u32,
    pub access: BindingAccess,
}

/// Artifact metadata persisted for one `.wgsl` file inside `wgsl/manifest.json`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShaderArtifactRecord {
    pub name: String,
    pub wgsl_path: String,
    pub sha256: String,
    pub workgroup_sram_bytes: u32,
    pub bindings: Vec<BindingRecord>,
}

/// Top-level `wgsl/manifest.json` describing portable and subgroup shader builds.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ShaderManifest {
    pub version: u32,
    pub target: String,
    pub portable: Vec<ShaderArtifactRecord>,
    pub subgroups: Vec<ShaderArtifactRecord>,
}

/// Prepends `enable subgroups;` when submitting a subgroup-enabled WGSL shader to browser
/// `navigator.gpu` (`Tint`), keeping checked-in artifacts directly parseable by `naga`.
#[must_use]
pub fn prepare_for_browser_webgpu(wgsl: &str, uses_subgroups: bool) -> String {
    if uses_subgroups && !wgsl.contains("enable subgroups;") {
        format!("enable subgroups;\n{wgsl}")
    } else {
        wgsl.to_owned()
    }
}
