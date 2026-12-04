//! Cross-stem contrastive FiLM descriptors, representative stem selection, and
//! tapered `1.5-entmax` disentanglement regularization (`#7`,
//! `ref[train.pipeline.backbone-trajectory-opt]`).
//!
//! All analysis operates strictly on aligned audio stems and derived `68-D`
//! perceptual/temporal difference descriptors—never on fixture names, target
//! frequencies, or control-name strings (`REQ-1.6`, `REQ-1.9`).

mod descriptors;
mod disent;

pub use descriptors::{
    CONTRASTIVE_DESCRIPTOR_DIMS, CONTRASTIVE_ENVELOPE_BINS, CONTRASTIVE_ERB_DIMS,
    CONTRASTIVE_MAX_REP_STEMS, CONTRASTIVE_STAIRCASE_BINS, StemDifferenceDescriptor,
    compute_cosine_similarity_matrix, compute_cross_stem_descriptors, select_representative_stems,
};
pub use disent::{DisentanglementConfig, disentanglement_taper, eval_disentanglement_loss_and_vjp};
