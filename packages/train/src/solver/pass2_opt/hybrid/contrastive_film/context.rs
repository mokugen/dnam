//! Data-driven representative stem selection for multi-stem contrastive FiLM (`#7`).

use crate::TrainError;
use crate::perceptual::contrastive_film::{
    CONTRASTIVE_MAX_REP_STEMS, compute_cosine_similarity_matrix, compute_cross_stem_descriptors,
    select_representative_stems,
};
use crate::perceptual::loss::{SharedUattLossEvaluator, UattLossConfig};
use crate::perceptual::uatt::RepeatabilityBaseline;
use crate::solver::model::StereoTrainingPairs;
use crate::solver::pass2_opt::ContrastiveStemsSpec;

use super::multistem_eval::MultiStemAudioSlice;

const MIN_STEM_DIFF_NORM: f64 = 1.0e-6;

/// Repeatability & topology options for [`ContrastiveFilmContext::from_specs`].
pub(crate) struct ContrastiveLossSpec<'a> {
    pub sample_rate_hz: f64,
    pub warmup: usize,
    pub repeatability: Option<&'a RepeatabilityBaseline>,
    pub single_input: bool,
    pub is_stereo: bool,
}

/// Selected representative non-`StarCenter` stems and their cosine similarity submatrix.
pub(crate) struct ContrastiveFilmContext<'a> {
    pub rep_stems: Vec<MultiStemAudioSlice<'a>>,
    pub rep_loss_evals: Vec<SharedUattLossEvaluator>,
    pub cosine_rep: Vec<Vec<f64>>,
}

impl<'a> ContrastiveFilmContext<'a> {
    /// Builds a purely data-driven `K_rep <= 12` contrastive context from aligned audio stems.
    pub(crate) fn from_specs(
        star_pairs: StereoTrainingPairs<'a>,
        spec: &ContrastiveStemsSpec<'a>,
        loss_spec: ContrastiveLossSpec<'_>,
    ) -> Result<Self, TrainError> {
        let star_in_l = star_pairs.in_l;
        let star_in_r = star_pairs.in_r;
        let star_tgt_l = star_pairs.target_l;
        let star_tgt_r = star_pairs.target_r;
        let ContrastiveLossSpec {
            sample_rate_hz,
            warmup,
            repeatability,
            single_input,
            is_stereo,
        } = loss_spec;
        let n = star_in_l
            .len()
            .min(star_in_r.len())
            .min(star_tgt_l.len())
            .min(star_tgt_r.len());
        if n < 64 || spec.stems.is_empty() {
            return Ok(Self {
                rep_stems: Vec::new(),
                rep_loss_evals: Vec::new(),
                cosine_rep: Vec::new(),
            });
        }

        let mut valid_stems = Vec::new();
        let mut cand_targets = Vec::new();
        for s in spec.stems {
            let len = s
                .in_l
                .len()
                .min(s.in_r.len())
                .min(s.target_l.len())
                .min(s.target_r.len());
            if len >= n {
                valid_stems.push(MultiStemAudioSlice {
                    in_l: &s.in_l[..n],
                    in_r: &s.in_r[..n],
                    tgt_l: &s.target_l[..n],
                    tgt_r: &s.target_r[..n],
                });
                cand_targets.push((&s.target_l[..n], &s.target_r[..n]));
            }
        }
        if valid_stems.is_empty() {
            return Ok(Self {
                rep_stems: Vec::new(),
                rep_loss_evals: Vec::new(),
                cosine_rep: Vec::new(),
            });
        }

        let all_descs = compute_cross_stem_descriptors(
            &star_tgt_l[..n],
            &star_tgt_r[..n],
            &cand_targets,
            sample_rate_hz,
            spec.regime2_range,
        )?;
        let mut non_trivial_indices = Vec::new();
        let mut non_trivial_descs = Vec::new();
        for (idx, desc) in all_descs.into_iter().enumerate() {
            if desc.l2_norm() > MIN_STEM_DIFF_NORM {
                non_trivial_indices.push(idx);
                non_trivial_descs.push(desc);
            }
        }
        if non_trivial_descs.is_empty() {
            return Ok(Self {
                rep_stems: Vec::new(),
                rep_loss_evals: Vec::new(),
                cosine_rep: Vec::new(),
            });
        }

        let sim = compute_cosine_similarity_matrix(&non_trivial_descs);
        let selected_local =
            select_representative_stems(&non_trivial_descs, &sim, CONTRASTIVE_MAX_REP_STEMS);
        let k_rep = selected_local.len();
        let mut rep_stems = Vec::with_capacity(k_rep);
        let mut rep_loss_evals = Vec::with_capacity(k_rep);
        let mut cosine_rep = vec![vec![0.0_f64; k_rep]; k_rep];
        let loss_cfg = UattLossConfig {
            sample_rate_hz,
            warmup,
            single_input,
            is_stereo,
            ..UattLossConfig::default()
        };
        for (row_i, &loc_i) in selected_local.iter().enumerate() {
            let st = valid_stems[non_trivial_indices[loc_i]];
            rep_loss_evals.push(
                SharedUattLossEvaluator::from_stereo_pairs_and_repeatability(
                    StereoTrainingPairs {
                        in_l: st.in_l,
                        in_r: st.in_r,
                        target_l: st.tgt_l,
                        target_r: st.tgt_r,
                    },
                    None,
                    repeatability,
                    loss_cfg.clone(),
                )?,
            );
            rep_stems.push(st);
            for (col_j, &loc_j) in selected_local.iter().enumerate() {
                cosine_rep[row_i][col_j] = sim[loc_i][loc_j];
            }
        }

        Ok(Self {
            rep_stems,
            rep_loss_evals,
            cosine_rep,
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_representatives(&self) -> bool {
        !self.rep_stems.is_empty()
    }
}
