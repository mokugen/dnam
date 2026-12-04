//! Shared FFT, thermal-hiss noise-floor utilities, 33-band Welch `LTAS`, and 4-tier quality
//! certification (`ref[qual.uatt.erblet-frame]`, `ref[qual.tiers.benchmark-matrix]`).

pub mod certification;
pub mod fft;
pub mod ltas;
pub mod noise_floor;

pub use certification::{
    ChannelCertTargetCache, DRY_SILENCE_EPS, DrySilentGapMask, MIN_DRY_SILENT_GAP_SECS,
    POST_T60_GAP_AMP_RATIO, StereoCertTargetCache, TierCertificationReport, certify_tier_audio,
    certify_tier_audio_with_cache, certify_tier_audio_with_gaps, check_adjacent_tier_monotone,
    has_dry_silent_gap_violation, is_tier_pair_monotone,
};
pub use fft::{Radix2FftPlan, build_hann_window, compute_welch_seg_starts};
pub use ltas::{
    LtasChannelReport, LtasInterval, LtasLossMode, Welch33TargetCache,
    canonical_ltas_33_centers_hz, canonical_ltas_33_intervals_hz, compute_ltas_channel,
    eval_ltas_and_nyquist_fused, eval_ltas_loss_and_adjoint, eval_nyquist_hinge_and_adjoint,
};
pub use noise_floor::{
    EXCESS_TAU_FRAC, EXCESS_TAU_MIN, ONE_DB_POWER_FACTOR, SNR_EPS, smooth_excess_sq, snr_weight,
};
