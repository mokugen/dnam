//! Physics-driven signal seeders preserved for SONA v5.0 (`524,288`-pt GCC-PHAT delay peak
//! extractor, `<= 16 Hz` Quad-LFO + `±64 Hz` shimmer seeder, and `< 0.5 ms` CPU `Op-P` probe,
//! `ref[train.pipeline.physics-probe]`).

pub mod gcc_phat;
pub mod ssm_lfo;

pub use gcc_phat::{
    GCC_LS_EVAL_CAP, GCC_MAX_FFT_LEN, GCC_MAX_LAG_48K, GccPeakStats,
    detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag,
};
pub use ssm_lfo::{
    OpPProbeSummary, SSM_CHIRP_Z_GRID_POINTS, SSM_LFO_MAX_HZ, SSM_QUAD_LFO_COUNT,
    SSM_SHIMMER_MAX_HZ, SsmLfoSeed, refine_peak_hz_jacobsen_chirp_z, run_cpu_op_p_probe,
    seed_sparse_er_from_gcc_phat, seed_ssm_lfo_and_shimmer,
};
