//! Physics-driven signal seeders preserved for SONA v5.0 (`524,288`-pt GCC-PHAT delay peak
//! extractor and modulation statistics, `ref[train.pipeline.physics-probe]`).

pub mod gcc_phat;

pub use gcc_phat::{
    GCC_LS_EVAL_CAP, GCC_MAX_FFT_LEN, GCC_MAX_LAG_48K, GccPeakStats,
    detect_gcc_phat_cepstrum_peaks, scaled_gcc_max_lag,
};
