//! Wave-batched forward cascade (`Waves 0..=3` + `tile_mix_fwd_adj(0)`) and reverse BPTT adjoint
//! (`Waves 3..=0` + `tile_mix_fwd_adj(1,2,3)`) executing inside persistent [`super::GpuTrainArena`] with
//! automatic `<= 2,048`-frame chunked streaming (`ref[train.pipeline.webgpu-scans-and-ozaki]`).

mod adjoint;
mod chunking;
mod forward;

pub(super) use adjoint::run_wave_core_adjoint;
pub(super) use forward::run_wave_core_cascade;
