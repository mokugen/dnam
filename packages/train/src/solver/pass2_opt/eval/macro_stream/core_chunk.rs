//! Chunked forward & reverse `FrontSvfPreBank` + `CoreQuad` + `InterBlockTile` orchestration
//! executing directly via [`crate::runner::TrainRunner::fused_core_scan_256`],
//! [`crate::runner::TrainRunner::tile_mix_fwd_adj`], and
//! [`crate::runner::TrainRunner::adjoint_scan_256`] (`SPEC.md` §3.2).

mod adjoint;
mod forward;

pub(in crate::solver::pass2_opt) use adjoint::{
    reduce_deferred_tile_weight_grads, run_core_and_front_chunk_adjoint,
};
pub(in crate::solver::pass2_opt) use forward::{
    CoreChunkForwardOut, run_core_and_front_chunk_forward,
};

#[cfg(test)]
pub(super) struct CoreChunkTestBundle {
    pub model: crate::solver::model::SonaModelF64,
    pub ux_l: Vec<f64>,
    pub ux_r: Vec<f64>,
    pub cb_l: Vec<[f64; 4]>,
    pub cb_r: Vec<[f64; 4]>,
}

#[cfg(test)]
pub(super) fn sample_core_chunk_test_bundle(chunk_len: usize) -> CoreChunkTestBundle {
    let mut model = crate::solver::model::SonaModelF64::new(48_000.0);
    for q in 0..6 {
        model.core_quads[q].svf_g = [0.1, 0.2, 0.3, 0.4];
        model.core_quads[q].in_mid_weight = [0.6, 0.35, -0.25, 0.2];
        model.core_quads[q].in_side_weight = [0.15, -0.1, 0.1, -0.05];
        model.core_quads[q].tone_bp = [0.4, -0.2, 0.3, 0.15];
        model.core_quads[q].adaa_drive = [1.2, 0.8, 1.5, 1.0];
        model.core_quads[q].wavefolder_mix = [0.15; 4];
        model.core_quads[q].glu_mix = [0.2; 4];
    }
    for f in 0..2 {
        model.front_svf[f].front_svf_g = [0.12, 0.22, 0.35, 0.5];
        model.front_svf[f].front_svf_k = [0.7; 4];
        model.front_svf[f].front_c_lp = [0.5; 4];
        model.front_svf[f].front_c_bp = [0.3; 4];
        model.front_svf[f].front_c_u = [0.2; 4];
    }
    for t in 0..13 {
        model.tiles[t].w_odd_4x4[0] = [0.12, -0.08, 0.05, 0.03];
        model.tiles[t].w_odd_4x4[1] = [-0.06, 0.10, -0.04, 0.02];
        model.tiles[t].w_even_4x4[0] = [0.05; 4];
        model.tiles[t].w_lru_4x4[0] = [0.04; 4];
    }
    let ux_l: Vec<f64> = (0..chunk_len)
        .map(|t| 0.35 * ((t as f64) * 0.041).sin() + 0.15 * ((t as f64) * 0.11).cos())
        .collect();
    let ux_r: Vec<f64> = (0..chunk_len)
        .map(|t| 0.30 * ((t as f64) * 0.053).cos() - 0.12 * ((t as f64) * 0.09).sin())
        .collect();
    let cb_l: Vec<[f64; 4]> = (0..6 * chunk_len)
        .map(|i| {
            let s = 0.04 * ((i as f64) * 0.07).sin();
            [s, -0.5 * s, 0.25 * s, -0.1 * s]
        })
        .collect();
    let cb_r: Vec<[f64; 4]> = (0..6 * chunk_len)
        .map(|i| {
            let s = 0.035 * ((i as f64) * 0.09).cos();
            [-s, 0.4 * s, -0.2 * s, 0.15 * s]
        })
        .collect();
    CoreChunkTestBundle {
        model,
        ux_l,
        ux_r,
        cb_l,
        cb_r,
    }
}
