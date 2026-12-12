//! Canonical parameter/gradient packing and weighted accumulation helpers shared by Anchor
//! Co-Training and multi-stem end-to-end `GRA(u)` hypernetwork backpropagation.

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_FEATURES_PER_STRIP, SONA_V5_STAGES_L};
use dnam_vm::control::gra::{GRA_MAX_XI, GRA_OUT_DELTA_DIM, GRA_Z_HEAD_DIM};

use crate::solver::eval::SonaV5StripGradsF64;
use crate::solver::model::SonaV5StripF64;

use super::{GraGradsF64, GraParamsF64, StripCtrlGradsF64};

pub(super) fn pack_gra_static_params(gra: &GraParamsF64, out: &mut Vec<f64>) {
    let xd = gra.xi_dim;
    for r in 0..16 {
        out.extend_from_slice(&gra.mat.w_in[r][..xd]);
        out.extend_from_slice(&gra.mat.w_o[r]);
    }
    for r in 0..16 {
        out.extend_from_slice(&gra.mat.w_g[r]);
        out.extend_from_slice(&gra.mat.w_v[r]);
        out.extend_from_slice(&gra.mat.w_num[r]);
    }
    for r in 0..8 {
        out.extend_from_slice(&gra.mat.w_den[r]);
    }
    for k in 1..16 {
        out.extend_from_slice(&gra.mat.v_proto[k]);
    }
    if gra.has_rat_direct {
        for o in 0..GRA_OUT_DELTA_DIM {
            out.extend_from_slice(&gra.mat.w_rat_direct[o]);
        }
    }
}

pub(super) fn unpack_gra_static_params(gra: &mut GraParamsF64, src: &[f64], cursor: &mut usize) {
    let xd = gra.xi_dim;
    let mut take = |dst: &mut [f64]| {
        let len = dst.len();
        dst.copy_from_slice(&src[*cursor..*cursor + len]);
        *cursor += len;
    };
    for r in 0..16 {
        take(&mut gra.mat.w_in[r][..xd]);
        take(&mut gra.mat.w_o[r]);
    }
    for r in 0..16 {
        take(&mut gra.mat.w_g[r]);
        take(&mut gra.mat.w_v[r]);
        take(&mut gra.mat.w_num[r]);
    }
    for r in 0..8 {
        take(&mut gra.mat.w_den[r]);
    }
    for k in 1..16 {
        take(&mut gra.mat.v_proto[k]);
    }
    if gra.has_rat_direct {
        for o in 0..GRA_OUT_DELTA_DIM {
            take(&mut gra.mat.w_rat_direct[o]);
        }
    }
    gra.enforce_anchor_invariant();
}

pub(super) fn pack_gra_static_grads(
    grads: &GraGradsF64,
    xi_dim: usize,
    has_rat_direct: bool,
    out: &mut Vec<f64>,
) {
    for r in 0..16 {
        out.extend_from_slice(&grads.mat.w_in[r][..xi_dim]);
        out.extend_from_slice(&grads.mat.w_o[r]);
    }
    for r in 0..16 {
        out.extend_from_slice(&grads.mat.w_g[r]);
        out.extend_from_slice(&grads.mat.w_v[r]);
        out.extend_from_slice(&grads.mat.w_num[r]);
    }
    for r in 0..8 {
        out.extend_from_slice(&grads.mat.w_den[r]);
    }
    for k in 1..16 {
        out.extend_from_slice(&grads.mat.v_proto[k]);
    }
    if has_rat_direct {
        for o in 0..GRA_OUT_DELTA_DIM {
            out.extend_from_slice(&grads.mat.w_rat_direct[o]);
        }
    }
}

pub(super) fn pack_strip_ctrl_params(strip: &SonaV5StripF64, out: &mut Vec<f64>) {
    for st in 0..SONA_V5_STAGES_L {
        out.extend_from_slice(&strip.z_stage_l_g[st]);
        out.extend_from_slice(&strip.z_stage_l_k[st]);
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        out.extend_from_slice(&strip.z_stage_s_drive[c]);
        out.extend_from_slice(&strip.z_stage_d_bias[c]);
    }
    for k in 0..GRA_Z_HEAD_DIM {
        out.extend_from_slice(&strip.w_ro_head[k][0]);
        out.extend_from_slice(&strip.w_ro_head[k][1]);
    }
}

pub(super) fn unpack_strip_ctrl_params(
    strip: &mut SonaV5StripF64,
    src: &[f64],
    cursor: &mut usize,
) {
    let mut take = |dst: &mut [f64]| {
        let len = dst.len();
        dst.copy_from_slice(&src[*cursor..*cursor + len]);
        *cursor += len;
    };
    for st in 0..SONA_V5_STAGES_L {
        take(&mut strip.z_stage_l_g[st]);
        take(&mut strip.z_stage_l_k[st]);
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        take(&mut strip.z_stage_s_drive[c]);
        take(&mut strip.z_stage_d_bias[c]);
    }
    for k in 0..GRA_Z_HEAD_DIM {
        take(&mut strip.w_ro_head[k][0]);
        take(&mut strip.w_ro_head[k][1]);
    }
}

pub(super) fn pack_strip_ctrl_grads(grads: &StripCtrlGradsF64, out: &mut Vec<f64>) {
    for st in 0..SONA_V5_STAGES_L {
        out.extend_from_slice(&grads.z_stage_l_g[st]);
        out.extend_from_slice(&grads.z_stage_l_k[st]);
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        out.extend_from_slice(&grads.z_stage_s_drive[c]);
        out.extend_from_slice(&grads.z_stage_d_bias[c]);
    }
    for k in 0..GRA_Z_HEAD_DIM {
        out.extend_from_slice(&grads.w_ro_head[k][0]);
        out.extend_from_slice(&grads.w_ro_head[k][1]);
    }
}

pub(super) fn pack_strip0_core_params(s0: &SonaV5StripF64, out: &mut Vec<f64>) {
    out.extend_from_slice(&s0.w_in_mid);
    out.extend_from_slice(&s0.w_in_side);
    for st in 0..SONA_V5_STAGES_L {
        out.extend_from_slice(&s0.stages_l[st].log2_fc_hz);
        out.extend_from_slice(&s0.stages_l[st].k);
        out.extend_from_slice(&s0.stages_l[st].c_lp);
        out.extend_from_slice(&s0.stages_l[st].c_bp);
        out.extend_from_slice(&s0.stages_l[st].c_u);
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        out.extend_from_slice(&s0.stages_s[c].drive);
        out.extend_from_slice(&s0.stages_s[c].g_even);
        out.extend_from_slice(&s0.stages_s[c].lin_mix);
        out.extend_from_slice(&s0.stages_d[c].b_dyn);
    }
    out.extend_from_slice(&s0.w_ro_lr[0]);
    out.extend_from_slice(&s0.w_ro_lr[1]);
}

pub(super) fn unpack_strip0_core_params(s0: &mut SonaV5StripF64, src: &[f64], cursor: &mut usize) {
    let mut take = |dst: &mut [f64]| {
        let len = dst.len();
        dst.copy_from_slice(&src[*cursor..*cursor + len]);
        *cursor += len;
    };
    take(&mut s0.w_in_mid);
    take(&mut s0.w_in_side);
    for st in 0..SONA_V5_STAGES_L {
        take(&mut s0.stages_l[st].log2_fc_hz);
        take(&mut s0.stages_l[st].k);
        take(&mut s0.stages_l[st].c_lp);
        take(&mut s0.stages_l[st].c_bp);
        take(&mut s0.stages_l[st].c_u);
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        take(&mut s0.stages_s[c].drive);
        take(&mut s0.stages_s[c].g_even);
        take(&mut s0.stages_s[c].lin_mix);
        take(&mut s0.stages_d[c].b_dyn);
    }
    take(&mut s0.w_ro_lr[0]);
    take(&mut s0.w_ro_lr[1]);
    s0.clamp_stability_bounds();
}

pub(super) fn pack_strip0_core_grads(g0: &SonaV5StripGradsF64, out: &mut Vec<f64>) {
    out.extend_from_slice(&g0.w_in_mid);
    out.extend_from_slice(&g0.w_in_side);
    for st in 0..SONA_V5_STAGES_L {
        out.extend_from_slice(&g0.stages_l[st].log2_fc_hz);
        out.extend_from_slice(&g0.stages_l[st].k);
        out.extend_from_slice(&g0.stages_l[st].c_lp);
        out.extend_from_slice(&g0.stages_l[st].c_bp);
        out.extend_from_slice(&g0.stages_l[st].c_u);
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        out.extend_from_slice(&g0.stages_s[c].drive);
        out.extend_from_slice(&g0.stages_s[c].g_even);
        out.extend_from_slice(&g0.stages_s[c].lin_mix);
        out.extend_from_slice(&g0.stages_d[c].b_dyn);
    }
    out.extend_from_slice(&g0.w_ro_lr[0]);
    out.extend_from_slice(&g0.w_ro_lr[1]);
}

pub(super) fn scale_add_gra_grads(dst: &mut GraGradsF64, src: &GraGradsF64, w: f64) {
    dst.trust_radius += w * src.trust_radius;
    dst.anchor_margin += w * src.anchor_margin;
    for r in 0..16 {
        for c in 0..GRA_MAX_XI {
            dst.mat.w_in[r][c] += w * src.mat.w_in[r][c];
        }
        for c in 0..16 {
            dst.mat.w_o[r][c] += w * src.mat.w_o[r][c];
            dst.mat.w_g[r][c] += w * src.mat.w_g[r][c];
            dst.mat.w_v[r][c] += w * src.mat.w_v[r][c];
            dst.mat.w_num[r][c] += w * src.mat.w_num[r][c];
        }
    }
    for r in 0..8 {
        for c in 0..16 {
            dst.mat.w_den[r][c] += w * src.mat.w_den[r][c];
        }
    }
    for k in 1..16 {
        for o in 0..GRA_OUT_DELTA_DIM {
            dst.mat.v_proto[k][o] += w * src.mat.v_proto[k][o];
        }
    }
    for o in 0..GRA_OUT_DELTA_DIM {
        for k in 0..16 {
            dst.mat.w_rat_direct[o][k] += w * src.mat.w_rat_direct[o][k];
        }
    }
}

pub(super) fn scale_add_strip_ctrl_grads(
    dst: &mut StripCtrlGradsF64,
    src: &StripCtrlGradsF64,
    w: f64,
) {
    for st in 0..SONA_V5_STAGES_L {
        for l in 0..4 {
            dst.z_stage_l_g[st][l] += w * src.z_stage_l_g[st][l];
            dst.z_stage_l_k[st][l] += w * src.z_stage_l_k[st][l];
        }
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        for l in 0..4 {
            dst.z_stage_s_drive[c][l] += w * src.z_stage_s_drive[c][l];
            dst.z_stage_d_bias[c][l] += w * src.z_stage_d_bias[c][l];
        }
    }
    for k in 0..GRA_Z_HEAD_DIM {
        for ch in 0..2 {
            for f in 0..SONA_V5_FEATURES_PER_STRIP {
                dst.w_ro_head[k][ch][f] += w * src.w_ro_head[k][ch][f];
            }
        }
    }
}

pub(super) fn scale_add_strip_grads(
    dst: &mut SonaV5StripGradsF64,
    src: &SonaV5StripGradsF64,
    w: f64,
) {
    for l in 0..4 {
        dst.w_in_mid[l] += w * src.w_in_mid[l];
        dst.w_in_side[l] += w * src.w_in_side[l];
    }
    for st in 0..SONA_V5_STAGES_L {
        for l in 0..4 {
            dst.stages_l[st].log2_fc_hz[l] += w * src.stages_l[st].log2_fc_hz[l];
            dst.stages_l[st].k[l] += w * src.stages_l[st].k[l];
            dst.stages_l[st].c_lp[l] += w * src.stages_l[st].c_lp[l];
            dst.stages_l[st].c_bp[l] += w * src.stages_l[st].c_bp[l];
            dst.stages_l[st].c_u[l] += w * src.stages_l[st].c_u[l];
        }
    }
    for c in 0..SONA_V5_CELLS_PER_STRIP {
        for l in 0..4 {
            dst.stages_s[c].drive[l] += w * src.stages_s[c].drive[l];
            dst.stages_s[c].g_even[l] += w * src.stages_s[c].g_even[l];
            dst.stages_s[c].lin_mix[l] += w * src.stages_s[c].lin_mix[l];
            dst.stages_d[c].b_dyn[l] += w * src.stages_d[c].b_dyn[l];
        }
    }
    for ch in 0..2 {
        for f in 0..SONA_V5_FEATURES_PER_STRIP {
            dst.w_ro_lr[ch][f] += w * src.w_ro_lr[ch][f];
        }
    }
}
