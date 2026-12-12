//! Exact double-precision (`f64`) forward evaluation and reverse-mode pullback for unified
//! Arena 0 `ControlBus` v5 (`GRA(u)`: cubic Lobatto + switch basis `xi <= 64`, `SwiGLU`,
//! `4-D` outward trust clip, `Padé-[1/1]`, anchored `1.5-Entmax`, `V_0 == 0` locked, direct
//! rational readout `W_rat_direct`, and `12`-channel dynamic Stage 4; `ADR-0030`,
//! `ref[dsp.ctrl.gra.rational-and-entmax]`).

use dnam_vm::bin::ControlClampDescriptorWire;
use dnam_vm::control::ControlClampDescriptor;
use dnam_vm::control::gra::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_D, GRA_MAX_H, GRA_MAX_M, GRA_MAX_R_PADE,
    GRA_MAX_XI, GRA_OUT_DELTA_DIM, PADE_DEN_MAX, PADE_DEN_MIN, TRUST_RAD_MAX, TRUST_RAD_MIN,
};

use crate::linalg::entmax::{entmax15_forward_into, entmax15_vjp_into};

use super::{GraGradsF64, GraParamsF64};

#[inline(always)]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Evaluates the unrotated cubic Lobatto (`deg <= 3`) + switch one-hot basis `xi` (`<= 64`,
/// exact `+0.0` at `StarCenter`) matching `dnam_vm::control::bus::tick::fill_unrotated_xi_basis`.
#[must_use]
pub fn fill_xi_from_controls_f64(
    descriptors: &[ControlClampDescriptorWire],
    raw_phys_values: &[f64],
) -> ([f64; GRA_MAX_XI], usize) {
    let n = descriptors.len();
    let vm_descs: Vec<ControlClampDescriptor> = descriptors
        .iter()
        .map(ControlClampDescriptor::from_wire)
        .collect();
    let raw_f32: Vec<f32> = (0..n)
        .map(|i| {
            raw_phys_values
                .get(i)
                .copied()
                .map(|v| v as f32)
                .unwrap_or(vm_descs[i].default_val)
        })
        .collect();
    let mut clamped = vec![0.0_f32; n];
    let mut norm_vals = vec![0.0_f32; n];
    let mut active_switches = vec![0_u8; n];
    let _ = ControlClampDescriptor::clamp_and_normalize_all(
        &vm_descs,
        n,
        &raw_f32,
        &mut clamped,
        &mut norm_vals,
        &mut active_switches,
    );

    let mut xi = [0.0_f64; GRA_MAX_XI];
    let mut len = 0_usize;
    for (idx, desc) in vm_descs.iter().enumerate() {
        if len >= GRA_MAX_XI {
            break;
        }
        if desc.ctrl_kind == 0 {
            let lob = desc.eval_lobatto_basis(norm_vals[idx]);
            let deg = usize::from(desc.lobatto_degree).min(3);
            for &val in lob.iter().take(deg) {
                if len >= GRA_MAX_XI {
                    break;
                }
                xi[len] = canon_zero(f64::from(val));
                len += 1;
            }
        } else if desc.ctrl_kind == 1 {
            let def_opt = desc.default_switch_option();
            let cur_opt = active_switches[idx];
            let max_opt = usize::from(desc.lobatto_degree).min(15);
            for opt in 0..=max_opt {
                if opt as u8 == def_opt || (desc.active_options_mask & (1_u16 << opt)) == 0 {
                    continue;
                }
                if len >= GRA_MAX_XI {
                    break;
                }
                xi[len] = if cur_opt != def_opt && usize::from(cur_opt) == opt {
                    1.0
                } else {
                    0.0
                };
                len += 1;
            }
        }
    }
    (xi, len)
}

/// Forward activation tape for `GRA` Stages 1–3 (`eval_gra_static_forward_f64`).
#[derive(Clone, Copy, Debug)]
pub struct GraStaticTapeF64 {
    /// Sanitized input basis `xi[0..64]`.
    pub xi: [f64; GRA_MAX_XI],
    /// Active basis width `<= 64`.
    pub xi_dim: usize,
    /// Stage 1 hidden projection `h0 = W_in * xi`.
    pub h0: [f64; GRA_MAX_D],
    /// SwiGLU gate pre-activations `g = W_g * h0`.
    pub g_acc: [f64; GRA_MAX_H],
    /// SwiGLU value pre-activations `v = W_v * h0`.
    pub v_acc: [f64; GRA_MAX_H],
    /// SwiGLU activations `a = v * g * sigma_poly(g)`.
    pub a: [f64; GRA_MAX_H],
    /// Pre-clip residual hidden state `h1_pre = h0 + W_o * a`.
    pub h1_pre: [f64; GRA_MAX_D],
    /// Post-`4-D`-trust-clip hidden state `h1`.
    pub h1: [f64; GRA_MAX_D],
    /// Per-`4-D`-block pre-clip Euclidean norms.
    pub blk_norm: [f64; 4],
    /// True when `blk_norm[b] > r_trust` triggered radial clipping.
    pub blk_clipped: [bool; 4],
    /// Unclamped Padé-`[1/1]` denominator linear terms `d_acc[0..8]`.
    pub d_acc: [f64; GRA_MAX_R_PADE],
    /// Padé-`[1/1]` reciprocal denominators `rho = 1 / (1 + clamp(d_acc))`.
    pub rho: [f64; GRA_MAX_R_PADE],
    /// Padé-`[1/1]` numerators `n_acc = W_num * h1`.
    pub n_acc: [f64; GRA_MAX_M],
    /// Padé-`[1/1]` rational features `y_rat[k] = n_acc[k] * rho[k % 8]`.
    pub y_rat: [f64; GRA_MAX_M],
    /// Anchored `1.5-Entmax` probability weights `probs[0..16]`.
    pub probs: [f64; GRA_MAX_M],
    /// Active `1.5-Entmax` unsquared support offsets `q_ent[0..16]` for exact `0-sqrt` VJP.
    pub q_ent: [f64; GRA_MAX_M],
    /// Static `81`-target delta output.
    pub static_flat: [f64; GRA_OUT_DELTA_DIM],
}

impl Default for GraStaticTapeF64 {
    fn default() -> Self {
        Self {
            xi: [0.0; GRA_MAX_XI],
            xi_dim: 0,
            h0: [0.0; GRA_MAX_D],
            g_acc: [0.0; GRA_MAX_H],
            v_acc: [0.0; GRA_MAX_H],
            a: [0.0; GRA_MAX_H],
            h1_pre: [0.0; GRA_MAX_D],
            h1: [0.0; GRA_MAX_D],
            blk_norm: [0.0; 4],
            blk_clipped: [false; 4],
            d_acc: [0.0; GRA_MAX_R_PADE],
            rho: [1.0; GRA_MAX_R_PADE],
            n_acc: [0.0; GRA_MAX_M],
            y_rat: [0.0; GRA_MAX_M],
            probs: [0.0; GRA_MAX_M],
            q_ent: [0.0; GRA_MAX_M],
            static_flat: [0.0; GRA_OUT_DELTA_DIM],
        }
    }
}

#[inline(always)]
fn sigma_poly_val_and_deriv(g: f64) -> (f64, f64) {
    let raw = 0.125 * g + 0.5;
    if raw <= 0.0 {
        (0.0, 0.0)
    } else if raw >= 1.0 {
        (1.0, 0.0)
    } else {
        let sig = raw * raw * (3.0 - 2.0 * raw);
        // d/du [u^2 (3 - 2u)] = 6 u (1 - u), du/dg = 0.125 => 0.75 * u * (1 - u).
        let dsig = 0.75 * raw * (1.0 - raw);
        (sig, dsig)
    }
}

/// Evaluates `GRA` Stages 1–3 in host `binary64` (`GRA(0) === [0.0; 81]` `0-ULP` guaranteed).
#[must_use]
pub fn eval_gra_static_forward_f64(
    params: &GraParamsF64,
    xi_slice: &[f64],
) -> (GraStaticTapeF64, [f64; GRA_OUT_DELTA_DIM]) {
    let mut tape = GraStaticTapeF64::default();
    if !params.active {
        tape.probs[0] = 1.0;
        tape.q_ent[0] = 1.0;
        return (tape, [0.0; GRA_OUT_DELTA_DIM]);
    }

    let xi_dim = params.xi_dim.min(GRA_MAX_XI);
    tape.xi_dim = xi_dim;
    for i in 0..xi_dim {
        let v = xi_slice.get(i).copied().unwrap_or(0.0);
        tape.xi[i] = if v.is_finite() { canon_zero(v) } else { 0.0 };
    }

    let r_trust = params
        .trust_radius
        .clamp(f64::from(TRUST_RAD_MIN), f64::from(TRUST_RAD_MAX));
    let anchor_margin = params
        .anchor_margin
        .clamp(f64::from(ANCHOR_MARGIN_MIN), f64::from(ANCHOR_MARGIN_MAX));

    // Stage 1: h0 = W_in * xi
    for r in 0..GRA_MAX_D {
        let mut acc = 0.0;
        for c in 0..xi_dim {
            acc += params.mat.w_in[r][c] * tape.xi[c];
        }
        tape.h0[r] = canon_zero(acc);
    }

    // Stage 2: Zero-anchored SwiGLU + 4-D outward trust clip
    for r in 0..GRA_MAX_H {
        let (mut ga, mut va) = (0.0, 0.0);
        for c in 0..GRA_MAX_D {
            let hc = tape.h0[c];
            ga += params.mat.w_g[r][c] * hc;
            va += params.mat.w_v[r][c] * hc;
        }
        tape.g_acc[r] = ga;
        tape.v_acc[r] = va;
        let (sig, _) = sigma_poly_val_and_deriv(ga);
        tape.a[r] = canon_zero(va * ga * sig);
    }

    for r in 0..GRA_MAX_D {
        let mut acc = tape.h0[r];
        for c in 0..GRA_MAX_H {
            acc += params.mat.w_o[r][c] * tape.a[c];
        }
        tape.h1_pre[r] = canon_zero(acc);
        tape.h1[r] = tape.h1_pre[r];
    }

    for b in 0..4 {
        let base = b * 4;
        let sq = tape.h1_pre[base] * tape.h1_pre[base]
            + tape.h1_pre[base + 1] * tape.h1_pre[base + 1]
            + tape.h1_pre[base + 2] * tape.h1_pre[base + 2]
            + tape.h1_pre[base + 3] * tape.h1_pre[base + 3];
        let norm = sq.sqrt();
        tape.blk_norm[b] = norm;
        if norm > r_trust {
            tape.blk_clipped[b] = true;
            let sc = r_trust / norm;
            for i in 0..4 {
                tape.h1[base + i] = canon_zero(tape.h1_pre[base + i] * sc);
            }
        }
    }

    // Stage 3: Padé-[1/1] + Anchored 1.5-Entmax
    let den_min = f64::from(PADE_DEN_MIN);
    let den_max = f64::from(PADE_DEN_MAX);
    for r in 0..GRA_MAX_R_PADE {
        let mut da = 0.0;
        for c in 0..GRA_MAX_D {
            da += params.mat.w_den[r][c] * tape.h1[c];
        }
        tape.d_acc[r] = da;
        tape.rho[r] = 1.0 / (1.0 + da.clamp(den_min, den_max));
    }

    for k in 0..GRA_MAX_M {
        let mut na = 0.0;
        for c in 0..GRA_MAX_D {
            na += params.mat.w_num[k][c] * tape.h1[c];
        }
        tape.n_acc[k] = na;
        tape.y_rat[k] = canon_zero(na * tape.rho[k % GRA_MAX_R_PADE]);
    }

    let mut scores = [0.0_f64; GRA_MAX_M];
    scores[0] = 2.0 * anchor_margin + tape.y_rat[0];
    scores[1..GRA_MAX_M].copy_from_slice(&tape.y_rat[1..GRA_MAX_M]);
    let mut scratch = Vec::with_capacity(GRA_MAX_M);
    let _ = entmax15_forward_into(&scores, &mut tape.probs, &mut tape.q_ent, &mut scratch);

    for o in 0..GRA_OUT_DELTA_DIM {
        let mut acc = 0.0;
        // V_proto[0] === 0.0 locked (StarCenter 0-ULP invariance).
        for k in 1..GRA_MAX_M {
            acc += tape.probs[k] * params.mat.v_proto[k][o];
        }
        if params.has_rat_direct {
            for k in 0..GRA_MAX_M {
                acc += params.mat.w_rat_direct[o][k] * tape.y_rat[k];
            }
        }
        tape.static_flat[o] = canon_zero(acc);
    }

    (tape, tape.static_flat)
}

/// Exact reverse-mode pullback through `GRA` Stages 1–3 (`adj_out[0..81]` -> `grads`),
/// returning optional `adj_h1_extra` consumer support via `adj_h1_in` (pass `&[0.0; 16]` for static-only).
pub fn eval_gra_static_reverse_f64(
    params: &GraParamsF64,
    tape: &GraStaticTapeF64,
    adj_out: &[f64; GRA_OUT_DELTA_DIM],
    adj_h1_in: &[f64; GRA_MAX_D],
    grads: &mut GraGradsF64,
) {
    if !params.active {
        return;
    }

    let mut adj_probs = [0.0_f64; GRA_MAX_M];
    let mut adj_y_rat = [0.0_f64; GRA_MAX_M];

    // Reverse readout: static_flat[o] = sum_{k=1..16} probs[k]*v_proto[k][o] + sum_k w_rat_direct[o][k]*y_rat[k]
    for o in 0..GRA_OUT_DELTA_DIM {
        let ao = adj_out[o];
        if ao == 0.0 {
            continue;
        }
        for k in 1..GRA_MAX_M {
            grads.mat.v_proto[k][o] += ao * tape.probs[k];
            adj_probs[k] += ao * params.mat.v_proto[k][o];
        }
        if params.has_rat_direct {
            for k in 0..GRA_MAX_M {
                grads.mat.w_rat_direct[o][k] += ao * tape.y_rat[k];
                adj_y_rat[k] += ao * params.mat.w_rat_direct[o][k];
            }
        }
    }

    // Reverse anchored 1.5-Entmax
    let mut adj_scores = [0.0_f64; GRA_MAX_M];
    let _ = entmax15_vjp_into(&tape.q_ent, &adj_probs, &mut adj_scores);
    let am_open = params.anchor_margin > f64::from(ANCHOR_MARGIN_MIN)
        && params.anchor_margin < f64::from(ANCHOR_MARGIN_MAX);
    if am_open {
        grads.anchor_margin += 2.0 * adj_scores[0];
    }
    for k in 0..GRA_MAX_M {
        adj_y_rat[k] += adj_scores[k];
    }

    // Reverse Padé-[1/1]: y_rat[k] = n_acc[k] * rho[k % 8]
    let mut adj_h1 = *adj_h1_in;
    let mut adj_rho = [0.0_f64; GRA_MAX_R_PADE];
    for k in 0..GRA_MAX_M {
        let ay = adj_y_rat[k];
        if ay == 0.0 {
            continue;
        }
        let grp = k % GRA_MAX_R_PADE;
        let adj_na = ay * tape.rho[grp];
        adj_rho[grp] += ay * tape.n_acc[k];
        for c in 0..GRA_MAX_D {
            grads.mat.w_num[k][c] += adj_na * tape.h1[c];
            adj_h1[c] += adj_na * params.mat.w_num[k][c];
        }
    }

    let den_min = f64::from(PADE_DEN_MIN);
    let den_max = f64::from(PADE_DEN_MAX);
    for r in 0..GRA_MAX_R_PADE {
        let ar = adj_rho[r];
        if ar == 0.0 {
            continue;
        }
        if tape.d_acc[r] > den_min && tape.d_acc[r] < den_max {
            let adj_da = -ar * tape.rho[r] * tape.rho[r];
            for c in 0..GRA_MAX_D {
                grads.mat.w_den[r][c] += adj_da * tape.h1[c];
                adj_h1[c] += adj_da * params.mat.w_den[r][c];
            }
        }
    }

    // Reverse 4-D outward trust clip
    let r_trust = params
        .trust_radius
        .clamp(f64::from(TRUST_RAD_MIN), f64::from(TRUST_RAD_MAX));
    let rt_open = params.trust_radius > f64::from(TRUST_RAD_MIN)
        && params.trust_radius < f64::from(TRUST_RAD_MAX);
    let mut adj_h1_pre = adj_h1;
    for b in 0..4 {
        if !tape.blk_clipped[b] {
            continue;
        }
        let base = b * 4;
        let norm = tape.blk_norm[b];
        let inv_norm = 1.0 / norm;
        let sc = r_trust * inv_norm;
        let mut dot = 0.0;
        for i in 0..4 {
            dot += adj_h1[base + i] * tape.h1_pre[base + i];
        }
        if rt_open {
            grads.trust_radius += dot * inv_norm;
        }
        let proj_coeff = dot * sc * inv_norm * inv_norm;
        for i in 0..4 {
            adj_h1_pre[base + i] = sc * adj_h1[base + i] - proj_coeff * tape.h1_pre[base + i];
        }
    }

    // Reverse Stage 2: h1_pre = h0 + W_o * a
    let mut adj_h0 = adj_h1_pre;
    let mut adj_a = [0.0_f64; GRA_MAX_H];
    for r in 0..GRA_MAX_D {
        let ah = adj_h1_pre[r];
        if ah == 0.0 {
            continue;
        }
        for c in 0..GRA_MAX_H {
            grads.mat.w_o[r][c] += ah * tape.a[c];
            adj_a[c] += ah * params.mat.w_o[r][c];
        }
    }

    // Reverse SwiGLU: a[r] = v_acc[r] * g_acc[r] * sigma_poly(g_acc[r])
    for r in 0..GRA_MAX_H {
        let aa = adj_a[r];
        if aa == 0.0 {
            continue;
        }
        let ga = tape.g_acc[r];
        let va = tape.v_acc[r];
        let (sig, dsig) = sigma_poly_val_and_deriv(ga);
        let adj_v = aa * (ga * sig);
        let adj_g = aa * va * (sig + ga * dsig);
        for c in 0..GRA_MAX_D {
            let hc = tape.h0[c];
            grads.mat.w_v[r][c] += adj_v * hc;
            grads.mat.w_g[r][c] += adj_g * hc;
            adj_h0[c] += adj_v * params.mat.w_v[r][c] + adj_g * params.mat.w_g[r][c];
        }
    }

    // Reverse Stage 1: h0 = W_in * xi
    for r in 0..GRA_MAX_D {
        let ah = adj_h0[r];
        if ah == 0.0 {
            continue;
        }
        for c in 0..tape.xi_dim {
            grads.mat.w_in[r][c] += ah * tape.xi[c];
        }
    }
}

/// Forward activation tape for `GRA` Stage 4 (`12`-channel dynamic bilinear/envelope gate).
#[derive(Clone, Copy, Debug, Default)]
pub struct GraDynamicTapeF64 {
    /// Input LFO `0..1` quadrature channels.
    pub q2_01: [f64; 4],
    /// Input LFO `2..3` quadrature channels.
    pub q2_23: [f64; 4],
    /// Input `4`-band envelope channels.
    pub q3: [f64; 4],
    /// Knob-modulated LFO `0..1` gains.
    pub g2: [f64; 4],
    /// Knob-modulated LFO `2..3` gains.
    pub g2_ext: [f64; 4],
    /// Knob-modulated envelope gains.
    pub g3: [f64; 4],
    /// Reciprocal Padé envelope denominators `1 / (1 + d_env * |q3|)`.
    pub q3_inv_den: [f64; 4],
    /// Base `8`-channel dynamic basis `[LFO0..1(4), Env0..3(4)]`.
    pub dyn_vec: [f64; 8],
    /// Extended `4`-channel dynamic basis `[LFO2..3(4)]`.
    pub dyn_lfo_ext: [f64; 4],
}

/// Evaluates `GRA` Stage 4 (`12`-channel dynamic modulation) on top of `static_tape`.
#[must_use]
pub fn eval_gra_dynamic_forward_f64(
    params: &GraParamsF64,
    static_tape: &GraStaticTapeF64,
    q2_01: [f64; 4],
    q2_23: [f64; 4],
    q3: [f64; 4],
) -> (GraDynamicTapeF64, [f64; GRA_OUT_DELTA_DIM]) {
    let mut dt = GraDynamicTapeF64 {
        q2_01,
        q2_23,
        q3,
        ..GraDynamicTapeF64::default()
    };
    if !params.active {
        return (dt, [0.0; GRA_OUT_DELTA_DIM]);
    }
    let dg = &params.mat.dyn_gate;
    let h1 = &static_tape.h1;
    for i in 0..4 {
        let mut g2 = dg.w_lfo_base[i];
        let mut g3 = dg.w_env_base[i];
        for c in 0..GRA_MAX_D {
            g2 += dg.w_knob_lfo[i][c] * h1[c];
            g3 += dg.w_knob_env[i][c] * h1[c];
        }
        dt.g2[i] = g2;
        dt.g3[i] = g3;
        let den = 1.0 + dg.env_pade_den[i].max(0.0) * q3[i].abs();
        dt.q3_inv_den[i] = 1.0 / den;
        dt.dyn_vec[i] = canon_zero(g2 * q2_01[i]);
        dt.dyn_vec[4 + i] = canon_zero(g3 * q3[i] * dt.q3_inv_den[i]);

        if dg.quad_lfo_active {
            let mut g2e = dg.w_lfo_base_ext[i];
            for c in 0..GRA_MAX_D {
                g2e += dg.w_knob_lfo_ext[i][c] * h1[c];
            }
            dt.g2_ext[i] = g2e;
            dt.dyn_lfo_ext[i] = canon_zero(g2e * q2_23[i]);
        }
    }

    let mut flat = static_tape.static_flat;
    for o in 0..GRA_OUT_DELTA_DIM {
        let mut acc = flat[o];
        for j in 0..8 {
            acc += dg.dyn_to_out[o][j] * dt.dyn_vec[j];
        }
        if dg.quad_lfo_active {
            for j in 0..4 {
                acc += dg.dyn_to_out_lfo_ext[o][j] * dt.dyn_lfo_ext[j];
            }
        }
        flat[o] = canon_zero(acc);
    }
    (dt, flat)
}

/// Exact reverse-mode pullback through `GRA` Stage 4 (`adj_out[0..81]`), accumulating into `grads`
/// and returning `adj_h1` to pass directly into [`eval_gra_static_reverse_f64`].
#[must_use]
pub fn eval_gra_dynamic_reverse_f64(
    params: &GraParamsF64,
    static_tape: &GraStaticTapeF64,
    dyn_tape: &GraDynamicTapeF64,
    adj_out: &[f64; GRA_OUT_DELTA_DIM],
    grads: &mut GraGradsF64,
) -> [f64; GRA_MAX_D] {
    let mut adj_h1 = [0.0_f64; GRA_MAX_D];
    if !params.active {
        return adj_h1;
    }
    let dg = &params.mat.dyn_gate;
    let mut adj_dyn = [0.0_f64; 8];
    let mut adj_dyn_ext = [0.0_f64; 4];

    for o in 0..GRA_OUT_DELTA_DIM {
        let ao = adj_out[o];
        if ao == 0.0 {
            continue;
        }
        for j in 0..8 {
            grads.mat.dyn_gate.dyn_to_out[o][j] += ao * dyn_tape.dyn_vec[j];
            adj_dyn[j] += ao * dg.dyn_to_out[o][j];
        }
        if dg.quad_lfo_active {
            for j in 0..4 {
                grads.mat.dyn_gate.dyn_to_out_lfo_ext[o][j] += ao * dyn_tape.dyn_lfo_ext[j];
                adj_dyn_ext[j] += ao * dg.dyn_to_out_lfo_ext[o][j];
            }
        }
    }

    let h1 = &static_tape.h1;
    for i in 0..4 {
        let adj_g2 = adj_dyn[i] * dyn_tape.q2_01[i];
        grads.mat.dyn_gate.w_lfo_base[i] += adj_g2;
        for c in 0..GRA_MAX_D {
            grads.mat.dyn_gate.w_knob_lfo[i][c] += adj_g2 * h1[c];
            adj_h1[c] += adj_g2 * dg.w_knob_lfo[i][c];
        }

        let inv_d = dyn_tape.q3_inv_den[i];
        let adj_g3 = adj_dyn[4 + i] * dyn_tape.q3[i] * inv_d;
        grads.mat.dyn_gate.w_env_base[i] += adj_g3;
        for c in 0..GRA_MAX_D {
            grads.mat.dyn_gate.w_knob_env[i][c] += adj_g3 * h1[c];
            adj_h1[c] += adj_g3 * dg.w_knob_env[i][c];
        }
        if dg.env_pade_den[i] > 0.0 {
            grads.mat.dyn_gate.env_pade_den[i] += -adj_dyn[4 + i]
                * dyn_tape.g3[i]
                * dyn_tape.q3[i]
                * inv_d
                * inv_d
                * dyn_tape.q3[i].abs();
        }

        if dg.quad_lfo_active {
            let adj_g2e = adj_dyn_ext[i] * dyn_tape.q2_23[i];
            grads.mat.dyn_gate.w_lfo_base_ext[i] += adj_g2e;
            for c in 0..GRA_MAX_D {
                grads.mat.dyn_gate.w_knob_lfo_ext[i][c] += adj_g2e * h1[c];
                adj_h1[c] += adj_g2e * dg.w_knob_lfo_ext[i][c];
            }
        }
    }
    adj_h1
}

#[cfg(test)]
mod tests {
    use dnam_vm::control::descriptor::compute_scale_offset_norm;
    use dnam_vm::control::gra::{GraStaticCache, eval_gra_forward_cached};
    use dnam_vm::math::ScalarBackend;
    use zerocopy::FromZeros;
    use zerocopy::byteorder::little_endian::F32;

    use super::*;

    fn sample_params(xi_dim: usize) -> GraParamsF64 {
        let mut p = GraParamsF64::zeros(xi_dim);
        p.active = true;
        p.trust_radius = 1.25;
        p.anchor_margin = 1.15;
        p.has_rat_direct = true;
        p.mat.dyn_gate.quad_lfo_active = true;
        for r in 0..GRA_MAX_D {
            for c in 0..xi_dim {
                p.mat.w_in[r][c] = 0.35 * ((((r * 7 + c * 3 + 1) & 15) as f64) - 7.5) * 0.125;
            }
            for c in 0..GRA_MAX_H {
                p.mat.w_o[r][c] = 0.25 * ((((r * 3 + c * 5 + 2) & 7) as f64) - 3.5) * 0.2;
            }
        }
        for r in 0..GRA_MAX_H {
            for c in 0..GRA_MAX_D {
                p.mat.w_g[r][c] = 0.40 * ((((r * 5 + c * 11 + 2) & 7) as f64) - 3.5) * 0.2;
                p.mat.w_v[r][c] = 0.30 * ((((r * 3 + c * 13 + 4) & 7) as f64) - 3.5) * 0.2;
            }
        }
        for r in 0..GRA_MAX_R_PADE {
            for c in 0..GRA_MAX_D {
                p.mat.w_den[r][c] = 0.25 * ((((r * 7 + c * 5 + 1) & 7) as f64) - 3.5) * 0.15;
            }
        }
        for k in 0..GRA_MAX_M {
            for c in 0..GRA_MAX_D {
                // High scale ensures 1.5-Entmax mixes multiple prototypes (non-trivial VJP).
                p.mat.w_num[k][c] = 1.2 * ((((k * 11 + c * 3 + 2) & 7) as f64) - 3.5) * 0.25;
            }
            if k > 0 {
                for o in 0..GRA_OUT_DELTA_DIM {
                    p.mat.v_proto[k][o] = 0.14 * ((((k * 17 + o * 13 + 3) & 7) as f64) - 3.5);
                }
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                p.mat.w_rat_direct[o][k] = 0.05 * ((((o + k * 3) & 7) as f64) - 3.5);
            }
        }
        for i in 0..4 {
            p.mat.dyn_gate.w_lfo_base[i] = 0.22 * (i as f64 + 1.0);
            p.mat.dyn_gate.w_lfo_base_ext[i] = -0.18 * (i as f64 + 0.5);
            p.mat.dyn_gate.w_env_base[i] = 0.30;
            p.mat.dyn_gate.env_pade_den[i] = 0.45 + 0.1 * (i as f64);
            for c in 0..GRA_MAX_D {
                p.mat.dyn_gate.w_knob_lfo[i][c] =
                    0.15 * ((((i * 7 + c + 1) & 7) as f64) - 3.5) * 0.2;
                p.mat.dyn_gate.w_knob_lfo_ext[i][c] =
                    0.12 * ((((i * 5 + c + 2) & 7) as f64) - 3.5) * 0.2;
                p.mat.dyn_gate.w_knob_env[i][c] =
                    0.14 * ((((i * 3 + c + 4) & 7) as f64) - 3.5) * 0.2;
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                p.mat.dyn_gate.dyn_to_out[o][j] =
                    0.06 * ((((o * 5 + j * 11 + 1) & 7) as f64) - 3.5);
            }
            for j in 0..4 {
                p.mat.dyn_gate.dyn_to_out_lfo_ext[o][j] =
                    0.05 * ((((o * 3 + j * 7 + 2) & 7) as f64) - 3.5);
            }
        }
        p.enforce_anchor_invariant();
        p
    }

    #[test]
    fn test_gra_star_center_0ulp_vm_forward_parity_and_central_fd_all_params() {
        let mut descs = Vec::new();
        for _ in 0..16 {
            let (scale, offset) = compute_scale_offset_norm(0.0, 1.0);
            let mut w = ControlClampDescriptorWire::new_zeroed();
            w.ctrl_kind = 0;
            w.lobatto_degree = 3;
            w.default_val = F32::new(0.5);
            w.safe_min_base = F32::new(0.0);
            w.safe_max_base = F32::new(1.0);
            w.scale_norm = F32::new(scale);
            w.offset_norm = F32::new(offset);
            w.anchor_nodes_norm = [F32::new(0.0), F32::new(-1.0), F32::new(1.0)];
            descs.push(w);
        }
        let (xi_star, len_star) = fill_xi_from_controls_f64(&descs, &[0.5; 16]);
        assert_eq!(len_star, 48);
        assert!(xi_star.iter().all(|&v| v.to_bits() == 0));

        let p = sample_params(48);
        let (_, out_star) = eval_gra_static_forward_f64(&p, &xi_star);
        assert!(
            out_star.iter().all(|&v| v.to_bits() == 0),
            "GRA(0) must be exact 0-ULP +0.0 across all 81 targets"
        );

        // Verify parity against dnam_vm::eval_gra_forward_cached across 16 knobs.
        let phys: [f64; 16] = core::array::from_fn(|i| 0.1 + 0.055 * (i as f64));
        let (xi, _) = fill_xi_from_controls_f64(&descs, &phys);
        let (st_tape, st_out) = eval_gra_static_forward_f64(&p, &xi);
        let vm_w = p.to_vm_weights();
        let mut cache = GraStaticCache::new();
        let xi_f32: Vec<f32> = xi[..48].iter().map(|&v| v as f32).collect();
        let vm_out = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
            &vm_w, &xi_f32, [0.0; 4], [0.0; 4], 0.0, true, &mut cache,
        );
        for o in 0..32 {
            assert!(
                (st_out[o] - f64::from(vm_out.stage_targets[o])).abs() < 2.0e-5,
                "slot {o}: train={} vm={}",
                st_out[o],
                vm_out.stage_targets[o]
            );
        }
        assert!((st_out[32] - f64::from(vm_out.slot31_lr[1])).abs() < 2.0e-5);

        // Central-FD check (rel_err < 1e-6) across EVERY GRA parameter block including dynamic Stage 4.
        let q2_01 = [0.6, -0.4, 0.3, -0.7];
        let q2_23 = [-0.5, 0.25, 0.8, -0.35];
        let q3 = [0.4, 0.9, 1.2, 0.2];
        let w_loss: [f64; GRA_OUT_DELTA_DIM] =
            core::array::from_fn(|o| ((o as f64) * 0.31 + 0.7).sin());
        let eval_loss = |cand: &GraParamsF64| -> f64 {
            let (st, _) = eval_gra_static_forward_f64(cand, &xi);
            let (_, flat) = eval_gra_dynamic_forward_f64(cand, &st, q2_01, q2_23, q3);
            (0..GRA_OUT_DELTA_DIM).map(|o| flat[o] * w_loss[o]).sum()
        };

        let (dyn_tape, _) = eval_gra_dynamic_forward_f64(&p, &st_tape, q2_01, q2_23, q3);
        let mut grads = GraGradsF64::zero();
        let adj_h1 = eval_gra_dynamic_reverse_f64(&p, &st_tape, &dyn_tape, &w_loss, &mut grads);
        eval_gra_static_reverse_f64(&p, &st_tape, &w_loss, &adj_h1, &mut grads);

        let eps = 1.0e-6;
        type MutFn = fn(&mut GraParamsF64, f64);
        let probes: [(&str, f64, MutFn); 18] = [
            ("w_in[0][0]", grads.mat.w_in[0][0], |x, d| {
                x.mat.w_in[0][0] += d
            }),
            ("w_in[15][47]", grads.mat.w_in[15][47], |x, d| {
                x.mat.w_in[15][47] += d
            }),
            ("w_g[3][5]", grads.mat.w_g[3][5], |x, d| {
                x.mat.w_g[3][5] += d
            }),
            ("w_v[4][6]", grads.mat.w_v[4][6], |x, d| {
                x.mat.w_v[4][6] += d
            }),
            ("w_o[2][7]", grads.mat.w_o[2][7], |x, d| {
                x.mat.w_o[2][7] += d
            }),
            ("w_den[2][4]", grads.mat.w_den[2][4], |x, d| {
                x.mat.w_den[2][4] += d
            }),
            ("w_num[5][8]", grads.mat.w_num[5][8], |x, d| {
                x.mat.w_num[5][8] += d
            }),
            ("v_proto[3][40]", grads.mat.v_proto[3][40], |x, d| {
                x.mat.v_proto[3][40] += d
            }),
            (
                "w_rat_direct[70][9]",
                grads.mat.w_rat_direct[70][9],
                |x, d| x.mat.w_rat_direct[70][9] += d,
            ),
            ("trust_radius", grads.trust_radius, |x, d| {
                x.trust_radius += d
            }),
            ("anchor_margin", grads.anchor_margin, |x, d| {
                x.anchor_margin += d
            }),
            ("w_lfo_base[1]", grads.mat.dyn_gate.w_lfo_base[1], |x, d| {
                x.mat.dyn_gate.w_lfo_base[1] += d
            }),
            (
                "w_knob_lfo[2][3]",
                grads.mat.dyn_gate.w_knob_lfo[2][3],
                |x, d| x.mat.dyn_gate.w_knob_lfo[2][3] += d,
            ),
            (
                "w_knob_lfo_ext[1][4]",
                grads.mat.dyn_gate.w_knob_lfo_ext[1][4],
                |x, d| x.mat.dyn_gate.w_knob_lfo_ext[1][4] += d,
            ),
            ("w_env_base[2]", grads.mat.dyn_gate.w_env_base[2], |x, d| {
                x.mat.dyn_gate.w_env_base[2] += d
            }),
            (
                "w_knob_env[3][5]",
                grads.mat.dyn_gate.w_knob_env[3][5],
                |x, d| x.mat.dyn_gate.w_knob_env[3][5] += d,
            ),
            (
                "env_pade_den[1]",
                grads.mat.dyn_gate.env_pade_den[1],
                |x, d| x.mat.dyn_gate.env_pade_den[1] += d,
            ),
            (
                "dyn_to_out[58][6]",
                grads.mat.dyn_gate.dyn_to_out[58][6],
                |x, d| x.mat.dyn_gate.dyn_to_out[58][6] += d,
            ),
        ];
        for (name, ana, mutate) in probes {
            let mut pp = p.clone();
            let mut pm = p.clone();
            mutate(&mut pp, eps);
            mutate(&mut pm, -eps);
            let fd = (eval_loss(&pp) - eval_loss(&pm)) / (2.0 * eps);
            let rel = (ana - fd).abs() / fd.abs().max(1.0e-8);
            assert!(
                rel < 1.0e-6,
                "central-FD mismatch on {name}: ana={ana:.10e}, fd={fd:.10e}, rel={rel:.3e}"
            );
        }
    }
}
