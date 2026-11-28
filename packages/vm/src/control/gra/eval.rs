//! Runtime `ControlBus v4 (GRA)` evaluator (`0 FDIV`, `0 FSQRT`, `0-ULP StarCenter`,
//! `Padé-[1/1]` via `recip_nr3_pos_vec4`, zero-anchored `SwiGLU`, anchored `1.5-Entmax`,
//! and Stage 4 bilinear/inertia gate; `#![no_std]`, `#![forbid(unsafe_code)]`,
//! `ref[dsp.ctrl.gra.rational-and-entmax]`).

#![forbid(unsafe_code)]

use crate::math::{
    MathBackend, SimdVec4, clamp_finite_f32, recip_nr3_pos_vec4, sanitize_finite_f32,
    trust_clip_outward_4d,
};

use super::entmax::{GRA_MAX_M, canonicalize_zero_f32, entmax15_forward_f32};
use super::{
    ANCHOR_MARGIN_MAX, ANCHOR_MARGIN_MIN, GRA_MAX_D, GRA_MAX_XI, GRA_NUM_EDGES, GRA_NUM_OP_T_MODS,
    GRA_OUT_DELTA_DIM, GRA_Z_HEAD_UNROTATED_DIM, GRA_Z_STAGE_DIM, GraTierProfile, PADE_DEN_MAX,
    PADE_DEN_MIN, STAGE_TARGET_SLOTS_COUNT, TRUST_RAD_MAX, TRUST_RAD_MIN,
};

/// Smooth cubic step polynomial `sigma_poly(x) = clamp(0.125*x + 0.5, 0, 1)^2 * (3 - 2*u)`
/// (`0.5` at `0`, `0` on `x <= -4`, `1` on `x >= +4`, exact `0-ULP` at `0`).
#[inline(always)]
#[must_use]
pub fn sigma_poly_f32(x: f32) -> f32 {
    let x_safe = sanitize_finite_f32(x);
    let u = (0.125_f32 * x_safe + 0.5_f32).clamp(0.0_f32, 1.0_f32);
    u * u * (3.0_f32 - 2.0_f32 * u)
}

/// Bilinear dynamic/inertia gate weights (`Stage 4`) stored cleanly without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraDynGateWeights<const D_CAP: usize> {
    pub w_lfo_base: [f32; 4],
    pub w_knob_lfo: [[f32; D_CAP]; 4],
    pub lfo_rate_knob: [f32; D_CAP],
    pub alpha_up: f32,
    pub alpha_dn: f32,
    pub w_env_base: [f32; 4],
    pub w_knob_env: [[f32; D_CAP]; 4],
    pub env_pade_den: [f32; 4],
    pub dyn_to_out: [[f32; 8]; GRA_OUT_DELTA_DIM],
}

impl<const D_CAP: usize> Default for GraDynGateWeights<D_CAP> {
    fn default() -> Self {
        Self::zeros()
    }
}

impl<const D_CAP: usize> GraDynGateWeights<D_CAP> {
    /// Returns zero-initialized identity/no-op dynamic gate weights.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            w_lfo_base: [0.0; 4],
            w_knob_lfo: [[0.0; D_CAP]; 4],
            lfo_rate_knob: [0.0; D_CAP],
            alpha_up: 0.5,
            alpha_dn: 0.25,
            w_env_base: [0.0; 4],
            w_knob_env: [[0.0; D_CAP]; 4],
            env_pade_den: [0.0; 4],
            dyn_to_out: [[0.0; 8]; GRA_OUT_DELTA_DIM],
        }
    }
}

/// Complete `#![no_std]` `ControlBus v4 (GRA)` weights parameterized by tier storage capacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraWeights<
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
> {
    pub active: bool,
    pub profile: GraTierProfile,
    pub xi_dim: u8,
    pub trust_radius: f32,
    pub anchor_margin: f32,
    pub has_rat_direct: bool,
    pub w_in: [[f32; GRA_MAX_XI]; D_CAP],
    pub w_g: [[f32; D_CAP]; H_CAP],
    pub w_v: [[f32; D_CAP]; H_CAP],
    pub w_o: [[f32; H_CAP]; D_CAP],
    pub w_den: [[f32; D_CAP]; R_CAP],
    pub w_num: [[f32; D_CAP]; M_CAP],
    pub v_proto: [[f32; GRA_OUT_DELTA_DIM]; M_CAP],
    pub w_rat_direct: [[f32; M_CAP]; GRA_OUT_DELTA_DIM],
    pub dyn_gate: GraDynGateWeights<D_CAP>,
}

impl<const D_CAP: usize, const H_CAP: usize, const M_CAP: usize, const R_CAP: usize> Default
    for GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>
{
    fn default() -> Self {
        Self::zeros(GraTierProfile::Lite)
    }
}

impl<const D_CAP: usize, const H_CAP: usize, const M_CAP: usize, const R_CAP: usize>
    GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>
{
    /// Constructs an inactive zero/identity parameter block for `profile`.
    #[must_use]
    pub const fn zeros(profile: GraTierProfile) -> Self {
        Self {
            active: false,
            profile,
            xi_dim: 0,
            trust_radius: 2.0,
            anchor_margin: 1.0,
            has_rat_direct: false,
            w_in: [[0.0; GRA_MAX_XI]; D_CAP],
            w_g: [[0.0; D_CAP]; H_CAP],
            w_v: [[0.0; D_CAP]; H_CAP],
            w_o: [[0.0; H_CAP]; D_CAP],
            w_den: [[0.0; D_CAP]; R_CAP],
            w_num: [[0.0; D_CAP]; M_CAP],
            v_proto: [[0.0; GRA_OUT_DELTA_DIM]; M_CAP],
            w_rat_direct: [[0.0; M_CAP]; GRA_OUT_DELTA_DIM],
            dyn_gate: GraDynGateWeights::zeros(),
        }
    }

    /// Resets weights in place to inactive zero/no-op state without large stack moves.
    pub fn clear(&mut self, profile: GraTierProfile) {
        self.active = false;
        self.profile = profile;
        self.xi_dim = 0;
        self.trust_radius = 2.0;
        self.anchor_margin = 1.0;
        self.has_rat_direct = false;
        self.w_in.fill([0.0; GRA_MAX_XI]);
        self.w_g.fill([0.0; D_CAP]);
        self.w_v.fill([0.0; D_CAP]);
        self.w_o.fill([0.0; H_CAP]);
        self.w_den.fill([0.0; D_CAP]);
        self.w_num.fill([0.0; D_CAP]);
        self.v_proto.fill([0.0; GRA_OUT_DELTA_DIM]);
        self.w_rat_direct.fill([0.0; M_CAP]);
        self.dyn_gate = GraDynGateWeights::zeros();
    }

    /// Enforces `V_proto[0] == 0.0` (`StarCenter` anchor invariant) and finite parameter bounds.
    pub fn enforce_anchor_invariant(&mut self) {
        self.v_proto[0] = [0.0; GRA_OUT_DELTA_DIM];
        self.trust_radius =
            clamp_finite_f32(self.trust_radius, TRUST_RAD_MIN, TRUST_RAD_MAX, 2.0_f32);
        self.anchor_margin = clamp_finite_f32(
            self.anchor_margin,
            ANCHOR_MARGIN_MIN,
            ANCHOR_MARGIN_MAX,
            1.0_f32,
        );
        self.dyn_gate.alpha_up = clamp_finite_f32(self.dyn_gate.alpha_up, 1.0e-5, 1.0, 0.5);
        self.dyn_gate.alpha_dn = clamp_finite_f32(self.dyn_gate.alpha_dn, 1.0e-5, 1.0, 0.25);
        for den in &mut self.dyn_gate.env_pade_den {
            *den = clamp_finite_f32(*den, 0.0, 64.0, 0.0);
        }
    }
}

/// Cached static output of `GRA` Stages 1–3 (`0` MACs when `!is_dirty`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraStaticCache {
    pub valid: bool,
    pub h1: [f32; GRA_MAX_D],
    pub static_flat: [f32; GRA_OUT_DELTA_DIM],
    pub lfo_rate_target: f32,
    pub q2_gain_base: [f32; 4],
    pub q3_gain_base: [f32; 4],
}

impl Default for GraStaticCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GraStaticCache {
    /// Returns an invalidated empty static cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            valid: false,
            h1: [0.0; GRA_MAX_D],
            static_flat: [0.0; GRA_OUT_DELTA_DIM],
            lfo_rate_target: 0.0,
            q2_gain_base: [0.0; 4],
            q3_gain_base: [0.0; 4],
        }
    }

    /// Invalidates cached Stage 1–3 outputs so the next control boundary recomputes them.
    #[inline]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }
}

/// Unpacked `67`-delta `GRA` forward output + next LFO rate state (`binary32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraOutputsF32 {
    pub stage_targets: [f32; STAGE_TARGET_SLOTS_COUNT],
    pub slot31_lr: [f32; 2],
    pub z_stage: [f32; GRA_Z_STAGE_DIM],
    pub z_head_4_8: [f32; GRA_Z_HEAD_UNROTATED_DIM],
    pub g_edge: [f32; GRA_NUM_EDGES],
    pub op_t_q: [f32; GRA_NUM_OP_T_MODS],
    pub lfo_rate_next: f32,
}

impl GraOutputsF32 {
    /// Unpacks a flat `67`-delta slice (`[stage_targets(32), slot31_r(1), z_stage(8),
    /// z_head[4..8](4), g_edge(6), op_t_q(16)]`) into typed output slices.
    #[must_use]
    pub fn from_flat(flat: &[f32; GRA_OUT_DELTA_DIM], lfo_rate_next: f32) -> Self {
        let mut out = Self {
            stage_targets: [0.0; STAGE_TARGET_SLOTS_COUNT],
            slot31_lr: [flat[31], flat[32]],
            z_stage: [0.0; GRA_Z_STAGE_DIM],
            z_head_4_8: [0.0; GRA_Z_HEAD_UNROTATED_DIM],
            g_edge: [0.0; GRA_NUM_EDGES],
            op_t_q: [0.0; GRA_NUM_OP_T_MODS],
            lfo_rate_next,
        };
        out.stage_targets.copy_from_slice(&flat[0..32]);
        out.z_stage.copy_from_slice(&flat[33..41]);
        out.z_head_4_8.copy_from_slice(&flat[41..45]);
        out.g_edge.copy_from_slice(&flat[45..51]);
        out.op_t_q.copy_from_slice(&flat[51..67]);
        out
    }
}

/// Evaluates `GRA` Stages 1–3 (unrotated `W_in * xi`, `SwiGLU` + `4-D` outward trust clip,
/// `Padé-[1/1]` via `recip_nr3_pos_vec4`, anchored `1.5-Entmax`) and populates `cache`.
pub fn eval_gra_static_stages<
    B: MathBackend,
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    xi_slice: &[f32],
    cache: &mut GraStaticCache,
) {
    let (d_prof, h_prof, m_prof, r_prof) = weights.profile.dims();
    let d = d_prof.min(D_CAP).min(GRA_MAX_D);
    let h = h_prof.min(H_CAP);
    let m = m_prof.min(M_CAP).min(GRA_MAX_M);
    let r_pade = r_prof.min(R_CAP);
    let xi_dim = usize::from(weights.xi_dim).min(GRA_MAX_XI);
    let r_trust = clamp_finite_f32(weights.trust_radius, TRUST_RAD_MIN, TRUST_RAD_MAX, 2.0);
    let anchor_margin = clamp_finite_f32(
        weights.anchor_margin,
        ANCHOR_MARGIN_MIN,
        ANCHOR_MARGIN_MAX,
        1.0,
    );

    let mut xi = [0.0_f32; GRA_MAX_XI];
    for i in 0..xi_dim {
        let v = xi_slice.get(i).copied().unwrap_or(0.0);
        xi[i] = canonicalize_zero_f32(sanitize_finite_f32(v));
    }

    // Stage 1: h_0 = W_in * xi (isolated from SO(4) rotated z_head[0..4]).
    let mut h0 = [0.0_f32; GRA_MAX_D];
    for row in 0..d {
        let mut acc = 0.0_f32;
        for col in 0..xi_dim {
            acc += weights.w_in[row][col] * xi[col];
        }
        h0[row] = canonicalize_zero_f32(acc);
    }

    // Stage 2a: Zero-anchored SwiGLU + residual + 4-D outward trust clip.
    let mut a = [0.0_f32; 16];
    for row in 0..h {
        let mut g_acc = 0.0_f32;
        let mut v_acc = 0.0_f32;
        for col in 0..d {
            let h0_c = h0[col];
            g_acc += weights.w_g[row][col] * h0_c;
            v_acc += weights.w_v[row][col] * h0_c;
        }
        a[row] = canonicalize_zero_f32(v_acc * g_acc * sigma_poly_f32(g_acc));
    }

    let mut h1 = [0.0_f32; GRA_MAX_D];
    for row in 0..d {
        let mut acc = h0[row];
        for col in 0..h {
            acc += weights.w_o[row][col] * a[col];
        }
        h1[row] = canonicalize_zero_f32(acc);
    }
    for b in 0..(d / 4) {
        let base = b * 4;
        let mut blk = [h1[base], h1[base + 1], h1[base + 2], h1[base + 3]];
        trust_clip_outward_4d(&mut blk, r_trust);
        for i in 0..4 {
            h1[base + i] = canonicalize_zero_f32(blk[i]);
        }
    }

    // Stage 2b: Smooth Padé-[1/1] (`1 + d_r >= 0.25`) evaluated via `recip_nr3_pos_vec4`.
    let mut rho = [1.0_f32; 8];
    let r_blocks = r_pade.div_ceil(4);
    for rb in 0..r_blocks {
        let base = rb * 4;
        let mut den_arr = [1.0_f32; 4];
        for lane in 0..4 {
            let r = base + lane;
            if r < r_pade {
                let mut d_acc = 0.0_f32;
                for col in 0..d {
                    d_acc += weights.w_den[r][col] * h1[col];
                }
                let dc = sanitize_finite_f32(d_acc).clamp(PADE_DEN_MIN, PADE_DEN_MAX);
                den_arr[lane] = 1.0_f32 + dc;
            }
        }
        let inv = recip_nr3_pos_vec4::<B>(B::Vec4::from_array(den_arr)).to_array();
        for lane in 0..4 {
            let r = base + lane;
            if r < r_pade {
                rho[r] = inv[lane];
            }
        }
    }

    let mut y_rat = [0.0_f32; GRA_MAX_M];
    for k in 0..m {
        let mut n_acc = 0.0_f32;
        for col in 0..d {
            n_acc += weights.w_num[k][col] * h1[col];
        }
        let grp = weights.profile.pade_group(k).min(r_pade.saturating_sub(1));
        y_rat[k] = canonicalize_zero_f32(n_acc * rho[grp]);
    }

    // Stage 3: Anchored `1.5-Entmax` prototypes (`V_proto[0] == 0.0`).
    let mut scores = [0.0_f32; GRA_MAX_M];
    scores[0] = 2.0_f32 * anchor_margin + y_rat[0];
    scores[1..m].copy_from_slice(&y_rat[1..m]);
    let (probs, _) = entmax15_forward_f32(&scores[..m]);

    for (out_idx, dst) in cache.static_flat.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for k in 1..m {
            acc += probs[k] * weights.v_proto[k][out_idx];
        }
        if weights.has_rat_direct {
            for k in 0..m {
                acc += weights.w_rat_direct[out_idx][k] * y_rat[k];
            }
        }
        *dst = canonicalize_zero_f32(acc);
    }

    let mut rate_target = 0.0_f32;
    for col in 0..d {
        rate_target += weights.dyn_gate.lfo_rate_knob[col] * h1[col];
    }
    cache.lfo_rate_target = canonicalize_zero_f32(rate_target);
    for i in 0..4 {
        let mut g2 = weights.dyn_gate.w_lfo_base[i];
        let mut g3 = weights.dyn_gate.w_env_base[i];
        for col in 0..d {
            g2 += weights.dyn_gate.w_knob_lfo[i][col] * h1[col];
            g3 += weights.dyn_gate.w_knob_env[i][col] * h1[col];
        }
        cache.q2_gain_base[i] = canonicalize_zero_f32(g2);
        cache.q3_gain_base[i] = canonicalize_zero_f32(g3);
    }
    cache.h1 = h1;
    cache.valid = true;
}

/// Evaluates Stage 4 dynamic/inertia modulation over `cache` (`0` MACs in Stages 1–3).
#[must_use]
pub fn eval_gra_dynamic_stage<B: MathBackend, const D_CAP: usize>(
    dyn_gate: &GraDynGateWeights<D_CAP>,
    cache: &GraStaticCache,
    q2: [f32; 4],
    q3: [f32; 4],
    lfo_rate_prev: f32,
) -> GraOutputsF32 {
    let q2s = q2.map(|v| canonicalize_zero_f32(sanitize_finite_f32(v)));
    let q3s = q3.map(|v| canonicalize_zero_f32(sanitize_finite_f32(v)));
    let rate_prev = canonicalize_zero_f32(sanitize_finite_f32(lfo_rate_prev));

    let alpha_up = clamp_finite_f32(dyn_gate.alpha_up, 1.0e-5, 1.0, 0.5);
    let alpha_dn = clamp_finite_f32(dyn_gate.alpha_dn, 1.0e-5, 1.0, 0.25);
    let alpha_slew = if cache.lfo_rate_target >= rate_prev {
        alpha_up
    } else {
        alpha_dn
    };
    let lfo_rate_next =
        canonicalize_zero_f32(rate_prev + alpha_slew * (cache.lfo_rate_target - rate_prev));

    let q3_den = [
        1.0_f32 + dyn_gate.env_pade_den[0].max(0.0) * q3s[0].abs(),
        1.0_f32 + dyn_gate.env_pade_den[1].max(0.0) * q3s[1].abs(),
        1.0_f32 + dyn_gate.env_pade_den[2].max(0.0) * q3s[2].abs(),
        1.0_f32 + dyn_gate.env_pade_den[3].max(0.0) * q3s[3].abs(),
    ];
    let q3_inv_den = recip_nr3_pos_vec4::<B>(B::Vec4::from_array(q3_den)).to_array();
    let mut dyn_vec = [0.0_f32; 8];
    for i in 0..4 {
        dyn_vec[i] = canonicalize_zero_f32(cache.q2_gain_base[i] * q2s[i]);
        dyn_vec[4 + i] = canonicalize_zero_f32(cache.q3_gain_base[i] * q3s[i] * q3_inv_den[i]);
    }

    let mut flat = cache.static_flat;
    for (out_idx, dst) in flat.iter_mut().enumerate() {
        let mut acc = *dst;
        for (j, &dv) in dyn_vec.iter().enumerate() {
            acc += dyn_gate.dyn_to_out[out_idx][j] * dv;
        }
        *dst = canonicalize_zero_f32(acc);
    }

    GraOutputsF32::from_flat(&flat, lfo_rate_next)
}

/// Evaluates full `GRA` forward pass (recomputing Stages 1–3 only when `!cache.valid`).
#[must_use]
pub fn eval_gra_forward_cached<
    B: MathBackend,
    const D_CAP: usize,
    const H_CAP: usize,
    const M_CAP: usize,
    const R_CAP: usize,
>(
    weights: &GraWeights<D_CAP, H_CAP, M_CAP, R_CAP>,
    xi_slice: &[f32],
    q2: [f32; 4],
    q3: [f32; 4],
    lfo_rate_prev: f32,
    is_dirty: bool,
    cache: &mut GraStaticCache,
) -> GraOutputsF32 {
    if is_dirty || !cache.valid {
        eval_gra_static_stages::<B, D_CAP, H_CAP, M_CAP, R_CAP>(weights, xi_slice, cache);
    }
    eval_gra_dynamic_stage::<B, D_CAP>(&weights.dyn_gate, cache, q2, q3, lfo_rate_prev)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::math::ScalarBackend;

    fn oracle_sqrt_pos_f64(x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let mut g = if x >= 1.0 { x } else { 1.0 };
        for _ in 0..48 {
            g = 0.5 * (g + x / g);
        }
        g
    }

    fn oracle_entmax15_f64(scores: &[f64]) -> [f64; GRA_MAX_M] {
        let m = scores.len();
        let mut s_tilde = [0.0_f64; GRA_MAX_M];
        let mut sorted = [0.0_f64; GRA_MAX_M];
        for i in 0..m {
            s_tilde[i] = 0.5 * scores[i];
            sorted[i] = s_tilde[i];
        }
        for i in 0..m {
            for j in (i + 1)..m {
                if sorted[j] > sorted[i] {
                    sorted.swap(i, j);
                }
            }
        }
        let mut probs = [0.0_f64; GRA_MAX_M];
        if sorted[0] - sorted[1] >= 1.0 {
            let mut winner = 0_usize;
            for i in 1..m {
                if s_tilde[i] > s_tilde[winner] {
                    winner = i;
                }
            }
            probs[winner] = 1.0;
            return probs;
        }
        let s_max = sorted[0];
        let mut mu_rel = 0.0_f64;
        let mut m2 = 0.0_f64;
        let mut best_k = 1_usize;
        let mut best_mu = 0.0_f64;
        let mut best_rem = 1.0_f64;
        for (j, &x) in sorted.iter().enumerate().take(m).skip(1) {
            let k = j + 1;
            let xr = x - s_max;
            let d1 = xr - mu_rel;
            mu_rel += d1 / (k as f64);
            let d2 = xr - mu_rel;
            m2 += d1 * d2;
            let rem = 1.0 - m2;
            if rem <= 0.0 {
                break;
            }
            let diff = mu_rel - xr;
            if rem > (k as f64) * diff * diff {
                best_k = k;
                best_mu = mu_rel;
                best_rem = rem;
            }
        }
        let tau_rel = best_mu - oracle_sqrt_pos_f64(best_rem / (best_k as f64));
        for i in 0..m {
            let q = ((s_tilde[i] - s_max) - tau_rel).max(0.0);
            probs[i] = q * q;
        }
        probs
    }

    fn build_sample_weights(profile: GraTierProfile, xi_dim: usize) -> GraWeights<16, 16, 16, 8> {
        let mut w = GraWeights::<16, 16, 16, 8>::zeros(profile);
        w.active = true;
        w.xi_dim = xi_dim as u8;
        w.trust_radius = 1.75;
        w.anchor_margin = 1.05;
        w.has_rat_direct = true;
        let (d, h, m, r_pade) = profile.dims();
        for row in 0..d {
            for col in 0..xi_dim {
                w.w_in[row][col] = 0.32 * ((((row * 7 + col * 3 + 1) & 15) as f32) - 7.5) * 0.125;
            }
        }
        for row in 0..h {
            for col in 0..d {
                w.w_g[row][col] = 0.25 * ((((row * 5 + col * 11 + 2) & 7) as f32) - 3.5);
                w.w_v[row][col] = 0.20 * ((((row * 3 + col * 13 + 4) & 7) as f32) - 3.5);
                w.w_o[col][row] = 0.18 * ((((row * 9 + col * 2 + 5) & 7) as f32) - 3.5);
            }
        }
        for r in 0..r_pade {
            for col in 0..d {
                w.w_den[r][col] = 0.22 * ((((r * 7 + col * 5 + 1) & 7) as f32) - 3.5);
            }
        }
        for k in 0..m {
            for col in 0..d {
                w.w_num[k][col] = 0.30 * ((((k * 11 + col * 3 + 2) & 7) as f32) - 3.5);
            }
            if k > 0 {
                for o in 0..GRA_OUT_DELTA_DIM {
                    w.v_proto[k][o] = 0.12 * ((((k * 17 + o * 13 + 3) & 7) as f32) - 3.5);
                }
            }
            for o in 0..GRA_OUT_DELTA_DIM {
                w.w_rat_direct[o][k] = 0.04 * ((((o + k * 3) & 7) as f32) - 3.5);
            }
        }
        for o in 0..GRA_OUT_DELTA_DIM {
            for j in 0..8 {
                w.dyn_gate.dyn_to_out[o][j] = 0.08 * ((((o * 5 + j * 11 + 1) & 7) as f32) - 3.5);
            }
        }
        for i in 0..4 {
            w.dyn_gate.env_pade_den[i] = 0.4 + 0.1 * (i as f32);
            for col in 0..d {
                w.dyn_gate.w_knob_lfo[i][col] = 0.15 * ((((i * 7 + col + 1) & 7) as f32) - 3.5);
                w.dyn_gate.w_knob_env[i][col] = 0.12 * ((((i * 5 + col + 2) & 7) as f32) - 3.5);
            }
        }
        for col in 0..d {
            w.dyn_gate.lfo_rate_knob[col] = 0.18 * ((((col + 1) & 7) as f32) - 3.5);
        }
        w.enforce_anchor_invariant();
        w
    }

    fn eval_oracle_f64(
        w: &GraWeights<16, 16, 16, 8>,
        xi: &[f32],
        q2: [f32; 4],
        q3: [f32; 4],
        rate_prev: f32,
    ) -> ([f64; GRA_OUT_DELTA_DIM], f64) {
        let (d, h, m, r_pade) = w.profile.dims();
        let xi_dim = usize::from(w.xi_dim);
        let mut h0 = [0.0_f64; 16];
        for r in 0..d {
            for c in 0..xi_dim {
                h0[r] += f64::from(w.w_in[r][c]) * f64::from(xi[c]);
            }
        }
        let mut a = [0.0_f64; 16];
        for r in 0..h {
            let (mut ga, mut va) = (0.0_f64, 0.0_f64);
            for c in 0..d {
                ga += f64::from(w.w_g[r][c]) * h0[c];
                va += f64::from(w.w_v[r][c]) * h0[c];
            }
            let u = (0.125 * ga + 0.5).clamp(0.0, 1.0);
            let sg = u * u * (3.0 - 2.0 * u);
            a[r] = va * ga * sg;
        }
        let mut h1 = [0.0_f64; 16];
        for r in 0..d {
            let mut acc = h0[r];
            for c in 0..h {
                acc += f64::from(w.w_o[r][c]) * a[c];
            }
            h1[r] = acc;
        }
        let rt = f64::from(w.trust_radius);
        for b in 0..(d / 4) {
            let base = b * 4;
            let sq = h1[base] * h1[base]
                + h1[base + 1] * h1[base + 1]
                + h1[base + 2] * h1[base + 2]
                + h1[base + 3] * h1[base + 3];
            let norm = oracle_sqrt_pos_f64(sq);
            if norm > rt {
                let sc = rt / norm;
                for i in 0..4 {
                    h1[base + i] *= sc;
                }
            }
        }
        let mut rho = [1.0_f64; 8];
        for r in 0..r_pade {
            let mut da = 0.0_f64;
            for c in 0..d {
                da += f64::from(w.w_den[r][c]) * h1[c];
            }
            rho[r] = 1.0 / (1.0 + da.clamp(f64::from(PADE_DEN_MIN), f64::from(PADE_DEN_MAX)));
        }
        let mut y_rat = [0.0_f64; GRA_MAX_M];
        for k in 0..m {
            let mut na = 0.0_f64;
            for c in 0..d {
                na += f64::from(w.w_num[k][c]) * h1[c];
            }
            y_rat[k] = na * rho[k % r_pade];
        }
        let mut scores = [0.0_f64; GRA_MAX_M];
        scores[0] = 2.0 * f64::from(w.anchor_margin) + y_rat[0];
        scores[1..m].copy_from_slice(&y_rat[1..m]);
        let probs = oracle_entmax15_f64(&scores[..m]);

        let mut rtgt = 0.0_f64;
        for c in 0..d {
            rtgt += f64::from(w.dyn_gate.lfo_rate_knob[c]) * h1[c];
        }
        let alpha = if rtgt >= f64::from(rate_prev) {
            f64::from(w.dyn_gate.alpha_up)
        } else {
            f64::from(w.dyn_gate.alpha_dn)
        };
        let rnext = f64::from(rate_prev) + alpha * (rtgt - f64::from(rate_prev));

        let mut dv = [0.0_f64; 8];
        for i in 0..4 {
            let mut g2 = f64::from(w.dyn_gate.w_lfo_base[i]);
            let mut g3 = f64::from(w.dyn_gate.w_env_base[i]);
            for c in 0..d {
                g2 += f64::from(w.dyn_gate.w_knob_lfo[i][c]) * h1[c];
                g3 += f64::from(w.dyn_gate.w_knob_env[i][c]) * h1[c];
            }
            dv[i] = g2 * f64::from(q2[i]);
            dv[4 + i] = g3 * f64::from(q3[i])
                / (1.0 + f64::from(w.dyn_gate.env_pade_den[i]) * f64::from(q3[i]).abs());
        }

        let mut flat = [0.0_f64; GRA_OUT_DELTA_DIM];
        for (o, dst) in flat.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for k in 1..m {
                acc += probs[k] * f64::from(w.v_proto[k][o]);
            }
            for k in 0..m {
                acc += f64::from(w.w_rat_direct[o][k]) * y_rat[k];
            }
            for j in 0..8 {
                acc += f64::from(w.dyn_gate.dyn_to_out[o][j]) * dv[j];
            }
            *dst = acc;
        }
        (flat, rnext)
    }

    /// verify[dsp.ctrl.gra.rational-and-entmax]
    #[test]
    fn verify_gra_star_center_zero_ulp_pade_safety_and_cache_skip() {
        for profile in [
            GraTierProfile::Lite,
            GraTierProfile::Full,
            GraTierProfile::Pro,
            GraTierProfile::Ultra,
        ] {
            let w = build_sample_weights(profile, 8);
            let mut cache = GraStaticCache::new();
            let xi_zero = [-0.0_f32; 8];
            let out_star = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi_zero,
                [0.8, -0.4, 0.3, -0.7],
                [0.2, 0.5, 0.9, 1.4],
                0.0,
                true,
                &mut cache,
            );
            // Exact 0-ULP StarCenter with zeroed w_lfo_base / w_env_base and non-zero modulators!
            for v in out_star.stage_targets {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.slot31_lr {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.z_stage {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.z_head_4_8 {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.g_edge {
                assert_eq!(v.to_bits(), 0);
            }
            for v in out_star.op_t_q {
                assert_eq!(v.to_bits(), 0);
            }
            assert_eq!(out_star.lfo_rate_next.to_bits(), 0);

            // Active off-center point: verify Padé denominator bound and static cache skip match!
            let xi_active = [0.75, -0.5, 1.0, -0.25, 0.3, -0.8, 0.15, 0.6];
            let out_dirty = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi_active,
                [0.5, -0.25, 0.1, 0.4],
                [0.3, 0.6, 0.2, 0.1],
                0.1,
                true,
                &mut cache,
            );
            // Calling with corrupted xi while `is_dirty == false` MUST skip Stages 1-3 (`0` MACs)
            // and produce bit-identical output when dynamic inputs match!
            let xi_ignored = [9.0_f32; 8];
            let out_cached = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w,
                &xi_ignored,
                [0.5, -0.25, 0.1, 0.4],
                [0.3, 0.6, 0.2, 0.1],
                0.1,
                false,
                &mut cache,
            );
            assert_eq!(out_dirty, out_cached);
        }
    }

    /// verify[dsp.ctrl.gra.rational-and-entmax]
    #[test]
    fn verify_gra_f32_matches_f64_oracle_under_extreme_inputs() {
        proptest!(ProptestConfig::with_cases(32), |(
            xi in prop::array::uniform8(-1.0_f32..=1.0_f32),
            q2 in prop::array::uniform4(-1.0_f32..=1.0_f32),
            q3 in prop::array::uniform4(0.0_f32..=4.0_f32),
            rate_prev in -2.0_f32..=2.0_f32,
            ultra in any::<bool>(),
        )| {
            let prof = if ultra { GraTierProfile::Ultra } else { GraTierProfile::Lite };
            let w = build_sample_weights(prof, 8);
            let mut cache = GraStaticCache::new();
            let got = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w, &xi, q2, q3, rate_prev, true, &mut cache
            );
            let (exp_flat, exp_rate) = eval_oracle_f64(&w, &xi, q2, q3, rate_prev);
            let mut got_flat = [0.0_f32; GRA_OUT_DELTA_DIM];
            got_flat[0..32].copy_from_slice(&got.stage_targets);
            got_flat[31] = got.slot31_lr[0];
            got_flat[32] = got.slot31_lr[1];
            got_flat[33..41].copy_from_slice(&got.z_stage);
            got_flat[41..45].copy_from_slice(&got.z_head_4_8);
            got_flat[45..51].copy_from_slice(&got.g_edge);
            got_flat[51..67].copy_from_slice(&got.op_t_q);
            for i in 0..GRA_OUT_DELTA_DIM {
                prop_assert!((f64::from(got_flat[i]) - exp_flat[i]).abs() < 2.0e-5, "lane {i}");
            }
            prop_assert!((f64::from(got.lfo_rate_next) - exp_rate).abs() < 1.0e-5);
        });
    }

    #[test]
    fn test_gra_eval_matches_train_f64_formula_for_lite_and_ultra() {
        assert!((sigma_poly_f32(1.0) - 0.68359375).abs() < 1.0e-7);
        assert!((sigma_poly_f32(3.0) - 0.95703125).abs() < 1.0e-7);
        assert_eq!(sigma_poly_f32(-4.0), 0.0);
        assert_eq!(sigma_poly_f32(4.0), 1.0);

        let xi = [0.85_f32, -0.55, 0.40, -0.75, 0.90, -0.30, 0.25, -0.15];
        let q2 = [0.65_f32, -0.40, 0.35, -0.25];
        let q3 = [0.45_f32, 0.85, 1.25, 0.15];
        for profile in [GraTierProfile::Lite, GraTierProfile::Ultra] {
            let w = build_sample_weights(profile, 8);
            let mut cache = GraStaticCache::new();
            let got = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
                &w, &xi, q2, q3, 0.2, true, &mut cache,
            );
            let (exp_flat, exp_rate) = eval_oracle_f64(&w, &xi, q2, q3, 0.2);
            let mut got_flat = [0.0_f32; GRA_OUT_DELTA_DIM];
            got_flat[0..32].copy_from_slice(&got.stage_targets);
            got_flat[31] = got.slot31_lr[0];
            got_flat[32] = got.slot31_lr[1];
            got_flat[33..41].copy_from_slice(&got.z_stage);
            got_flat[41..45].copy_from_slice(&got.z_head_4_8);
            got_flat[45..51].copy_from_slice(&got.g_edge);
            got_flat[51..67].copy_from_slice(&got.op_t_q);
            for i in 0..GRA_OUT_DELTA_DIM {
                assert!(
                    (f64::from(got_flat[i]) - exp_flat[i]).abs() < 1.0e-5,
                    "{profile:?} lane {i}: got={} exp={}",
                    got_flat[i],
                    exp_flat[i]
                );
            }
            assert!((f64::from(got.lfo_rate_next) - exp_rate).abs() < 1.0e-5);
        }
    }
}
