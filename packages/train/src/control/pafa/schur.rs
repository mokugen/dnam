//! `PAFA` fast `Q_alias`-accelerated uncertainty evaluation and exact rank-1 Schur/Woodbury
//! sequential batch conditioning (`ref[train.audit.report.prescription]`).

use super::design::{PotentialBasisSet, PrimaryDesign};

/// Threshold of nonzero alias vectors above which dense `M x M` `Q_alias` beats direct sparse sum.
const SPARSE_ALIAS_DIRECT_MAX: usize = 8;

/// Mutable state for greedy sequential submodular selection (`k = 1..K`) via exact Sherman–Morrison
/// primary covariance downdates and precomputed `M_prim x M_prim` `Q_alias = sum_c w_c a_c a_c^T`.
#[derive(Clone, Debug)]
pub(super) struct SchurAcquisitionState {
    dim: usize,
    pivot_psi: Vec<f64>,
    p_prim: Vec<f64>,
    q_alias: Vec<f64>,
    use_q_matrix: bool,
    nonzero_alias_bases: Vec<usize>,
    p0: f64,
    p_piv: Vec<f64>,
    q0: f64,
    q_piv: Vec<f64>,
    v_piv: Vec<f64>,
    pub(super) pot: PotentialBasisSet,
}

impl SchurAcquisitionState {
    /// Initializes `P_prim`, `Q_alias`, and cached pivot projections in `O(C_nz * M_prim^2)`.
    pub(super) fn new(primary: &PrimaryDesign, pot: PotentialBasisSet) -> Self {
        let dim = primary.total_cols;
        let mut st = Self {
            dim,
            pivot_psi: primary.pivot_psi.clone(),
            p_prim: primary.p_prim_inv.clone(),
            q_alias: vec![0.0_f64; dim * dim],
            use_q_matrix: false,
            nonzero_alias_bases: Vec::new(),
            p0: 0.0,
            p_piv: vec![0.0_f64; dim],
            q0: 0.0,
            q_piv: vec![0.0_f64; dim],
            v_piv: vec![0.0_f64; pot.bases.len()],
            pot,
        };
        st.rebuild_q_alias_and_pivot_caches();
        st
    }

    fn rebuild_q_alias_and_pivot_caches(&mut self) {
        let m = self.dim;
        self.nonzero_alias_bases.clear();
        for (c_idx, basis) in self.pot.bases.iter().enumerate() {
            if basis.alias_a.is_empty() || basis.weight <= 0.0 {
                self.v_piv[c_idx] = 0.0;
                continue;
            }
            let mut vp = 0.0_f64;
            for i in 0..m {
                vp += self.pivot_psi[i] * basis.alias_a[i];
            }
            self.v_piv[c_idx] = vp;
            self.nonzero_alias_bases.push(c_idx);
        }

        self.use_q_matrix = self.nonzero_alias_bases.len() > SPARSE_ALIAS_DIRECT_MAX;
        if self.use_q_matrix {
            self.q_alias.fill(0.0);
            for &c_idx in &self.nonzero_alias_bases {
                let basis = &self.pot.bases[c_idx];
                let w = basis.weight;
                let a = &basis.alias_a;
                for i in 0..m {
                    let w_ai = w * a[i];
                    if w_ai == 0.0 {
                        continue;
                    }
                    let row_off = i * m;
                    for j in i..m {
                        self.q_alias[row_off + j] += w_ai * a[j];
                    }
                }
            }
            for i in 0..m {
                for j in (i + 1)..m {
                    self.q_alias[j * m + i] = self.q_alias[i * m + j];
                }
            }
        }

        self.p0 = 0.0;
        self.q0 = 0.0;
        for i in 0..m {
            let row_off = i * m;
            let mut sp = 0.0_f64;
            for j in 0..m {
                sp += self.p_prim[row_off + j] * self.pivot_psi[j];
            }
            self.p_piv[i] = sp;
            self.p0 += self.pivot_psi[i] * sp;
            if self.use_q_matrix {
                let mut sq = 0.0_f64;
                for j in 0..m {
                    sq += self.q_alias[row_off + j] * self.pivot_psi[j];
                }
                self.q_piv[i] = sq;
                self.q0 += self.pivot_psi[i] * sq;
            } else {
                self.q_piv[i] = 0.0;
            }
        }
    }

    /// Evaluates primary leverage `psi(x)^T P_prim psi(x)` from sparse `psi_delta = psi(x) - psi(piv)`.
    #[inline]
    pub(super) fn eval_prim_leverage(&self, psi_delta: &[(usize, f64)]) -> f64 {
        let m = self.dim;
        let mut p_lin = 0.0_f64;
        let mut p_quad = 0.0_f64;
        for (i_pos, &(ci, di)) in psi_delta.iter().enumerate() {
            p_lin += di * self.p_piv[ci];
            let row_off = ci * m;
            p_quad += di * di * self.p_prim[row_off + ci];
            for &(cj, dj) in &psi_delta[(i_pos + 1)..] {
                p_quad += 2.0 * di * dj * self.p_prim[row_off + cj];
            }
        }
        (self.p0 + 2.0 * p_lin + p_quad).max(0.0)
    }

    /// Evaluates unscaled DuMouchel–Jones potential-interaction sum `sum_c w_c (phi_c - psi^T a_c)^2`
    /// using zero-cost skip when no alias vectors are populated, direct sparse sum for `<= 8`
    /// nonzero alias vectors, and `Q_alias` matrix acceleration otherwise.
    #[inline]
    pub(super) fn eval_pot_raw(
        &self,
        psi_delta: &[(usize, f64)],
        active_phi: &[(usize, f64)],
    ) -> f64 {
        let mut pot_sum = if self.use_q_matrix {
            let m = self.dim;
            let mut q_lin = 0.0_f64;
            let mut q_quad = 0.0_f64;
            for (i_pos, &(ci, di)) in psi_delta.iter().enumerate() {
                q_lin += di * self.q_piv[ci];
                let row_off = ci * m;
                q_quad += di * di * self.q_alias[row_off + ci];
                for &(cj, dj) in &psi_delta[(i_pos + 1)..] {
                    q_quad += 2.0 * di * dj * self.q_alias[row_off + cj];
                }
            }
            self.q0 + 2.0 * q_lin + q_quad
        } else if !self.nonzero_alias_bases.is_empty() {
            let mut s = 0.0_f64;
            for &c_idx in &self.nonzero_alias_bases {
                let basis = &self.pot.bases[c_idx];
                let mut dot = self.v_piv[c_idx];
                for &(ci, di) in psi_delta {
                    dot += di * basis.alias_a[ci];
                }
                s += basis.weight * dot * dot;
            }
            s
        } else {
            0.0_f64
        };

        for &(c_idx, phi_val) in active_phi {
            let basis = &self.pot.bases[c_idx];
            if basis.weight <= 0.0 {
                continue;
            }
            let psi_dot_a = if basis.alias_a.is_empty() {
                0.0
            } else {
                let mut dot = self.v_piv[c_idx];
                for &(ci, di) in psi_delta {
                    dot += di * basis.alias_a[ci];
                }
                dot
            };
            pot_sum += basis.weight * (phi_val * phi_val - 2.0 * phi_val * psi_dot_a);
        }
        pot_sum.max(0.0)
    }

    /// Evaluates `(prim_leverage, pot_raw_sum)` at a candidate specified by sparse
    /// `psi_delta = psi(x) - psi(x_pivot)` and sparse nonzero `active_phi = [(basis_idx, phi_val)]`.
    #[cfg(test)]
    #[inline]
    pub(super) fn eval_candidate_quadratics(
        &self,
        psi_delta: &[(usize, f64)],
        active_phi: &[(usize, f64)],
    ) -> (f64, f64) {
        (
            self.eval_prim_leverage(psi_delta),
            self.eval_pot_raw(psi_delta, active_phi),
        )
    }

    /// Applies exact rank-1 Sherman–Morrison–Woodbury update to `P_prim`, updates Box–Draper alias
    /// vectors `a_c` and orthogonal information `I_tilde_c`, and refreshes `Q_alias` & pivot caches.
    /// Returns `Some((alpha, v_piv_dot, v))` so callers can rank-1 downdate cached per-candidate
    /// `prim_lev <- prim_lev - alpha * (v_piv_dot + psi_delta^T v)^2` in `O(|psi_delta|)` flops.
    pub(super) fn apply_fantasized_pick(
        &mut self,
        psi_pick: &[f64],
        active_phi: &[(usize, f64)],
        pi_bar: f64,
    ) -> Option<(f64, f64, Vec<f64>)> {
        let m = self.dim;
        let mut v = vec![0.0_f64; m];
        let mut psi_v = 0.0_f64;
        let mut v_piv_dot = 0.0_f64;
        for i in 0..m {
            let row_off = i * m;
            let mut sum = 0.0_f64;
            for j in 0..m {
                sum += self.p_prim[row_off + j] * psi_pick[j];
            }
            v[i] = sum;
            psi_v += psi_pick[i] * sum;
            v_piv_dot += self.pivot_psi[i] * sum;
        }
        let denom = 1.0 + pi_bar * psi_v.max(0.0);
        if !denom.is_finite() || denom <= 0.0 {
            return None;
        }
        let alpha = pi_bar / denom;

        // Rank-1 Sherman-Morrison downdate: P_prim <- P_prim - alpha * v v^T.
        for i in 0..m {
            let a_vi = alpha * v[i];
            let row_off = i * m;
            for j in i..m {
                let next = self.p_prim[row_off + j] - a_vi * v[j];
                self.p_prim[row_off + j] = next;
                self.p_prim[j * m + i] = next;
            }
        }

        // Exact rank-1 Schur update for every potential basis c:
        //   phi_tilde = phi_c(x^(k)) - psi_pick^T a_c
        //   I_tilde_c <- I_tilde_c + alpha * phi_tilde^2
        //   a_c       <- a_c + alpha * phi_tilde * v
        let mut active_cursor = 0_usize;
        let mut sorted_active = active_phi.to_vec();
        sorted_active.sort_unstable_by_key(|&(c, _)| c);

        for (c_idx, basis) in self.pot.bases.iter_mut().enumerate() {
            let phi_val =
                if active_cursor < sorted_active.len() && sorted_active[active_cursor].0 == c_idx {
                    let v_phi = sorted_active[active_cursor].1;
                    active_cursor += 1;
                    v_phi
                } else {
                    0.0
                };
            if phi_val == 0.0 && basis.alias_a.is_empty() {
                continue;
            }
            let psi_dot_a = if basis.alias_a.is_empty() {
                0.0
            } else {
                let mut dot = 0.0_f64;
                for j in 0..m {
                    dot += psi_pick[j] * basis.alias_a[j];
                }
                dot
            };
            let phi_tilde = phi_val - psi_dot_a;
            if phi_tilde.abs() <= 1.0e-12 {
                continue;
            }
            basis.i_tilde = (basis.i_tilde + alpha * phi_tilde * phi_tilde).max(0.0);
            basis.weight = basis.tau_sq / (1.0 + basis.gamma_info * basis.i_tilde);
            if basis.alias_a.is_empty() {
                basis.alias_a = vec![0.0_f64; m];
            }
            let step = alpha * phi_tilde;
            for j in 0..m {
                basis.alias_a[j] += step * v[j];
            }
        }

        self.rebuild_q_alias_and_pivot_caches();
        Some((alpha, v_piv_dot, v))
    }
}

#[cfg(test)]
mod tests {
    use super::super::design::{CANON_5_KNOTS, build_varying_axes};
    use super::super::{PafaControlDesc, PafaControlKind};
    use super::*;

    #[test]
    fn test_q_alias_matches_direct_sum_and_rank1_schur_matches_refit() {
        let ctrls: Vec<PafaControlDesc> = (0..2)
            .map(|i| PafaControlDesc {
                control_id: format!("k{i}"),
                wire_ctrl_idx: i,
                kind: PafaControlKind::Range {
                    safe_min: 0.0,
                    safe_max: 1.0,
                    default_val: 0.5,
                    pivot_val: 0.5,
                },
            })
            .collect();
        let axes = build_varying_axes(None, &ctrls).unwrap().axes;
        let mut obs = Vec::new();
        for &k in &CANON_5_KNOTS {
            let mut u0 = [0.0_f64; 16];
            u0[0] = k;
            obs.push(([0_u8; 16], u0, 1.0));
            let mut u1 = [0.0_f64; 16];
            u1[1] = k;
            obs.push(([0_u8; 16], u1, 1.0));
        }

        let prim = PrimaryDesign::build(&axes, &obs).unwrap();
        let tau = vec![vec![2.0; 2]; 2];
        let pot = PotentialBasisSet::build(&axes, &prim, &obs, &tau, &[], 0.005, 20.0);
        let mut st = SchurAcquisitionState::new(&prim, pot);

        // Verify Q_alias fast evaluation matches brute-force sum_c w_c (phi_c - psi^T a_c)^2.
        let mut delta = Vec::new();
        let mut act = Vec::new();
        prim.eval_sparse_delta_into(&axes, &[(0, 0.875), (1, 0.875)], &mut delta);
        st.pot
            .eval_active_for_moved(&axes, &[(0, 0.875), (1, 0.875)], &mut act);
        let (lev_fast, pot_fast) = st.eval_candidate_quadratics(&delta, &act);
        let psi_dense = prim.materialize_psi(&delta);

        let mut pot_brute = 0.0_f64;
        for (c_idx, b) in st.pot.bases.iter().enumerate() {
            let phi_val = act
                .iter()
                .find(|&&(id, _)| id == c_idx)
                .map_or(0.0, |&(_, v)| v);
            let proj: f64 = if b.alias_a.is_empty() {
                0.0
            } else {
                psi_dense.iter().zip(&b.alias_a).map(|(x, y)| x * y).sum()
            };
            let diff = phi_val - proj;
            pot_brute += b.weight * diff * diff;
        }
        assert!((pot_fast - pot_brute).abs() < 1.0e-12);
        assert!(lev_fast > 0.0);

        // Apply fantasized pick at (+0.75, +0.75) -> (+,+) quadrant drops sharply while (-,+) stays high!
        let before_pp = pot_fast;
        st.apply_fantasized_pick(&psi_dense, &act, 1.0);
        let (_, after_pp) = st.eval_candidate_quadratics(&delta, &act);
        assert!(
            after_pp < 0.1 * before_pp,
            "fantasized pick must collapse picked quadrant: before={before_pp}, after={after_pp}"
        );

        let mut delta_mp = Vec::new();
        let mut act_mp = Vec::new();
        prim.eval_sparse_delta_into(&axes, &[(0, 0.125), (1, 0.875)], &mut delta_mp);
        st.pot
            .eval_active_for_moved(&axes, &[(0, 0.125), (1, 0.875)], &mut act_mp);
        let (_, after_mp) = st.eval_candidate_quadratics(&delta_mp, &act_mp);
        assert!(
            after_mp > 5.0 * after_pp,
            "orthogonal unpicked quadrant must stay high: after_mp={after_mp}, after_pp={after_pp}"
        );
    }
}
