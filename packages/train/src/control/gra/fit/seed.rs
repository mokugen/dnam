//! Subspace `SwiGLU`, whitened `1.5-Entmax` prototype, and Eckart-Young Padé numerator seeding
//! for `Stage C` `GRA` fitting.

mod bibo_proj;

pub(super) use bibo_proj::{
    enforce_bibo_hull_projection, quantize_params_f32_mirror, row_bibo_interval,
    sanitize_gra_params,
};

use super::super::forward::eval_gra_forward;
use super::super::model::{GRA_MAX_XI, GraParams};
use super::solver::{GraTierDataset, solve_dense_linear};

const MIN_WHITENED_VAR_F64: f64 = 1.0e-8;

pub(super) fn init_input_and_swiglu_subspace(params: &mut GraParams, dataset: &GraTierDataset<'_>) {
    let xi_dim = dataset.xi_dim;
    let xi_rows = dataset.xi_rows;
    let y_rows = dataset.y_rows;
    let w_rows = dataset.w_rows;
    let active_rows = dataset.active_rows;
    let off_indices = dataset.off_indices;
    let (d, h, _, _) = params.profile.dims();
    let mut col_scores = [(0.0_f64, 0_usize); GRA_MAX_XI];
    for (j, slot) in col_scores.iter_mut().enumerate().take(xi_dim) {
        let norm_sq: f64 = off_indices
            .iter()
            .map(|&s| xi_rows[s][j] * xi_rows[s][j])
            .sum();
        let mut weighted_cross = 0.0_f64;
        for &r in active_rows {
            let mut w_norm_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for &s in off_indices {
                let w = w_rows[s][r];
                if w > 0.0 {
                    let x = xi_rows[s][j];
                    w_norm_sq += w * x * x;
                    dot += w * x * y_rows[s][r];
                }
            }
            if w_norm_sq > 1.0e-18 {
                weighted_cross += (dot * dot) / (w_norm_sq + 1.0e-9);
            }
        }
        *slot = (weighted_cross + 1.0e-4 * norm_sq, j);
    }
    col_scores[..xi_dim].sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for row in 0..d {
        params.w_in[row] = [0.0; GRA_MAX_XI];
    }
    // Check whether each `(xi[2c], xi[2c+1])` secondary coordinate adds real non-redundant signal;
    // prune collinear/unused columns first to keep `h0` blocks sparse and `r_trust` minimal.
    let mut active_cols: Vec<usize> = Vec::new();
    for &(_, col) in col_scores[..xi_dim].iter() {
        let norm_sq: f64 = off_indices
            .iter()
            .map(|&s| xi_rows[s][col] * xi_rows[s][col])
            .sum();
        if norm_sq <= 1.0e-12 {
            continue;
        }
        let mut weighted_r2_sum = 0.0_f64;
        for &r in active_rows {
            let mut w_norm_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for &s in off_indices {
                let w = w_rows[s][r];
                if w > 0.0 {
                    let x = xi_rows[s][col];
                    w_norm_sq += w * x * x;
                    dot += w * x * y_rows[s][r];
                }
            }
            if w_norm_sq > 1.0e-12 {
                weighted_r2_sum += (dot * dot) / w_norm_sq;
            }
        }
        // Keep linear/switch bases with direct target correlation (`weighted_r2_sum > 1e-6`).
        if weighted_r2_sum > 1.0e-6 {
            active_cols.push(col);
        }
    }
    if active_cols.is_empty() {
        for &(score, col) in col_scores[..xi_dim].iter() {
            if score > 1.0e-12 {
                active_cols.push(col);
            }
        }
    }
    // Group mutually adjacent basis columns (such as options of the same switch) inside blocks
    // before spreading distinct controls across blocks to keep block norms tight.
    active_cols.sort_unstable();
    let num_cols = active_cols.len().max(1);
    let blocks = (d / 4).max(1);
    let mut blk_counts = vec![0_usize; blocks];
    let mut col_to_row = vec![0_usize; num_cols];
    if num_cols <= d {
        for (idx, &col) in active_cols.iter().enumerate() {
            // Keep adjacent `col ^ 1` (same switch/control) in the same block when <= 2 lanes used.
            let prev_blk = if idx > 0 && (active_cols[idx - 1] / 2) == (col / 2) {
                Some(col_to_row[idx - 1] / 4)
            } else {
                None
            };
            let chosen_blk = match prev_blk {
                Some(pb) if blk_counts[pb] < 3 => pb,
                _ => (0..blocks).min_by_key(|&b| blk_counts[b]).unwrap_or(0),
            };
            let lane = blk_counts[chosen_blk];
            blk_counts[chosen_blk] += 1;
            let row = (chosen_blk * 4 + lane).min(d - 1);
            col_to_row[idx] = row;
            params.w_in[row][col] = 1.0;
        }
    } else {
        let direct = d.saturating_sub(2).min(num_cols);
        for (idx, &col) in active_cols[..direct].iter().enumerate() {
            let blk = idx % blocks;
            let lane = (idx / blocks).min(3);
            params.w_in[(blk * 4 + lane).min(d - 1)][col] = 1.0;
        }
        let rem_rows = (d - direct).max(1);
        for (idx, &col) in active_cols.iter().enumerate().skip(direct) {
            let target_row = direct + (idx % rem_rows);
            params.w_in[target_row][col] = if (idx / rem_rows) & 1 == 0 {
                0.35
            } else {
                -0.35
            };
        }
    }

    let active_dims: Vec<usize> = (0..d)
        .filter(|&row| params.w_in[row][..xi_dim].iter().any(|&w| w.abs() > 1.0e-9))
        .collect();
    let num_pairs = (h / 2).max(1);
    let n_off = off_indices.len().max(1) as f64;
    let mut h0_off = vec![vec![0.0_f64; d]; off_indices.len()];
    for (pos, &s) in off_indices.iter().enumerate() {
        for &row in &active_dims {
            h0_off[pos][row] = (0..xi_dim)
                .map(|c| params.w_in[row][c] * xi_rows[s][c])
                .sum();
        }
    }

    let mut candidate_pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (a_idx, &i) in active_dims.iter().enumerate() {
        let is_binary_indicator = off_indices.iter().enumerate().all(|(pos, _)| {
            let v = h0_off[pos][i];
            v.abs() <= 1.0e-9 || (v - 1.0).abs() <= 1.0e-9
        });
        for &j in &active_dims[a_idx..] {
            if i == j && is_binary_indicator {
                continue;
            }
            let mut prod_energy = 0.0_f64;
            for row in &h0_off {
                let p = row[i] * row[j];
                prod_energy += p * p;
            }
            if prod_energy > 1.0e-12 {
                let mut weighted_cross = 0.0_f64;
                for &r in active_rows {
                    let mut w_prod = 0.0_f64;
                    let mut dot = 0.0_f64;
                    for (pos, &s) in off_indices.iter().enumerate() {
                        let w = w_rows[s][r];
                        if w > 0.0 {
                            let p = h0_off[pos][i] * h0_off[pos][j];
                            w_prod += w * p * p;
                            dot += w * p * y_rows[s][r];
                        }
                    }
                    if w_prod > 1.0e-18 {
                        weighted_cross += (dot * dot) / (w_prod + 1.0e-9);
                    }
                }
                let score = weighted_cross + 1.0e-6 * prod_energy / n_off;
                candidate_pairs.push((score, i, j));
            }
        }
    }
    candidate_pairs.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    if candidate_pairs.is_empty() {
        candidate_pairs.push((0.0, 0, 0));
    }

    let empty_rows: Vec<usize> = (0..d)
        .filter(|&row| {
            params.w_in[row][..xi_dim]
                .iter()
                .all(|&w| w.abs() <= 1.0e-9)
        })
        .collect();
    let pairs_used = num_pairs.min(empty_rows.len());
    for k in 0..pairs_used {
        let (_, i, j) = candidate_pairs[k % candidate_pairs.len()];
        let r_pos = 2 * k;
        let r_neg = r_pos + 1;
        params.w_g[r_pos][i] = 1.0;
        params.w_v[r_pos][j] = 1.0;
        params.w_g[r_neg][i] = -1.0;
        params.w_v[r_neg][j] = -1.0;
        let out_row = empty_rows[k];
        params.w_o[out_row][r_pos] = 0.5;
        params.w_o[out_row][r_neg] = 0.5;
    }
}

pub(super) fn seed_whitened_entmax_prototypes(
    params: &mut GraParams,
    dataset: &GraTierDataset<'_>,
) {
    let xi_dim = dataset.xi_dim;
    let xi_rows = dataset.xi_rows;
    let y_rows = dataset.y_rows;
    let active_rows = dataset.active_rows;
    let off_indices = dataset.off_indices;
    let (d, _, m, _) = params.profile.dims();
    let num_seeds = m.saturating_sub(1).min(off_indices.len());
    if num_seeds == 0 {
        return;
    }
    let n = off_indices.len() as f64;
    let mut mean = vec![0.0_f64; active_rows.len()];
    let mut inv_std = vec![1.0_f64; active_rows.len()];
    for (pos, &r) in active_rows.iter().enumerate() {
        let m_r: f64 = off_indices.iter().map(|&s| y_rows[s][r]).sum::<f64>() / n;
        let var_r: f64 = off_indices
            .iter()
            .map(|&s| (y_rows[s][r] - m_r).powi(2))
            .sum::<f64>()
            / n;
        mean[pos] = m_r;
        inv_std[pos] = 1.0 / (var_r + MIN_WHITENED_VAR_F64).sqrt();
    }

    let whitened_sq_dist = |a: usize, b: usize| -> f64 {
        let d_y: f64 = active_rows
            .iter()
            .enumerate()
            .map(|(pos, &r)| ((y_rows[a][r] - y_rows[b][r]) * inv_std[pos]).powi(2))
            .sum();
        let d_x: f64 = (0..xi_dim)
            .map(|j| (xi_rows[a][j] - xi_rows[b][j]).powi(2))
            .sum();
        d_y / (active_rows.len().max(1) as f64) + 0.5 * d_x / (xi_dim.max(1) as f64)
    };

    let mut chosen = Vec::with_capacity(num_seeds);
    let first = *off_indices
        .iter()
        .max_by(|&&a, &&b| {
            let score = |idx: usize| -> f64 {
                active_rows
                    .iter()
                    .enumerate()
                    .map(|(pos, &r)| ((y_rows[idx][r] - mean[pos]) * inv_std[pos]).powi(2))
                    .sum()
            };
            score(a).total_cmp(&score(b)).then_with(|| a.cmp(&b))
        })
        .unwrap_or(&off_indices[0]);
    chosen.push(first);

    while chosen.len() < num_seeds {
        let mut best_cand = off_indices[0];
        let mut best_dist = -1.0_f64;
        for &cand in off_indices {
            if chosen.contains(&cand) {
                continue;
            }
            let min_d = chosen
                .iter()
                .map(|&c| whitened_sq_dist(cand, c))
                .fold(f64::INFINITY, f64::min);
            if min_d > best_dist {
                best_dist = min_d;
                best_cand = cand;
            }
        }
        if best_dist <= 0.0 {
            break;
        }
        chosen.push(best_cand);
    }

    for (slot, &s_idx) in chosen.iter().enumerate() {
        let k = slot + 1;
        let (_, cache) =
            eval_gra_forward(params, &xi_rows[s_idx][..xi_dim], [0.0; 4], [0.0; 4], 0.0);
        let h1_norm_sq: f64 = cache.h1[..d].iter().map(|v| v * v).sum();
        let scale = 4.5 / (h1_norm_sq + 0.35);
        for col in 0..d {
            params.w_num[k][col] = cache.h1[col] * scale;
        }
    }
}

pub(super) fn seed_subspace_pade_num(params: &mut GraParams, dataset: &GraTierDataset<'_>) {
    let xi_dim = dataset.xi_dim;
    let xi_rows = dataset.xi_rows;
    let y_rows = dataset.y_rows;
    let w_rows = dataset.w_rows;
    let active_rows = dataset.active_rows;
    let off_indices = dataset.off_indices;
    let (d, _, m, _) = params.profile.dims();
    if d == 0 || m <= 1 || active_rows.is_empty() || xi_rows.is_empty() || off_indices.is_empty() {
        return;
    }
    let mut h1_rows = vec![vec![0.0_f64; d]; xi_rows.len()];
    for &s in off_indices {
        let (_, cache) = eval_gra_forward(params, &xi_rows[s][..xi_dim], [0.0; 4], [0.0; 4], 0.0);
        h1_rows[s].copy_from_slice(&cache.h1[..d]);
    }

    let build_hth = |row_w: Option<usize>| -> Vec<Vec<f64>> {
        let mut hth = vec![vec![0.0_f64; d]; d];
        for &s in off_indices {
            let w = row_w.map_or(1.0, |r| w_rows[s][r]);
            if w <= 0.0 {
                continue;
            }
            let row = &h1_rows[s];
            for i in 0..d {
                let hi = w * row[i];
                if hi == 0.0 {
                    continue;
                }
                for j in i..d {
                    hth[i][j] += hi * row[j];
                }
            }
        }
        for i in 0..d {
            for j in 0..i {
                hth[i][j] = hth[j][i];
            }
            hth[i][i] += 1.0e-6;
        }
        hth
    };
    let hth_base = build_hth(None);
    let n_off = off_indices.len().max(1) as f64;

    let mut gram = vec![vec![0.0_f64; d]; d];
    for &r in active_rows {
        let row_w_sum: f64 = off_indices.iter().map(|&s| w_rows[s][r]).sum();
        if row_w_sum <= 1.0e-18 {
            continue;
        }
        let w_mean_r = row_w_sum / n_off;
        let is_uniform = off_indices
            .iter()
            .all(|&s| ((w_rows[s][r] / w_mean_r) - 1.0).abs() <= 1.0e-12);
        let per_row_hth = if is_uniform {
            None
        } else {
            Some(build_hth(Some(r)))
        };
        let hth_ref = per_row_hth.as_ref().unwrap_or(&hth_base);

        let mut rhs = vec![0.0_f64; d];
        for &s in off_indices {
            let scale = if is_uniform { 1.0 } else { w_rows[s][r] };
            let yr = scale * y_rows[s][r];
            if yr != 0.0 {
                let h_row = &h1_rows[s];
                for i in 0..d {
                    rhs[i] += h_row[i] * yr;
                }
            }
        }
        if let Some(w_col) = solve_dense_linear(hth_ref, &rhs) {
            let norm = w_col.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1.0e-12 {
                for i in 0..d {
                    for j in i..d {
                        gram[i][j] += w_mean_r * (w_col[i] / norm) * (w_col[j] / norm);
                    }
                }
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            gram[i][j] = gram[j][i];
        }
    }

    let active_dims: Vec<usize> = (0..d).filter(|&c| gram[c][c] > 1.0e-6).collect();
    // Keep `w_num[0] == 0.0` so `scores[0] = 2 * anchor_margin` stays stationary. When active
    // coordinates fit in `1..m` (e.g., `Ultra` `m = 16` with `xi_dim <= 15`), allocate one pure
    // coordinate per numerator row so disjoint controls never mix across 4-D blocks; otherwise
    // fall back to target-subspace eigenvectors so multi-control bilinear surfaces stay spanned.
    for k in 0..m {
        params.w_num[k] = [0.0; super::super::model::GRA_MAX_D];
    }
    let avail = m - 1;
    if !active_dims.is_empty() && active_dims.len() <= avail {
        for (idx, &col) in active_dims.iter().enumerate() {
            params.w_num[1 + idx][col] = 1.25;
        }
        return;
    }

    if matches!(params.profile, super::super::model::GraTierProfile::Ultra) || xi_dim <= d {
        let num_blocks = d.div_ceil(4);
        let mut block_vecs: Vec<(f64, usize, [f64; 4])> = Vec::new();
        for b in 0..num_blocks {
            let base = b * 4;
            let len = (d - base).min(4);
            let mut blk = [[0.0_f64; 4]; 4];
            for i in 0..len {
                for j in 0..len {
                    blk[i][j] = gram[base + i][base + j];
                }
            }
            let mut prev_blk: Vec<[f64; 4]> = Vec::with_capacity(len);
            for _ in 0..len {
                let mut best_diag = -1.0_f64;
                let mut seed_lane = 0usize;
                for (lane, row) in blk.iter().enumerate().take(len) {
                    if row[lane] > best_diag {
                        best_diag = row[lane];
                        seed_lane = lane;
                    }
                }
                if best_diag <= 1.0e-12 {
                    break;
                }
                let mut v = [0.0_f64; 4];
                v[seed_lane] = 1.0;
                for _ in 0..24 {
                    let mut next = [0.0_f64; 4];
                    for i in 0..len {
                        next[i] = (0..len).map(|j| blk[i][j] * v[j]).sum();
                    }
                    for prev in &prev_blk {
                        let proj: f64 = (0..len).map(|i| next[i] * prev[i]).sum();
                        for i in 0..len {
                            next[i] -= proj * prev[i];
                        }
                    }
                    let norm = next[..len].iter().map(|x| x * x).sum::<f64>().sqrt();
                    if norm <= 1.0e-12 {
                        v = [0.0; 4];
                        break;
                    }
                    for x in &mut next[..len] {
                        *x /= norm;
                    }
                    v = next;
                }
                if v[..len].iter().map(|x| x * x).sum::<f64>() <= 0.5 {
                    continue;
                }
                let eig: f64 = (0..len)
                    .map(|i| v[i] * (0..len).map(|j| blk[i][j] * v[j]).sum::<f64>())
                    .sum();
                if eig > 1.0e-12 {
                    for i in 0..len {
                        for j in 0..len {
                            blk[i][j] -= eig * v[i] * v[j];
                        }
                    }
                    prev_blk.push(v);
                    block_vecs.push((eig, base, v));
                }
            }
        }
        block_vecs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (idx, (_, base, v)) in block_vecs.into_iter().take(avail).enumerate() {
            let len = (d - base).min(4);
            for lane in 0..len {
                params.w_num[1 + idx][base + lane] = 1.25 * v[lane];
            }
        }
        return;
    }

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut deflated = gram;
    for k in 0..m {
        let mut v = vec![0.0_f64; d];
        let mut seed_col = k % d;
        let mut best_diag = -1.0_f64;
        for (idx, row) in deflated.iter().enumerate() {
            if row[idx] > best_diag {
                best_diag = row[idx];
                seed_col = idx;
            }
        }
        if best_diag <= 1.0e-12 {
            break;
        }
        v[seed_col] = 1.0;
        for _ in 0..24 {
            let mut next = vec![0.0_f64; d];
            for (i, row) in deflated.iter().enumerate() {
                next[i] = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            }
            for prev in &basis {
                let proj: f64 = next.iter().zip(prev).map(|(a, b)| a * b).sum();
                for (val, &p) in next.iter_mut().zip(prev) {
                    *val -= proj * p;
                }
            }
            let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm <= 1.0e-12 {
                v.fill(0.0);
                break;
            }
            for x in &mut next {
                *x /= norm;
            }
            v = next;
        }
        if v.iter().map(|x| x * x).sum::<f64>() <= 0.5 {
            continue;
        }
        let eig: f64 = deflated
            .iter()
            .zip(&v)
            .map(|(row, &vi)| vi * row.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>())
            .sum();
        if eig > 1.0e-12 {
            for i in 0..d {
                for j in 0..d {
                    deflated[i][j] -= eig * v[i] * v[j];
                }
            }
        }
        basis.push(v);
    }

    let ey_slots = avail.min(basis.len());
    for (idx, vec_dir) in basis.into_iter().take(ey_slots).enumerate() {
        let k = 1 + idx;
        for col in 0..d {
            params.w_num[k][col] = 1.25 * vec_dir[col];
        }
    }
}

pub(super) fn calibrate_trust_radius_for_samples(
    params: &mut GraParams,
    xi_dim: usize,
    xi_rows: &[[f64; GRA_MAX_XI]],
    max_radius: f64,
) {
    let (d, h, _, _) = params.profile.dims();
    let mut observed_max_blk_norm = 0.0_f64;
    let mut lane_max_abs = vec![0.0_f64; d];
    for xi in xi_rows {
        let (_, cache) = eval_gra_forward(params, &xi[..xi_dim], [0.0; 4], [0.0; 4], 0.0);
        for (lane, dst) in lane_max_abs.iter_mut().enumerate().take(d) {
            *dst = dst.max(cache.h1[lane].abs());
        }
        for b in 0..(d / 4) {
            let base = b * 4;
            let sq = cache.h1[base].powi(2)
                + cache.h1[base + 1].powi(2)
                + cache.h1[base + 2].powi(2)
                + cache.h1[base + 3].powi(2);
            observed_max_blk_norm = observed_max_blk_norm.max(sq.sqrt());
        }
    }
    if xi_dim <= d {
        for b in 0..(d / 4) {
            let base = b * 4;
            let corner_sq: f64 = lane_max_abs[base..base + 4].iter().map(|v| v * v).sum();
            observed_max_blk_norm = observed_max_blk_norm.max(corner_sq.sqrt().min(max_radius));
        }
    }
    if xi_dim > d && !matches!(params.profile, super::super::model::GraTierProfile::Ultra) {
        for b in 0..(d / 4) {
            let base = b * 4;
            let mut blk_sq = 0.0_f64;
            for row in base..(base + 4) {
                let mut max_row = 0.0_f64;
                for xi in xi_rows {
                    let h0_r: f64 = (0..xi_dim).map(|c| params.w_in[row][c] * xi[c]).sum();
                    max_row = max_row.max(h0_r.abs());
                }
                let row_o: f64 = params.w_o[row][..h].iter().map(|v| v.abs()).sum();
                blk_sq += (max_row + row_o).powi(2);
            }
            observed_max_blk_norm = observed_max_blk_norm.max(blk_sq.sqrt().min(max_radius));
        }
    }
    params.trust_radius = (observed_max_blk_norm * 1.05).clamp(0.5, max_radius.max(0.5));
}

#[cfg(test)]
mod tests {
    use super::super::super::model::{GRA_MAX_D, GRA_OUT_DELTA_DIM, GraTierProfile};
    use super::*;

    #[test]
    fn test_seed_high_dim_folding_eigenvectors_and_edge_fallbacks() {
        // 1. `active_cols` empty fallback + `candidate_pairs` empty fallback (all-zero targets).
        let mut p_empty = GraParams::zeros(GraTierProfile::Lite, 4);
        let mut xi_bin = vec![[0.0_f64; GRA_MAX_XI]; 2];
        xi_bin[1][0] = 1.0;
        let y_zero = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; 2];
        let w_zero2 = vec![[1.0_f64; GRA_OUT_DELTA_DIM]; 2];
        let w_zero3 = vec![[1.0_f64; GRA_OUT_DELTA_DIM]; 3];
        let ds_empty = GraTierDataset {
            xi_dim: 4,
            xi_rows: &xi_bin,
            y_rows: &y_zero,
            w_rows: &w_zero2,
            active_rows: &[0],
            off_indices: &[0, 1],
        };
        init_input_and_swiglu_subspace(&mut p_empty, &ds_empty);
        assert!(p_empty.w_in[0][0] > 0.0);

        // `seed_whitened_entmax_prototypes` with `off_indices = []` and identical `off_indices`.
        let ds_no_off = GraTierDataset {
            off_indices: &[],
            ..ds_empty
        };
        seed_whitened_entmax_prototypes(&mut p_empty, &ds_no_off);
        let xi_same = vec![[0.5_f64; GRA_MAX_XI]; 3];
        let y_zero3 = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; 3];
        let ds_same = GraTierDataset {
            xi_dim: 4,
            xi_rows: &xi_same,
            y_rows: &y_zero3,
            w_rows: &w_zero3,
            active_rows: &[0],
            off_indices: &[0, 1, 2],
        };
        seed_whitened_entmax_prototypes(&mut p_empty, &ds_same);
        let ds_no_act = GraTierDataset {
            active_rows: &[],
            ..ds_same
        };
        seed_subspace_pade_num(&mut p_empty, &ds_no_act);

        // 2. High-dim (`xi_dim = 12 > d = 8` on `Lite`) folding, global Eckart-Young eigenvector
        //    seeding (`active_dims.len() > m - 1 = 7`), and `calibrate_trust_radius_for_samples`.
        let xi_dim = 12_usize;
        let n_samples = 20_usize;
        let mut xi_rows = vec![[0.0_f64; GRA_MAX_XI]; n_samples];
        let mut y_rows = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; n_samples];
        let mut active_rows = Vec::new();
        for r in 0..10 {
            active_rows.push(r);
        }
        for s in 0..n_samples {
            for c in 0..xi_dim {
                let v = (((s * 7 + c * 3) % 11) as f64 - 5.0) * 0.2;
                xi_rows[s][c] = v;
            }
            for &r in &active_rows {
                y_rows[s][r] = 0.25 * xi_rows[s][r] + 0.1 * xi_rows[s][(r + 1) % xi_dim];
            }
        }
        let off_indices: Vec<usize> = (0..n_samples).collect();

        let w_lite = vec![[1.0_f64; GRA_OUT_DELTA_DIM]; n_samples];
        let ds_lite = GraTierDataset {
            xi_dim,
            xi_rows: &xi_rows,
            y_rows: &y_rows,
            w_rows: &w_lite,
            active_rows: &active_rows,
            off_indices: &off_indices,
        };
        let mut p_lite = GraParams::zeros(GraTierProfile::Lite, xi_dim);
        init_input_and_swiglu_subspace(&mut p_lite, &ds_lite);
        seed_whitened_entmax_prototypes(&mut p_lite, &ds_lite);
        seed_subspace_pade_num(&mut p_lite, &ds_lite);
        calibrate_trust_radius_for_samples(&mut p_lite, xi_dim, &xi_rows, 4.0);
        assert!(p_lite.trust_radius >= 0.5 && p_lite.trust_radius <= 4.0);
        assert!(p_lite.w_num[1].iter().any(|&v| v.abs() > 0.0));

        // 3. `Ultra` (`d = 16, m = 16`) with `active_dims.len() = 16 > avail = 15` covers the
        //    block-eigenvector path in `seed_subspace_pade_num`.
        let xi_dim_u = 16_usize;
        let n_u = 24_usize;
        let mut xi_u = vec![[0.0_f64; GRA_MAX_XI]; n_u];
        let mut y_u = vec![[0.0_f64; GRA_OUT_DELTA_DIM]; n_u];
        let active_u: Vec<usize> = (0..16).collect();
        for s in 0..n_u {
            for c in 0..xi_dim_u {
                xi_u[s][c] = (((s * 5 + c * 7) % 13) as f64 - 6.0) * 0.15;
            }
            for &r in &active_u {
                y_u[s][r] = 0.20 * xi_u[s][r] + 0.05 * xi_u[s][(r + 3) % xi_dim_u];
            }
        }
        let off_u: Vec<usize> = (0..n_u).collect();
        let w_u = vec![[1.0_f64; GRA_OUT_DELTA_DIM]; n_u];
        let ds_u = GraTierDataset {
            xi_dim: xi_dim_u,
            xi_rows: &xi_u,
            y_rows: &y_u,
            w_rows: &w_u,
            active_rows: &active_u,
            off_indices: &off_u,
        };
        let mut p_ultra = GraParams::zeros(GraTierProfile::Ultra, xi_dim_u);
        init_input_and_swiglu_subspace(&mut p_ultra, &ds_u);
        seed_subspace_pade_num(&mut p_ultra, &ds_u);
        assert_eq!(p_ultra.w_num[0], [0.0; GRA_MAX_D]);
        assert!(p_ultra.w_num[15].iter().any(|&v| v.abs() > 0.0));
    }
}
