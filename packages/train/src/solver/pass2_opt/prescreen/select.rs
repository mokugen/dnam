//! Topology-diverse Top-K Sobol seed selection for [`super`] (`REQ-1.9`).

use super::seeds::seed_feature_vec;
use crate::gpu::abi::PRESCREEN_SEED_PARAM_STRIDE;

#[inline]
fn seed_fc_band(seed_table: &[f32], s_idx: usize) -> usize {
    let fc_ratio = f64::from(seed_table[s_idx * PRESCREEN_SEED_PARAM_STRIDE]);
    if fc_ratio < 0.008 {
        0
    } else if fc_ratio < 0.05 {
        1
    } else {
        2
    }
}

#[inline]
fn seed_drive_regime(seed_table: &[f32], s_idx: usize) -> usize {
    let drive = f64::from(seed_table[s_idx * PRESCREEN_SEED_PARAM_STRIDE + 14]);
    if drive < 1.0 {
        0
    } else if drive >= 1.5 {
        1
    } else {
        2
    }
}

fn record_seed_pick(
    seed_table: &[f32],
    s_idx: usize,
    chosen_seeds: &mut Vec<usize>,
    covered_fc: &mut [bool; 3],
    covered_low: &mut bool,
    covered_driven: &mut bool,
) {
    covered_fc[seed_fc_band(seed_table, s_idx)] = true;
    match seed_drive_regime(seed_table, s_idx) {
        0 => *covered_low = true,
        1 => *covered_driven = true,
        _ => {}
    }
    chosen_seeds.push(s_idx);
}

/// Guarantees `ranked[0].0`, covers all `4` universal filter topologies (`s_idx % 4 == topo`)
/// when `n_seeds >= 4 && k_keep >= 4`, and stratifies remaining picks across `(topo, fc_band,
/// drive_regime)` (`low < 1.0` vs `driven >= 1.5`).
pub(super) fn select_diverse_top_k_seeds(
    seed_table: &[f32],
    n_seeds: usize,
    ranked: &[(usize, f64)],
    k_keep: usize,
) -> Vec<usize> {
    let mut chosen_seeds = Vec::with_capacity(k_keep);
    let mut covered_fc = [false; 3];
    let mut covered_low = false;
    let mut covered_driven = false;

    record_seed_pick(
        seed_table,
        ranked[0].0,
        &mut chosen_seeds,
        &mut covered_fc,
        &mut covered_low,
        &mut covered_driven,
    );
    if n_seeds >= 4 && k_keep >= 4 {
        for topo in 0..4_usize {
            if chosen_seeds.len() >= k_keep {
                break;
            }
            if chosen_seeds.iter().any(|&sel| sel % 4 == topo) {
                continue;
            }
            let first = ranked
                .iter()
                .find(|&&(s_idx, _)| s_idx % 4 == topo && !chosen_seeds.contains(&s_idx))
                .copied();
            if let Some((first_idx, first_raw)) = first {
                let first_fc = seed_fc_band(seed_table, first_idx);
                let first_reg = seed_drive_regime(seed_table, first_idx);
                let first_redundant = covered_fc[first_fc]
                    && ((first_reg == 0 && covered_low)
                        || (first_reg == 1 && covered_driven)
                        || first_reg == 2);
                let alt = if first_redundant && first_raw.is_finite() {
                    let score_cap = (first_raw * 2.5).max(first_raw + 0.25);
                    ranked
                        .iter()
                        .find(|&&(s_idx, raw)| {
                            s_idx % 4 == topo
                                && !chosen_seeds.contains(&s_idx)
                                && raw.is_finite()
                                && raw <= score_cap
                                && (!covered_fc[seed_fc_band(seed_table, s_idx)]
                                    || (seed_drive_regime(seed_table, s_idx) == 0 && !covered_low)
                                    || (seed_drive_regime(seed_table, s_idx) == 1
                                        && !covered_driven))
                        })
                        .map(|&(s_idx, _)| s_idx)
                } else {
                    None
                };
                record_seed_pick(
                    seed_table,
                    alt.unwrap_or(first_idx),
                    &mut chosen_seeds,
                    &mut covered_fc,
                    &mut covered_low,
                    &mut covered_driven,
                );
            }
        }
    }

    // Explicitly guarantee both low (< 1.0) and driven (>= 1.5) regimes, plus all 3 fc bands,
    // when capacity remains (k_keep >= 5).
    for want_reg in [1_usize, 0] {
        if chosen_seeds.len() >= k_keep {
            break;
        }
        let missing = (want_reg == 0 && !covered_low) || (want_reg == 1 && !covered_driven);
        if missing
            && let Some(&(pick, _)) = ranked
                .iter()
                .find(|&&(s_idx, _)| {
                    !chosen_seeds.contains(&s_idx)
                        && seed_drive_regime(seed_table, s_idx) == want_reg
                        && !covered_fc[seed_fc_band(seed_table, s_idx)]
                })
                .or_else(|| {
                    ranked.iter().find(|&&(s_idx, _)| {
                        !chosen_seeds.contains(&s_idx)
                            && seed_drive_regime(seed_table, s_idx) == want_reg
                    })
                })
        {
            record_seed_pick(
                seed_table,
                pick,
                &mut chosen_seeds,
                &mut covered_fc,
                &mut covered_low,
                &mut covered_driven,
            );
        }
    }
    for want_fc in 0..3_usize {
        if chosen_seeds.len() >= k_keep {
            break;
        }
        if !covered_fc[want_fc]
            && let Some(&(pick, _)) = ranked.iter().find(|&&(s_idx, _)| {
                !chosen_seeds.contains(&s_idx) && seed_fc_band(seed_table, s_idx) == want_fc
            })
        {
            record_seed_pick(
                seed_table,
                pick,
                &mut chosen_seeds,
                &mut covered_fc,
                &mut covered_low,
                &mut covered_driven,
            );
        }
    }

    let pool_cap = (k_keep * 8).clamp(32.min(n_seeds), n_seeds);
    let best_raw = ranked[0].1.max(1.0e-6);
    while chosen_seeds.len() < k_keep {
        let mut best_pick = None;
        let mut best_obj = f64::INFINITY;
        for &(s_idx, raw_score) in ranked.iter().take(pool_cap) {
            if chosen_seeds.contains(&s_idx) {
                continue;
            }
            let f_cand = seed_feature_vec(seed_table, s_idx);
            let min_dist = chosen_seeds
                .iter()
                .map(|&sel| {
                    let f_sel = seed_feature_vec(seed_table, sel);
                    f_cand
                        .iter()
                        .zip(&f_sel)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let rel_raw = if raw_score.is_finite() {
                raw_score / best_raw
            } else {
                1.0e6
            };
            let fc_b = seed_fc_band(seed_table, s_idx);
            let reg = seed_drive_regime(seed_table, s_idx);
            let drive_bonus = if (reg == 0 && !covered_low) || (reg == 1 && !covered_driven) {
                0.45
            } else {
                0.0
            };
            let fc_bonus = if !covered_fc[fc_b] { 0.30 } else { 0.0 };
            let cell_bonus = if !chosen_seeds.iter().any(|&sel| {
                sel % 4 == s_idx % 4
                    && seed_fc_band(seed_table, sel) == fc_b
                    && seed_drive_regime(seed_table, sel) == reg
            }) {
                0.10
            } else {
                0.0
            };
            let obj = rel_raw - 0.15 * min_dist - drive_bonus - fc_bonus - cell_bonus;
            if obj < best_obj {
                best_obj = obj;
                best_pick = Some(s_idx);
            }
        }
        if let Some(pick) = best_pick {
            record_seed_pick(
                seed_table,
                pick,
                &mut chosen_seeds,
                &mut covered_fc,
                &mut covered_low,
                &mut covered_driven,
            );
        } else {
            break;
        }
    }
    chosen_seeds
}

#[cfg(test)]
mod tests {
    use super::super::generate_generic_sobol_seeds;
    use super::select_diverse_top_k_seeds;

    #[test]
    fn test_select_diverse_top_k_guarantees_all_four_filter_topologies() {
        let n_seeds = 24_usize;
        let seeds = generate_generic_sobol_seeds(n_seeds, 48_000.0);
        // Strongly favor topology 0 (s_idx % 4 == 0) in raw scores so without the 4-topology
        // guarantee all top-4 picks would collapse onto topology 0.
        let mut ranked: Vec<(usize, f64)> = (0..n_seeds)
            .map(|idx| {
                let sc = match idx % 4 {
                    0 => 0.10 + 0.01 * ((idx / 4) as f64),
                    1 => 2.50 + 0.01 * ((idx / 4) as f64),
                    2 => 3.50 + 0.01 * ((idx / 4) as f64),
                    _ => 4.50 + 0.01 * ((idx / 4) as f64),
                };
                (idx, sc)
            })
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let chosen = select_diverse_top_k_seeds(&seeds, n_seeds, &ranked, 5);
        assert_eq!(chosen.len(), 5);
        assert_eq!(chosen[0], 0);
        for topo in 0..4_usize {
            assert!(
                chosen.iter().any(|&s| s % 4 == topo),
                "expected filter topology {topo} in chosen={chosen:?}"
            );
        }

        // Stratification across (topo, fc_band, drive_regime): when low-drive seeds score slightly
        // lower than driven seeds, k_keep = 8 must still retain both low (< 1.0) and driven (>= 1.5)
        // regimes as well as distinct fc bands.
        let strat_seeds = generate_generic_sobol_seeds(64, 48_000.0);
        let mut strat_ranked: Vec<(usize, f64)> = (0..64)
            .map(|idx| {
                let d = f64::from(strat_seeds[idx * 16 + 14]);
                let base_sc = if d < 1.0 { 0.25 } else { 0.45 };
                (idx, base_sc + 0.002 * (idx as f64))
            })
            .collect();
        strat_ranked.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let strat_chosen = select_diverse_top_k_seeds(&strat_seeds, 64, &strat_ranked, 8);
        assert_eq!(strat_chosen.len(), 8);
        assert!(
            strat_chosen
                .iter()
                .any(|&s| f64::from(strat_seeds[s * 16 + 14]) < 1.0),
            "expected low-drive seed in strat_chosen={strat_chosen:?}"
        );
        assert!(
            strat_chosen
                .iter()
                .any(|&s| f64::from(strat_seeds[s * 16 + 14]) >= 1.5),
            "expected driven seed in strat_chosen={strat_chosen:?}"
        );
    }
}
