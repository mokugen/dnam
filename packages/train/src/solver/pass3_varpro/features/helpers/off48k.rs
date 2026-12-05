//! Off-`48 kHz` (`CaseB` / `HighSrKaiser` / `CatmullRomFallback`) FIR feature column synthesis
//! for [`super::OpTSeriesPlan`] across nested tiers (`ref[train.pipeline.nested-varpro-schur]`).

use super::{FirTierBases, OpTSeriesPlan, TierColTarget};
use crate::solver::pass2_opt::op_t_quad::forward::{OpTOutTarget, eval_op_t_quad_forward_into};

impl OpTSeriesPlan {
    pub(super) fn fill_off48k_fir_taps_into_tiers(
        &mut self,
        pre_conv_chan: &[f64],
        pre_quad: &[Option<Vec<f64>>; 4],
        fir_range: core::ops::Range<usize>,
        start_col: usize,
        dst_tiers: &mut TierColTarget<'_, '_>,
        fir_bases: &FirTierBases<'_>,
    ) -> usize {
        let n = self.n;
        let m = n - dst_tiers.w;
        if !self.any_active {
            let unit_dry = (self.dry - 1.0).abs() <= 1.0e-12;
            let mut col = start_col;
            for k in fir_range {
                let ultra_col = fir_bases.ultra.convolve_column(k, pre_conv_chan);
                for ti in 0..4 {
                    if let Some(ref mut mat) = dst_tiers.tier_mats[ti]
                        && col < dst_tiers.tier_dims[ti]
                    {
                        let tb_opt = if ti < 3 {
                            fir_bases.prefixes[ti]
                                .as_ref()
                                .filter(|tb| k + 16 >= tb.prep_len())
                        } else {
                            None
                        };
                        let col_ref = tb_opt.map(|tb| tb.convolve_column(k, pre_conv_chan));
                        let src = col_ref.as_deref().unwrap_or(&ultra_col);
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            let v = src[dst_tiers.w + t];
                            dst[t] = (if unit_dry { v } else { self.dry * v }) as f32;
                        }
                    }
                }
                col += 1;
            }
            return col;
        }

        if self.all_shift_invariant {
            let mut tier_sum: [Option<Vec<f64>>; 4] = [None, None, None, None];
            let mut acc_pre = vec![0.0_f64; n];
            for q in 0..4 {
                if let Some(ref pq) = pre_quad[q] {
                    for t in 0..n {
                        acc_pre[t] += pq[t];
                    }
                }
                if dst_tiers.tier_mats[q].is_some() {
                    let v: Vec<f64> = (0..n)
                        .map(|t| self.dry * pre_conv_chan[t] + acc_pre[t])
                        .collect();
                    tier_sum[q] = Some(v);
                }
            }
            let mut col = start_col;
            for k in fir_range {
                for ti in 0..4 {
                    if let (Some(mat), Some(pre_filt)) = (
                        dst_tiers.tier_mats[ti].as_deref_mut(),
                        tier_sum[ti].as_deref(),
                    ) && col < dst_tiers.tier_dims[ti]
                    {
                        let basis = if ti < 3 {
                            fir_bases.prefixes[ti].as_ref().unwrap_or(fir_bases.ultra)
                        } else {
                            fir_bases.ultra
                        };
                        let conv = basis.convolve_column(k, pre_filt);
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            dst[t] = conv[dst_tiers.w + t] as f32;
                        }
                    }
                }
                col += 1;
            }
            return col;
        }

        let mut col = start_col;
        for k in fir_range {
            let tap_buf = fir_bases.ultra.convolve_column(k, pre_conv_chan);
            if !tap_buf.iter().all(|&v| v == 0.0) {
                self.acc.fill(0.0);
                let inputs = if dst_tiers.is_right {
                    (None, Some(&tap_buf[..n]))
                } else {
                    (Some(&tap_buf[..n]), None)
                };
                for q in 0..4 {
                    if let Some(ref pq) = pre_quad[q] {
                        let conv_q = fir_bases.ultra.convolve_column(k, pq);
                        for t in 0..n {
                            self.acc[t] += conv_q[t];
                        }
                    } else if let Some(ref p) = self.quads[q] {
                        eval_op_t_quad_forward_into(
                            p,
                            inputs,
                            n,
                            self.scheds[q].as_ref(),
                            &mut self.ws,
                            OpTOutTarget::SingleChannel {
                                out: &mut self.acc,
                                is_right: dst_tiers.is_right,
                                add: true,
                            },
                        );
                    }
                    if let Some(ref mut mat) = dst_tiers.tier_mats[q]
                        && col < dst_tiers.tier_dims[q]
                    {
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            dst[t] = (self.dry * tap_buf[dst_tiers.w + t]
                                + self.acc[dst_tiers.w + t])
                                as f32;
                        }
                    }
                }
            }
            for q in 0..3 {
                if let Some(tb) = fir_bases.prefixes[q].as_ref()
                    && k + 16 >= tb.prep_len()
                    && dst_tiers.tier_mats[q].is_some()
                    && col < dst_tiers.tier_dims[q]
                {
                    let tb_buf = tb.convolve_column(k, pre_conv_chan);
                    self.acc.fill(0.0);
                    let tb_in = if dst_tiers.is_right {
                        (None, Some(&tb_buf[..n]))
                    } else {
                        (Some(&tb_buf[..n]), None)
                    };
                    for sub_q in 0..=q {
                        if let Some(ref pq) = pre_quad[sub_q] {
                            let conv_q = tb.convolve_column(k, pq);
                            for t in 0..n {
                                self.acc[t] += conv_q[t];
                            }
                        } else if let Some(ref p) = self.quads[sub_q] {
                            eval_op_t_quad_forward_into(
                                p,
                                tb_in,
                                n,
                                self.scheds[sub_q].as_ref(),
                                &mut self.ws,
                                OpTOutTarget::SingleChannel {
                                    out: &mut self.acc,
                                    is_right: dst_tiers.is_right,
                                    add: true,
                                },
                            );
                        }
                    }
                    if let Some(ref mut mat) = dst_tiers.tier_mats[q] {
                        let dst = &mut mat[col * m..(col + 1) * m];
                        for t in 0..m {
                            dst[t] = (self.dry * tb_buf[dst_tiers.w + t]
                                + self.acc[dst_tiers.w + t])
                                as f32;
                        }
                    }
                }
            }
            col += 1;
        }
        col
    }
}
