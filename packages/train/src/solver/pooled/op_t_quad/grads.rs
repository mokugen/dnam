//! Gradient accumulators, adjoint input slices, and `ControlBus` Quad-LFO lane binding
//! helpers for `Op-T` `TransportQuad` evaluation (`ref[dsp.op-t.lfo.lane-binding]`).

use super::super::super::model::TransportQuadF64;

/// Exact parameter gradients for one [`TransportQuadF64`] in canonical wire/theta order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpTQuadAdjointGrads {
    /// Gradient wrt base delay lengths in 48 kHz samples (`4` lanes).
    pub d_delay_samples: [f64; 4],
    /// Gradient wrt ramp span widths in 48 kHz samples (`4` lanes).
    pub d_ramp_spans_samples: [f64; 4],
    /// Gradient wrt raw feedback loop gain.
    pub d_g_loop: f64,
    /// Gradient wrt loop DC blocker pole (`48 kHz`).
    pub d_r_dc: f64,
    /// Gradient wrt loop damping pole (`48 kHz`).
    pub d_damp_pole: f64,
    /// Gradient wrt modulation LFO frequency (`Hz`).
    pub d_lfo_rate_hz: f64,
    /// Gradient wrt grain/delay ramp frequency (`Hz`).
    pub d_ramp_rate_hz: f64,
    /// Gradient wrt LFO depth (`4` lanes).
    pub d_lfo_depths: [f64; 4],
    /// Gradient wrt loop injection gains (`4` lanes).
    pub d_input_gains: [f64; 4],
    /// Gradient wrt embedded Schroeder allpass coefficients (`4` lanes).
    pub d_allpass_g: [f64; 4],
    /// Gradient wrt Hadamard/SO(4) feedback rotation angle.
    pub d_fb_psi: f64,
    /// Gradient wrt cubic soft-saturator knee parameter.
    pub d_sigma_knee: f64,
    /// Gradient wrt freeze mix `[0, 0.999]`.
    pub d_freeze_mix: f64,
    /// Gradient wrt dual-tap window depth `[0, 1]`.
    pub d_window_depth: f64,
    /// Gradient wrt read/write paraunitary scattering angle.
    pub d_scat_psi: f64,
    /// Gradient wrt per-lane LFO rate multipliers (`4` lanes).
    pub d_lfo_rate_ratio: [f64; 4],
    /// Gradient wrt wet output tap weights (`4` lanes).
    pub d_wet_tap_l: [f64; 4],
    /// Gradient wrt right wet output tap weights (`4` lanes).
    pub d_wet_tap_r: [f64; 4],
    /// Gradient wrt per-lane wet tap multipliers `m_tap` (`[0, 1]`, `4` lanes).
    pub d_m_tap: [f64; 4],
    /// Gradient wrt lower-triangular inter-quad series coupling `m_series[0..6]` (`[-2, 2]`).
    pub d_m_series: [f64; 6],
    /// Gradient wrt convex Hadamard/pair-rotation feedback mix `m_fb_alpha` (`[0, 1]`).
    pub d_m_fb_alpha: f64,
    /// Gradient wrt convex feedback pair-rotation angle `m_fb_beta` (`[-PI, PI]`).
    pub d_m_fb_beta: f64,
    /// Gradient wrt wet quadrature AM depth `am_depth` (`[-1, 1]`).
    pub d_am_depth: f64,
    /// Gradient wrt even-harmonic shimmer injection `eta_even` (`[-0.5, 0.5]`).
    pub d_eta_even: f64,
    /// Gradient wrt sum-bus feedback coupling `alpha_sum_fb` (`[-0.5, 0.5]`).
    pub d_alpha_sum_fb: f64,
    /// Gradient wrt freeze unitary crossmix `freeze_ortho_mix` (`[0, 1]`).
    pub d_freeze_ortho_mix: f64,
    /// Gradient wrt bound `ControlBus` LFO base frequencies (`4` LFOs, Hz).
    pub d_cb_lfo_hz: [f64; 4],
    /// Gradient wrt bound `ControlBus` LFO Chebyshev-2 skews (`4` LFOs, `[-1, 1]`).
    pub d_cb_lfo_skew: [f64; 4],
}

impl OpTQuadAdjointGrads {
    /// Element-wise canonical accumulation of `rhs` into `self`.
    pub fn accumulate(&mut self, rhs: &Self) {
        for k in 0..4 {
            self.d_delay_samples[k] += rhs.d_delay_samples[k];
            self.d_ramp_spans_samples[k] += rhs.d_ramp_spans_samples[k];
            self.d_lfo_depths[k] += rhs.d_lfo_depths[k];
            self.d_input_gains[k] += rhs.d_input_gains[k];
            self.d_allpass_g[k] += rhs.d_allpass_g[k];
            self.d_lfo_rate_ratio[k] += rhs.d_lfo_rate_ratio[k];
            self.d_wet_tap_l[k] += rhs.d_wet_tap_l[k];
            self.d_wet_tap_r[k] += rhs.d_wet_tap_r[k];
            self.d_m_tap[k] += rhs.d_m_tap[k];
            self.d_cb_lfo_hz[k] += rhs.d_cb_lfo_hz[k];
            self.d_cb_lfo_skew[k] += rhs.d_cb_lfo_skew[k];
        }
        for i in 0..6 {
            self.d_m_series[i] += rhs.d_m_series[i];
        }
        self.d_g_loop += rhs.d_g_loop;
        self.d_r_dc += rhs.d_r_dc;
        self.d_damp_pole += rhs.d_damp_pole;
        self.d_lfo_rate_hz += rhs.d_lfo_rate_hz;
        self.d_ramp_rate_hz += rhs.d_ramp_rate_hz;
        self.d_fb_psi += rhs.d_fb_psi;
        self.d_sigma_knee += rhs.d_sigma_knee;
        self.d_freeze_mix += rhs.d_freeze_mix;
        self.d_window_depth += rhs.d_window_depth;
        self.d_scat_psi += rhs.d_scat_psi;
        self.d_m_fb_alpha += rhs.d_m_fb_alpha;
        self.d_m_fb_beta += rhs.d_m_fb_beta;
        self.d_am_depth += rhs.d_am_depth;
        self.d_eta_even += rhs.d_eta_even;
        self.d_alpha_sum_fb += rhs.d_alpha_sum_fb;
        self.d_freeze_ortho_mix += rhs.d_freeze_ortho_mix;
    }
}

/// Maps `(dst_quad_idx, src_quad_idx)` with `src_quad_idx < dst_quad_idx < 4` to its
/// canonical `m_series[0..6]` storage slot (`q=1 -> [0]`, `q=2 -> [1,2]`, `q=3 -> [3,4,5]`).
#[inline]
#[must_use]
pub(crate) const fn m_series_slot(dst_quad: usize, src_quad: usize) -> Option<usize> {
    if src_quad >= dst_quad || dst_quad >= 4 {
        return None;
    }
    Some(match dst_quad {
        1 => 0,
        2 => 1 + src_quad,
        3 => 3 + src_quad,
        _ => return None,
    })
}

/// Optional `ControlBus` Quad-LFO metadata supplied to `Op-T` evaluation for bound lanes
/// (`lfo_lane_src[k] in 1..=4`, `ref[dsp.op-t.lfo.lane-binding]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpTCbLfoContext {
    /// Base `ControlBus` LFO frequencies (`Hz` in `[0.0, 16.0]`) for LFOs `0..4`.
    pub lfo_base_hz: [f64; 4],
    /// Chebyshev-2 LFO skew parameters (`[-1.0, 1.0]`) for LFOs `0..4`.
    pub lfo_skew: [f64; 4],
    /// `3 kHz` control stride in host frames when `ControlBus` ticks at `t = 0` (`0` if inactive).
    pub ctrl_stride_frames: usize,
}

/// Frequency-matching tolerance (`0.08 Hz`) for automatic `ControlBus` LFO lane binding (`ADR-0028 §4.2`).
pub const OP_T_CB_LFO_MATCH_TOL_HZ: f64 = 0.08;

/// Descriptor for one `ControlBus` LFO candidate evaluated by [`match_op_t_lfo_lanes_to_control_bus`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CbLfoBindingCandidate {
    /// Oscillator base rate in `Hz` (`[0.0, 16.0]`).
    pub freq_hz: f64,
    /// True when this `ControlBus` LFO also modulates SVF/AM/`g_edge` or undergoes Stage-C inertia.
    pub eligible_for_op_t_binding: bool,
}

/// Matches active `Op-T` lane frequencies `f_lane[0..4]` to the closest eligible `ControlBus`
/// LFO `j in 0..4` within [`OP_T_CB_LFO_MATCH_TOL_HZ`] (`0.08 Hz`), packing `(j + 1)` into
/// `tq.lfo_lane_src_packed` and locking `tq.lfo_rate_ratio[k] = 1.0` for bound lanes.
pub fn match_op_t_lfo_lanes_to_control_bus(
    tq: &mut TransportQuadF64,
    candidates: &[CbLfoBindingCandidate; 4],
) -> u16 {
    let cb_hz = candidates.map(|c| {
        if c.freq_hz.is_finite() {
            c.freq_hz.clamp(0.0, 16.0)
        } else {
            0.0
        }
    });
    let mut packed = 0_u16;
    for k in 0..4 {
        if tq.lfo_depths[k].abs() <= 1.0e-12 {
            continue;
        }
        let f_lane = tq.effective_lane_lfo_hz(k, &cb_hz);
        if f_lane <= 0.0 {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for (j, cand) in candidates.iter().enumerate() {
            if !cand.eligible_for_op_t_binding || cb_hz[j] <= 0.0 {
                continue;
            }
            let diff = (f_lane - cb_hz[j]).abs();
            if diff <= OP_T_CB_LFO_MATCH_TOL_HZ
                && best.is_none_or(|(_, best_diff)| diff < best_diff - 1.0e-12)
            {
                best = Some((j, diff));
            }
        }
        if let Some((j, _)) = best {
            packed |= ((j as u16) + 1) << (k * 4);
            tq.lfo_rate_ratio[k] = 1.0;
        }
    }
    tq.lfo_lane_src_packed = TransportQuadF64::sanitize_lfo_lane_src_packed(packed);
    tq.lfo_lane_src_packed
}

/// Optional reverse-time adjoint inputs and gradient destinations for `Op-T`.
#[derive(Debug)]
pub struct OpTQuadAdjointSlices<'a> {
    /// Reverse sensitivity wrt left wet output `[0..n]`.
    pub d_out_l: &'a [f64],
    /// Reverse sensitivity wrt right wet output `[0..n]`.
    pub d_out_r: &'a [f64],
    /// Optional accumulator for reverse sensitivity wrt left input `[0..n]`.
    pub grad_x_l: Option<&'a mut [f64]>,
    /// Optional accumulator for reverse sensitivity wrt right input `[0..n]`.
    pub grad_x_r: Option<&'a mut [f64]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_op_t_grads_accumulate_m_series_slot_and_cb_lfo_matching() {
        let mut a = OpTQuadAdjointGrads {
            d_delay_samples: [1.0, 2.0, 3.0, 4.0],
            d_m_series: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            d_g_loop: 0.5,
            d_freeze_ortho_mix: -0.25,
            ..OpTQuadAdjointGrads::default()
        };
        let b = OpTQuadAdjointGrads {
            d_delay_samples: [0.5, 0.5, 0.5, 0.5],
            d_m_series: [1.0; 6],
            d_g_loop: 0.25,
            d_freeze_ortho_mix: 0.75,
            d_cb_lfo_hz: [0.1, 0.2, 0.3, 0.4],
            d_cb_lfo_skew: [-0.1, -0.2, -0.3, -0.4],
            ..OpTQuadAdjointGrads::default()
        };
        a.accumulate(&b);
        assert_eq!(a.d_delay_samples, [1.5, 2.5, 3.5, 4.5]);
        assert_eq!(a.d_g_loop, 0.75);
        assert_eq!(a.d_freeze_ortho_mix, 0.5);
        assert_eq!(a.d_cb_lfo_hz, [0.1, 0.2, 0.3, 0.4]);

        assert_eq!(m_series_slot(0, 0), None);
        assert_eq!(m_series_slot(1, 0), Some(0));
        assert_eq!(m_series_slot(2, 0), Some(1));
        assert_eq!(m_series_slot(2, 1), Some(2));
        assert_eq!(m_series_slot(3, 0), Some(3));
        assert_eq!(m_series_slot(3, 2), Some(5));
        assert_eq!(m_series_slot(4, 0), None);
        assert_eq!(m_series_slot(2, 2), None);

        let mut tq = TransportQuadF64 {
            lfo_rate_hz: 2.0,
            lfo_depths: [0.5, 0.0, 0.3, 0.4],
            lfo_rate_ratio: [1.0, 1.0, 2.5, 0.5],
            ..TransportQuadF64::default()
        };
        let cands = [
            CbLfoBindingCandidate {
                freq_hz: 2.02,
                eligible_for_op_t_binding: true,
            },
            CbLfoBindingCandidate {
                freq_hz: 5.01,
                eligible_for_op_t_binding: true,
            },
            CbLfoBindingCandidate {
                freq_hz: 1.0,
                eligible_for_op_t_binding: false,
            },
            CbLfoBindingCandidate {
                freq_hz: f64::NAN,
                eligible_for_op_t_binding: true,
            },
        ];
        let packed = match_op_t_lfo_lanes_to_control_bus(&mut tq, &cands);
        assert_eq!(packed & 0xF, 1); // lane 0 -> CB LFO 0 (code 1)
        assert_eq!((packed >> 4) & 0xF, 0); // lane 1 has zero depth
        assert_eq!((packed >> 8) & 0xF, 2); // lane 2 (5.0 Hz) -> CB LFO 1 (code 2)
        assert_eq!((packed >> 12) & 0xF, 0); // lane 3 (1.0 Hz) ineligible
        assert_eq!(tq.lfo_rate_ratio[2], 1.0);
    }
}
