//! Double-precision (`f64`) training model containers and shared stereo audio pair views.

use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;

use crate::control::stability::MIN_DELAY_CROSSBAR_SAMP;

/// Maximum number of `Op-T` transport quads in `Tier::Ultra` (`4`).
pub const NUM_TRANSPORT_QUADS_ULTRA: usize = 4;

/// High-precision (`f64`) pooled `Op-T` 4-lane transport quad parameters matching
/// `dnam_vm::bin::TransportQuadWire` (`ref[dsp.op-t.ring.declaration]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportQuadF64 {
    /// Nominal per-lane fractional delays (`>= 5.0`, or `>= 42.0` when crossbar-coupled).
    pub delay_samples: [f64; 4],
    /// Grain/pitch ramp spans in samples.
    pub ramp_spans_samples: [f64; 4],
    /// Loop attenuation scalar (`[-0.999, 0.999]`).
    pub g_loop: f64,
    /// DC blocker pole (`TANK_DC_BLOCKER_48K`).
    pub r_dc: f64,
    /// Feedback low-pass damping pole (`[0.0, 0.9995]`).
    pub damp_pole: f64,
    /// LFO rate in Hz (`[0.0, 16.0]`).
    pub lfo_rate_hz: f64,
    /// Pitch/grain ramp rate in Hz (`[-64.0, 64.0]`).
    pub ramp_rate_hz: f64,
    /// Per-lane LFO initial phase offsets (`Q0.16`, upper 16 bits of `Q0.32`).
    pub lfo_phase_off_q16: [u16; 4],
    /// Per-lane grain/ramp initial phase offsets (`Q0.16`, upper 16 bits of `Q0.32`).
    pub ramp_phase_off_q16: [u16; 4],
    /// Per-lane LFO modulation depths in samples.
    pub lfo_depths: [f64; 4],
    /// Per-lane quad input weights.
    pub input_gains: [f64; 4],
    /// Per-lane Left wet tap gains.
    pub wet_tap_l: [f64; 4],
    /// Per-lane Right wet tap gains.
    pub wet_tap_r: [f64; 4],
    /// Schroeder diffuser coefficients (`[-0.75, 0.75]`).
    pub allpass_g: [f64; 4],
    /// Schroeder allpass delays in samples (`<= 255`; `0` isolates pure `SO(4)` identity).
    pub allpass_delays: [u8; 4],
    /// Givens rotation feedback mixing angle in radians (`[-pi, pi]`).
    pub fb_psi: f64,
    /// Cubic feedback knee `sigma_sat` (`[1e-3, 4.0]`).
    pub sigma_knee: f64,
    /// Passive continuous recirculation mix `[0.0, 1.0]`.
    pub freeze_mix: f64,
    /// Hann crossfade window depth `[0.0, 1.0]`.
    pub window_depth: f64,
    /// Base `SO(4)` paraunitary diffuser scattering rotor angle in radians (`[-pi, pi]`).
    pub scat_psi: f64,
    /// Use external large `f32` ring buffer (`ext_ring_pow2_frames >= 7`).
    pub ext_f32: bool,
    /// Per-lane LFO rate multipliers (`[1.0; 4]` canonical).
    pub lfo_rate_ratio: [f64; 4],
    /// Causal lower-triangular series matrix `M_series`.
    pub m_series: [f64; 6],
    /// Per-lane tap feedback/crossfeed modulation (`[1.0; 4]` canonical).
    pub m_tap: [f64; 4],
    /// Passive feedback rotation parameter `alpha` (`1.0` canonical).
    pub m_fb_alpha: f64,
    /// Passive feedback parameter `beta` (`0.0` canonical).
    pub m_fb_beta: f64,
    /// Loop amplitude modulation depth (`0.0` canonical).
    pub am_depth: f64,
    /// Asymmetric even-harmonic saturation blend (`0.0` canonical).
    pub eta_even: f64,
    /// Sum-bus feedback coupling `alpha_sum_fb` (`0.0` canonical).
    pub alpha_sum_fb: f64,
    /// Orthonormal freeze crossmix `freeze_ortho_mix` (`0.0` canonical).
    pub freeze_ortho_mix: f64,
    /// Packed 4-bit per-lane LFO source selectors (`0 = local`,
    /// `1..=4 = ControlBus LFO 0..3`, `> 4` clamped to `0`).
    pub lfo_lane_src_packed: u16,
}

impl TransportQuadF64 {
    /// Sanitizes each 4-bit nibble of `lfo_lane_src_packed` (`0..=4` valid; `> 4` cleared to `0`).
    #[inline]
    #[must_use]
    pub const fn sanitize_lfo_lane_src_packed(raw: u16) -> u16 {
        let mut out = 0_u16;
        let mut k = 0_usize;
        while k < 4 {
            let nibble = (raw >> (k * 4)) & 0x0F;
            if nibble <= 4 {
                out |= nibble << (k * 4);
            }
            k += 1;
        }
        out
    }

    /// Returns the sanitized LFO source selector (`0 = local`, `1..=4 = ControlBus LFO 0..3`)
    /// for transport lane `lane in 0..4`.
    #[inline]
    #[must_use]
    pub const fn lfo_lane_src(&self, lane: usize) -> u8 {
        if lane >= 4 {
            return 0;
        }
        let nibble = ((self.lfo_lane_src_packed >> (lane * 4)) & 0x0F) as u8;
        if nibble <= 4 { nibble } else { 0 }
    }

    /// Updates nibble `lane in 0..4` in `lfo_lane_src_packed` (`src > 4` is cleared to `0`).
    #[inline]
    pub fn set_lfo_lane_src(&mut self, lane: usize, src: u8) {
        if lane >= 4 {
            return;
        }
        let shift = lane * 4;
        let clean = u16::from(if src <= 4 { src } else { 0 });
        self.lfo_lane_src_packed = Self::sanitize_lfo_lane_src_packed(
            (self.lfo_lane_src_packed & !(0x0F << shift)) | (clean << shift),
        );
    }

    /// Returns the effective lane `k` LFO frequency in Hz (`0.0..=16.0`) given `cb_lfo_hz[0..4]`.
    #[inline]
    #[must_use]
    pub fn effective_lane_lfo_hz(&self, lane: usize, cb_lfo_hz: &[f64; 4]) -> f64 {
        if lane >= 4 {
            return 0.0;
        }
        let ratio = if self.lfo_rate_ratio[lane].is_finite() {
            self.lfo_rate_ratio[lane].clamp(0.0, 16.0)
        } else {
            1.0
        };
        let src = self.lfo_lane_src(lane);
        let base_hz = if (1..=4).contains(&src) {
            cb_lfo_hz[usize::from(src - 1)]
        } else {
            self.lfo_rate_hz
        };
        let clean_base = if base_hz.is_finite() {
            base_hz.clamp(0.0, 16.0)
        } else {
            0.0
        };
        (clean_base * ratio).clamp(0.0, 16.0)
    }

    /// Canonicalizes local (`src == 0`) lane LFO frequencies `f_lane[k] = lfo_rate_hz * ratio[k]`
    /// to `lfo_rate_hz = max_k(f_lane[k])` and `lfo_rate_ratio[k] = f_lane[k] / lfo_rate_hz`,
    /// preserving `[1.0; 4]` when neutral and preserving bound lanes (`src in 1..=4`).
    pub fn canonicalize_lfo_rate_and_ratios(&mut self) {
        self.lfo_lane_src_packed = Self::sanitize_lfo_lane_src_packed(self.lfo_lane_src_packed);
        let base = if self.lfo_rate_hz.is_finite() {
            self.lfo_rate_hz.clamp(0.0, 16.0)
        } else {
            0.0
        };
        let mut local_freqs = [0.0_f64; 4];
        let mut max_local = 0.0_f64;
        let mut any_local = false;
        let mut all_local_unit = true;
        for k in 0..4 {
            let ratio = if self.lfo_rate_ratio[k].is_finite() {
                self.lfo_rate_ratio[k].clamp(0.0, 16.0)
            } else {
                1.0
            };
            self.lfo_rate_ratio[k] = ratio;
            if self.lfo_lane_src(k) == 0 {
                any_local = true;
                if (ratio - 1.0).abs() > 1.0e-6 {
                    all_local_unit = false;
                }
                let fk = (base * ratio).clamp(0.0, 16.0);
                local_freqs[k] = fk;
                if fk > max_local {
                    max_local = fk;
                }
            }
        }
        if !any_local {
            self.lfo_rate_hz = base;
            return;
        }
        if max_local > 0.0 {
            self.lfo_rate_hz = max_local;
            for k in 0..4 {
                if self.lfo_lane_src(k) == 0 {
                    self.lfo_rate_ratio[k] = if local_freqs[k] > 0.0 {
                        (local_freqs[k] / max_local).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                }
            }
        } else {
            self.lfo_rate_hz = 0.0;
            if !all_local_unit {
                for k in 0..4 {
                    if self.lfo_lane_src(k) == 0 {
                        self.lfo_rate_ratio[k] = 0.0;
                    }
                }
            }
        }
    }
}

impl Default for TransportQuadF64 {
    fn default() -> Self {
        Self {
            delay_samples: [MIN_DELAY_CROSSBAR_SAMP.max(16.0); 4],
            ramp_spans_samples: [0.0; 4],
            g_loop: 0.0,
            r_dc: f64::from(TANK_DC_BLOCKER_48K_F32),
            damp_pole: 0.0,
            lfo_rate_hz: 0.0,
            ramp_rate_hz: 0.0,
            lfo_phase_off_q16: [0; 4],
            ramp_phase_off_q16: [0; 4],
            lfo_depths: [0.0; 4],
            input_gains: [0.0; 4],
            wet_tap_l: [0.0; 4],
            wet_tap_r: [0.0; 4],
            allpass_g: [0.0; 4],
            allpass_delays: [0; 4],
            fb_psi: 0.0,
            sigma_knee: 0.984_375,
            freeze_mix: 0.0,
            window_depth: 0.0,
            scat_psi: 0.0,
            ext_f32: false,
            lfo_rate_ratio: [1.0; 4],
            m_series: [0.0; 6],
            m_tap: [1.0; 4],
            m_fb_alpha: 1.0,
            m_fb_beta: 0.0,
            am_depth: 0.0,
            eta_even: 0.0,
            alpha_sum_fb: 0.0,
            freeze_ortho_mix: 0.0,
            lfo_lane_src_packed: 0,
        }
    }
}

/// Borrowed stereo training input/target slice bundle (`in_l, in_r, target_l, target_r`).
#[derive(Clone, Copy, Debug)]
pub struct StereoTrainingPairs<'a> {
    /// Dry Left channel input excitation.
    pub in_l: &'a [f64],
    /// Dry Right channel input excitation.
    pub in_r: &'a [f64],
    /// Aligned Left wet target waveform.
    pub target_l: &'a [f64],
    /// Aligned Right wet target waveform.
    pub target_r: &'a [f64],
}

impl<'a> StereoTrainingPairs<'a> {
    /// Returns the common aligned frame count across all 4 channels.
    #[inline]
    #[must_use]
    pub fn aligned_len(&self) -> usize {
        self.in_l
            .len()
            .min(self.in_r.len())
            .min(self.target_l.len())
            .min(self.target_r.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transport_quad_lfo_lane_binding_and_canonicalization() {
        let mut tq = TransportQuadF64::default();
        assert_eq!(
            TransportQuadF64::sanitize_lfo_lane_src_packed(0xF543),
            0x0043
        );
        tq.set_lfo_lane_src(0, 1);
        tq.set_lfo_lane_src(2, 9);
        assert_eq!(tq.lfo_lane_src(0), 1);
        assert_eq!(tq.lfo_lane_src(2), 0);
        assert_eq!(tq.lfo_lane_src(4), 0);
        tq.lfo_rate_hz = 4.0;
        tq.lfo_rate_ratio = [1.0, 0.5, 2.0, 0.0];
        let cb = [2.5, 0.0, 0.0, 0.0];
        assert!((tq.effective_lane_lfo_hz(0, &cb) - 2.5).abs() < 1.0e-12);
        assert!((tq.effective_lane_lfo_hz(2, &cb) - 8.0).abs() < 1.0e-12);
        tq.canonicalize_lfo_rate_and_ratios();
        assert!((tq.lfo_rate_hz - 8.0).abs() < 1.0e-12);
        assert!((tq.lfo_rate_ratio[1] - 0.25).abs() < 1.0e-12);
        assert!((tq.lfo_rate_ratio[2] - 1.0).abs() < 1.0e-12);

        let pairs = StereoTrainingPairs {
            in_l: &[0.0; 10],
            in_r: &[0.0; 8],
            target_l: &[0.0; 9],
            target_r: &[0.0; 12],
        };
        assert_eq!(pairs.aligned_len(), 8);
    }
}
