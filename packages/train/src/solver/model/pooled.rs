//! Double-precision (`f64`) pooled `{P, Q, T}` operators (`PooledBusPF64`, `PooledQuantizerF64`,
//! `UnifiedTemporalRouteF64`, `TransportQuadF64`, and `[16, 32, 48, 64]` `TransportReflectionTapF64`)
//! matching `dnam_vm::bin` v5.0 wire blocks (`ADR-0030`, `ref[container.dnam.tensor-directory]`).

use dnam_kernels::{
    LOG_VCA_MAX_OCT, LOG_VCA_MIN_OCT, MAX_PARALRU_R_F32, OP_N_PRE_MAX_ZOH_HOLD_DEPTH,
    TANK_MAX_G_LIN_F32, TANK_MAX_SIGMA_SAT_F32,
};
use dnam_vm::bin::{
    PooledQuantizerRouteWire, T_REFL_BANK_TAPS, TransportQuadWire, TransportReflectionBank16Wire,
    UnifiedTemporalRouteWire,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16};

use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP};

use super::strip::{MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, clamp_finite, decode_fp16, encode_fp16};

/// Maximum number of `Op-T` transport quads in `Tier::Ultra` (`4`).
pub const NUM_TRANSPORT_QUADS_ULTRA: usize = 4;
/// Maximum number of `1x` `T` continuous-lag reflection taps in `Tier::Ultra` (`64`).
pub const NUM_T_REFL_TAPS_ULTRA: usize = 4 * T_REFL_BANK_TAPS;
/// Compatibility alias for [`NUM_T_REFL_TAPS_ULTRA`] (`64`).
pub const NUM_SPARSE_ER_TAPS_ULTRA: usize = NUM_T_REFL_TAPS_ULTRA;

/// High-precision (`f64`) single continuous-lag damped `1x` `T` reflection tap
/// (`[16, 32, 48, 64]` cumulative across `Lite..Ultra`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TransportReflectionTapF64 {
    /// Continuous-time `48 kHz`-normalized fractional reflection lag (`0.0` = inactive, else `>= 1.0`).
    pub delay_samples_48k: f64,
    /// Left channel reflection tap gain.
    pub gain_l: f64,
    /// Right channel reflection tap gain.
    pub gain_r: f64,
    /// Continuous-time one-pole damping cutoff `log2(fc_hz)` (`<= 0.0` = full-band bypass).
    pub damp_log2_fc_hz: f64,
}

/// Compatibility alias for [`TransportReflectionTapF64`].
pub type SparseErTapF64 = TransportReflectionTapF64;

impl TransportReflectionTapF64 {
    /// Clamps reflection tap parameters onto admissible `dnam-vm` bounds.
    pub fn clamp_stability_bounds(&mut self) {
        self.delay_samples_48k =
            if self.delay_samples_48k.is_finite() && self.delay_samples_48k >= 1.0 {
                self.delay_samples_48k.min(240_000.0)
            } else {
                0.0
            };
        self.gain_l = clamp_finite(self.gain_l, -16.0, 16.0, 0.0);
        self.gain_r = clamp_finite(self.gain_r, -16.0, 16.0, 0.0);
        self.damp_log2_fc_hz = clamp_finite(self.damp_log2_fc_hz, 0.0, 18.5, 0.0);
    }

    /// Packs `16` reflection taps into one `256 B` [`TransportReflectionBank16Wire`].
    #[must_use]
    pub fn pack_bank16_wire(taps: &[Self; T_REFL_BANK_TAPS]) -> TransportReflectionBank16Wire {
        let mut w = TransportReflectionBank16Wire::new_zeroed();
        for (i, t) in taps.iter().enumerate() {
            let mut c = *t;
            c.clamp_stability_bounds();
            w.delay_samples_48k[i] = F32::new(c.delay_samples_48k as f32);
            w.damp_log2_fc_hz[i] = F32::new(c.damp_log2_fc_hz as f32);
            w.gain_l_f32[i] = F32::new(c.gain_l as f32);
            w.gain_r_f32[i] = F32::new(c.gain_r as f32);
        }
        w
    }

    /// Unpacks one [`TransportReflectionBank16Wire`] into `16` `TransportReflectionTapF64` entries.
    #[must_use]
    pub fn unpack_bank16_wire(w: &TransportReflectionBank16Wire) -> [Self; T_REFL_BANK_TAPS] {
        core::array::from_fn(|i| Self {
            delay_samples_48k: f64::from(w.delay_samples_48k[i].get()),
            gain_l: f64::from(w.gain_l_f32[i].get()),
            gain_r: f64::from(w.gain_r_f32[i].get()),
            damp_log2_fc_hz: f64::from(w.damp_log2_fc_hz[i].get()),
        })
    }
}

/// High-precision (`f64`) pooled `P` continuous-time carrier & sub-octave bus parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PooledBusPF64 {
    /// Pitch-tracker LPF cutoff `log2(fc_trk_hz)` (default `log2(200 Hz)`).
    pub op_p_fc_trk_log2_hz: f64,
    /// `-1` octave sub-harmonic blend.
    pub op_p_alpha_oct: f64,
    /// `-2` octave sub-harmonic blend.
    pub op_p_beta_oc2: f64,
    /// Stereo carrier blend.
    pub op_p_stereo_mix: f64,
    /// Sub-band mix.
    pub op_p_sub_band_mix: f64,
    /// Four `Q0.32` pooled carrier oscillator base frequencies in Hz.
    pub phasor_freq_hz: [f64; 4],
    /// Four `Q0.32` pooled carrier initial phase offsets.
    pub phasor_init_phase_q32: [u32; 4],
    /// Four stereo phase offsets for the pooled carrier oscillators.
    pub phasor_stereo_phase: [f64; 4],
    /// `3 x 4` pooled `P` carrier basis weights.
    pub carrier_basis_w: [[f64; 4]; 3],
    /// Pooled `P` / `T` crossbar operator gains `[p, t]`.
    pub crossbar_op_gains: [f64; 2],
}

impl Default for PooledBusPF64 {
    fn default() -> Self {
        Self {
            op_p_fc_trk_log2_hz: 7.643_856_189_774_724, // log2(200 Hz)
            op_p_alpha_oct: 0.0,
            op_p_beta_oc2: 0.0,
            op_p_stereo_mix: 0.0,
            op_p_sub_band_mix: 0.0,
            phasor_freq_hz: [0.0; 4],
            phasor_init_phase_q32: [0; 4],
            phasor_stereo_phase: [0.0; 4],
            carrier_basis_w: [[0.0; 4]; 3],
            crossbar_op_gains: [0.0; 2],
        }
    }
}

impl PooledBusPF64 {
    /// Clamps pooled `P` bus parameters onto valid continuous-time bounds.
    pub fn clamp_stability_bounds(&mut self) {
        self.op_p_fc_trk_log2_hz = clamp_finite(
            self.op_p_fc_trk_log2_hz,
            MIN_LOG2_FC_HZ,
            MAX_LOG2_FC_HZ,
            7.643_856_189_774_724,
        );
        self.op_p_alpha_oct = clamp_finite(self.op_p_alpha_oct, -4.0, 4.0, 0.0);
        self.op_p_beta_oc2 = clamp_finite(self.op_p_beta_oc2, -4.0, 4.0, 0.0);
        self.op_p_stereo_mix = clamp_finite(self.op_p_stereo_mix, -4.0, 4.0, 0.0);
        self.op_p_sub_band_mix = clamp_finite(self.op_p_sub_band_mix, -4.0, 4.0, 0.0);
        for k in 0..4 {
            self.phasor_freq_hz[k] = clamp_finite(self.phasor_freq_hz[k], -24_000.0, 24_000.0, 0.0);
            self.phasor_stereo_phase[k] = clamp_finite(
                self.phasor_stereo_phase[k],
                -core::f64::consts::PI,
                core::f64::consts::PI,
                0.0,
            );
        }
        for row in &mut self.carrier_basis_w {
            for w in row {
                *w = clamp_finite(*w, -16.0, 16.0, 0.0);
            }
        }
        for g in &mut self.crossbar_op_gains {
            *g = clamp_finite(*g, -16.0, 16.0, 0.0);
        }
    }
}

/// High-precision (`f64`) pooled `Q` (`Op-N[Pre]`) quantizer + clocked ZOH + pre-core/post-sum routing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PooledQuantizerF64 {
    /// Bit-depth crush depth `gamma_bc` (`[0.0, 1.0]`).
    pub gamma_bc: f64,
    /// Continuous-time clocked ZOH sample rate in Hz (`0.0` = bypass, else `[10.0, 384_000.0]`).
    pub zoh_rate_hz: f64,
    /// Staircase quantizer bit exponent / wet blend `beta_q` (`[0.0, 16.0]`).
    pub beta_q: f64,
    /// Hermite smoothing curvature `kappa_h` (`[0.0, 1.0]`).
    pub kappa_h: f64,
    /// Pre-core `1x` quantizer blend weight (`[0.0, 1.0]`).
    pub pre_mix: f64,
    /// Post-sum `1x` quantizer blend weight (`[0.0, 1.0]`).
    pub post_mix: f64,
}

impl PooledQuantizerF64 {
    /// Converts `zoh_rate_hz` into normalized `48 kHz` ZOH hold depth (`[0.0, 0.9999]`).
    #[must_use]
    pub fn zoh_hold_depth_48k(&self) -> f64 {
        if !self.zoh_rate_hz.is_finite() || self.zoh_rate_hz <= 0.0 || self.zoh_rate_hz >= 48_000.0
        {
            return 0.0;
        }
        (1.0 - self.zoh_rate_hz / 48_000.0).clamp(0.0, f64::from(OP_N_PRE_MAX_ZOH_HOLD_DEPTH))
    }

    /// Clamps quantizer parameters onto valid continuous-time bounds.
    pub fn clamp_stability_bounds(&mut self) {
        self.gamma_bc = clamp_finite(self.gamma_bc, 0.0, 1.0, 0.0);
        self.zoh_rate_hz = if self.zoh_rate_hz.is_finite() && self.zoh_rate_hz > 0.0 {
            self.zoh_rate_hz.clamp(10.0, 384_000.0)
        } else {
            0.0
        };
        self.beta_q = clamp_finite(self.beta_q, 0.0, 16.0, 0.0);
        self.kappa_h = clamp_finite(self.kappa_h, 0.0, 1.0, 0.0);
        self.pre_mix = clamp_finite(self.pre_mix, 0.0, 1.0, 0.0);
        self.post_mix = clamp_finite(self.post_mix, 0.0, 1.0, 0.0);
    }

    /// Packs into [`PooledQuantizerRouteWire`].
    #[must_use]
    pub fn to_wire(&self) -> PooledQuantizerRouteWire {
        let mut c = *self;
        c.clamp_stability_bounds();
        PooledQuantizerRouteWire {
            gamma_bc: F32::new(c.gamma_bc as f32),
            zoh_rate_hz: F32::new(c.zoh_rate_hz as f32),
            beta_q_fp16: encode_fp16(c.beta_q),
            kappa_h_fp16: encode_fp16(c.kappa_h),
            pre_mix_fp16: encode_fp16(c.pre_mix),
            post_mix_fp16: encode_fp16(c.post_mix),
            reserved: [0; 16],
        }
    }

    /// Unpacks from [`PooledQuantizerRouteWire`].
    #[must_use]
    pub fn from_wire(w: &PooledQuantizerRouteWire) -> Self {
        Self {
            gamma_bc: f64::from(w.gamma_bc.get()),
            zoh_rate_hz: f64::from(w.zoh_rate_hz.get()),
            beta_q: decode_fp16(w.beta_q_fp16),
            kappa_h: decode_fp16(w.kappa_h_fp16),
            pre_mix: decode_fp16(w.pre_mix_fp16),
            post_mix: decode_fp16(w.post_mix_fp16),
        }
    }
}

/// High-precision (`f64`) unified `1x` `T` `v_T -> Strip` top-of-frame tap projection, `1x` `D_0`
/// front sensory detector/VCA configuration, and direct `u_in -> TransportQuad` send.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UnifiedTemporalRouteF64 {
    /// `16` transport line-to-`v_T` `[L, R]` top-of-frame routing weights (`[-4.0, 4.0]`).
    pub opt_to_lr: [[f64; 2]; 16],
    /// `4`-lane `1x` `D_0` front sensory detector Left input mix weights (`[-4.0, 4.0]`).
    pub sense_in_l: [f64; 4],
    /// `4`-lane `1x` `D_0` front sensory detector Right input mix weights (`[-4.0, 4.0]`).
    pub sense_in_r: [f64; 4],
    /// `1x` `D_0` front sensory VCA parameters `[theta_lin, c_knee, l_scale, slope, b_makeup, tau_rel_inv_hz]`.
    pub sense_vca_params: [f64; 6],
    /// Direct `1x` `u_in -> TransportQuad` injection weight (`[-2.0, 2.0]`).
    pub quad_uin_send: f64,
}

impl UnifiedTemporalRouteF64 {
    /// Clamps unified `1x` `T` / `D_0` front sensory routing parameters onto admissible `dnam-vm` bounds.
    pub fn clamp_stability_bounds(&mut self) {
        for row in &mut self.opt_to_lr {
            for w in row {
                *w = clamp_finite(*w, -4.0, 4.0, 0.0);
            }
        }
        for k in 0..4 {
            self.sense_in_l[k] = clamp_finite(self.sense_in_l[k], -4.0, 4.0, 0.0);
            self.sense_in_r[k] = clamp_finite(self.sense_in_r[k], -4.0, 4.0, 0.0);
        }
        self.sense_vca_params[0] = clamp_finite(self.sense_vca_params[0], 0.0, 65_504.0, 0.0);
        self.sense_vca_params[1] = clamp_finite(self.sense_vca_params[1], 0.0, 65_504.0, 0.0);
        self.sense_vca_params[2] = clamp_finite(self.sense_vca_params[2], -40.0, 40.0, 0.0);
        self.sense_vca_params[3] = clamp_finite(self.sense_vca_params[3], -4.0, 4.0, 0.0);
        self.sense_vca_params[4] = clamp_finite(
            self.sense_vca_params[4],
            f64::from(LOG_VCA_MIN_OCT),
            f64::from(LOG_VCA_MAX_OCT),
            0.0,
        );
        self.sense_vca_params[5] = clamp_finite(self.sense_vca_params[5], 0.0, 4_096.0, 0.0);
        self.quad_uin_send = clamp_finite(self.quad_uin_send, -2.0, 2.0, 0.0);
    }

    /// Packs into [`UnifiedTemporalRouteWire`].
    #[must_use]
    pub fn to_wire(&self) -> UnifiedTemporalRouteWire {
        let mut c = *self;
        c.clamp_stability_bounds();
        UnifiedTemporalRouteWire {
            opt_to_lr_fp16: c.opt_to_lr.map(|r| r.map(encode_fp16)),
            sense_in_l_fp16: c.sense_in_l.map(encode_fp16),
            sense_in_r_fp16: c.sense_in_r.map(encode_fp16),
            sense_vca_params_fp16: c.sense_vca_params.map(encode_fp16),
            quad_uin_send_fp16: encode_fp16(c.quad_uin_send),
            reserved: U16::new(0),
        }
    }

    /// Unpacks from [`UnifiedTemporalRouteWire`].
    #[must_use]
    pub fn from_wire(w: &UnifiedTemporalRouteWire) -> Self {
        Self {
            opt_to_lr: w.opt_to_lr_fp16.map(|r| r.map(decode_fp16)),
            sense_in_l: w.sense_in_l_fp16.map(decode_fp16),
            sense_in_r: w.sense_in_r_fp16.map(decode_fp16),
            sense_vca_params: w.sense_vca_params_fp16.map(decode_fp16),
            quad_uin_send: decode_fp16(w.quad_uin_send_fp16),
        }
    }
}

/// High-precision (`f64`) pooled `Op-T` 4-lane transport quad parameters matching
/// `dnam_vm::bin::TransportQuadWire` (`ref[dsp.op-t.ring.declaration]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportQuadF64 {
    /// Nominal per-lane fractional delays (`>= 5.0` crossbar-coupled, `>= 4.0` standalone).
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
        let ratio = clamp_finite(self.lfo_rate_ratio[lane], 0.0, 16.0, 1.0);
        let src = self.lfo_lane_src(lane);
        let base_hz = if (1..=4).contains(&src) {
            cb_lfo_hz[usize::from(src - 1)]
        } else {
            self.lfo_rate_hz
        };
        (clamp_finite(base_hz, 0.0, 16.0, 0.0) * ratio).clamp(0.0, 16.0)
    }

    /// Canonicalizes local (`src == 0`) lane LFO frequencies `f_lane[k] = lfo_rate_hz * ratio[k]`
    /// to `lfo_rate_hz = max_k(f_lane[k])` and `lfo_rate_ratio[k] = f_lane[k] / lfo_rate_hz`.
    pub fn canonicalize_lfo_rate_and_ratios(&mut self) {
        self.lfo_lane_src_packed = Self::sanitize_lfo_lane_src_packed(self.lfo_lane_src_packed);
        let base = clamp_finite(self.lfo_rate_hz, 0.0, 16.0, 0.0);
        let mut local_freqs = [0.0_f64; 4];
        let mut max_local = 0.0_f64;
        let mut any_local = false;
        let mut all_local_unit = true;
        for k in 0..4 {
            let ratio = clamp_finite(self.lfo_rate_ratio[k], 0.0, 16.0, 1.0);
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

    /// Clamps all transport quad parameters onto admissible `dnam-vm` stability bounds.
    pub fn clamp_stability_bounds(&mut self, crossbar_coupled: bool) {
        let tau_min = if crossbar_coupled {
            MIN_DELAY_CROSSBAR_SAMP
        } else {
            MIN_DELAY_STANDALONE_SAMP
        };
        let max_g = f64::from(TANK_MAX_G_LIN_F32);
        let max_r = f64::from(MAX_PARALRU_R_F32);
        let max_sig = f64::from(TANK_MAX_SIGMA_SAT_F32);
        let pi = core::f64::consts::PI;
        for k in 0..4 {
            self.delay_samples[k] = clamp_finite(self.delay_samples[k], tau_min, 240_000.0, 16.0);
            self.ramp_spans_samples[k] =
                clamp_finite(self.ramp_spans_samples[k], 0.0, 65_536.0, 0.0);
            self.lfo_depths[k] = clamp_finite(self.lfo_depths[k], 0.0, 2_048.0, 0.0);
            self.input_gains[k] = clamp_finite(self.input_gains[k], -4.0, 4.0, 0.0);
            self.wet_tap_l[k] = clamp_finite(self.wet_tap_l[k], -4.0, 4.0, 0.0);
            self.wet_tap_r[k] = clamp_finite(self.wet_tap_r[k], -4.0, 4.0, 0.0);
            self.allpass_g[k] = clamp_finite(self.allpass_g[k], -0.75, 0.75, 0.0);
            self.lfo_rate_ratio[k] = clamp_finite(self.lfo_rate_ratio[k], 0.0, 16.0, 1.0);
            self.m_tap[k] = clamp_finite(self.m_tap[k], 0.0, 1.0, 1.0);
        }
        self.g_loop = clamp_finite(self.g_loop, -max_g, max_g, 0.0);
        self.r_dc = clamp_finite(self.r_dc, 0.95, max_r, f64::from(TANK_DC_BLOCKER_48K_F32));
        self.damp_pole = clamp_finite(self.damp_pole, 0.0, 0.9995, 0.0);
        self.lfo_rate_hz = clamp_finite(self.lfo_rate_hz, 0.0, 16.0, 0.0);
        self.ramp_rate_hz = clamp_finite(self.ramp_rate_hz, -64.0, 64.0, 0.0);
        self.fb_psi = clamp_finite(self.fb_psi, -pi, pi, 0.0);
        self.sigma_knee = clamp_finite(self.sigma_knee, 1.0e-3, max_sig, 0.984_375);
        self.freeze_mix = clamp_finite(self.freeze_mix, 0.0, 0.999, 0.0);
        self.window_depth = clamp_finite(self.window_depth, 0.0, 1.0, 0.0);
        self.scat_psi = clamp_finite(self.scat_psi, -pi, pi, 0.0);
        for v in &mut self.m_series {
            *v = clamp_finite(*v, -2.0, 2.0, 0.0);
        }
        self.m_fb_alpha = clamp_finite(self.m_fb_alpha, 0.0, 1.0, 1.0);
        self.m_fb_beta = clamp_finite(self.m_fb_beta, -pi, pi, 0.0);
        self.am_depth = clamp_finite(self.am_depth, -1.0, 1.0, 0.0);
        self.eta_even = clamp_finite(self.eta_even, -0.5, 0.5, 0.0);
        self.alpha_sum_fb = clamp_finite(self.alpha_sum_fb, -0.5, 0.5, 0.0);
        self.freeze_ortho_mix = clamp_finite(self.freeze_ortho_mix, 0.0, 1.0, 0.0);
        self.lfo_lane_src_packed = Self::sanitize_lfo_lane_src_packed(self.lfo_lane_src_packed);
    }

    /// Packs this transport quad into a `192 B` [`TransportQuadWire`].
    #[must_use]
    pub fn to_wire(&self, crossbar_coupled: bool) -> TransportQuadWire {
        let mut c = *self;
        c.clamp_stability_bounds(crossbar_coupled);
        c.canonicalize_lfo_rate_and_ratios();
        let mut w = TransportQuadWire::new_zeroed();
        w.delay_samples = c.delay_samples.map(|v| F32::new(v as f32));
        w.ramp_spans_samples = c.ramp_spans_samples.map(|v| F32::new(v as f32));
        w.g_loop = F32::new(c.g_loop as f32);
        w.r_dc = F32::new(c.r_dc as f32);
        w.damp_pole = F32::new(c.damp_pole as f32);
        w.lfo_rate_hz = F32::new(c.lfo_rate_hz as f32);
        w.ramp_rate_hz = F32::new(c.ramp_rate_hz as f32);
        w.lfo_depths_fp16 = c.lfo_depths.map(encode_fp16);
        w.lfo_phase_off_q16 = c.lfo_phase_off_q16.map(U16::new);
        w.ramp_phase_off_q16 = c.ramp_phase_off_q16.map(U16::new);
        w.input_gains_fp16 = c.input_gains.map(encode_fp16);
        w.wet_tap_l_fp16 = c.wet_tap_l.map(encode_fp16);
        w.wet_tap_r_fp16 = c.wet_tap_r.map(encode_fp16);
        w.allpass_g_fp16 = c.allpass_g.map(encode_fp16);
        w.fb_psi_fp16 = encode_fp16(c.fb_psi);
        w.sigma_knee_fp16 = encode_fp16(c.sigma_knee);
        w.freeze_mix_fp16 = encode_fp16(c.freeze_mix);
        w.window_depth_fp16 = encode_fp16(c.window_depth);
        w.scat_psi_fp16 = encode_fp16(c.scat_psi);
        w.allpass_delays = c.allpass_delays;
        w.flags = if c.ext_f32 { 1 << 1 } else { 0 };
        w.lfo_rate_ratio_fp16 = c.lfo_rate_ratio.map(encode_fp16);
        w.m_series_fp16 = c.m_series.map(encode_fp16);
        w.m_tap_fp16 = c.m_tap.map(encode_fp16);
        w.m_fb_alpha_fp16 = encode_fp16(c.m_fb_alpha);
        w.m_fb_beta_fp16 = encode_fp16(c.m_fb_beta);
        w.am_depth_fp16 = encode_fp16(c.am_depth);
        w.eta_even_fp16 = encode_fp16(c.eta_even);
        w.alpha_sum_fb_fp16 = encode_fp16(c.alpha_sum_fb);
        w.freeze_ortho_mix_fp16 = encode_fp16(c.freeze_ortho_mix);
        w.lfo_lane_src_packed = U16::new(c.lfo_lane_src_packed);
        w
    }

    /// Unpacks a [`TransportQuadWire`] into `f64` host precision.
    #[must_use]
    pub fn from_wire(w: &TransportQuadWire) -> Self {
        let mut out = Self {
            delay_samples: w.delay_samples.map(|v| f64::from(v.get())),
            ramp_spans_samples: w.ramp_spans_samples.map(|v| f64::from(v.get())),
            g_loop: f64::from(w.g_loop.get()),
            r_dc: f64::from(w.r_dc.get()),
            damp_pole: f64::from(w.damp_pole.get()),
            lfo_rate_hz: f64::from(w.lfo_rate_hz.get()),
            ramp_rate_hz: f64::from(w.ramp_rate_hz.get()),
            lfo_phase_off_q16: w.lfo_phase_off_q16.map(U16::get),
            ramp_phase_off_q16: w.ramp_phase_off_q16.map(U16::get),
            lfo_depths: w.lfo_depths_fp16.map(decode_fp16),
            input_gains: w.input_gains_fp16.map(decode_fp16),
            wet_tap_l: w.wet_tap_l_fp16.map(decode_fp16),
            wet_tap_r: w.wet_tap_r_fp16.map(decode_fp16),
            allpass_g: w.allpass_g_fp16.map(decode_fp16),
            allpass_delays: w.allpass_delays,
            fb_psi: decode_fp16(w.fb_psi_fp16),
            sigma_knee: decode_fp16(w.sigma_knee_fp16),
            freeze_mix: decode_fp16(w.freeze_mix_fp16),
            window_depth: decode_fp16(w.window_depth_fp16),
            scat_psi: decode_fp16(w.scat_psi_fp16),
            ext_f32: (w.flags & (1 << 1)) != 0,
            lfo_rate_ratio: w.lfo_rate_ratio_fp16.map(decode_fp16),
            m_series: w.m_series_fp16.map(decode_fp16),
            m_tap: w.m_tap_fp16.map(decode_fp16),
            m_fb_alpha: decode_fp16(w.m_fb_alpha_fp16),
            m_fb_beta: decode_fp16(w.m_fb_beta_fp16),
            am_depth: decode_fp16(w.am_depth_fp16),
            eta_even: decode_fp16(w.eta_even_fp16),
            alpha_sum_fb: decode_fp16(w.alpha_sum_fb_fp16),
            freeze_ortho_mix: decode_fp16(w.freeze_ortho_mix_fp16),
            lfo_lane_src_packed: Self::sanitize_lfo_lane_src_packed(w.lfo_lane_src_packed.get()),
        };
        if out.r_dc == 0.0 {
            out.r_dc = f64::from(TANK_DC_BLOCKER_48K_F32);
        }
        if out.sigma_knee == 0.0 {
            out.sigma_knee = 0.984_375;
        }
        if out.m_tap.iter().all(|&v| v == 0.0) && out.m_fb_alpha == 0.0 {
            out.m_tap = [1.0; 4];
            out.m_fb_alpha = 1.0;
        }
        if out.lfo_rate_ratio.iter().all(|&v| v == 0.0) {
            out.lfo_rate_ratio = [1.0; 4];
        }
        out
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pooled_blocks_and_transport_wire_roundtrip() {
        let mut taps = [TransportReflectionTapF64::default(); T_REFL_BANK_TAPS];
        taps[0] = TransportReflectionTapF64 {
            delay_samples_48k: 16.5,
            gain_l: 0.25,
            gain_r: -0.125,
            damp_log2_fc_hz: 11.5,
        };
        let bank = TransportReflectionTapF64::pack_bank16_wire(&taps);
        let unpacked = TransportReflectionTapF64::unpack_bank16_wire(&bank);
        assert_eq!(unpacked[0], taps[0]);

        let q = PooledQuantizerF64 {
            gamma_bc: 0.25,
            zoh_rate_hz: 24_000.0,
            beta_q: 4.0,
            kappa_h: 0.5,
            pre_mix: 0.25,
            post_mix: 0.125,
        };
        assert!((q.zoh_hold_depth_48k() - 0.5).abs() < 1.0e-12);
        let qw = q.to_wire();
        assert_eq!(PooledQuantizerF64::from_wire(&qw), q);

        let mut tr = UnifiedTemporalRouteF64::default();
        tr.opt_to_lr[0] = [0.5, -0.5];
        tr.sense_in_l = [0.5, 0.0, 0.0, 0.0];
        tr.sense_in_r = [0.5, 0.0, 0.0, 0.0];
        tr.sense_vca_params = [0.125, 0.25, -4.0, 0.5, 0.0, 20.0];
        tr.quad_uin_send = 0.5;
        let trw = tr.to_wire();
        assert_eq!(UnifiedTemporalRouteF64::from_wire(&trw), tr);

        let tq = TransportQuadF64 {
            delay_samples: [24.0, 36.0, 48.0, 64.0],
            g_loop: 0.5,
            wet_tap_l: [0.5, 0.0, 0.0, 0.0],
            wet_tap_r: [0.0, 0.5, 0.0, 0.0],
            ..TransportQuadF64::default()
        };
        let tqw = tq.to_wire(true);
        let tq_dec = TransportQuadF64::from_wire(&tqw);
        assert_eq!(tq_dec.delay_samples, tq.delay_samples);
        assert_eq!(tq_dec.g_loop, tq.g_loop);
    }
}
