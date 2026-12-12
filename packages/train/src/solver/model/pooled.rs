//! Double-precision (`f64`) pooled `Node 0..2` operators (`PooledBusPF64`, `PooledQuantizerF64`,
//! `StageTemporalRouteF64`, `TransportQuadF64`), AP-chained `LModalBiquadF64`, and `SparseErTapF64`
//! matching `dnam_vm::bin` v5.0 wire blocks (`ADR-0030`, `ref[container.dnam.tensor-directory]`).

use dnam_kernels::{
    MAX_LTV_TPT_K_BASE, MAX_PARALRU_R_F32, OP_N_PRE_MAX_ZOH_HOLD_DEPTH, TANK_MAX_G_LIN_F32,
    TANK_MAX_SIGMA_SAT_F32,
};
use dnam_vm::bin::{
    LModalSvfQuadWire, NODE1_MIN_TAU_FB_48K, PooledQuantizerRouteWire, SparseErBank8Wire,
    StageTemporalNodeRouteWire, TransportQuadWire,
};
use dnam_vm::math::TANK_DC_BLOCKER_48K_F32;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::{F32, U16};

use crate::control::stability::{MIN_DELAY_CROSSBAR_SAMP, MIN_DELAY_STANDALONE_SAMP};

use super::strip::{
    DEFAULT_LOG2_FC_1KHZ, MAX_LOG2_FC_HZ, MIN_LOG2_FC_HZ, clamp_finite, decode_fp16, encode_fp16,
};

/// Maximum number of `Op-T` transport quads in `Tier::Ultra` (`4`).
pub const NUM_TRANSPORT_QUADS_ULTRA: usize = 4;
/// Maximum number of AP-chained `L_modal` biquads in `Tier::Ultra` (`32`).
pub const NUM_L_MODAL_BIQUADS_ULTRA: usize = 32;
/// Maximum number of `T_sparse_ER` reflection taps in `Tier::Ultra` (`32`).
pub const NUM_SPARSE_ER_TAPS_ULTRA: usize = 32;
/// Maximum number of `T_dense` early FIR taps in `Tier::Ultra` (`128`).
pub const NUM_T_DENSE_TAPS_ULTRA: usize = 128;

/// High-precision (`f64`) single All-Pass-Chained ZDF `TPT-SVF` modal biquad (`L_modal`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LModalBiquadF64 {
    /// Continuous-time resonance cutoff `log2(fc_hz)`.
    pub log2_fc_hz: f64,
    /// Passive linear `TPT-SVF` damping `k` (`[0.01, 8.0]`).
    pub k: f64,
    /// `48 kHz`-normalized onset delay in samples (`u16`).
    pub onset_delay_samp_48k: u16,
    /// Stereo cross-coupling weight `c_cross` (`[-1.0, 1.0]`).
    pub c_cross: f64,
    /// Input excitation scale `b_gamma` (`binary32`).
    pub b_gamma: f64,
    /// Binary32 lowpass Left readout weight.
    pub w_lp_l: f64,
    /// Binary32 lowpass Right readout weight.
    pub w_lp_r: f64,
    /// Binary32 bandpass Left readout weight.
    pub w_bp_l: f64,
    /// Binary32 bandpass Right readout weight.
    pub w_bp_r: f64,
}

impl Default for LModalBiquadF64 {
    fn default() -> Self {
        Self::neutral()
    }
}

impl LModalBiquadF64 {
    /// Returns a zero-output, stable-pole default `L_modal` biquad (`fc = 1 kHz`, `k = 1/sqrt(2)`).
    #[must_use]
    pub fn neutral() -> Self {
        Self {
            log2_fc_hz: DEFAULT_LOG2_FC_1KHZ,
            k: core::f64::consts::FRAC_1_SQRT_2,
            onset_delay_samp_48k: 0,
            c_cross: 0.0,
            b_gamma: 0.0,
            w_lp_l: 0.0,
            w_lp_r: 0.0,
            w_bp_l: 0.0,
            w_bp_r: 0.0,
        }
    }

    /// Clamps modal biquad parameters onto passive `TPT-SVF` stability bounds.
    pub fn clamp_stability_bounds(&mut self) {
        self.log2_fc_hz = clamp_finite(
            self.log2_fc_hz,
            MIN_LOG2_FC_HZ,
            MAX_LOG2_FC_HZ,
            DEFAULT_LOG2_FC_1KHZ,
        );
        self.k = clamp_finite(
            self.k,
            0.01,
            f64::from(MAX_LTV_TPT_K_BASE),
            core::f64::consts::FRAC_1_SQRT_2,
        );
        self.c_cross = clamp_finite(self.c_cross, -1.0, 1.0, 0.0);
        self.b_gamma = clamp_finite(self.b_gamma, -64.0, 64.0, 0.0);
        self.w_lp_l = clamp_finite(self.w_lp_l, -64.0, 64.0, 0.0);
        self.w_lp_r = clamp_finite(self.w_lp_r, -64.0, 64.0, 0.0);
        self.w_bp_l = clamp_finite(self.w_bp_l, -64.0, 64.0, 0.0);
        self.w_bp_r = clamp_finite(self.w_bp_r, -64.0, 64.0, 0.0);
    }

    /// Packs 4 consecutive modal biquads into one `128 B` [`LModalSvfQuadWire`].
    #[must_use]
    pub fn pack_quad_wire(quad: &[Self; 4]) -> LModalSvfQuadWire {
        let mut w = LModalSvfQuadWire::new_zeroed();
        for (l, b) in quad.iter().enumerate() {
            let mut c = *b;
            c.clamp_stability_bounds();
            w.log2_fc_hz[l] = F32::new(c.log2_fc_hz as f32);
            w.k_fp16[l] = encode_fp16(c.k);
            w.onset_delay_samp_48k[l] = U16::new(c.onset_delay_samp_48k);
            w.c_cross_fp16[l] = encode_fp16(c.c_cross);
            w.b_gamma[l] = F32::new(c.b_gamma as f32);
            w.w_lp_l[l] = F32::new(c.w_lp_l as f32);
            w.w_lp_r[l] = F32::new(c.w_lp_r as f32);
            w.w_bp_l[l] = F32::new(c.w_bp_l as f32);
            w.w_bp_r[l] = F32::new(c.w_bp_r as f32);
        }
        w
    }

    /// Unpacks one [`LModalSvfQuadWire`] into 4 `LModalBiquadF64` entries.
    #[must_use]
    pub fn unpack_quad_wire(w: &LModalSvfQuadWire) -> [Self; 4] {
        core::array::from_fn(|l| Self {
            log2_fc_hz: f64::from(w.log2_fc_hz[l].get()),
            k: decode_fp16(w.k_fp16[l]),
            onset_delay_samp_48k: w.onset_delay_samp_48k[l].get(),
            c_cross: decode_fp16(w.c_cross_fp16[l]),
            b_gamma: f64::from(w.b_gamma[l].get()),
            w_lp_l: f64::from(w.w_lp_l[l].get()),
            w_lp_r: f64::from(w.w_lp_r[l].get()),
            w_bp_l: f64::from(w.w_bp_l[l].get()),
            w_bp_r: f64::from(w.w_bp_r[l].get()),
        })
    }
}

/// High-precision (`f64`) single cascaded early-reflection tap (`T_sparse_ER`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseErTapF64 {
    /// Continuous-time `48 kHz`-normalized fractional reflection lag (`>= 0.0`, `0.0` = inactive).
    pub delay_samples_48k: f64,
    /// Left channel reflection tap gain.
    pub gain_l: f64,
    /// Right channel reflection tap gain.
    pub gain_r: f64,
    /// Continuous-time one-pole damping cutoff `log2(fc_hz)` (`0.0` = full-band).
    pub damp_log2_fc_hz: f64,
}

impl SparseErTapF64 {
    /// Clamps early-reflection tap parameters onto safe bounds.
    pub fn clamp_stability_bounds(&mut self) {
        self.delay_samples_48k = clamp_finite(self.delay_samples_48k, 0.0, 240_000.0, 0.0);
        self.gain_l = clamp_finite(self.gain_l, -16.0, 16.0, 0.0);
        self.gain_r = clamp_finite(self.gain_r, -16.0, 16.0, 0.0);
        self.damp_log2_fc_hz = clamp_finite(self.damp_log2_fc_hz, 0.0, MAX_LOG2_FC_HZ, 0.0);
    }

    /// Packs 8 reflection taps into one `128 B` [`SparseErBank8Wire`].
    #[must_use]
    pub fn pack_bank8_wire(taps: &[Self; 8]) -> SparseErBank8Wire {
        let mut w = SparseErBank8Wire::new_zeroed();
        for (i, t) in taps.iter().enumerate() {
            let mut c = *t;
            c.clamp_stability_bounds();
            w.delay_samples_48k[i] = F32::new(c.delay_samples_48k as f32);
            w.gain_l_f32[i] = F32::new(c.gain_l as f32);
            w.gain_r_f32[i] = F32::new(c.gain_r as f32);
            w.damp_log2_fc_hz[i] = F32::new(c.damp_log2_fc_hz as f32);
        }
        w
    }

    /// Unpacks one [`SparseErBank8Wire`] into 8 `SparseErTapF64` entries.
    #[must_use]
    pub fn unpack_bank8_wire(w: &SparseErBank8Wire) -> [Self; 8] {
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

/// High-precision (`f64`) pooled `Q` (`Op-N[Pre]`) quantizer + clocked ZOH + `Node 0`/`Node 2` routing.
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
    /// `Node 0` pre-core quantizer send/blend weight (`[0.0, 1.0]`).
    pub node0_mix: f64,
    /// `Node 2` post-core quantizer send/blend weight (`[0.0, 1.0]`).
    pub node2_mix: f64,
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
        self.node0_mix = clamp_finite(self.node0_mix, 0.0, 1.0, 0.0);
        self.node2_mix = clamp_finite(self.node2_mix, 0.0, 1.0, 0.0);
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
            node0_mix_fp16: encode_fp16(c.node0_mix),
            node2_mix_fp16: encode_fp16(c.node2_mix),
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
            node0_mix: decode_fp16(w.node0_mix_fp16),
            node2_mix: decode_fp16(w.node2_mix_fp16),
        }
    }
}

/// High-precision (`f64`) stage-addressable pooled `T` routing (`Node 0`, `Node 1` mid-strip
/// `tau_fb >= 64` wavefront feedback, and `Node 2` wet + `opt_to_lr`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageTemporalRouteF64 {
    /// `Node 0` pre-core temporal send gain `[L, R]`.
    pub node0_send_lr: [f64; 2],
    /// `Node 0` pre-core temporal return gain `[L, R]`.
    pub node0_ret_lr: [f64; 2],
    /// `Node 1` mid-strip feedback send gain `[L, R]`.
    pub node1_send_lr: [f64; 2],
    /// `Node 1` mid-strip feedback return gain `[L, R]`.
    pub node1_ret_lr: [f64; 2],
    /// `Node 1` continuous-time `48 kHz`-normalized feedback lag (`0.0` = inactive, or `>= 64.0`).
    pub node1_tau_fb_48k: f64,
    /// `Node 1` feedback loop gain (`[-0.999, 0.999]`).
    pub node1_fb_gain: f64,
    /// `Node 2` wet tank output scale (`[-4.0, 4.0]`, default `1.0`).
    pub node2_wet_scale: f64,
    /// `16` transport line-to-output `[L, R]` routing weights.
    pub opt_to_lr: [[f64; 2]; 16],
}

impl Default for StageTemporalRouteF64 {
    fn default() -> Self {
        Self {
            node0_send_lr: [0.0; 2],
            node0_ret_lr: [0.0; 2],
            node1_send_lr: [0.0; 2],
            node1_ret_lr: [0.0; 2],
            node1_tau_fb_48k: 0.0,
            node1_fb_gain: 0.0,
            node2_wet_scale: 1.0,
            opt_to_lr: [[0.0; 2]; 16],
        }
    }
}

impl StageTemporalRouteF64 {
    /// Clamps `Node 0..2` temporal routing parameters onto admissible `dnam-vm` bounds.
    pub fn clamp_stability_bounds(&mut self) {
        for ch in 0..2 {
            self.node0_send_lr[ch] = clamp_finite(self.node0_send_lr[ch], -4.0, 4.0, 0.0);
            self.node0_ret_lr[ch] = clamp_finite(self.node0_ret_lr[ch], -4.0, 4.0, 0.0);
            self.node1_send_lr[ch] = clamp_finite(self.node1_send_lr[ch], -4.0, 4.0, 0.0);
            self.node1_ret_lr[ch] = clamp_finite(self.node1_ret_lr[ch], -4.0, 4.0, 0.0);
        }
        let min_tau = f64::from(NODE1_MIN_TAU_FB_48K);
        self.node1_tau_fb_48k = if self.node1_tau_fb_48k.is_finite() && self.node1_tau_fb_48k > 0.0
        {
            self.node1_tau_fb_48k.clamp(min_tau, 240_000.0)
        } else {
            0.0
        };
        let max_g = f64::from(TANK_MAX_G_LIN_F32);
        self.node1_fb_gain = clamp_finite(self.node1_fb_gain, -max_g, max_g, 0.0);
        self.node2_wet_scale = clamp_finite(self.node2_wet_scale, -4.0, 4.0, 1.0);
        for row in &mut self.opt_to_lr {
            for w in row {
                *w = clamp_finite(*w, -4.0, 4.0, 0.0);
            }
        }
    }

    /// Packs into [`StageTemporalNodeRouteWire`].
    #[must_use]
    pub fn to_wire(&self) -> StageTemporalNodeRouteWire {
        let mut c = *self;
        c.clamp_stability_bounds();
        StageTemporalNodeRouteWire {
            node0_send_lr_fp16: c.node0_send_lr.map(encode_fp16),
            node0_ret_lr_fp16: c.node0_ret_lr.map(encode_fp16),
            node1_send_lr_fp16: c.node1_send_lr.map(encode_fp16),
            node1_ret_lr_fp16: c.node1_ret_lr.map(encode_fp16),
            node1_tau_fb_48k: F32::new(c.node1_tau_fb_48k as f32),
            node1_fb_gain_fp16: encode_fp16(c.node1_fb_gain),
            node2_wet_scale_fp16: encode_fp16(c.node2_wet_scale),
            opt_to_lr_fp16: c.opt_to_lr.map(|r| r.map(encode_fp16)),
            reserved: [0; 8],
        }
    }

    /// Unpacks from [`StageTemporalNodeRouteWire`].
    #[must_use]
    pub fn from_wire(w: &StageTemporalNodeRouteWire) -> Self {
        Self {
            node0_send_lr: w.node0_send_lr_fp16.map(decode_fp16),
            node0_ret_lr: w.node0_ret_lr_fp16.map(decode_fp16),
            node1_send_lr: w.node1_send_lr_fp16.map(decode_fp16),
            node1_ret_lr: w.node1_ret_lr_fp16.map(decode_fp16),
            node1_tau_fb_48k: f64::from(w.node1_tau_fb_48k.get()),
            node1_fb_gain: decode_fp16(w.node1_fb_gain_fp16),
            node2_wet_scale: decode_fp16(w.node2_wet_scale_fp16),
            opt_to_lr: w.opt_to_lr_fp16.map(|r| r.map(decode_fp16)),
        }
    }
}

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
        let modal = [
            LModalBiquadF64 {
                log2_fc_hz: 8.5,
                k: 0.125,
                onset_delay_samp_48k: 12,
                c_cross: -0.25,
                b_gamma: 0.5,
                w_lp_l: 0.2,
                w_lp_r: -0.1,
                w_bp_l: 0.3,
                w_bp_r: 0.4,
            },
            LModalBiquadF64::neutral(),
            LModalBiquadF64::neutral(),
            LModalBiquadF64::neutral(),
        ];
        let mw = LModalBiquadF64::pack_quad_wire(&modal);
        let mdec = LModalBiquadF64::unpack_quad_wire(&mw);
        assert!((mdec[0].log2_fc_hz - 8.5).abs() < 1.0e-6);
        assert!((mdec[0].w_bp_r - 0.4).abs() < 1.0e-6);

        let mut er = [SparseErTapF64::default(); 8];
        er[0] = SparseErTapF64 {
            delay_samples_48k: 128.5,
            gain_l: 0.25,
            gain_r: -0.15,
            damp_log2_fc_hz: 12.0,
        };
        let erw = SparseErTapF64::pack_bank8_wire(&er);
        let erd = SparseErTapF64::unpack_bank8_wire(&erw);
        assert!((erd[0].delay_samples_48k - 128.5).abs() < 1.0e-6);

        let q = PooledQuantizerF64 {
            gamma_bc: 0.5,
            zoh_rate_hz: 12_000.0,
            beta_q: 4.0,
            kappa_h: 0.25,
            node0_mix: 1.0,
            node2_mix: 0.0,
        };
        assert!((q.zoh_hold_depth_48k() - 0.75).abs() < 1.0e-12);
        let qd = PooledQuantizerF64::from_wire(&q.to_wire());
        assert!((qd.zoh_rate_hz - 12_000.0).abs() < 1.0e-3);

        let r = StageTemporalRouteF64 {
            node1_tau_fb_48k: 96.0,
            node1_fb_gain: 0.5,
            node1_send_lr: [0.25, -0.25],
            node1_ret_lr: [0.5, 0.5],
            ..StageTemporalRouteF64::default()
        };
        let rd = StageTemporalRouteF64::from_wire(&r.to_wire());
        assert!((rd.node1_tau_fb_48k - 96.0).abs() < 1.0e-6);
        assert!((rd.node1_fb_gain - 0.5).abs() < 1.0e-3);

        let tq = TransportQuadF64 {
            delay_samples: [32.0, 48.0, 64.0, 96.0],
            g_loop: 0.65,
            lfo_rate_hz: 2.5,
            lfo_depths: [1.0, 2.0, 1.5, 0.5],
            ext_f32: true,
            ..TransportQuadF64::default()
        };
        let tqd = TransportQuadF64::from_wire(&tq.to_wire(false));
        assert!(tqd.ext_f32);
        assert!((tqd.g_loop - 0.65).abs() < 1.0e-6);
    }
}
