//! Double-precision (`f64`) universal `SONA v4.0` state container ([`SonaModelF64`]),
//! rate-ratio ZOH rescaling, causal quad cascade, stability clamping, wire quantization
//! snapping, and GPU/CPU [`dnam_kernels::CoreQuadV4ParamsStereo4`] packing.

pub(crate) mod cascade;
mod clamp_and_quant;
mod quads;
pub mod stage_latent;

pub use clamp_and_quant::{snap_model_fp16, snap_non_readout_fp16};
pub use quads::{
    CoreQuadF64, ErSparseBank8F64, FrontSvfF64, InterBlockTileF64, KautzPairF64,
    NUM_CORE_QUADS_ULTRA, NUM_FIR_TAPS_ULTRA, NUM_INTER_BLOCK_TILES_ULTRA, NUM_KAUTZ_PAIRS_ULTRA,
    NUM_TRANSPORT_QUADS_ULTRA, TierReadoutPrefixF64, TransportQuadF64,
};
pub use stage_latent::SonaStageLatentModsF64;

use dnam_kernels::{SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL, fp16_to_f32};
use dnam_vm::control::bus::load::wire_gra::decode_gra_weights;
use dnam_vm::control::{GraBaseWeights, GraTierProfile, GraUltraWeights, control_stride_for_rate};

use super::pass2_opt::op_t_quad::{
    CbLfoBindingCandidate, OpTCbLfoContext, match_op_t_lfo_lanes_to_control_bus,
};
use crate::control::clamp::{Phase1ClampOutput, StageStabilityConstraint};
use crate::control::cp1::Cp1WireBundle;
use crate::error::TrainError;
use crate::gpu::abi::QUAD_PARAMS_VEC4_STRIDE;
use crate::runner::pack_core_quad_params;

use clamp_and_quant::{clamp_model_stability_bounds, sanitize_clamp};

/// Complete universal 4-tier causally nested `SONA v4.0` model in host `binary64`.
#[derive(Clone, Debug)]
pub struct SonaModelF64 {
    /// Reference training sample rate in Hz (`48_000.0` canonical).
    pub sample_rate_hz: f64,
    /// 10 Ultra causally nested `CoreQuad` blocks (`0..4` Lite, `4..6` Full, `6..8` Pro, `8..10` Ultra).
    pub core_quads: [CoreQuadF64; NUM_CORE_QUADS_ULTRA],
    /// 37 inter-block coupling tile pairs (`0..5` Lite, `5..13` Full, `13..24` Pro, `24..37` Ultra).
    pub tiles: [InterBlockTileF64; NUM_INTER_BLOCK_TILES_ULTRA],
    /// `Op-N[Pre]` wet bitcrush depth `[0.0, 1.0]`.
    pub op_n_pre_gamma_bc: f64,
    /// `Op-N[Pre]` ZOH hold depth `[0.0, 0.9999]`.
    pub op_n_pre_zoh_hold_depth: f64,
    /// `Op-N[Pre]` quantizer depth `beta_q` (`[0.0, 16.0]`).
    pub op_n_pre_beta_q: f64,
    /// `Op-N[Pre]` v4 quantizer edge sharpness `kappa_h` (`[0.0, 1.0]`).
    pub op_n_pre_kappa_h: f64,
    /// Block-0 matched front linear SVF pre-banks `[Lite/Q0, Full/Q4, Ultra/Q8]`.
    pub front_svf: [FrontSvfF64; 3],
    /// Sparse 8-tap `2x2` MIMO early-reflection banks `[Lite, Full+]`.
    pub er_sparse: [ErSparseBank8F64; 2],
    /// Crossbar `Op-P` and `Op-T` feed gains `[op_p, op_t]`.
    pub crossbar_op_gains: [f64; 2],
    /// Top-of-frame `Q0.32` phasor frequencies in Hz `[4]`.
    pub phasor_freq_hz: [f64; 4],
    /// Initial `Q0.32` phasor carrier phases `[4]`.
    pub phasor_init_phase_q32: [u32; 4],
    /// Carrier 3-basis projection weights `[3][4]`.
    pub carrier_basis_w: [[f64; 4]; 3],
    /// Direct pre-convolver linear input residual bypass `[L, R]`.
    pub pre_conv_u_gain: [f64; 2],
    /// Direct pre-convolver high-pass residual gain `[L, R]`.
    pub pre_conv_hp_gain: [f64; 2],
    /// Direct post-convolver S2 linear gain `[L, R]`.
    pub direct_s2_u_gain: [f64; 2],
    /// Direct post-convolver S2 high-pass gain `[L, R]`.
    pub direct_s2_hp_gain: [f64; 2],
    /// Learned `48 kHz` `LinearReadout` leak pole `ro_pole_48k` (`[0.0, 0x3F7F_FFAC]`).
    pub ro_pole_48k: f64,
    /// `Op-T` `48 kHz` stereo wet DF-I DC blocker pole (`(0.8, 0x3F7F_FFAC]`, `5 Hz` default).
    pub dc_blocker_pole_5hz: f64,
    /// Ultra-nested Left readout row matrix `[40][12]` (Lite uses `0..16`, Full `0..24`, Pro `0..32`).
    pub w_ro: [[f64; 12]; 40],
    /// `ModalConvolver` Left early FIR (`128` taps).
    pub fir_l: [f64; NUM_FIR_TAPS_ULTRA],
    /// `ModalConvolver` Right early FIR (`128` taps).
    pub fir_r: [f64; NUM_FIR_TAPS_ULTRA],
    /// `ModalConvolver` Kautz shared-pole pairs (`32` pairs).
    pub kautz: [KautzPairF64; NUM_KAUTZ_PAIRS_ULTRA],
    /// Active Kautz pair count actually fitted (`<= 32`).
    pub active_kautz_pairs: usize,
    /// Active FIR tap count (`<= 128`).
    pub active_fir_taps: usize,
    /// `Op-T` transport quads `0..4`.
    pub transport_quads: [TransportQuadF64; NUM_TRANSPORT_QUADS_ULTRA],
    /// Per-tier output loudness calibration scalars `[Lite, Full, Pro, Ultra]`.
    pub tier_gain_trim: [f64; 4],
    /// Optional Phase-1 audited control space metadata.
    pub control_audit: Option<Phase1ClampOutput>,
    /// Optional fitted `CP1` + `"CEXT"` + `"TSYN"` control bus bundle.
    pub control_bus: Option<Cp1WireBundle>,
    /// Control-space stability specification captured during Phase-1 audit.
    pub stability_constraint: StageStabilityConstraint,
    /// Optional `SensoryQuad` parameters `[svf_g, rel, atk, k, kappa, in_l, in_r, vca_w]`.
    pub sense_svf_g: [f64; 4],
    /// `SensoryQuad` release poles.
    pub sense_lru_rel: [f64; 4],
    /// `SensoryQuad` attack poles.
    pub sense_lru_atk: [f64; 4],
    /// `SensoryQuad` SVF damping factors.
    pub sense_svf_k: [f64; 4],
    /// `SensoryQuad` ParaLRU kappa.
    pub sense_lru_kappa: [f64; 4],
    /// `SensoryQuad` input VCA weights.
    pub sense_vca_w: [f64; 4],
    /// `SensoryQuad` Left stereo key weights `[-4.0, 4.0]`.
    pub sense_in_l: [f64; 4],
    /// `SensoryQuad` Right stereo key weights `[-4.0, 4.0]`.
    pub sense_in_r: [f64; 4],
    /// `SensoryQuad` TPT-SVF low-pass weights `[-16.0, 16.0]`.
    pub sense_tone_lp: [f64; 4],
    /// `SensoryQuad` TPT-SVF band-pass weights `[-16.0, 16.0]`.
    pub sense_tone_bp: [f64; 4],
    /// `SensoryQuad` TPT-SVF high-pass weights `[-16.0, 16.0]`.
    pub sense_tone_hp: [f64; 4],
    /// `SensoryQuad` Log-Knee VCA threshold `theta_lin` (`>= 0.0`).
    pub sense_vca_theta_lin: f64,
    /// `SensoryQuad` Log-Knee VCA knee softness `c_knee` (`>= 1e-6`, `1.0` default).
    pub sense_vca_c_knee: f64,
    /// `SensoryQuad` Log-Knee VCA makeup `b_makeup` (`[-5.0, 4.0]` octaves).
    pub sense_vca_b_makeup: f64,
    /// `SensoryQuad` Log-Knee VCA slope `s_slope` (`[0.0, 4.0]`).
    pub sense_vca_s_slope: f64,
    /// `SensoryQuad` Log-Knee VCA level scale `l_scale` (`[-16.0, 16.0]`).
    pub sense_vca_l_scale: f64,
    /// `SensoryQuad` peak-vs-RMS detector mix (`[0.0, 1.0]`).
    pub sense_peak_rms_mix: f64,
    /// `Op-P` v4 `T1+` tracker lowpass pole `g_trk` (`[0.0, MAX_PARALRU_R]`).
    pub op_p_pole_trk: f64,
    /// `Op-P` v4 `T1+` subharmonic octave mix (`[-4.0, 4.0]`).
    pub op_p_alpha_oct: f64,
    /// `Op-P` v4 `T1+` second-octave mix (`[-4.0, 4.0]`).
    pub op_p_beta_oc2: f64,
    /// `Op-P` v4 `T1+` stereo two-band crossover mix (`[-4.0, 4.0]`).
    pub op_p_stereo_mix: f64,
    /// `Op-P` v4 `T1+` sub-band rect/soft-square mix (`[-4.0, 4.0]`).
    pub op_p_sub_band_mix: f64,
    /// Crossbar `Op-P` -> core weights `[10][4]`.
    pub op_p_to_core: [[f64; 4]; NUM_CORE_QUADS_ULTRA],
    /// Crossbar `Q0.32` phasor -> core drive weights `[10][4]`.
    pub phasor_to_core: [[f64; 4]; NUM_CORE_QUADS_ULTRA],
    /// Crossbar `Opt` -> `[L, R]` direct matrix `[16][2]`.
    pub opt_to_lr: [[f64; 2]; 16],
    /// Stereo phasor carrier offsets in `[-pi, pi]`.
    pub phasor_stereo_phase: [f64; 4],
    /// Stage-level `Op-T` dry pass-through mix `[-2.0, 2.0]` (`1.0` canonical).
    pub tank_dry_mix: f64,
    /// Legacy tier-oversampling parsimony flag (`SONA v4.0` executes all tiers at `2×` `HbFir15`).
    pub oversample_upper_tiers_2x: bool,
    /// Independent Pass-3 per-tier readout + convolver prefix overrides `[Lite..Ultra]`.
    pub tier_overrides: [Option<Box<TierReadoutPrefixF64>>; 4],
    /// Per-tier flags indicating whether `SONA_META_CONVOLVER_PREFIX_OVERRIDES` is needed.
    pub prefix_override_needed: [bool; 4],
    /// Trainable `stage_latent_mods_fp16`, `stage_latent_ctrl_ultra_fp16`, and
    /// `stage_latent_mods_fp16` / `stage_latent_ctrl_ultra_fp16` sensitivity tables.
    pub stage_latent_mods: SonaStageLatentModsF64,
    /// Runtime-only `SensoryQuad` slot-30 threshold bias (`[-1.0, 1.0]`, not wire-serialized).
    pub sense_vca_bias: f64,
    /// Runtime-only `Op-T` slot-15 wet scaling (`[0.0, 2.0]`, `1.0` default, not wire-serialized).
    pub op_t_wet_scale: f64,
}

impl Default for SonaModelF64 {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl SonaModelF64 {
    /// Initializes a zero-DC neutral black-box `SonaModelF64` at `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: f64) -> Self {
        let sr = sanitize_clamp(sample_rate_hz, 44_100.0, 192_000.0, 48_000.0);
        Self {
            sample_rate_hz: sr,
            core_quads: [CoreQuadF64::default(); NUM_CORE_QUADS_ULTRA],
            tiles: [InterBlockTileF64::default(); NUM_INTER_BLOCK_TILES_ULTRA],
            op_n_pre_gamma_bc: 0.0,
            op_n_pre_zoh_hold_depth: 0.0,
            op_n_pre_beta_q: 0.0,
            op_n_pre_kappa_h: 0.0,
            front_svf: [FrontSvfF64::default(); 3],
            er_sparse: [ErSparseBank8F64::default(); 2],
            crossbar_op_gains: [0.0; 2],
            phasor_freq_hz: [0.0; 4],
            phasor_init_phase_q32: [0; 4],
            carrier_basis_w: [[0.0; 4]; 3],
            pre_conv_u_gain: [0.0; 2],
            pre_conv_hp_gain: [0.0; 2],
            direct_s2_u_gain: [1.0, 1.0],
            direct_s2_hp_gain: [0.0; 2],
            ro_pole_48k: 0.0,
            dc_blocker_pole_5hz: f64::from(dnam_vm::math::TANK_DC_BLOCKER_48K_F32),
            w_ro: [[0.0; 12]; 40],
            fir_l: [0.0; NUM_FIR_TAPS_ULTRA],
            fir_r: [0.0; NUM_FIR_TAPS_ULTRA],
            kautz: [KautzPairF64::default(); NUM_KAUTZ_PAIRS_ULTRA],
            active_kautz_pairs: 0,
            active_fir_taps: 0,
            transport_quads: [TransportQuadF64::default(); NUM_TRANSPORT_QUADS_ULTRA],
            tier_gain_trim: [1.0; 4],
            control_audit: None,
            control_bus: None,
            stability_constraint: StageStabilityConstraint::default(),
            sense_svf_g: [0.25; 4],
            sense_lru_rel: [0.995; 4],
            sense_lru_atk: [0.25; 4],
            sense_svf_k: [core::f64::consts::FRAC_1_SQRT_2; 4],
            sense_lru_kappa: [0.0; 4],
            sense_vca_w: [0.0; 4],
            sense_in_l: [0.5; 4],
            sense_in_r: [0.5; 4],
            sense_tone_lp: [1.0; 4],
            sense_tone_bp: [0.0; 4],
            sense_tone_hp: [0.0; 4],
            sense_vca_theta_lin: 0.0,
            sense_vca_c_knee: 1.0,
            sense_vca_b_makeup: 0.0,
            sense_vca_s_slope: 0.0,
            sense_vca_l_scale: 0.0,
            sense_peak_rms_mix: 0.0,
            op_p_pole_trk: 0.0,
            op_p_alpha_oct: 0.0,
            op_p_beta_oc2: 0.0,
            op_p_stereo_mix: 0.0,
            op_p_sub_band_mix: 0.0,
            op_p_to_core: [[0.0; 4]; NUM_CORE_QUADS_ULTRA],
            phasor_to_core: [[0.0; 4]; NUM_CORE_QUADS_ULTRA],
            opt_to_lr: [[0.0; 2]; 16],
            phasor_stereo_phase: [0.0; 4],
            tank_dry_mix: 1.0,
            oversample_upper_tiers_2x: true,
            tier_overrides: [None, None, None, None],
            prefix_override_needed: [false; 4],
            stage_latent_mods: SonaStageLatentModsF64::default(),
            sense_vca_bias: 0.0,
            op_t_wet_scale: 1.0,
        }
    }

    /// Packs the first `num_quads` `CoreQuad` blocks into flat `[[f32; 4]]` runner parameter buffers,
    /// masking `SVF_K_NL` to zero on linear Blocks `1..=3`.
    pub fn pack_core_quads_for_runner(
        &self,
        num_quads: usize,
    ) -> Result<Vec<[f32; 4]>, TrainError> {
        if num_quads > NUM_CORE_QUADS_ULTRA {
            return Err(TrainError::InvalidDimensions {
                context: "SonaModelF64::pack_core_quads_for_runner",
                expected: NUM_CORE_QUADS_ULTRA,
                actual: num_quads,
            });
        }
        let mut flat = Vec::with_capacity(num_quads * QUAD_PARAMS_VEC4_STRIDE);
        for (q_idx, q) in self.core_quads[..num_quads].iter().enumerate() {
            let block_idx = SONA_V4_CORE_QUAD_BLOCK_AND_LOCAL[q_idx].0 as u32;
            flat.extend_from_slice(&pack_core_quad_params(
                &q.to_v4_kernel_params_for_block(block_idx),
            ));
        }
        Ok(flat)
    }

    /// Clamps learned `ro_pole_48k`, `CoreQuad` poles/drives/`svf_k_nl`, `Op-N[Pre]`, `Op-T` delays &
    /// `scat_psi`, `Kautz` poles, `w_ro`/`fir`, and `tier_gain_trim` cleanly onto `dnam-vm` invariants.
    pub fn clamp_all_stability_bounds(&mut self, crossbar_coupled: bool) {
        clamp_model_stability_bounds(self, crossbar_coupled);
    }

    /// Extracts `ControlBus` Quad-LFO frequencies (`Hz`), Chebyshev-2 skews, and `3 kHz` control
    /// stride for bound `Op-T` lane evaluation (`lfo_lane_src[k] in 1..=4`).
    #[must_use]
    pub fn extract_cb_lfo_context(&self) -> OpTCbLfoContext {
        let Some(ref cb) = self.control_bus else {
            return OpTCbLfoContext::default();
        };
        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        let _ = decode_gra_weights(
            &cb.arena0_cb,
            Some(&cb.arena3_cb),
            &cb.cp1_overflow,
            &mut gra_base,
            &mut gra_ultra,
            &mut has_ultra,
        );
        let quad_active = gra_base.active && gra_base.dyn_gate.quad_lfo_active;
        let rad_to_hz = 48_000.0_f64 / (core::f64::consts::TAU * 16.0);
        let mut trains = [
            cb.arena0_cb.lfo_dphi_train[0].get(),
            cb.arena0_cb.lfo_dphi_train[1].get(),
            0.0_f32,
            0.0_f32,
        ];
        let mut skews = [
            fp16_to_f32(cb.arena0_cb.lfo_skew_fp16[0].get()),
            fp16_to_f32(cb.arena0_cb.lfo_skew_fp16[1].get()),
            0.0_f32,
            0.0_f32,
        ];
        let active_mask = if quad_active {
            trains[2] = gra_base.dyn_gate.lfo_dphi_train_ext[0];
            trains[3] = gra_base.dyn_gate.lfo_dphi_train_ext[1];
            skews[2] = gra_base.dyn_gate.lfo_skew_ext[0];
            skews[3] = gra_base.dyn_gate.lfo_skew_ext[1];
            gra_base.dyn_gate.lfo_active_mask
        } else {
            0x03
        };
        let mut lfo_base_hz = [0.0_f64; 4];
        let mut lfo_skew = [0.0_f64; 4];
        for j in 0..4 {
            if (active_mask & (1 << j)) != 0 && trains[j].is_finite() && trains[j] > 0.0 {
                lfo_base_hz[j] = (f64::from(trains[j]) * rad_to_hz).clamp(0.0, 16.0);
            }
            if skews[j].is_finite() {
                lfo_skew[j] = f64::from(skews[j]).clamp(-1.0, 1.0);
            }
        }
        let has_controls = self
            .control_audit
            .as_ref()
            .is_some_and(|a| !a.wire_descriptors.is_empty());
        let any_lfo = lfo_base_hz.iter().any(|&f| f > 0.0);
        let sr_f32 = if self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0 {
            self.sample_rate_hz as f32
        } else {
            48_000.0
        };
        let ctrl_stride_frames = if quad_active || gra_base.active || has_controls || any_lfo {
            control_stride_for_rate(sr_f32) as usize
        } else {
            0
        };
        OpTCbLfoContext {
            lfo_base_hz,
            lfo_skew,
            ctrl_stride_frames,
        }
    }

    /// Extracts `ControlBus` LFO candidates (`0..4`) with eligibility flags indicating whether
    /// each LFO drives SVF/AM/`g_edge` modulation rows or undergoes speed-switch inertia.
    #[must_use]
    pub fn extract_cb_lfo_binding_candidates(&self) -> [CbLfoBindingCandidate; 4] {
        let ctx = self.extract_cb_lfo_context();
        let Some(ref cb) = self.control_bus else {
            return [CbLfoBindingCandidate::default(); 4];
        };
        let mut gra_base = GraBaseWeights::zeros(GraTierProfile::Lite);
        let mut gra_ultra = GraUltraWeights::zeros(GraTierProfile::Ultra);
        let mut has_ultra = false;
        let _ = decode_gra_weights(
            &cb.arena0_cb,
            Some(&cb.arena3_cb),
            &cb.cp1_overflow,
            &mut gra_base,
            &mut gra_ultra,
            &mut has_ultra,
        );
        let mut out = [CbLfoBindingCandidate::default(); 4];
        for j in 0..4 {
            out[j].freq_hz = ctx.lfo_base_hz[j];
            if ctx.lfo_base_hz[j] <= 0.0 {
                continue;
            }
            let mut eligible = false;
            if gra_base.active {
                let dg = &gra_base.dyn_gate;
                if dg.log_inertia_active
                    && (dg.lfo_alpha_up_3k[j] < 1.0 - 1.0e-6
                        || dg.lfo_alpha_dn_3k[j] < 1.0 - 1.0e-6)
                {
                    eligible = true;
                }
                let svf_am_gedge_rows = (0..=1).chain(31..=32).chain(33..41).chain(45..51);
                for row in svf_am_gedge_rows {
                    if j < 2 {
                        let c0 = 2 * j;
                        if dg.dyn_to_out[row][c0].abs() > 1.0e-7
                            || dg.dyn_to_out[row][c0 + 1].abs() > 1.0e-7
                        {
                            eligible = true;
                            break;
                        }
                    } else if dg.quad_lfo_active {
                        let c0 = 2 * (j - 2);
                        if dg.dyn_to_out_lfo_ext[row][c0].abs() > 1.0e-7
                            || dg.dyn_to_out_lfo_ext[row][c0 + 1].abs() > 1.0e-7
                        {
                            eligible = true;
                            break;
                        }
                    }
                }
            } else if j < 2 {
                let c0 = 8 + 2 * j;
                for &row in &[0_usize, 1] {
                    if cb.arena0_cb.w_ctrl[row][c0].get().abs() > 1.0e-7
                        || cb.arena0_cb.w_ctrl[row][c0 + 1].get().abs() > 1.0e-7
                    {
                        eligible = true;
                        break;
                    }
                }
            }
            out[j].eligible_for_op_t_binding = eligible;
        }
        out
    }

    /// Automatically matches unbound `Op-T` LFO lanes (`lfo_lane_src_packed == 0`) against
    /// eligible `ControlBus` LFOs within `0.08 Hz` (`OP_T_CB_LFO_MATCH_TOL_HZ`).
    pub fn bind_op_t_lfo_lanes_to_control_bus(&mut self) -> [u16; NUM_TRANSPORT_QUADS_ULTRA] {
        let candidates = self.extract_cb_lfo_binding_candidates();
        let mut packed_out = [0_u16; NUM_TRANSPORT_QUADS_ULTRA];
        for (q, tq) in self.transport_quads.iter_mut().enumerate() {
            if tq.lfo_lane_src_packed == 0 {
                packed_out[q] = match_op_t_lfo_lanes_to_control_bus(tq, &candidates);
            } else {
                tq.lfo_lane_src_packed =
                    TransportQuadF64::sanitize_lfo_lane_src_packed(tq.lfo_lane_src_packed);
                packed_out[q] = tq.lfo_lane_src_packed;
            }
        }
        packed_out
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
    use crate::control::stability::MAX_RO_POLE_48K_F64;
    use crate::gpu::abi::quad_param_slots;
    use dnam_kernels::{MAX_SVF_K_NL, MIN_TPT_G, TANK_MAX_G_LIN_F32};

    #[test]
    fn test_sona_model_zoh_rescaling_packing_and_clamps() {
        let mut model = SonaModelF64::new(48_000.0);
        model.core_quads[0].svf_g = [0.25; 4];
        model.core_quads[0].lru_alpha_rel = [0.995; 4];
        model.core_quads[0].svf_k_nl = [0.85, 0.25, 0.0, 2.5];
        model.core_quads[1].svf_k_nl = [3.5; 4];
        let zoh_1x = model.core_quads[0].rescaled_1x_zoh(2.0);
        assert!(zoh_1x.lru_alpha_rel[0] < model.core_quads[0].lru_alpha_rel[0]);
        assert!(zoh_1x.svf_g[0] > 0.0 && zoh_1x.svf_g[0].is_finite());

        let rho_2x = model.core_quads[0].rescaled_for_rho(0.5);
        assert!(rho_2x.lru_alpha_rel[0] > model.core_quads[0].lru_alpha_rel[0]);
        assert!(rho_2x.svf_g[0] < model.core_quads[0].svf_g[0]);

        let packed = model.pack_core_quads_for_runner(4).unwrap();
        assert_eq!(packed.len(), 4 * QUAD_PARAMS_VEC4_STRIDE);
        assert_eq!(packed[quad_param_slots::SVF_K_NL], [0.85, 0.25, 0.0, 2.5]);
        assert_eq!(
            packed[QUAD_PARAMS_VEC4_STRIDE + quad_param_slots::SVF_K_NL],
            [0.0; 4]
        );

        model.ro_pole_48k = 1.0;
        model.transport_quads[0].delay_samples[0] = 1.0;
        model.transport_quads[0].g_loop = 0.9999;
        model.transport_quads[0].scat_psi = 10.0;
        model.core_quads[0].svf_g[0] = f64::NAN;
        model.core_quads[0].svf_g[1] = 1.0e-9;
        model.core_quads[0].svf_k_nl[0] = 99.0;
        model.tank_dry_mix = f64::NAN;
        model.clamp_all_stability_bounds(true);
        assert_eq!(model.ro_pole_48k, MAX_RO_POLE_48K_F64);
        assert_eq!(model.transport_quads[0].delay_samples[0], 5.0);
        assert_eq!(
            model.transport_quads[0].g_loop,
            f64::from(TANK_MAX_G_LIN_F32)
        );
        assert_eq!(model.transport_quads[0].scat_psi, core::f64::consts::PI);
        assert_eq!(model.core_quads[0].svf_g[0], 0.125);
        assert_eq!(model.core_quads[0].svf_g[1], f64::from(MIN_TPT_G));
        assert_eq!(model.core_quads[0].svf_k_nl[0], f64::from(MAX_SVF_K_NL));
        assert_eq!(model.core_quads[1].svf_k_nl, [0.0; 4]);
        assert_eq!(model.tank_dry_mix, 1.0);
    }

    #[test]
    fn test_auto_bind_op_t_lfo_lanes_to_control_bus_and_wire_canon() {
        use crate::control::gra::model::{GraParams, GraTierProfile};
        use crate::control::gra::wire::pack_gra_into_wire;
        use crate::solver::pass5_emit::{
            Pass5EmitConfig, decode_dnam_bin_to_model, encode_model_to_dnam_bin,
        };
        use dnam_kernels::f32_to_fp16;
        use dnam_vm::bin::{Arena0ControlBusWire, Arena3ControlBusWire};
        use zerocopy::FromZeros;
        use zerocopy::byteorder::little_endian::{F32, U16};

        let mut gra = GraParams::zeros(GraTierProfile::Lite, 4);
        gra.dyn_gate.quad_lfo_active = true;
        gra.dyn_gate.log_inertia_active = true;
        gra.dyn_gate.lfo_active_mask = 0x0F;
        gra.dyn_gate.lfo_alpha_up_3k = [0.5, 1.0, 0.25, 1.0];
        gra.dyn_gate.lfo_alpha_dn_3k = [0.5, 1.0, 0.25, 1.0];
        let hz_to_dphi = |hz: f64| -> f64 { hz * core::f64::consts::TAU * 16.0 / 48_000.0 };
        gra.dyn_gate.lfo_dphi_train_ext = [hz_to_dphi(3.2), hz_to_dphi(7.5)];
        gra.dyn_gate.lfo_skew_ext = [0.4, -0.35];
        // LFO 0 modulates SVF (row 0); LFO 2 has inertia (< 1.0); LFO 1 & 3 are ineligible.
        gra.dyn_gate.dyn_to_out[0][0] = 0.25;

        let mut a0_cb = Arena0ControlBusWire::new_zeroed();
        a0_cb.lfo_dphi_train = [
            F32::new(hz_to_dphi(1.4) as f32),
            F32::new(hz_to_dphi(5.0) as f32),
        ];
        a0_cb.lfo_skew_fp16 = [U16::new(f32_to_fp16(0.25)), U16::new(f32_to_fp16(0.0))];
        let mut a3_cb = Arena3ControlBusWire::new_zeroed();
        let mut overflow = Vec::new();
        pack_gra_into_wire(Some(&gra), None, &mut a0_cb, &mut a3_cb, &mut overflow).unwrap();

        let mut model = SonaModelF64::new(48_000.0);
        model.control_bus = Some(crate::control::cp1::Cp1WireBundle {
            arena0_cb: a0_cb,
            arena3_cb: a3_cb,
            tsyn: Vec::new(),
            cp1_overflow: overflow,
            contributor_count: 0,
            distinct_controls: 0,
        });
        // Lane 0: 1.44 Hz (within 0.08 Hz of LFO 0 = 1.4 Hz, eligible) -> bind 1
        // Lane 1: 5.0 Hz (matches LFO 1, NOT eligible) -> stay local 0
        // Lane 2: 3.16 Hz (within 0.08 Hz of LFO 2 = 3.2 Hz, eligible via inertia) -> bind 3
        // Lane 3: 7.5 Hz (matches LFO 3, NOT eligible) -> stay local 0
        model.transport_quads[0].lfo_rate_hz = 7.5;
        model.transport_quads[0].lfo_rate_ratio = [1.44 / 7.5, 5.0 / 7.5, 3.16 / 7.5, 1.0];
        model.transport_quads[0].lfo_depths = [2.0; 4];

        let packed = model.bind_op_t_lfo_lanes_to_control_bus();
        // Nibbles: lane 0 = 1, lane 1 = 0, lane 2 = 3, lane 3 = 0 => 0x0301
        assert_eq!(packed[0], 0x0301);
        assert_eq!(model.transport_quads[0].lfo_rate_ratio[0], 1.0);
        assert_eq!(model.transport_quads[0].lfo_rate_ratio[2], 1.0);

        let bin = encode_model_to_dnam_bin(&model, Pass5EmitConfig::default()).unwrap();
        let decoded = decode_dnam_bin_to_model(&bin).unwrap();
        assert_eq!(decoded.transport_quads[0].lfo_lane_src_packed, 0x0301);
        // Local lanes canonicalized: max(5.0, 7.5) = 7.5 Hz, ratio[1] = 5.0 / 7.5, ratio[3] = 1.0.
        assert!((decoded.transport_quads[0].lfo_rate_hz - 7.5).abs() < 1.0e-5);
        assert!((decoded.transport_quads[0].lfo_rate_ratio[1] - (5.0 / 7.5)).abs() < 1.0e-3);
        assert!((decoded.transport_quads[0].lfo_rate_ratio[3] - 1.0).abs() < 1.0e-3);
    }
}
