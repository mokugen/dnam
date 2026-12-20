//! Decoding, odd-parity single-lane classification, intra-tier strip remapping, and canonical
//! BIBO delta bounds for [`AfarsTargetId`] (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::f32::consts::PI;

use dnam_kernels::SONA_V5_MAX_STRIPS;

use super::{
    AfarsTargetId, AfarsTargetKind, LANE_D_B_DYN, LANE_D_BETA_RECT, LANE_D_BETA_SIGNED,
    LANE_D_LOG2_TAU_ATK, LANE_D_LOG2_TAU_REL, LANE_D_STEREO_LINK, LANE_D_VCA_B_MAKEUP,
    LANE_D_VCA_SLOPE, LANE_D_VCA_THRESHOLD, LANE_D_W_P, LANE_GLOBAL_D0_SENSE_VCA_LOG_BIAS,
    LANE_GLOBAL_DYN_GATE_CH, LANE_GLOBAL_END, LANE_GLOBAL_G_DI_L, LANE_GLOBAL_G_DI_R,
    LANE_GLOBAL_HWY_INTERTIER, LANE_GLOBAL_HWY_VT_RETURN, LANE_GLOBAL_LFO_RATE_DELTA,
    LANE_GLOBAL_LFO_SKEW_DELTA, LANE_GLOBAL_P_PHASOR_RATE_OCT, LANE_GLOBAL_Q_BETA_Q,
    LANE_GLOBAL_Q_GAMMA_BC, LANE_GLOBAL_Q_ZOH_HOLD_DEPTH, LANE_GLOBAL_REFL_GAIN_MOD,
    LANE_GLOBAL_SLOT31_L, LANE_GLOBAL_SLOT31_R, LANE_L_C_BP, LANE_L_C_LP, LANE_L_C_U,
    LANE_L_ENV_W_G, LANE_L_ENV_W_K, LANE_L_K, LANE_L_LOG2_FC, LANE_L_P_W_G, LANE_OPT_BASE,
    LANE_OPT_M_TAP_BASE, LANE_REFL_BANK_GAIN_MOD, LANE_REFL_DAMP_LOG2_FC, LANE_REFL_GAIN_L,
    LANE_REFL_GAIN_R, LANE_S_G_EVEN, LANE_S_LIN_MIX, LANE_S_LOG2_DRIVE, LANE_S_WF_MIX,
    LANE_STRIP_HWY_INTERTIER, LANE_STRIP_HWY_VT_RETURN, LANE_STRIP_LOG2_GAIN, OpTQuadParam,
    PooledQParam, ReflTapParam, StripDParam, StripLParam, StripSParam, strip_owner_tier,
};

impl AfarsTargetId {
    /// Decodes a packed [`AfarsTargetId`] back into its canonical [`AfarsTargetKind`],
    /// returning `None` for invalid `owner_tier`, `unit`, or `param_lane` combinations.
    #[inline]
    #[must_use]
    pub const fn decode(self) -> Option<AfarsTargetKind> {
        let tier = self.owner_tier();
        let unit = self.unit();
        let pl = self.param_lane();
        if pl == 0 {
            return None;
        }
        if pl <= LANE_STRIP_HWY_VT_RETURN {
            if strip_owner_tier(unit as usize) != tier {
                return None;
            }
            return Self::decode_strip_lane(unit, pl);
        }
        if pl >= LANE_REFL_GAIN_L && pl <= LANE_REFL_BANK_GAIN_MOD {
            if unit >= 4 || tier != unit {
                return None;
            }
            return if pl < LANE_REFL_GAIN_R {
                Some(AfarsTargetKind::ReflTap {
                    bank: unit,
                    tap: (pl - LANE_REFL_GAIN_L) as u8,
                    param: ReflTapParam::GainL,
                })
            } else if pl < LANE_REFL_DAMP_LOG2_FC {
                Some(AfarsTargetKind::ReflTap {
                    bank: unit,
                    tap: (pl - LANE_REFL_GAIN_R) as u8,
                    param: ReflTapParam::GainR,
                })
            } else if pl < LANE_REFL_BANK_GAIN_MOD {
                Some(AfarsTargetKind::ReflTap {
                    bank: unit,
                    tap: (pl - LANE_REFL_DAMP_LOG2_FC) as u8,
                    param: ReflTapParam::DampLog2Fc,
                })
            } else {
                Some(AfarsTargetKind::ReflBankGain { bank: unit })
            };
        }
        if pl >= LANE_OPT_BASE && pl < LANE_OPT_M_TAP_BASE + 4 {
            if unit >= 4 || tier != unit {
                return None;
            }
            let off = pl - LANE_OPT_BASE;
            let param = match off {
                0 => OpTQuadParam::DelayOct,
                1 => OpTQuadParam::DelaySamp,
                2 => OpTQuadParam::GLoop,
                3 => OpTQuadParam::FbPsi,
                4 => OpTQuadParam::WetScale,
                5 => OpTQuadParam::FreezeMix,
                6 => OpTQuadParam::RampRateHz,
                7 => OpTQuadParam::LfoRateHz,
                8 => OpTQuadParam::LfoDepthOct,
                9 => OpTQuadParam::DampPole,
                10 => OpTQuadParam::InputGainOct,
                11 => OpTQuadParam::WindowDepth,
                12 => OpTQuadParam::AllpassG,
                13 => OpTQuadParam::RampSpanOct,
                14..=17 => OpTQuadParam::MTap((off - 14) as u8),
                _ => return None,
            };
            return Some(AfarsTargetKind::OpTQuad { quad: unit, param });
        }
        if pl >= LANE_GLOBAL_G_DI_L && pl < LANE_GLOBAL_END {
            if tier != 0 || unit != 0 {
                return None;
            }
            return Self::decode_global_lane(pl);
        }
        None
    }

    const fn decode_global_lane(pl: u16) -> Option<AfarsTargetKind> {
        match pl {
            LANE_GLOBAL_G_DI_L => Some(AfarsTargetKind::GDi { ch: 0 }),
            LANE_GLOBAL_G_DI_R => Some(AfarsTargetKind::GDi { ch: 1 }),
            LANE_GLOBAL_SLOT31_L => Some(AfarsTargetKind::Slot31 { ch: 0 }),
            LANE_GLOBAL_SLOT31_R => Some(AfarsTargetKind::Slot31 { ch: 1 }),
            LANE_GLOBAL_D0_SENSE_VCA_LOG_BIAS => Some(AfarsTargetKind::D0SenseVcaLogBias),
            LANE_GLOBAL_HWY_INTERTIER => Some(AfarsTargetKind::GlobalHighwayIntertier),
            LANE_GLOBAL_HWY_VT_RETURN => Some(AfarsTargetKind::GlobalHighwayVtReturn),
            LANE_GLOBAL_REFL_GAIN_MOD => Some(AfarsTargetKind::GlobalReflGainMod),
            LANE_GLOBAL_Q_GAMMA_BC => Some(AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            }),
            LANE_GLOBAL_Q_ZOH_HOLD_DEPTH => Some(AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            }),
            LANE_GLOBAL_Q_BETA_Q => Some(AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            }),
            LANE_GLOBAL_P_PHASOR_RATE_OCT => Some(AfarsTargetKind::PooledPPhasorRateOct),
            x if x >= LANE_GLOBAL_LFO_RATE_DELTA && x < LANE_GLOBAL_LFO_SKEW_DELTA => {
                Some(AfarsTargetKind::LfoRateDelta {
                    lfo: (x - LANE_GLOBAL_LFO_RATE_DELTA) as u8,
                })
            }
            x if x >= LANE_GLOBAL_LFO_SKEW_DELTA && x < LANE_GLOBAL_DYN_GATE_CH => {
                Some(AfarsTargetKind::LfoSkewDelta {
                    lfo: (x - LANE_GLOBAL_LFO_SKEW_DELTA) as u8,
                })
            }
            x if x >= LANE_GLOBAL_DYN_GATE_CH && x < LANE_GLOBAL_END => {
                Some(AfarsTargetKind::DynGateCh {
                    ch: (x - LANE_GLOBAL_DYN_GATE_CH) as u8,
                })
            }
            _ => None,
        }
    }

    const fn decode_strip_lane(strip: u8, pl: u16) -> Option<AfarsTargetKind> {
        if pl < LANE_S_LOG2_DRIVE {
            let (base, stage_bias, param) = if pl < LANE_L_K {
                (LANE_L_LOG2_FC, 0_u8, StripLParam::Log2Fc)
            } else if pl < LANE_L_C_LP {
                (LANE_L_K, 0, StripLParam::K)
            } else if pl < LANE_L_C_BP {
                (LANE_L_C_LP, 0, StripLParam::CLp)
            } else if pl < LANE_L_C_U {
                (LANE_L_C_BP, 0, StripLParam::CBp)
            } else if pl < LANE_L_ENV_W_G {
                (LANE_L_C_U, 0, StripLParam::CU)
            } else if pl < LANE_L_ENV_W_K {
                (LANE_L_ENV_W_G, 1, StripLParam::EnvWG)
            } else if pl < LANE_L_P_W_G {
                (LANE_L_ENV_W_K, 1, StripLParam::EnvWK)
            } else {
                (LANE_L_P_W_G, 0, StripLParam::PWG)
            };
            let off = pl - base;
            return Some(AfarsTargetKind::StripL {
                strip,
                stage: stage_bias + (off >> 2) as u8,
                lane: (off & 3) as u8,
                param,
            });
        }
        if pl < LANE_D_VCA_SLOPE {
            let (base, param) = if pl < LANE_S_G_EVEN {
                (LANE_S_LOG2_DRIVE, StripSParam::Log2Drive)
            } else if pl < LANE_S_WF_MIX {
                (LANE_S_G_EVEN, StripSParam::GEven)
            } else if pl < LANE_S_LIN_MIX {
                (LANE_S_WF_MIX, StripSParam::WfMix)
            } else {
                (LANE_S_LIN_MIX, StripSParam::LinMix)
            };
            let off = pl - base;
            return Some(AfarsTargetKind::StripS {
                strip,
                cell: (off >> 2) as u8,
                lane: (off & 3) as u8,
                param,
            });
        }
        if pl < LANE_STRIP_LOG2_GAIN {
            let (base, param) = if pl < LANE_D_VCA_THRESHOLD {
                (LANE_D_VCA_SLOPE, StripDParam::VcaSlope)
            } else if pl < LANE_D_VCA_B_MAKEUP {
                (LANE_D_VCA_THRESHOLD, StripDParam::VcaThreshold)
            } else if pl < LANE_D_B_DYN {
                (LANE_D_VCA_B_MAKEUP, StripDParam::VcaBMakeup)
            } else if pl < LANE_D_BETA_SIGNED {
                (LANE_D_B_DYN, StripDParam::BDyn)
            } else if pl < LANE_D_BETA_RECT {
                (LANE_D_BETA_SIGNED, StripDParam::BetaSigned)
            } else if pl < LANE_D_STEREO_LINK {
                (LANE_D_BETA_RECT, StripDParam::BetaRect)
            } else if pl < LANE_D_W_P {
                (LANE_D_STEREO_LINK, StripDParam::StereoLink)
            } else if pl < LANE_D_LOG2_TAU_ATK {
                (LANE_D_W_P, StripDParam::WP)
            } else if pl < LANE_D_LOG2_TAU_REL {
                (LANE_D_LOG2_TAU_ATK, StripDParam::Log2TauAtk)
            } else {
                (LANE_D_LOG2_TAU_REL, StripDParam::Log2TauRel)
            };
            let off = pl - base;
            return Some(AfarsTargetKind::StripD {
                strip,
                cell: (off >> 2) as u8,
                lane: (off & 3) as u8,
                param,
            });
        }
        match pl {
            LANE_STRIP_LOG2_GAIN => Some(AfarsTargetKind::StripLog2Gain { strip }),
            LANE_STRIP_HWY_INTERTIER => Some(AfarsTargetKind::StripHighwayIntertier { strip }),
            LANE_STRIP_HWY_VT_RETURN => Some(AfarsTargetKind::StripHighwayVtReturn { strip }),
            _ => None,
        }
    }

    /// Returns `true` iff this target ID addresses a valid physical `SONA v5.0` parameter.
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.decode().is_some()
    }

    /// Returns `true` iff this target addresses a static-only dynamic-plane control parameter
    /// (`LFO_RATE_DELTA`, `LFO_SKEW_DELTA`, or `DYN_GATE_CH`) that cannot be driven by `dyn_terms`.
    #[inline]
    #[must_use]
    pub const fn is_dynamic_control_target(self) -> bool {
        matches!(
            self.decode(),
            Some(
                AfarsTargetKind::LfoRateDelta { .. }
                    | AfarsTargetKind::LfoSkewDelta { .. }
                    | AfarsTargetKind::DynGateCh { .. }
            )
        )
    }

    /// Returns `true` iff this target addresses a strip parameter (`unit = strip_idx in 0..8`).
    #[inline]
    #[must_use]
    pub const fn is_strip_target(self) -> bool {
        let pl = self.param_lane();
        pl >= LANE_L_LOG2_FC && pl <= LANE_STRIP_HWY_VT_RETURN
    }

    /// Returns `Some((strip, lane))` iff this target is a sign-odd single-lane strip parameter
    /// (`D_c.b_dyn`, `D_c.beta_signed`, or `S_c.g_even`) whose `AFARS` coefficients must toggle
    /// sign bit `0x8000` under `0-ULP` signed-permutation strip gauging
    /// (`ref[sec.watermark.reciprocal-gauge]`).
    #[inline]
    #[must_use]
    pub const fn odd_parity_strip_lane(self) -> Option<(usize, usize)> {
        match self.decode() {
            Some(AfarsTargetKind::StripS {
                strip,
                lane,
                param: StripSParam::GEven,
                ..
            })
            | Some(AfarsTargetKind::StripD {
                strip,
                lane,
                param: StripDParam::BDyn | StripDParam::BetaSigned,
                ..
            }) => Some((strip as usize, lane as usize)),
            _ => None,
        }
    }

    /// Remaps `unit` for an intra-tier strip permutation (`2 <-> 3` or `4..7`) while preserving
    /// `owner_tier` and `param_lane` (`ref[sec.watermark.reciprocal-gauge]`).
    #[inline]
    #[must_use]
    pub const fn with_remapped_strip(self, strip_perm: &[u8; SONA_V5_MAX_STRIPS]) -> Self {
        if !self.is_strip_target() {
            return self;
        }
        let old_strip = self.unit() as usize;
        if old_strip >= SONA_V5_MAX_STRIPS {
            return self;
        }
        let new_strip = strip_perm[old_strip];
        Self::pack(
            strip_owner_tier(new_strip as usize),
            new_strip,
            self.param_lane(),
        )
    }

    /// Returns `true` iff this target addresses `LFO_SKEW_DELTA[0..4]` or `DYN_GATE_CH[0..12]`.
    #[inline(always)]
    #[must_use]
    pub const fn is_lfo_skew_or_dyn_gate(self) -> bool {
        let pl = self.param_lane();
        self.owner_tier() == 0
            && self.unit() == 0
            && pl >= LANE_GLOBAL_LFO_SKEW_DELTA
            && pl < LANE_GLOBAL_END
    }

    /// Returns canonical `SONA v5.0` BIBO delta bounds `(min, max)` for this target
    /// (`ref[dsp.ctrl.dispatch.matrix]`, `ref[train.audit.phase1.clamp-stability]`).
    #[inline]
    #[must_use]
    pub const fn canonical_delta_bounds(self, min_tau_samp: f32) -> (f32, f32) {
        match self.decode() {
            Some(kind) => Self::canonical_delta_bounds_for_kind(kind, min_tau_samp),
            None => (0.0, 0.0),
        }
    }

    /// Returns canonical `SONA v5.0` BIBO delta bounds `(min, max)` for an already-decoded
    /// [`AfarsTargetKind`] without re-decoding the packed target ID.
    #[inline]
    #[must_use]
    pub const fn canonical_delta_bounds_for_kind(
        kind: AfarsTargetKind,
        min_tau_samp: f32,
    ) -> (f32, f32) {
        let floor = if min_tau_samp > 4.0 {
            min_tau_samp
        } else {
            4.0
        };
        let delay_neg = -(240_000.0 - floor);
        match kind {
            AfarsTargetKind::StripL { param, .. } => match param {
                StripLParam::Log2Fc
                | StripLParam::EnvWG
                | StripLParam::EnvWK
                | StripLParam::PWG => (-4.0, 4.0),
                StripLParam::K => (-8.0, 8.0),
                StripLParam::CLp | StripLParam::CBp | StripLParam::CU => (-16.0, 16.0),
            },
            AfarsTargetKind::StripS { param, .. } => match param {
                StripSParam::Log2Drive => (-3.0, 3.0),
                StripSParam::GEven => (-4.0, 4.0),
                StripSParam::WfMix | StripSParam::LinMix => (-1.0, 1.0),
            },
            AfarsTargetKind::StripD { param, .. } => match param {
                StripDParam::VcaSlope
                | StripDParam::BDyn
                | StripDParam::BetaSigned
                | StripDParam::BetaRect
                | StripDParam::WP => (-4.0, 4.0),
                StripDParam::VcaThreshold | StripDParam::VcaBMakeup => (-16.0, 16.0),
                StripDParam::StereoLink => (-1.0, 1.0),
                StripDParam::Log2TauAtk | StripDParam::Log2TauRel => (-6.0, 6.0),
            },
            AfarsTargetKind::StripLog2Gain { .. } => (-6.0, 4.0),
            AfarsTargetKind::StripHighwayIntertier { .. }
            | AfarsTargetKind::StripHighwayVtReturn { .. }
            | AfarsTargetKind::GlobalHighwayIntertier
            | AfarsTargetKind::GlobalHighwayVtReturn => (-1.5, 1.5),
            AfarsTargetKind::ReflTap { .. } => (-4.0, 4.0),
            AfarsTargetKind::ReflBankGain { .. } | AfarsTargetKind::GlobalReflGainMod => {
                (-1.0, 1.0)
            }
            AfarsTargetKind::OpTQuad { param, .. } => match param {
                OpTQuadParam::DelayOct => (-3.0, 3.0),
                OpTQuadParam::DelaySamp => {
                    (if delay_neg < -1.0 { delay_neg } else { -1.0 }, 240_000.0)
                }
                OpTQuadParam::GLoop => (-1.998, 1.998),
                OpTQuadParam::FbPsi => (-PI, PI),
                OpTQuadParam::WetScale
                | OpTQuadParam::FreezeMix
                | OpTQuadParam::WindowDepth
                | OpTQuadParam::MTap(_) => (-1.0, 1.0),
                OpTQuadParam::RampRateHz => (-64.0, 64.0),
                OpTQuadParam::LfoRateHz => (-16.0, 16.0),
                OpTQuadParam::LfoDepthOct | OpTQuadParam::InputGainOct => (-4.0, 4.0),
                OpTQuadParam::DampPole => (-1.0, 0.999_95),
                OpTQuadParam::AllpassG => (-0.75, 0.75),
                OpTQuadParam::RampSpanOct => (-2.0, 2.0),
            },
            AfarsTargetKind::GDi { .. }
            | AfarsTargetKind::LfoRateDelta { .. }
            | AfarsTargetKind::DynGateCh { .. } => (-16.0, 16.0),
            AfarsTargetKind::Slot31 { .. } | AfarsTargetKind::PooledPPhasorRateOct => (-4.0, 4.0),
            AfarsTargetKind::D0SenseVcaLogBias => (-5.0, 4.0),
            AfarsTargetKind::PooledQ { param } => match param {
                PooledQParam::GammaBc => (-1.0, 1.0),
                PooledQParam::ZohHoldDepth => (-1.0, 0.9999),
                PooledQParam::BetaQ => (-16.0, 16.0),
            },
            AfarsTargetKind::LfoSkewDelta { .. } => (-2.0, 2.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_every_valid_raw_target_id_roundtrips_bijectively(raw in 0_u16..=u16::MAX) {
            let id = AfarsTargetId(raw);
            if let Some(kind) = id.decode() {
                prop_assert_eq!(AfarsTargetId::encode(kind), Some(id));
                let (lo, hi) = id.canonical_delta_bounds(5.0);
                prop_assert!(lo.is_finite() && hi.is_finite() && lo < hi);
            }
        }
    }
}
