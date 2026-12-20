//! Packed 16-bit tier-sorted unaliased [`AfarsTargetId`] addressing
//! `(owner_tier: u2 | unit: u3 | param_lane: u11)` for the Arena 0 `AFARS` control table
//! (`#![no_std]`, `!alloc`, `#![forbid(unsafe_code)]`, `ADR-0030`,
//! `ref[dsp.ctrl.dispatch.matrix]`, `ref[dsp.ctrl.dispatch.per-block-svf-and-slots]`).

#![forbid(unsafe_code)]

mod decode;

use dnam_kernels::{SONA_V5_CELLS_PER_STRIP, SONA_V5_MAX_STRIPS, SONA_V5_STAGES_L};

/// Unassigned `AfarsTargetId` sentinel (`0x0000`, required in unused tail slots `num_targets..128`).
pub const AFARS_TARGET_NONE_RAW: u16 = 0;

const OWNER_TIER_SHIFT: u32 = 14;
const UNIT_SHIFT: u32 = 11;
const OWNER_TIER_MASK: u16 = 0x0003;
const UNIT_MASK: u16 = 0x0007;
const PARAM_LANE_MASK: u16 = 0x07FF;

// --- Strip param_lane bases (`unit = strip_idx in 0..8`, `1..=399`) ---
const LANE_L_LOG2_FC: u16 = 1;
const LANE_L_K: u16 = LANE_L_LOG2_FC + 24;
const LANE_L_C_LP: u16 = LANE_L_K + 24;
const LANE_L_C_BP: u16 = LANE_L_C_LP + 20;
const LANE_L_C_U: u16 = LANE_L_C_BP + 20;
const LANE_L_ENV_W_G: u16 = LANE_L_C_U + 20;
const LANE_L_ENV_W_K: u16 = LANE_L_ENV_W_G + 20;
const LANE_L_P_W_G: u16 = LANE_L_ENV_W_K + 20;
const LANE_S_LOG2_DRIVE: u16 = LANE_L_P_W_G + 24;
const LANE_S_G_EVEN: u16 = LANE_S_LOG2_DRIVE + 16;
const LANE_S_WF_MIX: u16 = LANE_S_G_EVEN + 16;
const LANE_S_LIN_MIX: u16 = LANE_S_WF_MIX + 16;
const LANE_D_VCA_SLOPE: u16 = LANE_S_LIN_MIX + 16;
const LANE_D_VCA_THRESHOLD: u16 = LANE_D_VCA_SLOPE + 16;
const LANE_D_VCA_B_MAKEUP: u16 = LANE_D_VCA_THRESHOLD + 16;
const LANE_D_B_DYN: u16 = LANE_D_VCA_B_MAKEUP + 16;
const LANE_D_BETA_SIGNED: u16 = LANE_D_B_DYN + 16;
const LANE_D_BETA_RECT: u16 = LANE_D_BETA_SIGNED + 16;
const LANE_D_STEREO_LINK: u16 = LANE_D_BETA_RECT + 16;
const LANE_D_W_P: u16 = LANE_D_STEREO_LINK + 16;
const LANE_D_LOG2_TAU_ATK: u16 = LANE_D_W_P + 16;
const LANE_D_LOG2_TAU_REL: u16 = LANE_D_LOG2_TAU_ATK + 16;
const LANE_STRIP_LOG2_GAIN: u16 = LANE_D_LOG2_TAU_REL + 16;
const LANE_STRIP_HWY_INTERTIER: u16 = LANE_STRIP_LOG2_GAIN + 1;
const LANE_STRIP_HWY_VT_RETURN: u16 = LANE_STRIP_HWY_INTERTIER + 1;

// --- 1x T Reflection bank param_lane bases (`unit = bank_idx in 0..4`, `512..=560`) ---
const LANE_REFL_GAIN_L: u16 = 512;
const LANE_REFL_GAIN_R: u16 = LANE_REFL_GAIN_L + 16;
const LANE_REFL_DAMP_LOG2_FC: u16 = LANE_REFL_GAIN_R + 16;
const LANE_REFL_BANK_GAIN_MOD: u16 = LANE_REFL_DAMP_LOG2_FC + 16;

// --- Op-T Transport Quad param_lane bases (`unit = quad_idx in 0..4`, `576..=593`) ---
const LANE_OPT_BASE: u16 = 576;
const LANE_OPT_M_TAP_BASE: u16 = LANE_OPT_BASE + 14;

// --- Tier-0 Global Bus / Pooled Q/P / Dynamic ControlBus bases (`unit = 0`, `640..=671`) ---
const LANE_GLOBAL_G_DI_L: u16 = 640;
const LANE_GLOBAL_G_DI_R: u16 = 641;
const LANE_GLOBAL_SLOT31_L: u16 = 642;
const LANE_GLOBAL_SLOT31_R: u16 = 643;
const LANE_GLOBAL_D0_SENSE_VCA_LOG_BIAS: u16 = 644;
const LANE_GLOBAL_HWY_INTERTIER: u16 = 645;
const LANE_GLOBAL_HWY_VT_RETURN: u16 = 646;
const LANE_GLOBAL_REFL_GAIN_MOD: u16 = 647;
const LANE_GLOBAL_Q_GAMMA_BC: u16 = 648;
const LANE_GLOBAL_Q_ZOH_HOLD_DEPTH: u16 = 649;
const LANE_GLOBAL_Q_BETA_Q: u16 = 650;
const LANE_GLOBAL_P_PHASOR_RATE_OCT: u16 = 651;
const LANE_GLOBAL_LFO_RATE_DELTA: u16 = 652;
const LANE_GLOBAL_LFO_SKEW_DELTA: u16 = LANE_GLOBAL_LFO_RATE_DELTA + 4;
const LANE_GLOBAL_DYN_GATE_CH: u16 = LANE_GLOBAL_LFO_SKEW_DELTA + 4;
const LANE_GLOBAL_END: u16 = LANE_GLOBAL_DYN_GATE_CH + 12;

const _: () = assert!(LANE_STRIP_HWY_VT_RETURN == 399);
const _: () = assert!(LANE_STRIP_HWY_VT_RETURN < LANE_REFL_GAIN_L);
const _: () = assert!(LANE_REFL_BANK_GAIN_MOD == 560 && LANE_REFL_BANK_GAIN_MOD < LANE_OPT_BASE);
const _: () = assert!(LANE_OPT_M_TAP_BASE + 4 <= LANE_GLOBAL_G_DI_L);
const _: () = assert!(LANE_GLOBAL_END <= (PARAM_LANE_MASK + 1));

/// Returns the owning cumulative tier (`0..=3`) for homogeneous strip index `strip in 0..8`.
#[inline]
#[must_use]
pub const fn strip_owner_tier(strip: usize) -> u8 {
    // Pure branchless threshold sum (0->0, 1->1, 2..=3->2, 4..=7->3), immune to switch-table lowering.
    (strip != 0) as u8 + (strip >= 2) as u8 + (strip >= 4) as u8
}

/// Per-stage, per-lane `L_0..L_5` parameter addressed by [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripLParam {
    Log2Fc,
    K,
    CLp,
    CBp,
    CU,
    EnvWG,
    EnvWK,
    PWG,
}

/// Per-cell, per-lane `S_0..S_3` parameter addressed by [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripSParam {
    Log2Drive,
    GEven,
    WfMix,
    LinMix,
}

/// Per-cell, per-lane `D_0..D_3` parameter addressed by [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripDParam {
    VcaSlope,
    VcaThreshold,
    VcaBMakeup,
    BDyn,
    BetaSigned,
    BetaRect,
    StereoLink,
    WP,
    Log2TauAtk,
    Log2TauRel,
}

/// Per-tap `1x` `T` reflection parameter addressed by [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflTapParam {
    GainL,
    GainR,
    DampLog2Fc,
}

/// Per-quad `Op-T` modulation parameter addressed by [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpTQuadParam {
    DelayOct,
    DelaySamp,
    GLoop,
    FbPsi,
    WetScale,
    FreezeMix,
    RampRateHz,
    LfoRateHz,
    LfoDepthOct,
    DampPole,
    InputGainOct,
    WindowDepth,
    AllpassG,
    RampSpanOct,
    MTap(u8),
}

/// Pooled `Q` quantizer/ZOH parameter addressed by [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PooledQParam {
    GammaBc,
    ZohHoldDepth,
    BetaQ,
}

/// Decoded natural-coordinate physical target for one [`AfarsTargetId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfarsTargetKind {
    StripL {
        strip: u8,
        stage: u8,
        lane: u8,
        param: StripLParam,
    },
    StripS {
        strip: u8,
        cell: u8,
        lane: u8,
        param: StripSParam,
    },
    StripD {
        strip: u8,
        cell: u8,
        lane: u8,
        param: StripDParam,
    },
    StripLog2Gain {
        strip: u8,
    },
    StripHighwayIntertier {
        strip: u8,
    },
    StripHighwayVtReturn {
        strip: u8,
    },
    ReflTap {
        bank: u8,
        tap: u8,
        param: ReflTapParam,
    },
    ReflBankGain {
        bank: u8,
    },
    OpTQuad {
        quad: u8,
        param: OpTQuadParam,
    },
    GDi {
        ch: u8,
    },
    Slot31 {
        ch: u8,
    },
    D0SenseVcaLogBias,
    GlobalHighwayIntertier,
    GlobalHighwayVtReturn,
    GlobalReflGainMod,
    PooledQ {
        param: PooledQParam,
    },
    PooledPPhasorRateOct,
    LfoRateDelta {
        lfo: u8,
    },
    LfoSkewDelta {
        lfo: u8,
    },
    DynGateCh {
        ch: u8,
    },
}

/// Packed 16-bit unaliased `AFARS` target identifier `(owner_tier: u2 | unit: u3 | param_lane: u11)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AfarsTargetId(pub u16);

impl AfarsTargetId {
    /// Unused / empty target slot sentinel (`0x0000`).
    pub const NONE: Self = Self(AFARS_TARGET_NONE_RAW);

    /// Packs `(owner_tier, unit, param_lane)` into a raw `AfarsTargetId`.
    #[inline]
    #[must_use]
    pub const fn pack(owner_tier: u8, unit: u8, param_lane: u16) -> Self {
        let t = (owner_tier as u16 & OWNER_TIER_MASK) << OWNER_TIER_SHIFT;
        let u = (unit as u16 & UNIT_MASK) << UNIT_SHIFT;
        let p = param_lane & PARAM_LANE_MASK;
        Self(t | u | p)
    }

    /// Returns the raw packed `u16` wire representation.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Returns the owning tier (`0 = Lite`, `1 = Full`, `2 = Pro`, `3 = Ultra`).
    #[inline]
    #[must_use]
    pub const fn owner_tier(self) -> u8 {
        ((self.0 >> OWNER_TIER_SHIFT) & OWNER_TIER_MASK) as u8
    }

    /// Returns the 3-bit unit index (`strip 0..7`, `bank 0..3`, `quad 0..3`, or `0` global).
    #[inline]
    #[must_use]
    pub const fn unit(self) -> u8 {
        ((self.0 >> UNIT_SHIFT) & UNIT_MASK) as u8
    }

    /// Returns the 11-bit parameter/lane selector.
    #[inline]
    #[must_use]
    pub const fn param_lane(self) -> u16 {
        self.0 & PARAM_LANE_MASK
    }

    /// Encodes a [`AfarsTargetKind`] into its canonical [`AfarsTargetId`], returning `None` if
    /// any index or stage-specific invariant (`L_0` `env_w_*`, `L_5` tone) is out of range.
    #[must_use]
    pub const fn encode(kind: AfarsTargetKind) -> Option<Self> {
        match kind {
            AfarsTargetKind::StripL {
                strip,
                stage,
                lane,
                param,
            } => {
                if (strip as usize) >= SONA_V5_MAX_STRIPS
                    || (stage as usize) >= SONA_V5_STAGES_L
                    || lane >= 4
                {
                    return None;
                }
                let pl = match param {
                    StripLParam::Log2Fc => LANE_L_LOG2_FC + (stage as u16) * 4 + (lane as u16),
                    StripLParam::K => LANE_L_K + (stage as u16) * 4 + (lane as u16),
                    StripLParam::CLp => {
                        if stage >= 5 {
                            return None;
                        }
                        LANE_L_C_LP + (stage as u16) * 4 + (lane as u16)
                    }
                    StripLParam::CBp => {
                        if stage >= 5 {
                            return None;
                        }
                        LANE_L_C_BP + (stage as u16) * 4 + (lane as u16)
                    }
                    StripLParam::CU => {
                        if stage >= 5 {
                            return None;
                        }
                        LANE_L_C_U + (stage as u16) * 4 + (lane as u16)
                    }
                    StripLParam::EnvWG => {
                        if stage == 0 {
                            return None;
                        }
                        LANE_L_ENV_W_G + ((stage - 1) as u16) * 4 + (lane as u16)
                    }
                    StripLParam::EnvWK => {
                        if stage == 0 {
                            return None;
                        }
                        LANE_L_ENV_W_K + ((stage - 1) as u16) * 4 + (lane as u16)
                    }
                    StripLParam::PWG => LANE_L_P_W_G + (stage as u16) * 4 + (lane as u16),
                };
                Some(Self::pack(strip_owner_tier(strip as usize), strip, pl))
            }
            AfarsTargetKind::StripS {
                strip,
                cell,
                lane,
                param,
            } => {
                if (strip as usize) >= SONA_V5_MAX_STRIPS
                    || (cell as usize) >= SONA_V5_CELLS_PER_STRIP
                    || lane >= 4
                {
                    return None;
                }
                let base = match param {
                    StripSParam::Log2Drive => LANE_S_LOG2_DRIVE,
                    StripSParam::GEven => LANE_S_G_EVEN,
                    StripSParam::WfMix => LANE_S_WF_MIX,
                    StripSParam::LinMix => LANE_S_LIN_MIX,
                };
                let pl = base + (cell as u16) * 4 + (lane as u16);
                Some(Self::pack(strip_owner_tier(strip as usize), strip, pl))
            }
            AfarsTargetKind::StripD {
                strip,
                cell,
                lane,
                param,
            } => {
                if (strip as usize) >= SONA_V5_MAX_STRIPS
                    || (cell as usize) >= SONA_V5_CELLS_PER_STRIP
                    || lane >= 4
                {
                    return None;
                }
                let base = match param {
                    StripDParam::VcaSlope => LANE_D_VCA_SLOPE,
                    StripDParam::VcaThreshold => LANE_D_VCA_THRESHOLD,
                    StripDParam::VcaBMakeup => LANE_D_VCA_B_MAKEUP,
                    StripDParam::BDyn => LANE_D_B_DYN,
                    StripDParam::BetaSigned => LANE_D_BETA_SIGNED,
                    StripDParam::BetaRect => LANE_D_BETA_RECT,
                    StripDParam::StereoLink => LANE_D_STEREO_LINK,
                    StripDParam::WP => LANE_D_W_P,
                    StripDParam::Log2TauAtk => LANE_D_LOG2_TAU_ATK,
                    StripDParam::Log2TauRel => LANE_D_LOG2_TAU_REL,
                };
                let pl = base + (cell as u16) * 4 + (lane as u16);
                Some(Self::pack(strip_owner_tier(strip as usize), strip, pl))
            }
            AfarsTargetKind::StripLog2Gain { strip } => {
                if (strip as usize) >= SONA_V5_MAX_STRIPS {
                    return None;
                }
                Some(Self::pack(
                    strip_owner_tier(strip as usize),
                    strip,
                    LANE_STRIP_LOG2_GAIN,
                ))
            }
            AfarsTargetKind::StripHighwayIntertier { strip } => {
                if (strip as usize) >= SONA_V5_MAX_STRIPS {
                    return None;
                }
                Some(Self::pack(
                    strip_owner_tier(strip as usize),
                    strip,
                    LANE_STRIP_HWY_INTERTIER,
                ))
            }
            AfarsTargetKind::StripHighwayVtReturn { strip } => {
                if (strip as usize) >= SONA_V5_MAX_STRIPS {
                    return None;
                }
                Some(Self::pack(
                    strip_owner_tier(strip as usize),
                    strip,
                    LANE_STRIP_HWY_VT_RETURN,
                ))
            }
            AfarsTargetKind::ReflTap { bank, tap, param } => {
                if bank >= 4 || tap >= 16 {
                    return None;
                }
                let base = match param {
                    ReflTapParam::GainL => LANE_REFL_GAIN_L,
                    ReflTapParam::GainR => LANE_REFL_GAIN_R,
                    ReflTapParam::DampLog2Fc => LANE_REFL_DAMP_LOG2_FC,
                };
                Some(Self::pack(bank, bank, base + tap as u16))
            }
            AfarsTargetKind::ReflBankGain { bank } => {
                if bank >= 4 {
                    return None;
                }
                Some(Self::pack(bank, bank, LANE_REFL_BANK_GAIN_MOD))
            }
            AfarsTargetKind::OpTQuad { quad, param } => {
                if quad >= 4 {
                    return None;
                }
                let off = match param {
                    OpTQuadParam::DelayOct => 0,
                    OpTQuadParam::DelaySamp => 1,
                    OpTQuadParam::GLoop => 2,
                    OpTQuadParam::FbPsi => 3,
                    OpTQuadParam::WetScale => 4,
                    OpTQuadParam::FreezeMix => 5,
                    OpTQuadParam::RampRateHz => 6,
                    OpTQuadParam::LfoRateHz => 7,
                    OpTQuadParam::LfoDepthOct => 8,
                    OpTQuadParam::DampPole => 9,
                    OpTQuadParam::InputGainOct => 10,
                    OpTQuadParam::WindowDepth => 11,
                    OpTQuadParam::AllpassG => 12,
                    OpTQuadParam::RampSpanOct => 13,
                    OpTQuadParam::MTap(lane) => {
                        if lane >= 4 {
                            return None;
                        }
                        14 + (lane as u16)
                    }
                };
                Some(Self::pack(quad, quad, LANE_OPT_BASE + off))
            }
            AfarsTargetKind::GDi { ch } => {
                if ch >= 2 {
                    return None;
                }
                Some(Self::pack(0, 0, LANE_GLOBAL_G_DI_L + ch as u16))
            }
            AfarsTargetKind::Slot31 { ch } => {
                if ch >= 2 {
                    return None;
                }
                Some(Self::pack(0, 0, LANE_GLOBAL_SLOT31_L + ch as u16))
            }
            AfarsTargetKind::D0SenseVcaLogBias => {
                Some(Self::pack(0, 0, LANE_GLOBAL_D0_SENSE_VCA_LOG_BIAS))
            }
            AfarsTargetKind::GlobalHighwayIntertier => {
                Some(Self::pack(0, 0, LANE_GLOBAL_HWY_INTERTIER))
            }
            AfarsTargetKind::GlobalHighwayVtReturn => {
                Some(Self::pack(0, 0, LANE_GLOBAL_HWY_VT_RETURN))
            }
            AfarsTargetKind::GlobalReflGainMod => Some(Self::pack(0, 0, LANE_GLOBAL_REFL_GAIN_MOD)),
            AfarsTargetKind::PooledQ { param } => {
                let pl = match param {
                    PooledQParam::GammaBc => LANE_GLOBAL_Q_GAMMA_BC,
                    PooledQParam::ZohHoldDepth => LANE_GLOBAL_Q_ZOH_HOLD_DEPTH,
                    PooledQParam::BetaQ => LANE_GLOBAL_Q_BETA_Q,
                };
                Some(Self::pack(0, 0, pl))
            }
            AfarsTargetKind::PooledPPhasorRateOct => {
                Some(Self::pack(0, 0, LANE_GLOBAL_P_PHASOR_RATE_OCT))
            }
            AfarsTargetKind::LfoRateDelta { lfo } => {
                if lfo >= 4 {
                    return None;
                }
                Some(Self::pack(0, 0, LANE_GLOBAL_LFO_RATE_DELTA + lfo as u16))
            }
            AfarsTargetKind::LfoSkewDelta { lfo } => {
                if lfo >= 4 {
                    return None;
                }
                Some(Self::pack(0, 0, LANE_GLOBAL_LFO_SKEW_DELTA + lfo as u16))
            }
            AfarsTargetKind::DynGateCh { ch } => {
                if ch >= 12 {
                    return None;
                }
                Some(Self::pack(0, 0, LANE_GLOBAL_DYN_GATE_CH + ch as u16))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_afars_target_id_exhaustive_strip_refl_opt_global_roundtrip() {
        assert_eq!(AfarsTargetId::NONE.decode(), None);
        assert!(!AfarsTargetId::NONE.is_valid());

        // Verify every strip L, S, D, and strip-level target encodes/decodes uniquely.
        const EXPECTED_STRIP_TIERS: [u8; 8] = [0, 1, 2, 2, 3, 3, 3, 3];
        for strip in 0..8_u8 {
            let expected_tier = EXPECTED_STRIP_TIERS[usize::from(strip)];
            assert_eq!(
                strip_owner_tier(core::hint::black_box(usize::from(strip))),
                expected_tier
            );
            for stage in 0..6_u8 {
                for lane in 0..4_u8 {
                    for param in [StripLParam::Log2Fc, StripLParam::K, StripLParam::PWG] {
                        let k = AfarsTargetKind::StripL {
                            strip,
                            stage,
                            lane,
                            param,
                        };
                        let id = AfarsTargetId::encode(k).unwrap();
                        assert_eq!(id.owner_tier(), expected_tier);
                        assert_eq!(id.unit(), strip);
                        assert_eq!(id.decode(), Some(k));
                        assert_eq!(id.odd_parity_strip_lane(), None);
                    }
                    for param in [StripLParam::CLp, StripLParam::CBp, StripLParam::CU] {
                        let k = AfarsTargetKind::StripL {
                            strip,
                            stage,
                            lane,
                            param,
                        };
                        if stage < 5 {
                            let id = AfarsTargetId::encode(k).unwrap();
                            assert_eq!(id.decode(), Some(k));
                        } else {
                            assert_eq!(AfarsTargetId::encode(k), None);
                        }
                    }
                    for param in [StripLParam::EnvWG, StripLParam::EnvWK] {
                        let k = AfarsTargetKind::StripL {
                            strip,
                            stage,
                            lane,
                            param,
                        };
                        if stage >= 1 {
                            let id = AfarsTargetId::encode(k).unwrap();
                            assert_eq!(id.decode(), Some(k));
                        } else {
                            assert_eq!(AfarsTargetId::encode(k), None);
                        }
                    }
                }
            }
            for cell in 0..4_u8 {
                for lane in 0..4_u8 {
                    for param in [
                        StripSParam::Log2Drive,
                        StripSParam::GEven,
                        StripSParam::WfMix,
                        StripSParam::LinMix,
                    ] {
                        let k = AfarsTargetKind::StripS {
                            strip,
                            cell,
                            lane,
                            param,
                        };
                        let id = AfarsTargetId::encode(k).unwrap();
                        assert_eq!(id.decode(), Some(k));
                        assert_eq!(
                            id.odd_parity_strip_lane(),
                            if param == StripSParam::GEven {
                                Some((strip as usize, lane as usize))
                            } else {
                                None
                            }
                        );
                    }
                    for param in [
                        StripDParam::VcaSlope,
                        StripDParam::VcaThreshold,
                        StripDParam::VcaBMakeup,
                        StripDParam::BDyn,
                        StripDParam::BetaSigned,
                        StripDParam::BetaRect,
                        StripDParam::StereoLink,
                        StripDParam::WP,
                        StripDParam::Log2TauAtk,
                        StripDParam::Log2TauRel,
                    ] {
                        let k = AfarsTargetKind::StripD {
                            strip,
                            cell,
                            lane,
                            param,
                        };
                        let id = AfarsTargetId::encode(k).unwrap();
                        assert_eq!(id.decode(), Some(k));
                        let expected_odd =
                            matches!(param, StripDParam::BDyn | StripDParam::BetaSigned);
                        assert_eq!(
                            id.odd_parity_strip_lane(),
                            if expected_odd {
                                Some((strip as usize, lane as usize))
                            } else {
                                None
                            }
                        );
                    }
                }
            }
            for k in [
                AfarsTargetKind::StripLog2Gain { strip },
                AfarsTargetKind::StripHighwayIntertier { strip },
                AfarsTargetKind::StripHighwayVtReturn { strip },
            ] {
                let id = AfarsTargetId::encode(core::hint::black_box(k)).unwrap();
                assert_eq!(id.owner_tier(), expected_tier);
                assert_eq!(id.unit(), strip);
                assert_eq!(core::hint::black_box(id).decode(), Some(k));
            }
        }

        // Intra-tier strip swap (2 <-> 3, 4 <-> 7) preserves owner_tier & param_lane.
        let perm = [0, 1, 3, 2, 7, 6, 5, 4];
        let s2 = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 2,
            stage: 4,
            lane: 3,
            param: StripLParam::Log2Fc,
        })
        .unwrap();
        let s3 = s2.with_remapped_strip(&perm);
        assert_eq!(s3.owner_tier(), 2);
        assert_eq!(
            s3.decode(),
            Some(AfarsTargetKind::StripL {
                strip: 3,
                stage: 4,
                lane: 3,
                param: StripLParam::Log2Fc,
            })
        );

        // Reflections, Op-T quads, global bus, and dynamic control targets.
        for bank in 0..4_u8 {
            for tap in 0..16_u8 {
                for param in [
                    ReflTapParam::GainL,
                    ReflTapParam::GainR,
                    ReflTapParam::DampLog2Fc,
                ] {
                    let k = AfarsTargetKind::ReflTap { bank, tap, param };
                    let id = AfarsTargetId::encode(k).unwrap();
                    assert_eq!(id.owner_tier(), bank);
                    assert_eq!(id.decode(), Some(k));
                }
            }
            let bg = AfarsTargetId::encode(AfarsTargetKind::ReflBankGain { bank }).unwrap();
            assert_eq!(bg.decode(), Some(AfarsTargetKind::ReflBankGain { bank }));
        }
        for quad in 0..4_u8 {
            for param in [
                OpTQuadParam::DelayOct,
                OpTQuadParam::DelaySamp,
                OpTQuadParam::GLoop,
                OpTQuadParam::FbPsi,
                OpTQuadParam::WetScale,
                OpTQuadParam::FreezeMix,
                OpTQuadParam::RampRateHz,
                OpTQuadParam::LfoRateHz,
                OpTQuadParam::LfoDepthOct,
                OpTQuadParam::DampPole,
                OpTQuadParam::InputGainOct,
                OpTQuadParam::WindowDepth,
                OpTQuadParam::AllpassG,
                OpTQuadParam::RampSpanOct,
                OpTQuadParam::MTap(0),
                OpTQuadParam::MTap(3),
            ] {
                let k = AfarsTargetKind::OpTQuad { quad, param };
                let id = AfarsTargetId::encode(k).unwrap();
                assert_eq!(id.owner_tier(), quad);
                assert_eq!(id.decode(), Some(k));
                assert!(!id.is_dynamic_control_target());
            }
        }
        for ch in 0..12_u8 {
            let g = AfarsTargetId::encode(AfarsTargetKind::DynGateCh { ch }).unwrap();
            assert_eq!(g.owner_tier(), 0);
            assert!(g.is_dynamic_control_target());
            assert_eq!(g.decode(), Some(AfarsTargetKind::DynGateCh { ch }));
        }
        for lfo in 0..4_u8 {
            let r = AfarsTargetId::encode(AfarsTargetKind::LfoRateDelta { lfo }).unwrap();
            let s = AfarsTargetId::encode(AfarsTargetKind::LfoSkewDelta { lfo }).unwrap();
            assert!(r.is_dynamic_control_target() && s.is_dynamic_control_target());
            assert_eq!(r.decode(), Some(AfarsTargetKind::LfoRateDelta { lfo }));
            assert_eq!(s.decode(), Some(AfarsTargetKind::LfoSkewDelta { lfo }));
        }
        for k in [
            AfarsTargetKind::GDi { ch: 0 },
            AfarsTargetKind::GDi { ch: 1 },
            AfarsTargetKind::Slot31 { ch: 0 },
            AfarsTargetKind::Slot31 { ch: 1 },
            AfarsTargetKind::D0SenseVcaLogBias,
            AfarsTargetKind::GlobalHighwayIntertier,
            AfarsTargetKind::GlobalHighwayVtReturn,
            AfarsTargetKind::GlobalReflGainMod,
            AfarsTargetKind::PooledQ {
                param: PooledQParam::GammaBc,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::ZohHoldDepth,
            },
            AfarsTargetKind::PooledQ {
                param: PooledQParam::BetaQ,
            },
            AfarsTargetKind::PooledPPhasorRateOct,
        ] {
            let id = AfarsTargetId::encode(k).unwrap();
            assert_eq!(id.owner_tier(), 0);
            assert_eq!(id.decode(), Some(k));
            let (lo, hi) = id.canonical_delta_bounds(5.0);
            assert!(lo < hi);
        }
    }
}
