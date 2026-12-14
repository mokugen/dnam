//! `SONA` Graph Topology and Subsystem Configurations (`schema/topology.rs`).
//!
//! Canonical Reference: `docs/specs/dsp/parametric_control_bus.md` and `docs/specs/architecture/sona_architecture.md`.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

pub const fn default_envelopes() -> u8 {
    4
}
pub const fn default_lfos() -> u8 {
    4
}
pub const fn default_fm_rank() -> u8 {
    8
}
pub const fn default_gra_hidden_dim() -> u8 {
    16
}
pub const fn default_entmax_prototypes() -> u8 {
    16
}
pub const fn default_modulation_bus_dim() -> u8 {
    16
}
pub const fn default_k_ctrl_44k1_48k() -> u8 {
    16
}
pub const fn default_micro_ramp_frames() -> u8 {
    4
}
pub const fn default_trust_radius() -> f32 {
    2.5
}

/// Unified Arena 0 Control-Bus (`GRA`) configuration (`control_bus`, `ref[container.dnam.cp1-profile]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ControlBusConfig {
    /// Number of `D_0` envelope follower lanes (`4`).
    #[serde(default = "default_envelopes")]
    pub envelopes: u8,
    /// Number of `Q0.192` skewed LFO oscillators (`4`).
    #[serde(default = "default_lfos")]
    pub lfo_oscillators: u8,
    /// Rational Padé-`[1/1]` / interaction rank ($R = 8$).
    #[serde(default = "default_fm_rank")]
    pub fm_interaction_rank: u8,
    /// `GRA` hidden SwiGLU dimension ($H = 16$).
    #[serde(default = "default_gra_hidden_dim")]
    pub gra_hidden_dim: u8,
    /// Sparse `1.5`-Entmax prototype count ($M = 16$).
    #[serde(default = "default_entmax_prototypes")]
    pub entmax_prototypes: u8,
    /// Dimension of the unified Arena 0 control latent basis ($D = 16$).
    #[serde(default = "default_modulation_bus_dim")]
    pub modulation_bus_dim: u8,
    /// Base control decimation stride at `44.1`/`48 kHz` (`16` samples = `3 kHz`).
    #[serde(default = "default_k_ctrl_44k1_48k")]
    pub k_ctrl_44k1_48k: u8,
    /// Crossbar/head micro-ramp length (`4` host frames).
    #[serde(default = "default_micro_ramp_frames")]
    pub micro_ramp_frames: u8,
    /// Trust-region soft-clip radius $M_h$ (`ref[dsp.ctrl.op-n.trust-clip]`, default `2.5`).
    #[serde(default = "default_trust_radius")]
    pub head_trust_region_radius: f32,
}

impl Default for ControlBusConfig {
    fn default() -> Self {
        Self {
            envelopes: default_envelopes(),
            lfo_oscillators: default_lfos(),
            fm_interaction_rank: default_fm_rank(),
            gra_hidden_dim: default_gra_hidden_dim(),
            entmax_prototypes: default_entmax_prototypes(),
            modulation_bus_dim: default_modulation_bus_dim(),
            k_ctrl_44k1_48k: default_k_ctrl_44k1_48k(),
            micro_ramp_frames: default_micro_ramp_frames(),
            head_trust_region_radius: default_trust_radius(),
        }
    }
}

pub fn default_delay_storage() -> String {
    "fp16".to_string()
}
pub fn default_interp() -> String {
    "catmull_rom_cubic".to_string()
}
pub const fn default_tzf_tap() -> f32 {
    64.0
}
pub const fn default_switch_xfade() -> u16 {
    128
}
pub const fn default_allpass_delays() -> [u16; 16] {
    [
        19, 31, 47, 73, 103, 139, 179, 223, 29, 53, 83, 113, 151, 191, 233, 251,
    ]
}

pub fn deserialize_allpass_delays<'de, D>(deserializer: D) -> Result<[u16; 16], D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Vec::<u16>::deserialize(deserializer)?;
    let mut out = default_allpass_delays();
    if v.len() == 8 || v.len() == 16 {
        for (i, &val) in v.iter().enumerate() {
            out[i] = val;
        }
        Ok(out)
    } else {
        Err(serde::de::Error::custom(
            "allpass_delays_samples must contain 8 or 16 u16 elements",
        ))
    }
}

pub const fn default_inline_quad0_frames() -> u16 {
    64
}
pub const fn default_dc_pole() -> f32 {
    0.995
}
pub const fn default_loop_ceiling() -> f32 {
    0.9990
}
pub const fn default_ramp_rate_max_hz() -> f32 {
    64.0
}
pub const fn default_sigma_sat_ceiling() -> f32 {
    4.0
}
/// Symmetric coercive `Op-T` Transport configuration (`transport`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TransportConfig {
    /// Delay buffer storage format (`"fp16"`).
    #[serde(default = "default_delay_storage")]
    pub delay_storage: String,
    /// Fractional delay interpolation kernel (`"catmull_rom_cubic"`).
    #[serde(default = "default_interp")]
    pub interp: String,
    /// Inline Quad 0 delay ring length in frames (`64`).
    #[serde(default = "default_inline_quad0_frames")]
    pub inline_quad0_frames: u16,
    /// Through-Zero Flanging (TZF) dry reference tap in samples (`64.0` at $48\text{ kHz}$).
    #[serde(default = "default_tzf_tap")]
    pub tzf_reference_tap_samples: f32,
    /// Raised-cosine switch crossfade window in samples (`128` at $48\text{ kHz}$).
    #[serde(default = "default_switch_xfade")]
    pub switch_xfade_samples: u16,
    /// Coprime Schroeder all-pass delay lengths in samples (`4..16` transport lines across `Lite`/`Full`/`Pro`/`Ultra`).
    #[serde(
        default = "default_allpass_delays",
        deserialize_with = "deserialize_allpass_delays"
    )]
    pub allpass_delays_samples: [u16; 16],
    /// In-loop $5\text{ Hz}$ DC blocker pole (`0.995` at $48\text{ kHz}$).
    #[serde(default = "default_dc_pole")]
    pub dc_blocker_pole: f32,
    /// Global loop ceiling (`0.9990`).
    #[serde(default = "default_loop_ceiling")]
    pub loop_ceiling: f32,
    /// Maximum smooth delay ramp rate in Hz (`64.0`).
    #[serde(default = "default_ramp_rate_max_hz")]
    pub ramp_rate_max_hz: f32,
    /// Coercive loop saturation threshold (`4.0`).
    #[serde(default = "default_sigma_sat_ceiling")]
    pub sigma_sat_ceiling: f32,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            delay_storage: default_delay_storage(),
            interp: default_interp(),
            inline_quad0_frames: default_inline_quad0_frames(),
            tzf_reference_tap_samples: default_tzf_tap(),
            switch_xfade_samples: default_switch_xfade(),
            allpass_delays_samples: default_allpass_delays(),
            dc_blocker_pole: default_dc_pole(),
            loop_ceiling: default_loop_ceiling(),
            ramp_rate_max_hz: default_ramp_rate_max_hz(),
            sigma_sat_ceiling: default_sigma_sat_ceiling(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_subsystem_configs_serde_and_defaults() {
        let bus = ControlBusConfig::default();
        assert_eq!(bus.envelopes, 4);
        assert_eq!(bus.lfo_oscillators, 4);
        assert_eq!(bus.fm_interaction_rank, 8);
        assert_eq!(bus.gra_hidden_dim, 16);
        assert_eq!(bus.entmax_prototypes, 16);
        assert_eq!(bus.modulation_bus_dim, 16);
        assert_eq!(bus.k_ctrl_44k1_48k, 16);
        assert_eq!(bus.micro_ramp_frames, 4);

        let transport = TransportConfig::default();
        assert_eq!(transport.delay_storage, "fp16");
        assert_eq!(transport.inline_quad0_frames, 64);
        assert_eq!(transport.tzf_reference_tap_samples, 64.0);
        assert!((transport.loop_ceiling - 0.9990).abs() < 1e-6);
        assert_eq!(transport.ramp_rate_max_hz, 64.0);
        assert_eq!(transport.sigma_sat_ceiling, 4.0);

        // Unknown fields fail serde deserialization on all subsystem configs.
        assert!(serde_json::from_str::<ControlBusConfig>(r#"{"extra":1}"#).is_err());
        assert!(serde_json::from_str::<TransportConfig>(r#"{"extra":1}"#).is_err());

        // Test allpass delays deserializer
        let json_8 = serde_json::json!([10, 20, 30, 40, 50, 60, 70, 80]);
        let parsed_8: [u16; 16] = deserialize_allpass_delays(json_8).unwrap();
        assert_eq!(parsed_8[0], 10);
        assert_eq!(parsed_8[7], 80);

        let json_invalid = serde_json::json!([1, 2, 3]);
        assert!(deserialize_allpass_delays(json_invalid).is_err());
    }

    proptest! {
        #[test]
        fn prop_control_bus_and_transport_json_roundtrip(
            envelopes in 1u8..=8u8,
            lfos in 1u8..=8u8,
            quad0_frames in 64u16..=512u16,
            xfade in 16u16..=512u16,
        ) {
            let bus = ControlBusConfig {
                envelopes,
                lfo_oscillators: lfos,
                ..ControlBusConfig::default()
            };
            let bus_json = serde_json::to_string(&bus).unwrap();
            let bus_rt: ControlBusConfig = serde_json::from_str(&bus_json).unwrap();
            prop_assert_eq!(bus_rt, bus);

            let tr = TransportConfig {
                inline_quad0_frames: quad0_frames,
                switch_xfade_samples: xfade,
                ..TransportConfig::default()
            };
            let tr_json = serde_json::to_string(&tr).unwrap();
            let tr_rt: TransportConfig = serde_json::from_str(&tr_json).unwrap();
            prop_assert_eq!(tr_rt, tr);
        }
    }
}
