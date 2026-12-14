//! Model-Declared Delay Histories, `64 B`-Aligned Strip-Highway & `1x` `T` Reflection Slices, and
//! Unified Arena 0 `ControlBus` v5 Profile Validation (`ref[container.dnam.delay-histories]`,
//! `ref[container.dnam.load-validation]`, `ref[container.dnam.cabinet-slices]`,
//! `ref[container.dnam.cp1-profile]`).

pub mod delay_and_convolver;

pub use delay_and_convolver::{
    DeclaredDelayHistory, DelayHistoryEntry, parse_canonical_reference_samples,
    validate_convolver_tier_slices, validate_delay_histories, validate_delay_history_entries,
};

use dnam_vm::bin::{ARENA0_LITE_BYTES, Arena0LiteWire, ControlBusV5Wire};
use zerocopy::FromBytes;

use crate::schema::DnamError;

/// Validates the unified Arena 0 `ControlBusV5Wire` profile (`D = H = M = 16, R = 8`,
/// `GRA_MAX_XI = 64`, `81` micro-ramped targets) inside an Arena 0 Lite payload
/// (`ref[container.dnam.cp1-profile]`, `ref[container.dnam.load-validation]`).
pub fn validate_arena0_control_bus_v5_profile(arena0_bytes: &[u8]) -> Result<(), DnamError> {
    if arena0_bytes.len() < ARENA0_LITE_BYTES {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA0_LITE_BYTES,
            actual: arena0_bytes.len(),
        });
    }
    let (a0, _) = Arena0LiteWire::ref_from_prefix(arena0_bytes).map_err(|_| {
        DnamError::SchemaValidationError("invalid Arena0LiteWire alignment or length".into())
    })?;
    validate_control_bus_v5_wire(&a0.control_bus)
}

/// Validates a standalone [`ControlBusV5Wire`] header, reserved bytes, `xi_dim <= 64`, and
/// finite `fp16` / `f32` weights (`ref[container.dnam.cp1-profile]`).
pub fn validate_control_bus_v5_wire(bus: &ControlBusV5Wire) -> Result<(), DnamError> {
    bus.validate()
        .map_err(|_| DnamError::SchemaValidationError("invalid ControlBusV5Wire profile".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use dnam_vm::bin::{
        CONTROL_BUS_V5_BASE, CONTROL_BUS_V5_MAGIC, CONTROL_BUS_V5_WIRE_BYTES,
        CTRL_BUS_V5_FLAG_ACTIVE, SONA_V5_STRIP_WIRE_BYTES, STRIP_BASES, T_REFL_BASES,
        TRANSPORT_REFLECTION_BANK16_WIRE_BYTES as TRANSPORT_REFL_BANK16_WIRE_BYTES,
    };
    use dnam_vm::control::gra::{GRA_MAX_XI, GraTierProfile};
    use serde_json::json;
    use zerocopy::IntoBytes;

    /// verify[container.dnam.delay-histories]
    #[test]
    fn test_delay_histories_v5_owners_and_canonical_counts() {
        let valid = vec![
            json!({
                "id": "transport.quad0.line0",
                "owner": "transport",
                "kind": "fractional",
                "introduced_tier": "lite",
                "sample_format": "fp16",
                "reference_samples": { "lite": "432000", "full": "432000" }
            }),
            json!({
                "id": "transport.quad1.allpass0",
                "owner": "transport",
                "kind": "allpass",
                "introduced_tier": "full",
                "sample_format": "f32",
                "reference_samples": { "full": "128" }
            }),
        ];
        let parsed = validate_delay_histories(&valid, 1).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].reference_samples_by_tier[0], 432_000);
        assert_eq!(parsed[0].owner, "transport");
        assert_eq!(parsed[1].owner, "transport");

        let retired_node = vec![json!({
            "id": "legacy.line0",
            "owner": "legacy_node",
            "kind": "fractional",
            "introduced_tier": "lite",
            "sample_format": "fp16",
            "reference_samples": { "lite": "64" }
        })];
        assert!(validate_delay_histories(&retired_node, 0).is_err());

        assert!(parse_canonical_reference_samples("0").is_err());
        assert!(parse_canonical_reference_samples("012").is_err());
        assert_eq!(
            parse_canonical_reference_samples("240000").unwrap(),
            240_000
        );
    }

    /// verify[container.dnam.load-validation]
    /// verify[container.dnam.cabinet-slices]
    /// verify[container.dnam.cp1-profile]
    #[test]
    fn test_v5_unified_arena0_control_bus_profile_and_acoustic_slices() {
        let a0 = Arena0LiteWire::default_v5();
        assert!(validate_arena0_control_bus_v5_profile(a0.as_bytes()).is_ok());
        assert!(validate_arena0_control_bus_v5_profile(&a0.as_bytes()[..64]).is_err());
        assert_eq!(CONTROL_BUS_V5_WIRE_BYTES % 64, 0);
        assert_eq!(CONTROL_BUS_V5_BASE % 64, 0);

        // Unified D=16, H=16, M=16, R=8 across all 4 tiers.
        for profile in [
            GraTierProfile::Lite,
            GraTierProfile::Full,
            GraTierProfile::Pro,
            GraTierProfile::Ultra,
        ] {
            assert_eq!(profile.dims(), (16, 16, 16, 8));
        }

        // Fail-closed when xi_dim exceeds GRA_MAX_XI (64) or reserved header bytes are nonzero.
        let mut bad_xi = ControlBusV5Wire::inactive_default();
        bad_xi.xi_dim = (GRA_MAX_XI + 1) as u8;
        assert!(validate_control_bus_v5_wire(&bad_xi).is_err());

        let mut active_bad_protos = ControlBusV5Wire::inactive_default();
        active_bad_protos.magic = CONTROL_BUS_V5_MAGIC;
        active_bad_protos.flags = CTRL_BUS_V5_FLAG_ACTIVE;
        active_bad_protos.active_protos = 0;
        assert!(validate_control_bus_v5_wire(&active_bad_protos).is_err());

        let mut active_ok = ControlBusV5Wire::inactive_default();
        active_ok.magic = CONTROL_BUS_V5_MAGIC;
        active_ok.flags = CTRL_BUS_V5_FLAG_ACTIVE;
        active_ok.xi_dim = 16;
        active_ok.active_protos = 4;
        assert!(validate_control_bus_v5_wire(&active_ok).is_ok());

        // Validate Arena 0 1x T reflection (256 B) and Strip 0 (2,624 B) slices at their v5.0 offsets.
        assert!(
            validate_convolver_tier_slices(
                0,
                a0.as_bytes(),
                T_REFL_BASES[0],
                TRANSPORT_REFL_BANK16_WIRE_BYTES,
                STRIP_BASES[0],
                SONA_V5_STRIP_WIRE_BYTES,
            )
            .is_ok()
        );
    }
}
