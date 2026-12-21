//! Model-Declared Delay Histories, `64 B`-Aligned Strip-Highway & `1x` `T` Reflection Slices, and
//! Unified Arena 0 `ControlBus` v5 Profile Validation (`ref[container.dnam.delay-histories]`,
//! `ref[container.dnam.load-validation]`, `ref[container.dnam.cabinet-slices]`,
//! `ref[container.dnam.afars-profile]`).

pub mod delay_and_convolver;

pub use delay_and_convolver::{
    DeclaredDelayHistory, DelayHistoryEntry, parse_canonical_reference_samples,
    validate_convolver_tier_slices, validate_delay_histories, validate_delay_history_entries,
};

use dnam_vm::bin::{ARENA0_LITE_BYTES, Arena0LiteWire, ControlBusAfarsV5Wire};
use zerocopy::FromBytes;

use crate::schema::DnamError;

/// Validates the unified Arena 0 [`ControlBusAfarsV5Wire`] profile (`11,968 B == 187 x 64 B`,
/// `"AFV5"`, `128` tier-sorted unaliased targets, `9` switch rows, `20` Möbius `Padé-[1/1]` 1D
/// curves, `4` cliques, `80` dynamic edges, and fixed-offset `SO(8)`-closed dense `z_head[0..8]`)
/// inside an Arena 0 Lite payload (`ref[container.dnam.afars-profile]`,
/// `ref[container.dnam.load-validation]`).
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
    validate_control_bus_afars_v5_wire(&a0.control_bus)
}

/// Validates a standalone [`ControlBusAfarsV5Wire`] header, reserved bytes, tier-sorted
/// `target_ids`, `DefaultOrigin` zero-anchor knots, positive Möbius warp weights, and finite
/// `fp16` / `f32` weights (`ref[container.dnam.afars-profile]`).
pub fn validate_control_bus_afars_v5_wire(bus: &ControlBusAfarsV5Wire) -> Result<(), DnamError> {
    bus.validate()
        .map_err(|_| DnamError::SchemaValidationError("invalid AFARS control bus profile".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use dnam_vm::bin::{
        AFARS_MAX_TARGETS, AfarsTargetId, AfarsTargetKind, CONTROL_BUS_AFARS_MAGIC,
        CONTROL_BUS_AFARS_WIRE_BYTES, CONTROL_BUS_V5_BASE, SONA_V5_STRIP_WIRE_BYTES, STRIP_BASES,
        T_REFL_BASES, TRANSPORT_REFLECTION_BANK16_WIRE_BYTES as TRANSPORT_REFL_BANK16_WIRE_BYTES,
    };
    use serde_json::json;
    use zerocopy::IntoBytes;
    use zerocopy::byteorder::little_endian::U16;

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
    /// verify[container.dnam.afars-profile]
    #[test]
    fn test_v5_unified_arena0_control_bus_profile_and_acoustic_slices() {
        let a0 = Arena0LiteWire::default_v5();
        assert!(validate_arena0_control_bus_v5_profile(a0.as_bytes()).is_ok());
        assert!(validate_arena0_control_bus_v5_profile(&a0.as_bytes()[..64]).is_err());
        assert_eq!(CONTROL_BUS_AFARS_WIRE_BYTES, 11_968);
        assert_eq!(CONTROL_BUS_AFARS_WIRE_BYTES % 64, 0);
        assert_eq!(CONTROL_BUS_V5_BASE % 64, 0);

        // Fail-closed when active AFARS target count exceeds capacity or tier_target_end disagrees.
        let mut bad_targets = ControlBusAfarsV5Wire::active_empty();
        bad_targets.hdr.num_targets = (AFARS_MAX_TARGETS + 1) as u8;
        assert!(validate_control_bus_afars_v5_wire(&bad_targets).is_err());

        let mut bad_ends = ControlBusAfarsV5Wire::active_empty();
        bad_ends.hdr.num_targets = 1;
        bad_ends.hdr.tier_target_end = [0, 0, 0, 0];
        assert!(validate_control_bus_afars_v5_wire(&bad_ends).is_err());

        let mut active_ok = ControlBusAfarsV5Wire::active_empty();
        assert_eq!(active_ok.hdr.magic, CONTROL_BUS_AFARS_MAGIC);
        let tid = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 0 }).unwrap();
        active_ok.target_ids[0] = U16::new(tid.raw());
        active_ok.hdr.num_targets = 1;
        active_ok.recompute_tier_target_ends().unwrap();
        assert!(validate_control_bus_afars_v5_wire(&active_ok).is_ok());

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
