//! Borrowed control-stem descriptors, `MODE_A_SWEEP` window slices, control metadata, and
//! canonical SHA-256 board digest computation for the `AFARS` Circuit-Union solver (`ADR-0030`,
//! `ref[train.resume.dependency-digests]`).

use dnam_vm::Tier;
use dnam_vm::bin::{ControlBusAfarsV5Wire, ControlClampDescriptorWire};
use sha2::{Digest, Sha256};
use zerocopy::IntoBytes;

use crate::solver::model::{SonaV5ModelF64, encode_v5_model_to_arenas};

/// One ordered window inside a synchronous `MODE_A_SWEEP` stem (`[start_frame..end_frame)`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepWindowSlice {
    /// Window start host frame (inclusive).
    pub start_frame: usize,
    /// Window end host frame (exclusive).
    pub end_frame: usize,
    /// Switch options active on this window.
    pub switch_opts: [u8; 16],
    /// Normalized continuous knob values in `[-1.0, +1.0]` at window settlement.
    pub u_norm: [f32; 16],
    /// Relative window confidence weight (`> 0.0`).
    pub weight: f64,
}

/// Borrowed stereo training stem paired with its physical/normalized control setting (`AFARS`).
#[derive(Clone, Copy, Debug)]
pub struct AfarsControlStem<'a> {
    /// Deterministic stem index matching `.dnam-proj` `stems_registry[*].chunk_id`.
    pub stem_index: u16,
    /// Whether this stem is the declared `ReferencePivot` reference setting.
    pub is_reference_pivot: bool,
    /// Whether this stem is a synchronous `MODE_A_SWEEP` trajectory stem.
    pub is_sweep: bool,
    /// Whether this stem is enabled in Studio vault assembly.
    pub enabled: bool,
    /// Non-negative stem weight (`1.0` default).
    pub stem_weight: f64,
    /// Discrete switch option indices (`0..=15`) for controls with `switch_ctrl_mask` set.
    pub switch_opts: [u8; 16],
    /// Normalized continuous knob coordinates in `[-1.0, +1.0]`.
    pub u_norm: [f32; 16],
    /// Aligned dry Left excitation (`1x` host rate).
    pub dry_l: &'a [f64],
    /// Aligned dry Right excitation (`1x` host rate).
    pub dry_r: &'a [f64],
    /// Aligned wet target Left response (`1x` host rate).
    pub target_l: &'a [f64],
    /// Aligned wet target Right response (`1x` host rate).
    pub target_r: &'a [f64],
    /// Optional ordered sweep windows for warm-state causal prefix rollout (`is_sweep == true`).
    pub sweep_windows: &'a [SweepWindowSlice],
    /// Optional explicit white-box or detected hold interval `(start_frame, end_frame)` for `freeze_mix`.
    pub freeze_hold_window: Option<(usize, usize)>,
}

impl<'a> AfarsControlStem<'a> {
    /// Returns the common aligned host frame count across all 4 stereo buffers.
    #[inline]
    #[must_use]
    pub fn aligned_len(&self) -> usize {
        self.dry_l
            .len()
            .min(self.dry_r.len())
            .min(self.target_l.len())
            .min(self.target_r.len())
    }
}

/// Control-space metadata describing declared switches, defaults, and Phase-1 audited descriptors.
#[derive(Clone, Debug, Default)]
pub struct AfarsControlMeta {
    /// Total control count `P` (`0..=16`).
    pub num_controls: usize,
    /// Bitmask of discrete switch control indices (`bit i == 1` => switch).
    pub switch_ctrl_mask: u16,
    /// Declared `DefaultOrigin` (`(s_0, u_0)`) discrete switch option indices.
    pub default_switch_opts: [u8; 16],
    /// Declared `DefaultOrigin` (`(s_0, u_0)`) normalized continuous knob coordinates in `[-1, +1]`.
    pub default_u_norm: [f32; 16],
    /// Phase-1 audited `64 B` wire control descriptors.
    pub descriptors: Vec<ControlClampDescriptorWire>,
}

impl AfarsControlMeta {
    /// Derives [`AfarsControlMeta`] directly from Phase-1 audited [`ControlClampDescriptorWire`]s.
    #[must_use]
    pub fn from_descriptors(descriptors: &[ControlClampDescriptorWire]) -> Self {
        let p = descriptors.len().min(16);
        let mut switch_ctrl_mask = 0_u16;
        let mut default_switch_opts = [0_u8; 16];
        let mut default_u_norm = [0.0_f32; 16];
        for (i, d) in descriptors.iter().take(p).enumerate() {
            if d.ctrl_kind == 1 {
                switch_ctrl_mask |= 1_u16 << i;
                default_switch_opts[i] = (d.default_val.get().round() as i32).clamp(0, 15) as u8;
            } else {
                let u = (d.default_val.get() * d.scale_norm.get() + d.offset_norm.get())
                    .clamp(-1.0, 1.0);
                default_u_norm[i] = if u.is_finite() { u } else { 0.0 };
            }
        }
        Self {
            num_controls: p,
            switch_ctrl_mask,
            default_switch_opts,
            default_u_norm,
            descriptors: descriptors.to_vec(),
        }
    }

    /// Returns `true` when control `ctrl_idx` is a discrete switch.
    #[inline]
    #[must_use]
    pub const fn is_switch(&self, ctrl_idx: usize) -> bool {
        ctrl_idx < 16 && (self.switch_ctrl_mask & (1_u16 << ctrl_idx)) != 0
    }

    /// Counts how many controls differ from the declared default pose `(default_switch_opts, default_u_norm)`.
    #[must_use]
    pub fn moved_controls_from_default(
        &self,
        switch_opts: &[u8; 16],
        u_norm: &[f32; 16],
    ) -> Vec<usize> {
        let mut moved = Vec::new();
        for c in 0..self.num_controls.min(16) {
            if self.is_switch(c) {
                if switch_opts[c] != self.default_switch_opts[c] {
                    moved.push(c);
                }
            } else if (u_norm[c] - self.default_u_norm[c]).abs() > 1.0e-3 {
                moved.push(c);
            }
        }
        moved
    }
}

/// Computes the canonical 32-byte SHA-256 board dependency digest binding `"GRAS"` pullback
/// sufficiency capsules to the frozen SIMO Circuit-Union board (`Theta_board`) across `Arena 0..=tier`,
/// masking out `Arena 0`'s `control_bus` bytes so re-assembling `AFARS` preserves digest identity
/// (`ref[train.resume.dependency-digests]`).
#[must_use]
pub fn compute_board_digest(model: &SonaV5ModelF64, tier: Tier) -> [u8; 32] {
    let mut arenas = encode_v5_model_to_arenas(model, tier);
    arenas.arena0.control_bus = ControlBusAfarsV5Wire::inactive_default();
    let mask = !dnam_vm::bin::SONA_META_GRA_CONTROL_BUS;
    let meta_flags = arenas.arena0.meta_and_pooled_pq.sona_meta_flags.get() & mask;
    arenas.arena0.meta_and_pooled_pq.sona_meta_flags =
        zerocopy::byteorder::little_endian::U32::new(meta_flags);
    let cell_flags = arenas.arena0.meta_and_pooled_pq.cell_desc.cell_flags.get() & mask;
    arenas.arena0.meta_and_pooled_pq.cell_desc.cell_flags =
        zerocopy::byteorder::little_endian::U32::new(cell_flags);
    arenas.arena0.meta_and_pooled_pq.tier_gain_trim =
        [zerocopy::byteorder::little_endian::F32::new(1.0); 4];
    let mut hasher = Sha256::new();
    hasher.update(b"DNAM-AFARS-BOARD-V5");
    hasher.update([tier.index() as u8]);
    hasher.update(arenas.arena0.as_bytes());
    if tier >= Tier::Full {
        hasher.update(arenas.arena1.as_bytes());
    }
    if tier >= Tier::Pro {
        hasher.update(arenas.arena2.as_bytes());
    }
    if tier >= Tier::Ultra {
        hasher.update(arenas.arena3.as_bytes());
    }
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::clamp::{
        ControlKindSpec, ControlSpec, StageStabilityConstraint, audit_phase1_controls,
    };

    #[test]
    fn test_board_digest_invariance_to_control_bus_mutations() {
        let mut m1 = SonaV5ModelF64::new(48_000.0);
        m1.strips[0].w_in_mid = [1.0, 0.5, 0.25, 0.125];
        let d1 = compute_board_digest(&m1, Tier::Ultra);

        let mut m2 = m1.clone();
        *m2.control_bus = ControlBusAfarsV5Wire::active_empty();
        m2.tier_gain_trim = [0.98, 1.01, 0.99, 1.02];
        assert_eq!(d1, compute_board_digest(&m2, Tier::Ultra));

        m2.strips[0].w_in_mid[0] = 0.5;
        assert_ne!(d1, compute_board_digest(&m2, Tier::Ultra));

        let p1 = audit_phase1_controls(
            &[
                ControlSpec {
                    kind: ControlKindSpec::Range {
                        declared_min: 0.0,
                        declared_max: 1.0,
                        default_val: 0.5,
                        obs_min: 0.0,
                        obs_max: 1.0,
                        unique_values: 5,
                        lobatto_anchors: [0.0, 0.5, 1.0],
                    },
                },
                ControlSpec {
                    kind: ControlKindSpec::Switch {
                        num_options: 2,
                        default_opt: 0,
                        declared_mask: 0b11,
                        observed_mask: 0b11,
                    },
                },
            ],
            &StageStabilityConstraint::default(),
        )
        .unwrap();
        let meta = AfarsControlMeta::from_descriptors(&p1.wire_descriptors);
        assert_eq!(meta.num_controls, 2);
        assert!(!meta.is_switch(0));
        assert!(meta.is_switch(1));
        assert_eq!(
            meta.moved_controls_from_default(&[0; 16], &[0.0; 16]),
            Vec::<usize>::new()
        );
        let mut u = [0.0_f32; 16];
        u[0] = 1.0;
        let mut sw = [0_u8; 16];
        sw[1] = 1;
        assert_eq!(meta.moved_controls_from_default(&sw, &u), vec![0, 1]);
    }
}
