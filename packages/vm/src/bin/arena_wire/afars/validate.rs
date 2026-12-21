//! Fail-closed validation for [`ControlBusAfarsV5Wire`] (`#![no_std]`, `!alloc`,
//! `#![forbid(unsafe_code)]`, `ADR-0030`, `ref[container.dnam.afars-profile]`).

#![forbid(unsafe_code)]

use zerocopy::byteorder::little_endian::U16;

use crate::math::fp16_to_f32;
use crate::types::VmError;

use super::{
    AFARS_ALL_FLAGS, AFARS_COND_SW_UNCONDITIONAL, AFARS_CURVE1D_Z_HEAD_COUNT, AFARS_DYN_CHANNELS,
    AFARS_MAX_CLIQUE_TERMS, AFARS_MAX_CLIQUES, AFARS_MAX_CURVES_1D, AFARS_MAX_DYN_TERMS,
    AFARS_MAX_KNOTS, AFARS_MAX_SW_ROWS, AFARS_MAX_TARGETS, AFARS_MAX_TERMS_1D,
    AFARS_SWITCH_RAMP_MAX_FRAMES, AFARS_SWITCH_RAMP_MIN_FRAMES, AFARS_TARGET_NONE_RAW,
    AfarsTargetId, CONTROL_BUS_AFARS_MAGIC, ControlBusAfarsV5Wire, fp16_bits_is_finite,
    fp16_bits_is_zero,
};

#[inline]
fn all_u16_fp16_finite(vals: &[U16]) -> bool {
    vals.iter().all(|v| fp16_bits_is_finite(v.get()))
}

impl ControlBusAfarsV5Wire {
    /// Validates all header invariants, reserved zero padding, tier-sorted unaliased `target_ids`,
    /// `DefaultOrigin` zero-anchor invariants, positive Möbius warp weights, acyclic `dyn_terms`,
    /// and IEEE-754 binary16/binary32 finiteness across active and dense `z_head` sub-blocks.
    pub fn validate(&self) -> Result<(), VmError> {
        let h = &self.hdr;
        if h.reserved_hdr0 != 0
            || h.reserved_hdr_tail.iter().any(|&b| b != 0)
            || self._pad_64.iter().any(|&b| b != 0)
            || (h.flags & !AFARS_ALL_FLAGS) != 0
            || (h.lfo_active_mask & !0x0F) != 0
            || (h.lfo_rate_oct_mask & !0x0F) != 0
        {
            return Err(VmError::InvalidArenaHeader);
        }
        if h.switch_ramp_frames != 0
            && !(AFARS_SWITCH_RAMP_MIN_FRAMES..=AFARS_SWITCH_RAMP_MAX_FRAMES)
                .contains(&h.switch_ramp_frames)
        {
            return Err(VmError::InvalidArenaHeader);
        }
        for &hz in &h.lfo_base_hz {
            let v = hz.get();
            if !v.is_finite() || !(0.0..=16.0).contains(&v) {
                return Err(VmError::InvalidArenaHeader);
            }
        }
        if !all_u16_fp16_finite(&h.lfo_skew_fp16)
            || !all_u16_fp16_finite(&h.lfo_fm_lt_fp16)
            || !all_u16_fp16_finite(&h.env_pade_den_fp16)
            || !all_u16_fp16_finite(&h.dyn_gate_base_fp16)
        {
            return Err(VmError::InvalidArenaHeader);
        }
        for &den_u16 in &h.env_pade_den_fp16 {
            if fp16_to_f32(den_u16.get()) < 0.0 {
                return Err(VmError::InvalidArenaHeader);
            }
        }
        for (p, &def_opt) in h.default_switch_opts.iter().enumerate() {
            let is_sw = (h.switch_ctrl_mask.get() & (1_u16 << p)) != 0;
            if is_sw {
                if def_opt > 15 {
                    return Err(VmError::InvalidControlDescriptor);
                }
            } else if def_opt != 0 {
                return Err(VmError::InvalidControlDescriptor);
            }
        }

        if !self.is_active() {
            if h.magic != [0; 4] && h.magic != CONTROL_BUS_AFARS_MAGIC {
                return Err(VmError::InvalidArenaHeader);
            }
            return Ok(());
        }
        if h.magic != CONTROL_BUS_AFARS_MAGIC {
            return Err(VmError::InvalidArenaHeader);
        }
        let n_targets = usize::from(h.num_targets);
        let n_sw = usize::from(h.num_sw_rows);
        let n_curves = usize::from(h.num_curves_1d);
        let n_terms1d = usize::from(h.num_terms_1d);
        let n_cliques = usize::from(h.num_cliques);
        let n_cterm = usize::from(h.num_clique_terms);
        let n_dyn = usize::from(h.num_dyn_terms);
        if n_targets > AFARS_MAX_TARGETS
            || n_sw > AFARS_MAX_SW_ROWS
            || n_curves > AFARS_MAX_CURVES_1D
            || n_terms1d > AFARS_MAX_TERMS_1D
            || n_cliques > AFARS_MAX_CLIQUES
            || n_cterm > AFARS_MAX_CLIQUE_TERMS
            || n_dyn > AFARS_MAX_DYN_TERMS
        {
            return Err(VmError::InvalidArenaHeader);
        }
        let te = h.tier_target_end;
        if te[0] > te[1] || te[1] > te[2] || te[2] > te[3] || usize::from(te[3]) != n_targets {
            return Err(VmError::InvalidArenaHeader);
        }

        self.validate_target_ids(n_targets, te)?;
        self.validate_switch_rows(n_sw, h.switch_ctrl_mask.get(), &h.default_switch_opts)?;
        self.validate_curves_and_terms_1d(
            n_curves,
            n_terms1d,
            n_targets,
            h.switch_ctrl_mask.get(),
        )?;
        self.validate_cliques_and_terms(n_cliques, n_cterm, n_targets, h.switch_ctrl_mask.get())?;
        self.validate_dyn_terms(n_dyn, n_targets)?;
        self.validate_dense_z_head_finite()?;
        Ok(())
    }

    fn validate_target_ids(&self, n_targets: usize, te: [u8; 4]) -> Result<(), VmError> {
        let mut prev_tier = 0_u8;
        for slot in 0..n_targets {
            let id = AfarsTargetId(self.target_ids[slot].get());
            if !id.is_valid() {
                return Err(VmError::InvalidControlDescriptor);
            }
            let tier = id.owner_tier();
            if tier < prev_tier {
                return Err(VmError::InvalidControlDescriptor);
            }
            let lo_bound = if tier == 0 {
                0
            } else {
                usize::from(te[usize::from(tier - 1)])
            };
            let hi_bound = usize::from(te[usize::from(tier)]);
            if slot < lo_bound || slot >= hi_bound {
                return Err(VmError::InvalidControlDescriptor);
            }
            for earlier in 0..slot {
                if self.target_ids[earlier].get() == id.raw() {
                    return Err(VmError::InvalidControlDescriptor);
                }
            }
            prev_tier = tier;
        }
        for slot in n_targets..AFARS_MAX_TARGETS {
            if self.target_ids[slot].get() != AFARS_TARGET_NONE_RAW {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
        Ok(())
    }

    fn validate_switch_rows(
        &self,
        n_sw: usize,
        sw_mask: u16,
        default_opts: &[u8; 16],
    ) -> Result<(), VmError> {
        for r in 0..n_sw {
            let row = &self.sw_rows[r];
            if row.reserved_sw.iter().any(|&b| b != 0) || !all_u16_fp16_finite(&row.deltas_fp16) {
                return Err(VmError::InvalidArenaHeader);
            }
            let mask = row.match_mask.get();
            if mask == 0 || (mask & !sw_mask) != 0 {
                return Err(VmError::InvalidControlDescriptor);
            }
            let mut differs_from_default = false;
            for p in 0..16_usize {
                if (mask & (1_u16 << p)) != 0 {
                    if row.match_opts[p] > 15 {
                        return Err(VmError::InvalidControlDescriptor);
                    }
                    if row.match_opts[p] != default_opts[p] {
                        differs_from_default = true;
                    }
                } else if row.match_opts[p] != 0 {
                    return Err(VmError::InvalidControlDescriptor);
                }
            }
            if !differs_from_default {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
        Ok(())
    }

    fn validate_curves_and_terms_1d(
        &self,
        n_curves: usize,
        n_terms1d: usize,
        n_targets: usize,
        sw_mask: u16,
    ) -> Result<(), VmError> {
        for c in 0..n_curves {
            let hdr = &self.curves_1d[c];
            if hdr.reserved != [0; 4] {
                return Err(VmError::InvalidArenaHeader);
            }
            if hdr.num_knots == 0 {
                continue;
            }
            let k_cnt = usize::from(hdr.num_knots);
            if hdr.ctrl_idx >= 16
                || (sw_mask & (1_u16 << hdr.ctrl_idx)) != 0
                || !(2..=AFARS_MAX_KNOTS).contains(&k_cnt)
                || usize::from(hdr.anchor_idx) >= k_cnt
            {
                return Err(VmError::InvalidControlDescriptor);
            }
            if hdr.cond_sw_ctrl == AFARS_COND_SW_UNCONDITIONAL {
                if hdr.cond_sw_opt_mask.get() != 0 {
                    return Err(VmError::InvalidControlDescriptor);
                }
            } else if hdr.cond_sw_ctrl >= 16
                || (sw_mask & (1_u16 << hdr.cond_sw_ctrl)) == 0
                || hdr.cond_sw_opt_mask.get() == 0
            {
                return Err(VmError::InvalidControlDescriptor);
            }
            let t_start = usize::from(hdr.term_start);
            let t_end = t_start + usize::from(hdr.term_count);
            if t_end > n_terms1d {
                return Err(VmError::InvalidControlDescriptor);
            }
            for k in 0..k_cnt {
                let u = hdr.knots_norm[k].get();
                if !u.is_finite() || !(-1.0..=1.0).contains(&u) {
                    return Err(VmError::InvalidControlDescriptor);
                }
                if k > 0 && u <= hdr.knots_norm[k - 1].get() {
                    return Err(VmError::InvalidControlDescriptor);
                }
            }
            for j in 0..(k_cnt - 1) {
                let inv_h = hdr.inv_seg_h[j].get();
                let w = fp16_to_f32(hdr.pade_w_fp16[j].get());
                let h_div_w = fp16_to_f32(hdr.h_div_w_fp16[j].get());
                if !inv_h.is_finite()
                    || inv_h <= 0.0
                    || !w.is_finite()
                    || w <= 0.0
                    || !h_div_w.is_finite()
                    || h_div_w <= 0.0
                {
                    return Err(VmError::InvalidControlDescriptor);
                }
            }
            let a_idx = usize::from(hdr.anchor_idx);
            if c < AFARS_CURVE1D_Z_HEAD_COUNT {
                for &z_u16 in &self.curve1d_z_head_fp16[c][a_idx] {
                    if !fp16_bits_is_zero(z_u16.get()) {
                        return Err(VmError::InvalidControlDescriptor);
                    }
                }
            }
            for t in t_start..t_end {
                let term = &self.terms_1d[t];
                if term.flags != 0
                    || term.reserved != 0
                    || usize::from(term.curve_idx) != c
                    || usize::from(term.target_slot) >= n_targets
                    || !all_u16_fp16_finite(&term.y_knots_fp16)
                    || !all_u16_fp16_finite(&term.s_knots_fp16)
                    || !fp16_bits_is_zero(term.y_knots_fp16[a_idx].get())
                {
                    return Err(VmError::InvalidControlDescriptor);
                }
            }
        }
        for t in 0..n_terms1d {
            let term = &self.terms_1d[t];
            if term.flags != 0
                || term.reserved != 0
                || usize::from(term.curve_idx) >= n_curves
                || usize::from(term.target_slot) >= n_targets
                || !all_u16_fp16_finite(&term.y_knots_fp16)
                || !all_u16_fp16_finite(&term.s_knots_fp16)
            {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
        Ok(())
    }

    fn validate_cliques_and_terms(
        &self,
        n_cliques: usize,
        n_cterm: usize,
        n_targets: usize,
        sw_mask: u16,
    ) -> Result<(), VmError> {
        for c in 0..n_cliques {
            let cl = &self.cliques[c];
            if cl.reserved0 != 0 || cl.reserved1 != [0; 2] || cl.reserved2 != [0; 4] {
                return Err(VmError::InvalidArenaHeader);
            }
            if cl.arity == 0 {
                continue;
            }
            let arity = usize::from(cl.arity);
            if arity != 2 && arity != 3 {
                return Err(VmError::InvalidControlDescriptor);
            }
            if cl.cond_sw_ctrl == AFARS_COND_SW_UNCONDITIONAL {
                if cl.cond_sw_opt_mask.get() != 0 {
                    return Err(VmError::InvalidControlDescriptor);
                }
            } else if cl.cond_sw_ctrl >= 16
                || (sw_mask & (1_u16 << cl.cond_sw_ctrl)) == 0
                || cl.cond_sw_opt_mask.get() == 0
            {
                return Err(VmError::InvalidControlDescriptor);
            }
            let t_start = usize::from(cl.term_start);
            let t_end = t_start + usize::from(cl.term_count);
            if t_end > n_cterm {
                return Err(VmError::InvalidControlDescriptor);
            }
            for a in 0..arity {
                let ci = cl.ctrl_indices[a];
                if ci >= 16 || (sw_mask & (1_u16 << ci)) != 0 {
                    return Err(VmError::InvalidControlDescriptor);
                }
                for prev in 0..a {
                    if cl.ctrl_indices[prev] == ci {
                        return Err(VmError::InvalidControlDescriptor);
                    }
                }
                let anc = cl.anchors[a].get();
                let inv_n = cl.inv_span_neg[a].get();
                let inv_p = cl.inv_span_pos[a].get();
                let wn = fp16_to_f32(cl.pade_w_neg_fp16[a].get());
                let wp = fp16_to_f32(cl.pade_w_pos_fp16[a].get());
                if !anc.is_finite()
                    || !(-1.0..=1.0).contains(&anc)
                    || !inv_n.is_finite()
                    || inv_n < 0.0
                    || !inv_p.is_finite()
                    || inv_p < 0.0
                    || !wn.is_finite()
                    || wn <= 0.0
                    || !wp.is_finite()
                    || wp <= 0.0
                {
                    return Err(VmError::InvalidControlDescriptor);
                }
            }
            let n_oct = 1_usize << arity;
            for t in t_start..t_end {
                let term = &self.clique_terms[t];
                if term.flags != 0
                    || term.reserved != 0
                    || usize::from(term.clique_idx) != c
                    || usize::from(term.target_slot) >= n_targets
                    || !all_u16_fp16_finite(&term.coeffs_fp16)
                {
                    return Err(VmError::InvalidControlDescriptor);
                }
                for o in n_oct..8 {
                    if !fp16_bits_is_zero(term.coeffs_fp16[o].get()) {
                        return Err(VmError::InvalidControlDescriptor);
                    }
                }
            }
        }
        for t in 0..n_cterm {
            let term = &self.clique_terms[t];
            if term.flags != 0
                || term.reserved != 0
                || usize::from(term.clique_idx) >= n_cliques
                || usize::from(term.target_slot) >= n_targets
                || !all_u16_fp16_finite(&term.coeffs_fp16)
            {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
        Ok(())
    }

    fn validate_dyn_terms(&self, n_dyn: usize, n_targets: usize) -> Result<(), VmError> {
        for e in 0..n_dyn {
            let edge = &self.dyn_terms[e];
            let slot = usize::from(edge.target_slot);
            if slot >= n_targets
                || usize::from(edge.dyn_ch) >= AFARS_DYN_CHANNELS
                || !fp16_bits_is_finite(edge.weight_fp16.get())
            {
                return Err(VmError::InvalidControlDescriptor);
            }
            let tid = AfarsTargetId(self.target_ids[slot].get());
            if tid.is_dynamic_control_target() {
                return Err(VmError::InvalidControlDescriptor);
            }
        }
        Ok(())
    }

    fn validate_dense_z_head_finite(&self) -> Result<(), VmError> {
        for row in &self.sw_z_head_fp16 {
            if !all_u16_fp16_finite(row) {
                return Err(VmError::InvalidArenaHeader);
            }
        }
        for curve in &self.curve1d_z_head_fp16 {
            for row in curve {
                if !all_u16_fp16_finite(row) {
                    return Err(VmError::InvalidArenaHeader);
                }
            }
        }
        for clique in &self.clique_z_head_fp16 {
            for row in clique {
                if !all_u16_fp16_finite(row) {
                    return Err(VmError::InvalidArenaHeader);
                }
            }
        }
        for row in &self.dyn_z_head_fp16 {
            if !all_u16_fp16_finite(row) {
                return Err(VmError::InvalidArenaHeader);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bin::arena_wire::afars::{
        AFARS_FLAG_QUAD_LFO, AfarsDynTermWire, AfarsTargetKind, CONTROL_BUS_AFARS_WIRE_BYTES,
        OpTQuadParam, StripLParam,
    };
    use crate::math::f32_to_fp16;
    use zerocopy::byteorder::little_endian::F32;
    use zerocopy::{FromBytes, IntoBytes};

    fn sample_valid_wire() -> ControlBusAfarsV5Wire {
        let mut wire = ControlBusAfarsV5Wire::active_empty();
        wire.hdr.flags |= AFARS_FLAG_QUAD_LFO;
        wire.hdr.lfo_active_mask = 0x03;
        wire.hdr.lfo_base_hz = [F32::new(1.5), F32::new(3.0), F32::new(0.0), F32::new(0.0)];
        wire.hdr.env_pade_den_fp16[0] = U16::new(f32_to_fp16(0.5));
        wire.hdr.switch_ctrl_mask = U16::new(0b0001);
        wire.hdr.default_switch_opts[0] = 0;

        let t0 = AfarsTargetId::encode(AfarsTargetKind::StripL {
            strip: 0,
            stage: 0,
            lane: 0,
            param: StripLParam::Log2Fc,
        })
        .unwrap();
        let t1 = AfarsTargetId::encode(AfarsTargetKind::DynGateCh { ch: 0 }).unwrap();
        let t2 = AfarsTargetId::encode(AfarsTargetKind::StripLog2Gain { strip: 1 }).unwrap();
        let t3 = AfarsTargetId::encode(AfarsTargetKind::OpTQuad {
            quad: 2,
            param: OpTQuadParam::GLoop,
        })
        .unwrap();
        wire.target_ids[..4].copy_from_slice(&[t0, t1, t2, t3].map(|t| U16::new(t.raw())));
        wire.hdr.num_targets = 4;
        wire.recompute_tier_target_ends().unwrap();

        wire.hdr.num_sw_rows = 1;
        wire.sw_rows[0].match_mask = U16::new(0b0001);
        wire.sw_rows[0].match_opts[0] = 1;
        wire.sw_rows[0].deltas_fp16[0] = U16::new(f32_to_fp16(0.5));

        wire.hdr.num_curves_1d = 1;
        wire.hdr.num_terms_1d = 1;
        wire.curves_1d[0] = ControlBusAfarsV5Wire::build_curve_1d_header(
            1,
            &[-1.0, 0.0, 1.0],
            1,
            &[1.0, 2.0],
            None,
            0,
            1,
        )
        .unwrap();
        wire.terms_1d[0].target_slot = 0;
        wire.terms_1d[0].curve_idx = 0;
        wire.terms_1d[0].y_knots_fp16[0] = U16::new(f32_to_fp16(-0.5));
        wire.terms_1d[0].y_knots_fp16[2] = U16::new(f32_to_fp16(0.75));

        wire.hdr.num_cliques = 1;
        wire.hdr.num_clique_terms = 1;
        wire.cliques[0] = ControlBusAfarsV5Wire::build_clique_header(
            &[1, 2],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 1.0],
            None,
            0,
            1,
        )
        .unwrap();
        wire.clique_terms[0].target_slot = 2;
        wire.clique_terms[0].clique_idx = 0;
        wire.clique_terms[0].coeffs_fp16[3] = U16::new(f32_to_fp16(0.25));

        wire.hdr.num_dyn_terms = 1;
        wire.dyn_terms[0] = AfarsDynTermWire {
            target_slot: 0,
            dyn_ch: 0,
            weight_fp16: U16::new(f32_to_fp16(0.125)),
        };
        wire
    }

    /// verify[container.dnam.afars-profile]
    /// verify[dsp.ctrl.accum.afars-scaling]
    #[test]
    fn test_afars_wire_roundtrip_and_fail_closed_validation() {
        let inactive = ControlBusAfarsV5Wire::inactive_default();
        assert_eq!(inactive.as_bytes().len(), CONTROL_BUS_AFARS_WIRE_BYTES);
        assert!(inactive.validate().is_ok());

        let wire = sample_valid_wire();
        assert_eq!(wire.hdr.tier_target_end, [2, 3, 4, 4]);
        let view = ControlBusAfarsV5Wire::ref_from_bytes(wire.as_bytes()).unwrap();
        assert_eq!(view, &wire);
        assert!(view.validate().is_ok());

        let mut bad_unsorted = wire;
        bad_unsorted.target_ids.swap(0, 2);
        assert_eq!(
            bad_unsorted.validate(),
            Err(VmError::InvalidControlDescriptor)
        );

        let mut bad_dup = wire;
        bad_dup.target_ids[1] = bad_dup.target_ids[0];
        assert_eq!(bad_dup.validate(), Err(VmError::InvalidControlDescriptor));

        let mut bad_sw_default = wire;
        bad_sw_default.sw_rows[0].match_opts[0] = 0;
        assert_eq!(
            bad_sw_default.validate(),
            Err(VmError::InvalidControlDescriptor)
        );

        let mut bad_anchor = wire;
        bad_anchor.terms_1d[0].y_knots_fp16[1] = U16::new(f32_to_fp16(0.1));
        assert_eq!(
            bad_anchor.validate(),
            Err(VmError::InvalidControlDescriptor)
        );

        let mut bad_z_anchor = wire;
        bad_z_anchor.curve1d_z_head_fp16[0][1][0] = U16::new(f32_to_fp16(0.1));
        assert_eq!(
            bad_z_anchor.validate(),
            Err(VmError::InvalidControlDescriptor)
        );

        let mut bad_dyn_cycle = wire;
        bad_dyn_cycle.dyn_terms[0].target_slot = 1;
        assert_eq!(
            bad_dyn_cycle.validate(),
            Err(VmError::InvalidControlDescriptor)
        );

        let mut bad_pad = wire;
        bad_pad._pad_64[15] = 1;
        assert_eq!(bad_pad.validate(), Err(VmError::InvalidArenaHeader));

        let mut bad_nan = wire;
        bad_nan.dyn_z_head_fp16[0][0] = U16::new(0x7E00);
        assert_eq!(bad_nan.validate(), Err(VmError::InvalidArenaHeader));

        let mut bad_ramp = wire;
        bad_ramp.hdr.switch_ramp_frames = 8;
        assert_eq!(bad_ramp.validate(), Err(VmError::InvalidArenaHeader));

        let mut bad_neg_env_den = wire;
        bad_neg_env_den.hdr.env_pade_den_fp16[0] = U16::new(f32_to_fp16(-0.5));
        assert_eq!(bad_neg_env_den.validate(), Err(VmError::InvalidArenaHeader));

        let mut bad_2d_hi_oct = wire;
        bad_2d_hi_oct.clique_terms[0].coeffs_fp16[4] = U16::new(f32_to_fp16(0.1));
        assert_eq!(
            bad_2d_hi_oct.validate(),
            Err(VmError::InvalidControlDescriptor)
        );

        // Exhaustive header/table fail-closed checks.
        let mut w = wire;
        w.hdr.magic = *b"NOPE";
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.flags |= 0x80;
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.lfo_active_mask = 0x10;
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.lfo_base_hz[0] = F32::new(-1.0);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.lfo_skew_fp16[0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.lfo_fm_lt_fp16[0] = U16::new(0x7C00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.dyn_gate_base_fp16[0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.hdr.tier_target_end[0] = 3;
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.target_ids[5] = U16::new(1);
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.sw_rows[0].match_mask = U16::new(0b0010); // not in switch_ctrl_mask
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.sw_rows[0].deltas_fp16[0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.curves_1d[0].ctrl_idx = 0; // switch ctrl cannot have 1D curve
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.curves_1d[0].knots_norm[1] = F32::new(-1.0); // non-strictly monotone
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.terms_1d[0].curve_idx = 2; // mismatched curve_idx
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.terms_1d[0].y_knots_fp16[0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.cliques[0].arity = 1;
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.clique_terms[0].coeffs_fp16[0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.dyn_terms[0].dyn_ch = 12;
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.dyn_terms[0].weight_fp16 = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidControlDescriptor));
        w = wire;
        w.sw_z_head_fp16[0][0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.curve1d_z_head_fp16[0][0][0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
        w = wire;
        w.clique_z_head_fp16[0][0][0] = U16::new(0x7E00);
        assert_eq!(w.validate(), Err(VmError::InvalidArenaHeader));
    }
}
