//! Layer 2 Post-`S_3` `[L_4, L_5]` Modal Pole-Angle Phase Coding buyer watermarking & black-box
//! scoring (`ref[sec.watermark.seed-derivation]`, `ref[sec.watermark.orthogonal-gauge]`).

use zerocopy::FromBytes;
use zerocopy::byteorder::little_endian::F32;

use super::{STAGE3_KAUTZ_BLOCKS_PER_TIER, kautz_soa_byte_offset, max_tiers_for_arena_len};
use crate::container::ARENA_OFFSET_LITE_END;
#[cfg(test)]
use crate::container::ARENA_OFFSET_ULTRA_END;
use crate::provenance::sha256::sha256_digest;
use crate::schema::{DnamError, cold_sqrt_f64};
use dnam_vm::bin::StripLStageWire;

/// Maximum Layer 2 modal pole log-frequency / phase perturbation (`8.726646e-4`, `0.00 dB` damping change).
pub const PHASE_CODING_MAX_RAD: f32 = 8.726_646e-4;

const MIN_MODAL_LOG2_FC: f32 = 3.33;
const MAX_MODAL_LOG2_FC: f32 = 14.30;

#[inline]
const fn floor_f64(x: f64) -> f64 {
    let t = x as i64;
    if (t as f64) > x {
        (t - 1) as f64
    } else {
        t as f64
    }
}

#[inline]
fn snap_pole_angle_guard_band(val: f32, lo: f32, hi: f32) -> f32 {
    const BIN_WIDTH: f64 = 0.01;
    let cell = (val as f64) / BIN_WIDTH;
    let base = floor_f64(cell);
    let frac = cell - base;
    let snapped = if frac < 0.2 {
        ((base + 0.2) * BIN_WIDTH) as f32
    } else if frac > 0.8 {
        ((base + 0.8) * BIN_WIDTH) as f32
    } else {
        val
    };
    snapped.clamp(lo, hi)
}

#[inline]
fn derive_phase_coding_tier_digest(buyer_seed: &[u8; 32], tier: u8) -> [u8; 32] {
    let mut msg = [0u8; 17 + 32 + 1];
    msg[0..17].copy_from_slice(b"DNAM-WM-PHASE-V1:");
    msg[17..49].copy_from_slice(buyer_seed);
    msg[49] = tier;
    sha256_digest(&msg)
}

#[inline]
fn phase_chip_from_digest(digest: &[u8; 32], chip_idx: usize) -> f32 {
    let byte = digest[(chip_idx / 8) & 31];
    let bit = (byte >> (chip_idx & 7)) & 1;
    if bit == 1 { 1.0_f32 } else { -1.0_f32 }
}

/// Applies **Layer 2 (Post-`S_3` `[L_4, L_5]` Modal Pole-Angle Phase Coding)** in-place on
/// `Arena 0..3` using domain tag `"DNAM-WM-PHASE-V1"` (`delta_rad <= PHASE_CODING_MAX_RAD = 8.726646e-4`):
/// - Perturbs each tier's post-`S_3` `[L_4, L_5]` biquad `log2_fc_hz` (`[8, 8, 16, 32]` added /
///   `[8, 16, 32, 64]` cumulative biquads across `Lite..Ultra`) by $\pm\Delta$ (`0.00 dB` damping
///   `k_fp16` change).
pub fn apply_phase_coding_watermark(
    arena: &mut [u8],
    buyer_seed: &[u8; 32],
    delta_rad: f32,
) -> Result<(), DnamError> {
    let max_tiers = max_tiers_for_arena_len(arena.len());
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_OFFSET_LITE_END as usize,
            actual: arena.len(),
        });
    }
    let step = delta_rad.clamp(0.0, PHASE_CODING_MAX_RAD);

    for tier in 0..max_tiers {
        let digest = derive_phase_coding_tier_digest(buyer_seed, tier as u8);
        let blocks = STAGE3_KAUTZ_BLOCKS_PER_TIER[tier];
        for blk in 0..blocks {
            let base = kautz_soa_byte_offset(tier, blk);
            let Ok((block_wire, _)) = StripLStageWire::mut_from_prefix(&mut arena[base..]) else {
                continue;
            };
            for lane in 0..4 {
                let log2_fc = block_wire.log2_fc_hz[lane].get();
                if (MIN_MODAL_LOG2_FC..=MAX_MODAL_LOG2_FC).contains(&log2_fc) {
                    let snapped =
                        snap_pole_angle_guard_band(log2_fc, MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
                    let chip_idx = blk * 4 + lane;
                    let chip = phase_chip_from_digest(&digest, chip_idx);
                    let perturbed =
                        (snapped + step * chip).clamp(MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
                    block_wire.log2_fc_hz[lane] = F32::new(perturbed);
                }
            }
        }
    }
    Ok(())
}

/// Computes the Layer 2 pole-frequency phase-coding Z-score ($\sigma$) of a suspect `Arena 0..3`
/// against `master_arena` and a candidate `buyer_seed` (`"DNAM-WM-PHASE-V1"`).
pub fn score_phase_coding_arena(
    master_arena: &[u8],
    suspect_arena: &[u8],
    buyer_seed: &[u8; 32],
) -> Result<f64, DnamError> {
    let shared_len = master_arena.len().min(suspect_arena.len());
    let max_tiers = max_tiers_for_arena_len(shared_len);
    if max_tiers == 0 {
        return Err(DnamError::BufferTooSmall {
            expected: ARENA_OFFSET_LITE_END as usize,
            actual: shared_len,
        });
    }
    let mut corr = 0.0_f64;
    let mut active = 0.0_f64;

    for tier in 0..max_tiers {
        let digest = derive_phase_coding_tier_digest(buyer_seed, tier as u8);
        let blocks = STAGE3_KAUTZ_BLOCKS_PER_TIER[tier];
        for blk in 0..blocks {
            let base = kautz_soa_byte_offset(tier, blk);
            let Ok((m_blk, _)) = StripLStageWire::ref_from_prefix(&master_arena[base..]) else {
                continue;
            };
            let Ok((s_blk, _)) = StripLStageWire::ref_from_prefix(&suspect_arena[base..]) else {
                continue;
            };
            for lane in 0..4 {
                let fc_m = m_blk.log2_fc_hz[lane].get();
                if !(MIN_MODAL_LOG2_FC..=MAX_MODAL_LOG2_FC).contains(&fc_m) {
                    continue;
                }
                let fc_s = s_blk.log2_fc_hz[lane].get();
                if ((fc_s - fc_m) as f64).abs() <= 1e-6 {
                    continue;
                }
                let chip_idx = blk * 4 + lane;
                let chip = phase_chip_from_digest(&digest, chip_idx) as f64;
                let carrier_m =
                    snap_pole_angle_guard_band(fc_m, MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
                let diff = (fc_s - carrier_m) as f64;
                let y = if diff > 1e-6 {
                    1.0
                } else if diff < -1e-6 {
                    -1.0
                } else {
                    0.0
                };
                corr += chip * y;
                active += y * y;
            }
        }
    }
    Ok(corr / cold_sqrt_f64(active.max(1.0)))
}

/// Computes the black-box Stage C pole-frequency phase correlation Z-score $Z_{\text{phase},j}$
/// from extracted/identified modal pole log-frequencies (`master_pole_angles` vs `suspect_pole_angles`)
/// against a candidate `buyer_seed` (`"DNAM-WM-PHASE-V1"`).
pub fn score_phase_coding_blackbox(
    master_pole_angles: &[f32],
    suspect_pole_angles: &[f32],
    buyer_seed: &[u8; 32],
) -> Result<f64, DnamError> {
    let n = master_pole_angles.len().min(suspect_pole_angles.len());
    if n < 4 {
        return Err(DnamError::BufferTooSmall {
            expected: 4,
            actual: n,
        });
    }
    let tier_counts = [8_usize, 8, 16, 32];
    let mut corr = 0.0_f64;
    let mut active = 0.0_f64;
    let mut global_idx = 0_usize;

    for (tier, &cnt) in tier_counts.iter().enumerate() {
        let digest = derive_phase_coding_tier_digest(buyer_seed, tier as u8);
        for c in 0..cnt {
            if global_idx >= n {
                break;
            }
            let fc_m = master_pole_angles[global_idx];
            let fc_s = suspect_pole_angles[global_idx];
            global_idx += 1;
            if ((fc_s - fc_m) as f64).abs() <= 1e-6 {
                continue;
            }
            let chip = phase_chip_from_digest(&digest, c) as f64;
            let carrier_m = snap_pole_angle_guard_band(fc_m, MIN_MODAL_LOG2_FC, MAX_MODAL_LOG2_FC);
            let diff = (fc_s - carrier_m) as f64;
            let y = if diff > 1e-6 {
                1.0
            } else if diff < -1e-6 {
                -1.0
            } else {
                0.0
            };
            corr += chip * y;
            active += y * y;
        }
    }
    Ok(corr / cold_sqrt_f64(active.max(1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase_coding_scoring_sign_and_blackbox_branches() {
        let mut short = [0u8; 512];
        assert!(
            apply_phase_coding_watermark(&mut short, &[0x11; 32], PHASE_CODING_MAX_RAD).is_err()
        );
        assert!(score_phase_coding_arena(&short, &short, &[0x11; 32]).is_err());
        assert!(score_phase_coding_blackbox(&[0.1; 2], &[0.1; 2], &[0x11; 32]).is_err());

        let mut master = alloc::vec![0u8; ARENA_OFFSET_ULTRA_END as usize];
        let mut master_angles = alloc::vec::Vec::with_capacity(64);
        for tier in 0..4 {
            for blk in 0..STAGE3_KAUTZ_BLOCKS_PER_TIER[tier] {
                let base = kautz_soa_byte_offset(tier, blk);
                let (block_wire, _) =
                    StripLStageWire::mut_from_prefix(&mut master[base..]).unwrap();
                for lane in 0..4 {
                    let fc = 6.255 + 0.35 * (lane as f32) + 0.12 * (tier as f32);
                    block_wire.log2_fc_hz[lane] = F32::new(fc);
                    master_angles.push(fc);
                }
            }
        }

        let seed = [0x3Cu8; 32];
        let mut wm = master.clone();
        apply_phase_coding_watermark(&mut wm, &seed, PHASE_CODING_MAX_RAD).unwrap();

        assert_eq!(
            score_phase_coding_arena(&master, &master, &seed).unwrap(),
            0.0
        );
        let z_pos = score_phase_coding_arena(&master, &wm, &seed).unwrap();
        assert!(z_pos > 3.9);

        let mut suspect_angles = alloc::vec::Vec::with_capacity(64);
        for tier in 0..4 {
            for blk in 0..STAGE3_KAUTZ_BLOCKS_PER_TIER[tier] {
                let base = kautz_soa_byte_offset(tier, blk);
                let (block_wire, _) = StripLStageWire::ref_from_prefix(&wm[base..]).unwrap();
                for lane in 0..4 {
                    suspect_angles.push(block_wire.log2_fc_hz[lane].get());
                }
            }
        }
        let z_bb = score_phase_coding_blackbox(&master_angles, &suspect_angles, &seed).unwrap();
        assert!((z_bb - z_pos).abs() < 1e-9);

        // Near-boundary log2_fc_hz values snap into [0.2, 0.8] guard band before ±step perturbation.
        let mut guard_arena = alloc::vec![0u8; ARENA_OFFSET_LITE_END as usize];
        {
            let base = kautz_soa_byte_offset(0, 0);
            let (blk, _) = StripLStageWire::mut_from_prefix(&mut guard_arena[base..]).unwrap();
            blk.log2_fc_hz[0] = F32::new(8.250_001);
            blk.log2_fc_hz[1] = F32::new(8.259_999);
        }
        apply_phase_coding_watermark(&mut guard_arena, &seed, PHASE_CODING_MAX_RAD).unwrap();
        {
            let base = kautz_soa_byte_offset(0, 0);
            let (blk, _) = StripLStageWire::ref_from_prefix(&guard_arena[base..]).unwrap();
            for lane in 0..2 {
                let fc = blk.log2_fc_hz[lane].get();
                let frac = (fc / 0.01) - ((fc / 0.01) as i32 as f32);
                assert!(
                    (0.11..=0.89).contains(&frac),
                    "lane {lane} escaped guard band frac={frac}"
                );
            }
        }

        let z_bb_short = score_phase_coding_blackbox(&[7.5; 6], &[7.5; 6], &seed).unwrap();
        assert_eq!(z_bb_short, 0.0);
        let mut s_bb = master_angles.clone();
        s_bb[0] += 1e-4;
        s_bb[1] -= 1e-4;
        assert!(
            score_phase_coding_blackbox(&master_angles, &s_bb, &seed)
                .unwrap()
                .is_finite()
        );
    }
}
