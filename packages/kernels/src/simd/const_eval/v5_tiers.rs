//! Compile-time fixed-shape `SONA v5.0` seven-atom tier capacity profiles and structural
//! constants (`[1, 2, 4, 8]` homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strips,
//! `28` readout features/strip, unified `1x` `T` reflections and delay quads, `PDC`, and `STAT`
//! column ceilings; `ADR-0030`, `ref[arch.tiers.arena-hierarchy]`, `ref[arch.simd.lane-packing]`,
//! `ref[repo.code.constant-eval-and-derivations]`).
//!
//! Strictly `#![no_std]`, zero `f64`/`u64`/`i64`, `spirv-unknown-naga-wgsl`-clean.

/// Number of nested `SONA v5.0` quality tiers (`[Lite, Full, Pro, Ultra]`).
pub const SONA_V5_TIER_COUNT: usize = 4;

/// Pure `2x` geometric strip counts per tier `[Lite, Full, Pro, Ultra]` (`[1, 2, 4, 8]`).
pub const SONA_V5_STRIPS_PER_TIER: [usize; SONA_V5_TIER_COUNT] = [1, 2, 4, 8];

/// Maximum homogeneous strips at `SONA v5.0` `Ultra` (`8`).
pub const SONA_V5_MAX_STRIPS: usize = SONA_V5_STRIPS_PER_TIER[SONA_V5_TIER_COUNT - 1];

/// Interleaved `[L -> M -> D -> S]` cells per homogeneous strip (`4`).
pub const SONA_V5_CELLS_PER_STRIP: usize = 4;

/// Linear `TPT-SVF` (`L_0..L_5`) stages per strip (`4` cell stages + coupled `[L_4 -> M_4 -> L_5]` = `6`).
pub const SONA_V5_STAGES_L: usize = SONA_V5_CELLS_PER_STRIP + 2;

/// Cross-lane mixer (`M_0..M_4`) stages per strip (`4` cell mixers + post-`S_3` `M_4` = `5`).
pub const SONA_V5_STAGES_M: usize = SONA_V5_CELLS_PER_STRIP + 1;

/// Ballistic/flux dynamic (`D_0..D_3`) stages per strip (`4`).
pub const SONA_V5_STAGES_D: usize = SONA_V5_CELLS_PER_STRIP;

/// Memoryless anti-aliased waveshaper (`S_0..S_3`) stages per strip (`4`).
pub const SONA_V5_STAGES_S: usize = SONA_V5_CELLS_PER_STRIP;

/// SIMD lanes per audio channel inside each homogeneous strip (`4` = `KernelVec4`).
pub const SONA_V5_LANES_PER_CHANNEL: usize = 4;

/// Stereo SIMD lanes per homogeneous strip (`4L + 4R = 8` = `StereoVec8`).
pub const SONA_V5_STEREO_LANES_PER_STRIP: usize = SONA_V5_LANES_PER_CHANNEL * 2;

/// Binomially delay-matched `[LP, BP]` readout taps emitted from `L_2` per strip (`8`).
pub const SONA_V5_L2_READOUT_TAPS: usize = 2 * SONA_V5_LANES_PER_CHANNEL;

/// Zero-completion-delay `[LP, BP]` readout taps emitted from `L_4` per strip (`8`).
pub const SONA_V5_L4_READOUT_TAPS: usize = 2 * SONA_V5_LANES_PER_CHANNEL;

/// Zero-completion-delay `[LP, BP, HP]` readout taps emitted from `L_5` per strip (`12`).
pub const SONA_V5_L5_READOUT_TAPS: usize = 3 * SONA_V5_LANES_PER_CHANNEL;

/// Base feature index of `L_2` `[LP, BP]` taps inside `W_ro[ch][28]` (`0`).
pub const SONA_V5_L2_READOUT_OFFSET: usize = 0;

/// Base feature index of `L_4` `[LP, BP]` taps inside `W_ro[ch][28]` (`8`).
pub const SONA_V5_L4_READOUT_OFFSET: usize = SONA_V5_L2_READOUT_OFFSET + SONA_V5_L2_READOUT_TAPS;

/// Base feature index of `L_5` `[LP, BP, HP]` taps inside `W_ro[ch][28]` (`16`).
pub const SONA_V5_L5_READOUT_OFFSET: usize = SONA_V5_L4_READOUT_OFFSET + SONA_V5_L4_READOUT_TAPS;

/// Orthogonal readout taps emitted per strip (`8` `L_2` `[LP, BP]` + `8` `L_4` `[LP, BP]` + `12` `L_5` `[LP, BP, HP]` = `28`).
pub const SONA_V5_FEATURES_PER_STRIP: usize = SONA_V5_L5_READOUT_OFFSET + SONA_V5_L5_READOUT_TAPS;

/// Stereo direct-dry (`G_di`) columns appended to strip readout features (`2`).
pub const SONA_V5_DRY_COLUMNS: usize = 2;

/// Maximum `uplo = 'U'` `STAT` / `VarPro` column ceiling (`256`).
pub const SONA_V5_STAT_MAX_COLUMNS: usize = 256;

/// Cumulative convex `VarPro` / `STAT` columns per tier `[Lite, Full, Pro, Ultra]` (`[30, 58, 114, 226]`).
pub const SONA_V5_VARPRO_COLUMNS: [usize; SONA_V5_TIER_COUNT] = [
    SONA_V5_STRIPS_PER_TIER[0] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
    SONA_V5_STRIPS_PER_TIER[1] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
    SONA_V5_STRIPS_PER_TIER[2] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
    SONA_V5_STRIPS_PER_TIER[3] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
];

/// Cumulative continuous-lag damped `1x` `T` reflection tap counts per tier `[Lite, Full, Pro, Ultra]` (`[16, 32, 48, 64]`).
pub const SONA_V5_T_REFLECTION_TAPS: [usize; SONA_V5_TIER_COUNT] = [16, 32, 48, 64];

/// Unified `1x` `T` modulated delay quad counts per tier `[Lite, Full, Pro, Ultra]` (`[1, 2, 3, 4]`).
pub const SONA_V5_T_MOD_QUADS: [usize; SONA_V5_TIER_COUNT] = [1, 2, 3, 4];

/// Exact integer `Live 2x` (`HB31_LIVE` up `7.5` + 4-`S` core `1.0` + `DECIM47_LIVE` down `11.5`)
/// `PDC` in `1x` host samples (`20`).
pub const SONA_V5_LIVE_2X_PDC: usize = 20;

/// Exact integer `Master 4x` (`HB63 + z^-1@2x + HB23` up + 4-`S` core `1` + `HB23 + DECIM63_MASTER`
/// down) `PDC` in `1x` host samples (`38`).
pub const SONA_V5_MASTER_4X_PDC: usize = 38;

/// Exact integer `Master 2x` (`176.4/192 kHz`: `HB63` up `15.5` + 4-`S` core `1.0` +
/// `DECIM63_MASTER` down `15.5`) `PDC` in `1x` host samples (`32`).
pub const SONA_V5_MASTER_2X_PDC: usize = 32;

/// Exact integer `1x` bypass (`352.8..384 kHz`: 4-`S` core `2.0` + `SHARP3` `1.0`) `PDC` in `1x`
/// host samples (`3`).
pub const SONA_V5_BYPASS_1X_PDC: usize = 3;

/// Active-hot L1D working-set bytes per tier `[Lite, Full, Pro, Ultra]` (`4,160..21,504 B`).
pub const SONA_V5_HOT_L1D_BYTES: [usize; SONA_V5_TIER_COUNT] = [4_160, 6_784, 12_032, 21_504];

/// Active-hot L1D ceiling bytes per tier `[Lite, Full, Pro, Ultra]` (`4,608..32,768 B`).
pub const SONA_V5_HOT_L1D_CEILINGS: [usize; SONA_V5_TIER_COUNT] = [4_608, 8_192, 16_384, 32_768];

/// Compile-time fixed-shape `SONA v5.0` tier capacity descriptor (`Lite ⊂ Full ⊂ Pro ⊂ Ultra`,
/// `ref[arch.tiers.arena-hierarchy]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SonaV5TierSpec {
    /// Active homogeneous `[L -> M -> D -> S] x 4 + [L_4 -> M_4 -> L_5]` strips (`1, 2, 4, 8`).
    pub strips: usize,
    /// Cumulative continuous-lag damped `1x` `T` reflection taps (`16, 32, 48, 64`).
    pub t_reflection_taps: usize,
    /// Active unified `1x` `T` modulated delay quads (`1, 2, 3, 4`).
    pub t_mod_quads: usize,
    /// Active-hot L1D footprint in bytes (`4,160 / 6,784 / 12,032 / 21,504`).
    pub hot_l1d_bytes: usize,
    /// Normative active-hot L1D ceiling in bytes (`4,608 / 8,192 / 16,384 / 32,768`).
    pub hot_l1d_ceiling_bytes: usize,
}

impl SonaV5TierSpec {
    /// Constructs a compile-time `SONA v5.0` tier profile from tier index `t in 0..4`.
    #[inline(always)]
    #[must_use]
    pub const fn for_tier(tier_idx: usize) -> Self {
        Self {
            strips: SONA_V5_STRIPS_PER_TIER[tier_idx],
            t_reflection_taps: SONA_V5_T_REFLECTION_TAPS[tier_idx],
            t_mod_quads: SONA_V5_T_MOD_QUADS[tier_idx],
            hot_l1d_bytes: SONA_V5_HOT_L1D_BYTES[tier_idx],
            hot_l1d_ceiling_bytes: SONA_V5_HOT_L1D_CEILINGS[tier_idx],
        }
    }

    /// Total stereo SIMD lanes across all active strips (`strips * 8`).
    #[inline(always)]
    #[must_use]
    pub const fn stereo_lanes(&self) -> usize {
        self.strips * SONA_V5_STEREO_LANES_PER_STRIP
    }

    /// Total mono SIMD lanes across all active strips (`strips * 4`).
    #[inline(always)]
    #[must_use]
    pub const fn mono_lanes(&self) -> usize {
        self.strips * SONA_V5_LANES_PER_CHANNEL
    }

    /// Total `L` (`TPT-SVF`) biquads per channel across all active strips (`strips * 6 * 4`).
    #[inline(always)]
    #[must_use]
    pub const fn svf_modes(&self) -> usize {
        self.strips * SONA_V5_STAGES_L * SONA_V5_LANES_PER_CHANNEL
    }

    /// Post-`S_3` coupled `[L_4 -> M_4 -> L_5]` modal biquads per channel (`strips * 2 * 4`).
    #[inline(always)]
    #[must_use]
    pub const fn post_s3_modal_biquads_per_ch(&self) -> usize {
        self.strips * 2 * SONA_V5_LANES_PER_CHANNEL
    }

    /// Total convex `VarPro` / `STAT` columns (`strips * 28 + 2`).
    #[inline(always)]
    #[must_use]
    pub const fn varpro_columns(&self) -> usize {
        self.strips * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS
    }
}

/// `SONA v5.0` `Lite` tier specification (`1` strip = `8` stereo lanes, `30` `VarPro` cols, `4,160 B` L1D).
pub const LITE_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(0);

/// `SONA v5.0` `Full` tier specification (`2` strips = `16` stereo lanes, `58` `VarPro` cols, `6,784 B` L1D).
pub const FULL_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(1);

/// `SONA v5.0` `Pro` tier specification (`4` strips = `32` stereo lanes, `114` `VarPro` cols, `12,032 B` L1D).
pub const PRO_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(2);

/// `SONA v5.0` `Ultra` tier specification (`8` strips = `64` stereo lanes, `226` `VarPro` cols, `21,504 B` L1D).
pub const ULTRA_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(3);

/// Verifies strict `SONA v5.0` Matryoshka prefix monotonicity `lo ⊂ hi`.
#[inline(always)]
#[must_use]
pub const fn is_v5_matryoshka_monotonic(lo: &SonaV5TierSpec, hi: &SonaV5TierSpec) -> bool {
    lo.strips < hi.strips
        && lo.t_reflection_taps < hi.t_reflection_taps
        && lo.t_mod_quads < hi.t_mod_quads
        && lo.hot_l1d_bytes <= lo.hot_l1d_ceiling_bytes
        && hi.hot_l1d_bytes <= hi.hot_l1d_ceiling_bytes
        && hi.varpro_columns() <= SONA_V5_STAT_MAX_COLUMNS
}

const _: () = assert!(SONA_V5_MAX_STRIPS == 8);
const _: () = assert!(SONA_V5_CELLS_PER_STRIP == 4);
const _: () = assert!(SONA_V5_STAGES_L == 6 && SONA_V5_STAGES_M == 5);
const _: () = assert!(SONA_V5_STAGES_D == 4 && SONA_V5_STAGES_S == 4);
const _: () = assert!(SONA_V5_LANES_PER_CHANNEL == 4 && SONA_V5_STEREO_LANES_PER_STRIP == 8);
const _: () = assert!(
    SONA_V5_L2_READOUT_OFFSET == 0
        && SONA_V5_L4_READOUT_OFFSET == 8
        && SONA_V5_L5_READOUT_OFFSET == 16
        && SONA_V5_FEATURES_PER_STRIP == 28
);
const _: () = assert!(
    SONA_V5_MAX_STRIPS * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS == 226
        && SONA_V5_MAX_STRIPS * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS
            <= SONA_V5_STAT_MAX_COLUMNS
);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[0] == 30);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[1] == 58);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[2] == 114);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[3] == 226);
const _: () = assert!(SONA_V5_T_REFLECTION_TAPS[0] == 16 && SONA_V5_T_REFLECTION_TAPS[3] == 64);
const _: () = assert!(SONA_V5_T_MOD_QUADS[0] == 1 && SONA_V5_T_MOD_QUADS[3] == 4);
const _: () = assert!(SONA_V5_LIVE_2X_PDC == 20);
const _: () = assert!(SONA_V5_MASTER_4X_PDC == 38);
const _: () = assert!(SONA_V5_MASTER_2X_PDC == 32);
const _: () = assert!(SONA_V5_BYPASS_1X_PDC == 3);
const _: () = assert!(LITE_V5_SPEC.hot_l1d_bytes * 14 <= 65_536);
const _: () = assert!(LITE_V5_SPEC.hot_l1d_bytes % 64 == 0);
const _: () = assert!(FULL_V5_SPEC.hot_l1d_bytes % 64 == 0);
const _: () = assert!(PRO_V5_SPEC.hot_l1d_bytes % 64 == 0);
const _: () = assert!(ULTRA_V5_SPEC.hot_l1d_bytes % 64 == 0);
const _: () = assert!(is_v5_matryoshka_monotonic(&LITE_V5_SPEC, &FULL_V5_SPEC));
const _: () = assert!(is_v5_matryoshka_monotonic(&FULL_V5_SPEC, &PRO_V5_SPEC));
const _: () = assert!(is_v5_matryoshka_monotonic(&PRO_V5_SPEC, &ULTRA_V5_SPEC));

#[cfg(test)]
mod tests {
    use super::*;

    /// verify[arch.tiers.arena-hierarchy]
    /// verify[arch.simd.lane-packing]
    /// verify[repo.code.constant-eval-and-derivations]
    #[test]
    fn test_sona_v5_tier_specs_and_pdc_invariants() {
        let specs = [LITE_V5_SPEC, FULL_V5_SPEC, PRO_V5_SPEC, ULTRA_V5_SPEC];
        let expected_stereo = [8_usize, 16, 32, 64];
        let expected_mono = [4_usize, 8, 16, 32];
        let expected_svf = [24_usize, 48, 96, 192];
        let expected_post_s3 = [8_usize, 16, 32, 64];
        let expected_cols = [30_usize, 58, 114, 226];
        let expected_refl = [16_usize, 32, 48, 64];
        let expected_quads = [1_usize, 2, 3, 4];

        for i in 0..SONA_V5_TIER_COUNT {
            assert_eq!(specs[i].strips, SONA_V5_STRIPS_PER_TIER[i]);
            assert_eq!(specs[i].stereo_lanes(), expected_stereo[i]);
            assert_eq!(specs[i].mono_lanes(), expected_mono[i]);
            assert_eq!(specs[i].svf_modes(), expected_svf[i]);
            assert_eq!(specs[i].post_s3_modal_biquads_per_ch(), expected_post_s3[i]);
            assert_eq!(specs[i].varpro_columns(), expected_cols[i]);
            assert_eq!(specs[i].t_reflection_taps, expected_refl[i]);
            assert_eq!(specs[i].t_mod_quads, expected_quads[i]);
            assert!(specs[i].varpro_columns() <= SONA_V5_STAT_MAX_COLUMNS);
            assert!(specs[i].hot_l1d_bytes <= specs[i].hot_l1d_ceiling_bytes);
            if i + 1 < SONA_V5_TIER_COUNT {
                assert_eq!(specs[i + 1].strips, specs[i].strips * 2);
                assert!(is_v5_matryoshka_monotonic(&specs[i], &specs[i + 1]));
                assert!(!is_v5_matryoshka_monotonic(&specs[i + 1], &specs[i]));
            }
        }
        assert_eq!(SONA_V5_LIVE_2X_PDC, 20);
        assert_eq!(SONA_V5_MASTER_4X_PDC, 38);
        assert_eq!(SONA_V5_MASTER_2X_PDC, 32);
        assert_eq!(SONA_V5_BYPASS_1X_PDC, 3);
    }
}
