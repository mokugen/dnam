//! Compile-time fixed-shape `SONA v5.0` seven-atom tier capacity profiles and structural
//! constants (`[1, 2, 4, 8]` homogeneous `[L -> M -> D -> S] x 4 + L_4` strips, `L_modal`
//! biquads, `T_dense`, `T_sparse_ER`, `PDC`, and `STAT` column ceilings; `ADR-0030`,
//! `ref[arch.tiers.arena-hierarchy]`, `ref[arch.simd.lane-packing]`,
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

/// Linear `TPT-SVF` (`L_0..L_4`) stages per strip (`4` cell stages + terminal `L_4` = `5`).
pub const SONA_V5_STAGES_L: usize = SONA_V5_CELLS_PER_STRIP + 1;

/// Cross-lane mixer (`M_0..M_3`) stages per strip (`4`).
pub const SONA_V5_STAGES_M: usize = SONA_V5_CELLS_PER_STRIP;

/// Ballistic/flux dynamic (`D_0..D_3`) stages per strip (`4`).
pub const SONA_V5_STAGES_D: usize = SONA_V5_CELLS_PER_STRIP;

/// Memoryless anti-aliased waveshaper (`S_0..S_3`) stages per strip (`4`).
pub const SONA_V5_STAGES_S: usize = SONA_V5_CELLS_PER_STRIP;

/// SIMD lanes per audio channel inside each homogeneous strip (`4` = `KernelVec4`).
pub const SONA_V5_LANES_PER_CHANNEL: usize = 4;

/// Stereo SIMD lanes per homogeneous strip (`4L + 4R = 8` = `StereoVec8`).
pub const SONA_V5_STEREO_LANES_PER_STRIP: usize = SONA_V5_LANES_PER_CHANNEL * 2;

/// Orthogonal `[LP, BP, HP]` readout taps emitted per strip (`12` from `L_2` + `12` from `L_4` = `24`).
pub const SONA_V5_FEATURES_PER_STRIP: usize = 2 * 3 * SONA_V5_LANES_PER_CHANNEL;

/// Stereo direct-dry (`G_di`) columns appended to strip readout features (`2`).
pub const SONA_V5_DRY_COLUMNS: usize = 2;

/// Maximum `uplo = 'U'` `STAT` / `VarPro` column ceiling (`256`).
pub const SONA_V5_STAT_MAX_COLUMNS: usize = 256;

/// Cumulative convex `VarPro` / `STAT` columns per tier `[Lite, Full, Pro, Ultra]` (`[26, 50, 98, 194]`).
pub const SONA_V5_VARPRO_COLUMNS: [usize; SONA_V5_TIER_COUNT] = [
    SONA_V5_STRIPS_PER_TIER[0] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
    SONA_V5_STRIPS_PER_TIER[1] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
    SONA_V5_STRIPS_PER_TIER[2] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
    SONA_V5_STRIPS_PER_TIER[3] * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS,
];

/// All-Pass-Chained `L_modal` `TPT-SVF` biquad counts per tier `[Lite, Full, Pro, Ultra]`.
pub const SONA_V5_L_MODAL_BIQUADS: [usize; SONA_V5_TIER_COUNT] = [8, 16, 24, 32];

/// Monic early-FIR `T_dense` (`k >= 1`) tap counts per tier `[Lite, Full, Pro, Ultra]`.
pub const SONA_V5_T_DENSE_TAPS: [usize; SONA_V5_TIER_COUNT] = [32, 48, 96, 128];

/// Cascaded `Node 2` static early-reflection `T_sparse_ER` tap counts per tier `[Lite, Full, Pro, Ultra]`.
pub const SONA_V5_T_SPARSE_ER_TAPS: [usize; SONA_V5_TIER_COUNT] = [8, 16, 24, 32];

/// Pooled `T_sparse_Mod` delay quad counts per tier `[Lite, Full, Pro, Ultra]` (`1..=4`).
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

/// Active-hot L1D working-set bytes per tier `[Lite, Full, Pro, Ultra]` (`4,032..19,136 B`).
pub const SONA_V5_HOT_L1D_BYTES: [usize; SONA_V5_TIER_COUNT] = [4_032, 6_528, 11_136, 19_136];

/// Active-hot L1D ceiling bytes per tier `[Lite, Full, Pro, Ultra]` (`4,608..32,768 B`).
pub const SONA_V5_HOT_L1D_CEILINGS: [usize; SONA_V5_TIER_COUNT] = [4_608, 8_192, 16_384, 32_768];

/// Compile-time fixed-shape `SONA v5.0` tier capacity descriptor (`Lite ⊂ Full ⊂ Pro ⊂ Ultra`,
/// `ref[arch.tiers.arena-hierarchy]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SonaV5TierSpec {
    /// Active homogeneous `[L -> M -> D -> S] x 4 + L_4` strips (`1, 2, 4, 8`).
    pub strips: usize,
    /// Cumulative `T_dense` monic FIR taps (`32, 48, 96, 128`).
    pub t_dense_taps: usize,
    /// Cumulative All-Pass-Chained `L_modal` biquads (`8, 16, 24, 32`).
    pub l_modal_biquads: usize,
    /// Cumulative cascaded `T_sparse_ER` taps (`8, 16, 24, 32`).
    pub t_sparse_er_taps: usize,
    /// Active pooled `T_sparse_Mod` delay quads (`1, 2, 3, 4`).
    pub t_mod_quads: usize,
    /// Active-hot L1D footprint in bytes (`4,032 / 6,528 / 11,136 / 19,136`).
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
            t_dense_taps: SONA_V5_T_DENSE_TAPS[tier_idx],
            l_modal_biquads: SONA_V5_L_MODAL_BIQUADS[tier_idx],
            t_sparse_er_taps: SONA_V5_T_SPARSE_ER_TAPS[tier_idx],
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

    /// Total `L` (`TPT-SVF`) scalar modes across all active strips (`strips * 5 * 4`).
    #[inline(always)]
    #[must_use]
    pub const fn svf_modes(&self) -> usize {
        self.strips * SONA_V5_STAGES_L * SONA_V5_LANES_PER_CHANNEL
    }

    /// Total convex `VarPro` / `STAT` columns (`strips * 24 + 2`).
    #[inline(always)]
    #[must_use]
    pub const fn varpro_columns(&self) -> usize {
        self.strips * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS
    }
}

/// `SONA v5.0` `Lite` tier specification (`1` strip = `8` stereo lanes, `26` `VarPro` cols, `4,032 B` L1D).
pub const LITE_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(0);

/// `SONA v5.0` `Full` tier specification (`2` strips = `16` stereo lanes, `50` `VarPro` cols, `6,528 B` L1D).
pub const FULL_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(1);

/// `SONA v5.0` `Pro` tier specification (`4` strips = `32` stereo lanes, `98` `VarPro` cols, `11,136 B` L1D).
pub const PRO_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(2);

/// `SONA v5.0` `Ultra` tier specification (`8` strips = `64` stereo lanes, `194` `VarPro` cols, `19,136 B` L1D).
pub const ULTRA_V5_SPEC: SonaV5TierSpec = SonaV5TierSpec::for_tier(3);

/// Verifies strict `SONA v5.0` Matryoshka prefix monotonicity `lo ⊂ hi`.
#[inline(always)]
#[must_use]
pub const fn is_v5_matryoshka_monotonic(lo: &SonaV5TierSpec, hi: &SonaV5TierSpec) -> bool {
    lo.strips < hi.strips
        && lo.t_dense_taps <= hi.t_dense_taps
        && lo.l_modal_biquads <= hi.l_modal_biquads
        && lo.t_sparse_er_taps <= hi.t_sparse_er_taps
        && lo.t_mod_quads <= hi.t_mod_quads
        && lo.hot_l1d_bytes <= lo.hot_l1d_ceiling_bytes
        && hi.hot_l1d_bytes <= hi.hot_l1d_ceiling_bytes
        && hi.varpro_columns() <= SONA_V5_STAT_MAX_COLUMNS
}

const _: () = assert!(SONA_V5_MAX_STRIPS == 8);
const _: () = assert!(SONA_V5_STAGES_L == 5 && SONA_V5_STAGES_M == 4);
const _: () = assert!(SONA_V5_STAGES_D == 4 && SONA_V5_STAGES_S == 4);
const _: () = assert!(SONA_V5_LANES_PER_CHANNEL == 4 && SONA_V5_STEREO_LANES_PER_STRIP == 8);
const _: () = assert!(SONA_V5_FEATURES_PER_STRIP == 24);
const _: () = assert!(
    SONA_V5_MAX_STRIPS * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS == 194
        && SONA_V5_MAX_STRIPS * SONA_V5_FEATURES_PER_STRIP + SONA_V5_DRY_COLUMNS
            <= SONA_V5_STAT_MAX_COLUMNS
);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[0] == 26);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[1] == 50);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[2] == 98);
const _: () = assert!(SONA_V5_VARPRO_COLUMNS[3] == 194);
const _: () = assert!(SONA_V5_LIVE_2X_PDC == 20);
const _: () = assert!(SONA_V5_MASTER_4X_PDC == 38);
const _: () = assert!(SONA_V5_MASTER_2X_PDC == 32);
const _: () = assert!(SONA_V5_BYPASS_1X_PDC == 3);
const _: () = assert!(LITE_V5_SPEC.hot_l1d_bytes * 16 <= 65_536);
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
        let expected_svf = [20_usize, 40, 80, 160];
        let expected_cols = [26_usize, 50, 98, 194];

        for i in 0..SONA_V5_TIER_COUNT {
            assert_eq!(specs[i].strips, SONA_V5_STRIPS_PER_TIER[i]);
            assert_eq!(specs[i].stereo_lanes(), expected_stereo[i]);
            assert_eq!(specs[i].mono_lanes(), expected_mono[i]);
            assert_eq!(specs[i].svf_modes(), expected_svf[i]);
            assert_eq!(specs[i].varpro_columns(), expected_cols[i]);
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
