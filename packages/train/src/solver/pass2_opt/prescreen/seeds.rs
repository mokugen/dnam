//! Pure black-box Sobol / multi-scale seed generation and candidate unpacking for Phase-2A
//! prescreening (`ref[train.pipeline.backbone-trajectory-opt]`, `REQ-1.9`).

use core::f64::consts::{FRAC_1_SQRT_2, PI};

use dnam_kernels::MIN_TPT_G;

use crate::gpu::abi::PRESCREEN_SEED_PARAM_STRIDE;

use super::super::super::model::{CoreQuadF64, FrontSvfF64, SonaModelF64};

#[inline]
fn van_der_corput(mut idx: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    while idx > 0 {
        f /= base as f64;
        r += f * ((idx % base) as f64);
        idx /= base;
    }
    r
}

/// Generates `1..=128` pure black-box Sobol + log-spaced generic initial parameter seeds across
/// audio bandwidth `[40 Hz, 12 kHz]` matching the 16-slot `prescreen_population` ABI
/// (`[fc_ratio, q_val, w_lp/bp/hp/dir, lru_*, rect_sign, sag_depth, adaa_drive, lru_bias_drive]`),
/// starting at zero-based Sobol sequence offset `seed_offset`.
#[must_use]
pub(in crate::solver::pass2_opt) fn generate_generic_sobol_seeds_with_offset(
    num_seeds: usize,
    sr_hz: f64,
    seed_offset: usize,
) -> Vec<f32> {
    let count = num_seeds.clamp(1, 128);
    let sr = sr_hz.max(8_000.0);
    let mut seeds = Vec::with_capacity(count * PRESCREEN_SEED_PARAM_STRIDE);
    for i in 0..count {
        let seq_idx = seed_offset.saturating_add(i).saturating_add(1);
        let per_topo = seed_offset.saturating_add(i) / 4 + 1;
        let u0 = van_der_corput(per_topo, 2);
        let u1 = van_der_corput(per_topo, 3);
        let u2 = van_der_corput(per_topo, 5);
        let u3 = van_der_corput(per_topo, 7);
        let fc_hz = 40.0 * (12_000.0 / 40.0_f64).powf(u0);
        let fc_ratio = (fc_hz / sr).clamp(1.0e-4, 0.45) as f32;
        let drive = (0.25 * (64.0_f64).powf(u2)) as f32;
        let rel = (0.85 + 0.145 * u3) as f32;
        let (q_val, tone_lp, tone_bp, tone_hp, tone_dir) = match i % 4 {
            0 => (
                (0.5 + 1.5 * u1) as f32,
                0.25_f32,
                0.25 + 0.5 * (u1 as f32),
                0.15,
                0.5 - (u2 as f32),
            ),
            1 => {
                if u1 < 0.5 {
                    (0.5_f32, 0.0, 1.0, 1.0, 0.0)
                } else {
                    ((0.5 + 3.0 * (u1 - 0.5)) as f32, 0.0, 0.0, 1.0, 0.0)
                }
            }
            2 => {
                if u1 < 0.5 {
                    (0.5_f32, 1.0, 1.0, 0.0, 0.0)
                } else {
                    ((0.5 + 3.0 * (u1 - 0.5)) as f32, 1.0, 0.0, 0.0, 0.0)
                }
            }
            _ => ((0.5 + 1.5 * u1) as f32, 0.0, 1.0, 0.0, 0.5 - (u2 as f32)),
        };
        let row: [f32; PRESCREEN_SEED_PARAM_STRIDE] = [
            fc_ratio,
            q_val,
            tone_lp,
            tone_bp,
            tone_hp,
            tone_dir,
            rel,
            0.25,
            0.1 * ((u3 - 0.5).abs() as f32),
            0.0,
            0.0,
            0.1 * (u1 as f32),
            if (seq_idx & 1) == 1 { 1.0 } else { -1.0 },
            0.05 * (u0 as f32),
            drive,
            0.0,
        ];
        seeds.extend_from_slice(&row);
    }
    seeds
}

/// Generates `1..=128` pure black-box Sobol + log-spaced generic initial parameter seeds across
/// audio bandwidth `[40 Hz, 12 kHz]` matching the 16-slot `prescreen_population` ABI.
#[must_use]
pub fn generate_generic_sobol_seeds(num_seeds: usize, sr_hz: f64) -> Vec<f32> {
    generate_generic_sobol_seeds_with_offset(num_seeds, sr_hz, 0)
}

struct OctaveQuadSpec {
    freqs_hz: [f64; 4],
    k_vals: [f64; 4],
    tones: [[f64; 4]; 4],
    lru_rel: [f64; 4],
    lru_atk: [f64; 4],
    lru_kap: [f64; 4],
    sag: [f64; 4],
    drive: [f64; 4],
    lin_mix: [f64; 4],
    link: f64,
}

#[inline]
fn set_clean_v4_dynamics(quad: &mut CoreQuadF64) {
    quad.g0 = [1.02, 1.0, 0.98, 1.0];
    quad.g_inf = [0.98, 1.0, 1.02, 1.0];
    quad.d_pre = [1.0e-3; 4];
    quad.se_w_sq = [0.25; 4];
    quad.se_d_bus = [0.0; 4];
    quad.out_gain = [1.0; 4];
}

fn set_octave_quad(quad: &mut CoreQuadF64, sr_hz: f64, spec: &OctaveQuadSpec) {
    quad.svf_g = spec.freqs_hz.map(|fc| {
        (PI * (fc / sr_hz.max(8_000.0)).clamp(1.0e-4, 0.45))
            .tan()
            .clamp(f64::from(MIN_TPT_G), 64.0)
    });
    quad.svf_k = spec.k_vals;
    quad.svf_k_nl = [0.0; 4];
    quad.tone_lp = spec.tones[0];
    quad.tone_bp = spec.tones[1];
    quad.tone_hp = spec.tones[2];
    quad.tone_ap = [0.0; 4];
    quad.tone_dir = spec.tones[3];
    quad.lru_alpha_rel = spec.lru_rel;
    quad.lru_alpha_atk = spec.lru_atk;
    quad.lru_kappa = spec.lru_kap;
    quad.lru_duhem_gamma = [0.0; 4];
    quad.lru_signed_mix = [0.0; 4];
    quad.lru_stereo_link = [spec.link; 4];
    quad.sag_depth = spec.sag;
    quad.adaa_drive = spec.drive;
    quad.lru_bias_drive = [0.0; 4];
    quad.wavefolder_mix = [0.0; 4];
    quad.glu_mix = [0.0; 4];
    quad.lin_mix = spec.lin_mix;
    set_clean_v4_dynamics(quad);
    quad.in_mid_weight = [1.0; 4];
    quad.in_side_weight = [1.0; 4];
}

fn universal_multiscale_quad_specs() -> [OctaveQuadSpec; 9] {
    let bp_split = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let bp_only = [[0.0; 4], [1.0; 4], [0.0; 4], [0.0; 4]];
    let low_oct = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let hi_oct = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let lpf_6db_bp = [
        [1.0, 1.0, 0.0, 0.0],
        [0.5, 0.5, 1.0, 1.0],
        [0.0; 4],
        [0.0; 4],
    ];
    let hpf_6db = [[0.0; 4], [2.0; 4], [1.0; 4], [0.0; 4]];
    let hpf_broadband = [
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 0.25, 0.0, 0.0],
        [1.0, 0.0, 0.25, 0.0],
        [0.0, 0.75, 0.75, 1.0],
    ];

    [
        // Quad 1 (Block 1 Local 0): 1st-order 6 dB/oct post-drive LPF lanes + 2nd-order BP lanes.
        OctaveQuadSpec {
            freqs_hz: [1_200.0, 3_600.0, 550.0, 1_400.0],
            k_vals: [2.5, 2.5, 1.414, 1.414],
            tones: lpf_6db_bp,
            lru_rel: [0.996, 0.992, 0.985, 0.970],
            lru_atk: [0.65, 0.45, 0.25, 0.15],
            lru_kap: [0.0; 4],
            sag: [0.0; 4],
            drive: [0.25, 0.5, 0.75, 1.0],
            lin_mix: [0.5, 0.75, 0.0, 0.0],
            link: 0.5,
        },
        // Quad 2 (Block 2 Local 0): 2nd-order bp_split covering [320, 900, 2400, 6200] Hz.
        OctaveQuadSpec {
            freqs_hz: [320.0, 900.0, 2_400.0, 6_200.0],
            k_vals: [1.414; 4],
            tones: bp_split,
            lru_rel: [0.994, 0.988, 0.975, 0.950],
            lru_atk: [0.80, 0.60, 0.35, 0.20],
            lru_kap: [0.0; 4],
            sag: [0.0; 4],
            drive: [0.6, 1.2, 2.0, 3.0],
            lin_mix: [0.0; 4],
            link: 0.8,
        },
        // Quad 3 (Block 3 Local 0): 1st-order 6 dB/oct HPF lane + broadband asymmetric drive.
        OctaveQuadSpec {
            freqs_hz: [720.0, 600.0, 2_000.0, 7_500.0],
            k_vals: [2.5, 1.0, 1.0, 1.0],
            tones: hpf_broadband,
            lru_rel: [0.995, 0.990, 0.980, 0.960],
            lru_atk: [0.50, 0.35, 0.20, 0.10],
            lru_kap: [0.0; 4],
            sag: [0.0; 4],
            drive: [0.5, 1.2, 2.2, 3.5],
            lin_mix: [0.0; 4],
            link: 0.25,
        },
        // Quad 4 (Block 0 Local 1): 1st-order 6 dB/oct Block-0 pre-drive HPF lanes.
        OctaveQuadSpec {
            freqs_hz: [80.0, 220.0, 720.0, 1_800.0],
            k_vals: [2.5; 4],
            tones: hpf_6db,
            lru_rel: [0.9985, 0.997, 0.993, 0.986],
            lru_atk: [0.75, 0.55, 0.35, 0.20],
            lru_kap: [0.02; 4],
            sag: [0.0; 4],
            drive: [0.6, 1.2, 2.2, 3.2],
            lin_mix: [0.0; 4],
            link: 1.0,
        },
        // Quad 5 (Block 1 Local 1): 2nd-order high-octave bank.
        OctaveQuadSpec {
            freqs_hz: [1_120.0, 2_240.0, 4_480.0, 8_960.0],
            k_vals: [0.87; 4],
            tones: hi_oct,
            lru_rel: [0.9985, 0.997, 0.993, 0.986],
            lru_atk: [0.75, 0.55, 0.35, 0.20],
            lru_kap: [0.02; 4],
            sag: [0.0; 4],
            drive: [0.8, 1.5, 2.5, 3.5],
            lin_mix: [0.0; 4],
            link: 1.0,
        },
        // Quad 6 (Block 2 Local 1): 2nd-order bandpass bank.
        OctaveQuadSpec {
            freqs_hz: [100.0, 350.0, 1_000.0, 3_000.0],
            k_vals: [0.62, 0.55, 0.55, 0.71],
            tones: bp_only,
            lru_rel: [0.995, 0.990, 0.980, 0.960],
            lru_atk: [0.60, 0.40, 0.25, 0.15],
            lru_kap: [0.02; 4],
            sag: [0.0; 4],
            drive: [0.7, 1.4, 2.4, 3.5],
            lin_mix: [0.0; 4],
            link: 0.5,
        },
        // Quad 7 (Block 3 Local 1): 2nd-order bp_split bank.
        OctaveQuadSpec {
            freqs_hz: [180.0, 700.0, 2_200.0, 6_800.0],
            k_vals: [1.18; 4],
            tones: bp_split,
            lru_rel: [0.997, 0.991, 0.978, 0.940],
            lru_atk: [0.70, 0.50, 0.30, 0.15],
            lru_kap: [0.02; 4],
            sag: [0.0; 4],
            drive: [0.6, 1.4, 2.4, 3.5],
            lin_mix: [0.0; 4],
            link: 0.75,
        },
        // Quad 8 (Block 0 Local 2): 2nd-order low-octave bank.
        OctaveQuadSpec {
            freqs_hz: [65.0, 190.0, 480.0, 1_300.0],
            k_vals: [0.83; 4],
            tones: low_oct,
            lru_rel: [0.9992, 0.996, 0.980, 0.920],
            lru_atk: [0.85, 0.50, 0.25, 0.10],
            lru_kap: [0.02; 4],
            sag: [0.0; 4],
            drive: [0.35, 0.75, 1.35, 2.1],
            lin_mix: [0.0; 4],
            link: 1.0,
        },
        // Quad 9 (Block 1 Local 2): 2nd-order high-octave bank.
        OctaveQuadSpec {
            freqs_hz: [2_800.0, 5_200.0, 8_200.0, 11_500.0],
            k_vals: [0.83; 4],
            tones: hi_oct,
            lru_rel: [0.9992, 0.996, 0.980, 0.920],
            lru_atk: [0.85, 0.50, 0.25, 0.10],
            lru_kap: [0.02; 4],
            sag: [0.0; 4],
            drive: [0.25, 0.45, 0.70, 1.0],
            lin_mix: [0.0; 4],
            link: 1.0,
        },
    ]
}

fn init_front_svf_pre_conv_and_tiles(
    model: &mut SonaModelF64,
    sr_hz: f64,
    include_lite_quads: bool,
) {
    let front_octave_g = [180.0_f64, 550.0, 1_800.0, 5_500.0].map(|fc| {
        (PI * (fc / sr_hz.max(8_000.0)).clamp(1.0e-4, 0.45))
            .tan()
            .clamp(f64::from(MIN_TPT_G), 64.0)
    });
    let default_front = FrontSvfF64::default();
    for f in &mut model.front_svf {
        if *f == default_front {
            *f = FrontSvfF64 {
                front_svf_g: front_octave_g,
                front_svf_k: [FRAC_1_SQRT_2; 4],
                front_c_lp: [0.0; 4],
                front_c_bp: [0.0; 4],
                front_c_u: [1.0; 4],
            };
        }
    }
    if include_lite_quads && model.core_quads[3].rect_sign.iter().all(|&v| v > 0.0) {
        model.core_quads[3].rect_sign = [1.0, -1.0, 1.0, -1.0];
    }

    let pre_conv_enabled = model.active_fir_taps == 0
        || model.pre_conv_u_gain[0].abs() > 1.0e-9
        || model.pre_conv_u_gain[1].abs() > 1.0e-9;
    let w_ro_all_zero = model
        .w_ro
        .iter()
        .all(|row| row[..6].iter().all(|&w| w.abs() < 1.0e-12));
    if w_ro_all_zero && pre_conv_enabled {
        for row in &mut model.w_ro[4..8] {
            row[0] = 0.1;
            row[1] = 0.1;
        }
    }

    // Causal multi-stage diagonal coupling across `SONA_INTERBLOCK_TILES` preserving tier prefixes:
    // `(0,1)=0, (1,2)=1, (2,3)=2, (4,5)=5, (6,7)=18, (5,7)=21, (8,9)=28`.
    let tile_gains: &[(usize, f64)] = if include_lite_quads {
        &[
            (0_usize, 0.40_f64),
            (1, 0.50),
            (2, 0.55),
            (5, 0.45),
            (18, 0.50),
            (21, 0.30),
            (28, 0.55),
        ]
    } else {
        &[(5_usize, 0.45_f64), (18, 0.50), (21, 0.30), (28, 0.55)]
    };
    for &(tile_idx, gain) in tile_gains {
        for lane in 0..4 {
            model.tiles[tile_idx].w_odd_4x4[lane][lane] = gain;
        }
    }
}

/// Populates `core_quads[1..10]` and causal tier inter-block tiles with a strictly
/// device-agnostic multi-scale `TPT-SVF` + Selective-Duhem `ParaLRU` + sag/ADAA basis so all
/// `40` lanes across `[Lite..Ultra]` offer diverse spectral, dynamic, and nonlinear bases
/// (`REQ-1.9`, `ref[dsp.op-n.core.matryoshka-blocks]`).
pub(in crate::solver::pass2_opt) fn init_universal_multiscale_core_quads(
    model: &mut SonaModelF64,
    sr_hz: f64,
) {
    let specs = universal_multiscale_quad_specs();
    for (idx, spec) in specs.iter().enumerate() {
        set_octave_quad(&mut model.core_quads[idx + 1], sr_hz, spec);
    }
    init_front_svf_pre_conv_and_tiles(model, sr_hz, true);
}

/// Keeps `core_quads[1..4]` clean/zero for `Q0`-first `Stage 0` (`Lite`) while populating upper
/// stage quads `core_quads[4..10]` (`Full/Pro/Ultra` `Stage 1..3`) with `lru_kap = 0.0` so
/// `Phase 2A` / `Stage 0` isolates `Q0` without polluting `Lite` (`REQ-1.9`).
pub(in crate::solver::pass2_opt) fn init_universal_multiscale_upper_core_quads(
    model: &mut SonaModelF64,
    sr_hz: f64,
) {
    for q in &mut model.core_quads[1..4] {
        *q = CoreQuadF64::default();
        q.tone_dir = [0.0; 4];
    }
    for tile_idx in [0_usize, 1, 2] {
        model.tiles[tile_idx].w_odd_4x4 = [[0.0; 4]; 4];
    }
    let specs = universal_multiscale_quad_specs();
    for (idx, spec) in specs.iter().enumerate().skip(3) {
        set_octave_quad(&mut model.core_quads[idx + 1], sr_hz, spec);
        model.core_quads[idx + 1].lru_kappa = [0.0; 4];
    }
    init_front_svf_pre_conv_and_tiles(model, sr_hz, false);
}

pub(in crate::solver::pass2_opt) fn unpack_prescreen_seed(
    model: &mut SonaModelF64,
    seed_table: &[f32],
    seed_idx: usize,
    sample_rate_hz: f64,
) {
    let s = &seed_table
        [seed_idx * PRESCREEN_SEED_PARAM_STRIDE..(seed_idx + 1) * PRESCREEN_SEED_PARAM_STRIDE];
    let fc_ratio = f64::from(s[0]).clamp(1.0e-4, 0.45);
    let q_val = f64::from(s[1]).max(0.1);
    let g_val = (PI * fc_ratio).tan().clamp(f64::from(MIN_TPT_G), 64.0);
    let k_val = (1.0 / q_val).clamp(0.0, 8.0);
    let d0 = f64::from(s[14]).clamp(0.25, 16.0);
    let q0 = &mut model.core_quads[0];
    q0.svf_g = [g_val; 4];
    q0.svf_k = [k_val; 4];
    q0.tone_lp = [f64::from(s[2]); 4];
    q0.tone_bp = [f64::from(s[3]); 4];
    q0.tone_hp = [f64::from(s[4]); 4];
    q0.tone_dir = [f64::from(s[5]); 4];
    q0.lru_alpha_rel = [f64::from(s[6]); 4];
    q0.lru_alpha_atk = [f64::from(s[7]); 4];
    q0.lru_kappa = [0.0; 4];
    q0.lru_duhem_gamma = [f64::from(s[9]); 4];
    q0.lru_signed_mix = [f64::from(s[10]); 4];
    q0.lru_stereo_link = [f64::from(s[11]); 4];
    if q0.rect_sign.iter().all(|&v| v >= 0.0) {
        q0.rect_sign = [if s[12] < 0.0 { -1.0 } else { 1.0 }; 4];
    }
    q0.sag_depth = [0.0; 4];
    q0.adaa_drive = [
        d0,
        (0.5 * d0).clamp(0.25, 30.0),
        (2.0 * d0).clamp(0.25, 30.0),
        (4.0 * d0).clamp(0.25, 30.0),
    ];
    q0.svf_k_nl = [0.0; 4];
    q0.tone_ap = [0.0; 4];
    q0.wavefolder_mix = [0.0; 4];
    q0.glu_mix = [0.0; 4];
    q0.lin_mix = [0.0; 4];
    q0.lru_bias_drive = [0.0; 4];
    set_clean_v4_dynamics(q0);
    init_universal_multiscale_upper_core_quads(model, sample_rate_hz);
}

pub(in crate::solver::pass2_opt) fn build_clean_broadband_polyadaa_candidate(
    base_model: &SonaModelF64,
    _sample_rate_hz: f64,
) -> SonaModelF64 {
    let mut cand = base_model.clone();
    cand.w_ro = [[0.0; 12]; 40];
    cand.tiles.fill(Default::default());
    cand.core_quads.fill(CoreQuadF64::default());
    for q in &mut cand.core_quads[1..] {
        q.tone_dir = [0.0; 4];
    }
    cand.phasor_freq_hz = [0.0; 4];
    cand.phasor_to_core = [[0.0; 4]; 10];
    cand.op_p_to_core = [[0.0; 4]; 10];
    let q0 = &mut cand.core_quads[0];
    q0.tone_dir = [1.0; 4];
    q0.adaa_drive = [0.25, 0.50, 1.0, 2.0];
    cand.w_ro[0][6] = 0.15;
    cand.w_ro[0][7] = 0.15;
    cand
}

pub(in crate::solver::pass2_opt) fn seed_feature_vec(seed_table: &[f32], s_idx: usize) -> [f64; 4] {
    let s =
        &seed_table[s_idx * PRESCREEN_SEED_PARAM_STRIDE..(s_idx + 1) * PRESCREEN_SEED_PARAM_STRIDE];
    let log_fc = (f64::from(s[0]).max(1.0e-4).ln() + 9.21) / 8.5;
    let q_norm = (f64::from(s[1]) - 0.5) / 1.5;
    let log_drive = (f64::from(s[14]).max(0.1).ln() + 1.4) / 4.2;
    let topo = 0.5 * (f64::from(s[4]) - f64::from(s[2]))
        + 0.25 * f64::from(s[5])
        + if s[12] < 0.0 { -0.25 } else { 0.25 };
    [log_fc, q_norm, log_drive, topo]
}

/// Clones `base_model` and unpacks `seed_idx` when `core_quads` (`adaa_drive`) and `w_ro` are inert.
pub(in crate::solver::pass2_opt) fn seed_pass1_inert_defaults(
    base_model: &SonaModelF64,
    seed_table_opt: Option<&[f32]>,
    seed_idx: usize,
    seed_spec: (usize, usize, f64),
) -> SonaModelF64 {
    let mut out = base_model.clone();
    let core_quads_inert = base_model
        .core_quads
        .iter()
        .all(|q| q.adaa_drive.iter().all(|&d| d.abs() < 1.0e-9));
    let w_ro_all_zero = base_model
        .w_ro
        .iter()
        .all(|row| row.iter().all(|&w| w.abs() < 1.0e-12));
    if core_quads_inert && w_ro_all_zero {
        let (num_seeds, seed_offset, sr_hz) = seed_spec;
        let n_seeds = num_seeds.clamp(1, 128);
        let idx = seed_idx.min(n_seeds - 1);
        if let Some(tbl) = seed_table_opt {
            unpack_prescreen_seed(&mut out, tbl, idx, sr_hz);
        } else {
            let tbl = generate_generic_sobol_seeds_with_offset(n_seeds, sr_hz, seed_offset);
            unpack_prescreen_seed(&mut out, &tbl, idx, sr_hz);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::model::FrontSvfF64;
    use crate::solver::pass5_emit::{
        Pass5EmitConfig, decode_dnam_bin_to_model, encode_model_to_dnam_bin,
    };

    #[test]
    fn test_clean_multiscale_core_quads_v4_dynamics_front_svf_and_pre_conv_seeding() {
        let base = SonaModelF64::new(48_000.0);
        let mut seeded = base.clone();
        seeded.core_quads[0].lin_mix = [1.0; 4];
        seeded.core_quads[0].wavefolder_mix = [0.5; 4];
        seeded.core_quads[0].glu_mix = [0.4; 4];
        seeded.core_quads[0].tone_ap = [0.3; 4];
        seeded.core_quads[0].svf_k_nl = [0.2; 4];
        let tbl = generate_generic_sobol_seeds_with_offset(8, 48_000.0, 0);
        unpack_prescreen_seed(&mut seeded, &tbl, 0, 48_000.0);
        assert_eq!(seeded.core_quads[0].lin_mix, [0.0; 4]);
        assert_eq!(seeded.core_quads[0].svf_k_nl, [0.0; 4]);
        assert_eq!(seeded.core_quads[0].tone_ap, [0.0; 4]);

        for (qi, q) in seeded.core_quads.iter().enumerate() {
            assert_eq!(q.sag_depth, [0.0; 4], "q{qi} sag_depth");
            assert_eq!(q.lru_bias_drive, [0.0; 4], "q{qi} lru_bias_drive");
            assert_eq!(q.wavefolder_mix, [0.0; 4], "q{qi} wf_mix");
            assert_eq!(q.glu_mix, [0.0; 4], "q{qi} glu");
            assert_eq!(q.lru_kappa, [0.0; 4], "q{qi} lru_kappa");
            if (1..=3).contains(&qi) {
                assert_eq!(q.adaa_drive, [0.0; 4], "q{qi} must stay clean in Stage 0");
                assert_eq!(q.tone_dir, [0.0; 4], "q{qi} tone_dir must stay zero");
            }
            if qi >= 4 {
                assert_eq!(q.g0, [1.02, 1.0, 0.98, 1.0], "q{qi} g0");
                assert_eq!(q.g_inf, [0.98, 1.0, 1.02, 1.0], "q{qi} g_inf");
                assert_eq!(q.d_pre, [1.0e-3; 4], "q{qi} d_pre");
                assert_eq!(q.se_w_sq, [0.25; 4], "q{qi} se_w_sq");
                assert_eq!(q.se_d_bus, [0.0; 4], "q{qi} se_d_bus");
                assert_eq!(q.out_gain, [1.0; 4], "q{qi} out_gain");
                assert!(q.adaa_drive.iter().all(|&d| (0.2..=4.0).contains(&d)));
            }
        }
        assert_eq!(seeded.core_quads[4].svf_k, [2.5; 4]);
        assert_eq!(seeded.core_quads[4].tone_hp, [1.0; 4]);
        assert_eq!(seeded.core_quads[4].tone_bp, [2.0; 4]);

        let mut full_seeded = base.clone();
        init_universal_multiscale_core_quads(&mut full_seeded, 48_000.0);
        assert_eq!(full_seeded.core_quads[1].svf_k, [2.5, 2.5, 1.414, 1.414]);
        assert_eq!(full_seeded.core_quads[1].tone_lp, [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(full_seeded.core_quads[1].tone_bp, [0.5, 0.5, 1.0, 1.0]);
        for (qi, q) in full_seeded.core_quads.iter().enumerate() {
            if qi <= 3 {
                assert_eq!(q.lru_kappa, [0.0; 4], "full q{qi} lru_kappa");
            }
        }

        let expected_front_g = [180.0_f64, 550.0, 1_800.0, 5_500.0].map(|fc| {
            (PI * (fc / 48_000.0).clamp(1.0e-4, 0.45))
                .tan()
                .clamp(f64::from(MIN_TPT_G), 64.0)
        });
        for f in &seeded.front_svf {
            assert_eq!(f.front_svf_g, expected_front_g);
            assert_eq!(f.front_svf_k, [FRAC_1_SQRT_2; 4]);
            assert_eq!(f.front_c_lp, [0.0; 4]);
            assert_eq!(f.front_c_bp, [0.0; 4]);
            assert_eq!(f.front_c_u, [1.0; 4]);
        }

        let bin = encode_model_to_dnam_bin(
            &seeded,
            Pass5EmitConfig {
                calibrate_lufs_trims: false,
                ..Pass5EmitConfig::default()
            },
        )
        .unwrap();
        let decoded = decode_dnam_bin_to_model(&bin).unwrap();
        for (qi, q) in decoded.core_quads.iter().enumerate() {
            assert_eq!(
                q.sag_depth, [0.0; 4],
                "q{qi} sag_depth after dnam-bin roundtrip"
            );
        }

        for l in 4..8 {
            assert_eq!(seeded.w_ro[l][0], 0.1);
            assert_eq!(seeded.w_ro[l][1], 0.1);
        }
        for row in &seeded.w_ro {
            assert_eq!((row[4], row[5], row[10], row[11]), (0.0, 0.0, 0.0, 0.0));
        }

        let mut ortho = build_clean_broadband_polyadaa_candidate(&base, 48_000.0);
        assert_eq!(ortho.core_quads[0].tone_lp, [0.0; 4]);
        assert_eq!(ortho.core_quads[0].tone_bp, [0.0; 4]);
        assert_eq!(ortho.core_quads[0].tone_hp, [0.0; 4]);
        assert_eq!(ortho.core_quads[0].tone_dir, [1.0; 4]);
        assert_eq!(ortho.core_quads[0].d_pre, [0.0; 4]);
        assert_eq!(ortho.core_quads[0].se_w_sq, [0.0; 4]);
        assert_eq!(ortho.front_svf, [FrontSvfF64::default(); 3]);
        assert_eq!(ortho.core_quads[1].adaa_drive, [0.0; 4]);
        let q0_snap = ortho.core_quads[0];
        init_universal_multiscale_core_quads(&mut ortho, 48_000.0);
        assert_eq!(ortho.core_quads[0], q0_snap);
    }

    #[test]
    fn test_init_universal_multiscale_core_quads_seeds_pre_conv_with_ortho_direct_s2() {
        let mut model = SonaModelF64::new(48_000.0);
        model.pre_conv_u_gain = [1.0, 1.0];
        model.active_fir_taps = 64;
        // OrthoSeed populates `w_ro[0][6..8]`; rows `4..8` col `0` must still be seeded to `0.1`.
        model.w_ro[0][6] = 0.15;
        model.w_ro[0][7] = 0.15;
        init_universal_multiscale_core_quads(&mut model, 48_000.0);
        for row in &model.w_ro[4..8] {
            assert_eq!(row[0], 0.1);
            assert_eq!(row[1], 0.1);
        }
        assert_eq!((model.w_ro[0][6], model.w_ro[0][7]), (0.15, 0.15));
    }

    #[test]
    fn test_sobol_4_filter_topologies_and_front_svf_identity_preserve_pretuned() {
        let sr = 48_000.0_f64;
        let tbl = generate_generic_sobol_seeds_with_offset(8, sr, 0);
        let row = |idx: usize| {
            &tbl[idx * PRESCREEN_SEED_PARAM_STRIDE..(idx + 1) * PRESCREEN_SEED_PARAM_STRIDE]
        };
        // i % 4 == 0: Mixed broadband shelf; u0..u3 are de-aliased per topology (0..4 share fc/drive).
        assert_eq!(row(0)[0], row(1)[0]);
        assert_eq!(row(0)[0], row(2)[0]);
        assert_eq!(row(0)[0], row(3)[0]);
        assert_eq!(row(0)[14], row(3)[14]);
        assert_eq!(row(0)[2], 0.25);
        assert_eq!(row(0)[4], 0.15);
        assert_eq!(row(4)[2], 0.25);
        // i % 4 == 1: High-Pass (1st-order 6 dB/oct at u1 < 0.5 vs 2nd-order at u1 >= 0.5)
        assert_eq!((row(1)[2], row(1)[4], row(1)[5]), (0.0, 1.0, 0.0));
        assert_eq!((row(1)[1], row(1)[3]), (0.5, 1.0));
        // i % 4 == 2: Low-Pass (1st-order 6 dB/oct at u1 < 0.5 vs 2nd-order at u1 >= 0.5)
        assert_eq!((row(2)[2], row(2)[4], row(2)[5]), (1.0, 0.0, 0.0));
        assert_eq!((row(2)[1], row(2)[3]), (0.5, 1.0));
        // At index 5/6 (per_topo = 2, u1 = 2/3 >= 0.5), HP/LP are 2nd-order (`bp == 0.0`, `q >= 0.5`).
        let tbl12 = generate_generic_sobol_seeds_with_offset(12, sr, 0);
        let row12 = |idx: usize| {
            &tbl12[idx * PRESCREEN_SEED_PARAM_STRIDE..(idx + 1) * PRESCREEN_SEED_PARAM_STRIDE]
        };
        assert_eq!((row12(5)[2], row12(5)[3], row12(5)[4]), (0.0, 0.0, 1.0));
        assert_eq!((row12(6)[2], row12(6)[3], row12(6)[4]), (1.0, 0.0, 0.0));
        assert!(row12(5)[1] >= 0.5 && row12(5)[1] <= 2.0);
        assert!(row12(6)[1] >= 0.5 && row12(6)[1] <= 2.0);
        // i % 4 == 3: Band-Pass / Notch
        assert_eq!((row(3)[2], row(3)[3], row(3)[4]), (0.0, 1.0, 0.0));

        // Exact 0.000 dB identity check across all 3 `FrontSvf[0..3]` slots feeding Block-0
        // `core_quads[0, 4, 8]` in `SonaVm`, plus non-overwrite guard for a pre-tuned slot.
        let mut base_front = SonaModelF64::new(sr);
        let mut oct_probe = SonaModelF64::new(sr);
        init_universal_multiscale_core_quads(&mut oct_probe, sr);
        let mut oct_front = base_front.clone();
        oct_front.front_svf = oct_probe.front_svf;
        for m in [&mut base_front, &mut oct_front] {
            for qi in [0_usize, 4, 8] {
                m.core_quads[qi].tone_dir = [1.0; 4];
                m.core_quads[qi].lin_mix = [1.0; 4];
                m.core_quads[qi].adaa_drive = [1.0; 4];
                m.core_quads[qi].in_mid_weight = [1.0; 4];
                m.core_quads[qi].out_gain = [1.0; 4];
                m.w_ro[qi * 4][6] = 0.35;
                m.w_ro[qi * 4][7] = 0.35;
            }
        }
        let mut pretuned = SonaModelF64::new(sr);
        pretuned.front_svf[1].front_c_lp = [0.4; 4];
        let saved_pretuned_slot = pretuned.front_svf[1];
        init_universal_multiscale_core_quads(&mut pretuned, sr);
        assert_eq!(pretuned.front_svf[1], saved_pretuned_slot);

        let no_cal = Pass5EmitConfig {
            calibrate_lufs_trims: false,
            ..Pass5EmitConfig::default()
        };
        let bin_base = encode_model_to_dnam_bin(&base_front, no_cal).unwrap();
        let bin_oct = encode_model_to_dnam_bin(&oct_front, no_cal).unwrap();
        let mut vm_base = dnam_vm::SonaVm::<dnam_vm::ScalarBackend>::open_dnam_bin_owned(
            &bin_base,
            dnam_vm::Tier::Ultra,
            sr as f32,
        )
        .unwrap();
        let mut vm_oct = dnam_vm::SonaVm::<dnam_vm::ScalarBackend>::open_dnam_bin_owned(
            &bin_oct,
            dnam_vm::Tier::Ultra,
            sr as f32,
        )
        .unwrap();
        let x_in: Vec<f32> = (0..256).map(|i| 0.35 * ((i as f32) * 0.11).sin()).collect();
        let (mut yb_l, mut yb_r) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
        let (mut yo_l, mut yo_r) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
        vm_base
            .process_block(&x_in, &x_in, &mut yb_l, &mut yb_r)
            .unwrap();
        vm_oct
            .process_block(&x_in, &x_in, &mut yo_l, &mut yo_r)
            .unwrap();
        let energy: f32 = yb_l.iter().map(|&v| v * v).sum();
        assert!(
            energy > 1.0,
            "Block-0 FrontSvf->CoreQuad path must be active, energy={energy}"
        );
        let max_err = yb_l
            .iter()
            .zip(&yo_l)
            .zip(yb_r.iter().zip(&yo_r))
            .fold(0.0_f32, |m, ((&bl, &ol), (&br, &or))| {
                m.max((bl - ol).abs()).max((br - or).abs())
            });
        assert!(
            max_err <= 1.0e-5,
            "4-octave FrontSVF must be 0.000 dB identity vs default, max_err={max_err}"
        );
    }
}
