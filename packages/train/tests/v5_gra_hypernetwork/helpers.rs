#![forbid(unsafe_code)]
//! Shared synthetic excitation, base strip, and `10,000`-corner BIBO verification helpers for
//! the `v5_gra_hypernetwork` integration suite.

use dnam_train::{
    GraBiboProjectionBounds, GraParamsF64, SonaV5EvalConfig, SonaV5ModelF64,
    apply_gra_81_ctrl_latch_into, eval_gra_static_forward_f64, eval_v5_model_forward,
    fill_xi_from_controls_f64, seed_strip_ctrl_modulation_basis,
};
use dnam_vm::bin::{ControlBusV5Wire, ControlClampDescriptorWire, DNBN_FLAG_STEREO_OUT};
use dnam_vm::control::gra::{
    GRA_MAX_XI, GraStaticCache, GraTierProfile, GraWeights, audit_gra_bibo_hull_12ch_f32,
    eval_gra_forward_cached,
};
use dnam_vm::math::ScalarBackend;
use zerocopy::FromZeros;
use zerocopy::byteorder::little_endian::F32;

pub(crate) const SAMPLE_RATE_HZ: f64 = 48_000.0;

pub(crate) fn next_prng_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

pub(crate) fn next_unit_f64(state: &mut u64) -> f64 {
    let bits = (next_prng_u64(state) >> 11) as f64 / ((1_u64 << 53) as f64);
    2.0 * bits - 1.0
}

pub(crate) fn make_range_wire(
    min_v: f32,
    max_v: f32,
    center_v: f32,
    deg: u8,
) -> ControlClampDescriptorWire {
    let span = (max_v - min_v).abs();
    let (scale, offset) = if span > 1.0e-9 {
        let s = 2.0 / span;
        (s, -(min_v + max_v) / span)
    } else {
        (0.0, 0.0)
    };
    let u_def = (center_v * scale + offset).clamp(-1.0, 1.0);
    let mut w = ControlClampDescriptorWire::new_zeroed();
    w.ctrl_kind = 0;
    w.lobatto_degree = deg;
    w.default_val = F32::new(center_v);
    w.safe_min_base = F32::new(min_v);
    w.safe_max_base = F32::new(max_v);
    w.scale_norm = F32::new(scale);
    w.offset_norm = F32::new(offset);
    w.anchor_nodes_norm = [F32::new(u_def), F32::new(-1.0), F32::new(1.0)];
    w
}

pub(crate) fn make_excitation(frames: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x_l = vec![0.0_f64; frames];
    let mut x_r = vec![0.0_f64; frames];
    for n in 0..frames {
        let t = (n as f64) / SAMPLE_RATE_HZ;
        let env = (0.28 + 0.72 * (2.0 * core::f64::consts::PI * 3.4 * t).sin().abs())
            * (1.0 - (-t * 95.0).exp());
        let s_l = 0.24 * (2.0 * core::f64::consts::PI * 110.0 * t).sin()
            + 0.19 * (2.0 * core::f64::consts::PI * 330.0 * t + 0.3).sin()
            + 0.15 * (2.0 * core::f64::consts::PI * 980.0 * t + 0.7).sin()
            + 0.11 * (2.0 * core::f64::consts::PI * 2_650.0 * t + 1.1).sin();
        let s_r = 0.22 * (2.0 * core::f64::consts::PI * 110.0 * t + 0.2).cos()
            + 0.18 * (2.0 * core::f64::consts::PI * 330.0 * t + 0.6).sin()
            + 0.16 * (2.0 * core::f64::consts::PI * 980.0 * t + 1.2).cos()
            + 0.10 * (2.0 * core::f64::consts::PI * 2_650.0 * t + 0.4).sin();
        x_l[n] = env * s_l;
        x_r[n] = env * s_r;
    }
    (x_l, x_r)
}

pub(crate) fn build_strip0_tone_and_drive_base(
    controls: Vec<ControlClampDescriptorWire>,
) -> SonaV5ModelF64 {
    let mut model = SonaV5ModelF64::new(SAMPLE_RATE_HZ);
    model.oversample_factor = 1;
    model.header_flags = DNBN_FLAG_STEREO_OUT;
    model.controls = controls;
    model.g_di_lr = [0.08, 0.08];

    let st = &mut model.strips[0];
    st.w_in_mid = [0.65, 0.55, 0.45, 0.35];
    st.w_in_side = [0.18, -0.14, 0.16, -0.12];
    for l_idx in 0..6 {
        st.stages_l[l_idx].log2_fc_hz = [7.4, 9.2, 10.7, 12.0];
        st.stages_l[l_idx].k = [0.75, 0.85, 0.90, 0.80];
        st.stages_l[l_idx].c_lp = [0.65, 0.50, 0.45, 0.55];
        st.stages_l[l_idx].c_bp = [0.32, 0.40, 0.35, 0.30];
        st.stages_l[l_idx].c_u = [0.72, 0.78, 0.75, 0.74];
        st.stages_l[l_idx].p_w_g = [0.0; 4];
        st.stages_l[l_idx].env_w_g = [0.0; 4];
        st.stages_l[l_idx].env_w_k = [0.0; 4];
    }
    for m_idx in 0..5 {
        st.stages_m[m_idx].cols = [
            [0.88, 0.08, -0.05, 0.03],
            [-0.07, 0.86, 0.09, -0.04],
            [0.05, -0.08, 0.87, 0.06],
            [-0.03, 0.06, -0.07, 0.90],
        ];
        st.stages_m[m_idx].ms_couple = 0.18;
    }
    for c in 0..4 {
        st.stages_s[c].drive = [1.5, 1.8, 1.3, 1.4];
        st.stages_s[c].g_even = [0.14, -0.10, 0.12, -0.08];
        st.stages_s[c].wf_mix = [0.20, 0.15, 0.18, 0.12];
        st.stages_s[c].lin_mix = [0.35, 0.40, 0.38, 0.42];
    }
    for f in 0..28 {
        let angle = (f as f64) * 0.41 + 0.25;
        st.w_ro_lr[0][f] = 0.36 * angle.sin();
        st.w_ro_lr[1][f] = 0.36 * angle.cos();
    }
    seed_strip_ctrl_modulation_basis(&mut model.strips[0]);
    model
}

pub(crate) fn eval_static_with_gra(
    base_model: &SonaV5ModelF64,
    gra: &GraParamsF64,
    xi: &[f64; GRA_MAX_XI],
    in_l: &[f64],
    in_r: &[f64],
    base_cfg: &SonaV5EvalConfig,
) -> (Vec<f64>, Vec<f64>) {
    let (_, gra_81) = eval_gra_static_forward_f64(gra, xi);
    let mut eff_model = base_model.clone();
    let mut eff_cfg = *base_cfg;
    apply_gra_81_ctrl_latch_into(base_model, base_cfg, &gra_81, &mut eff_model, &mut eff_cfg);
    let out = eval_v5_model_forward(&eff_model, in_l, in_r, &eff_cfg).expect("static GRA forward");
    (out.out_l, out.out_r)
}

pub(crate) fn assert_zero_bibo_violations_10k_corners(
    wire: &ControlBusV5Wire,
    controls: &[ControlClampDescriptorWire],
    bounds: &GraBiboProjectionBounds,
    seed: u64,
) {
    let mut decoded = GraWeights::<16, 16, 16, 8>::zeros(GraTierProfile::Ultra);
    let _meta = wire
        .decode_into(&mut decoded)
        .expect("decode ControlBusV5Wire");

    // 1. Canonical O(P + M) convex-hull VM audit must report 0 violations.
    let vm_rep = audit_gra_bibo_hull_12ch_f32(
        &decoded,
        &bounds.stage_bounds,
        bounds.max_q2_01,
        bounds.max_q2_23,
        bounds.max_q3,
    );
    assert!(
        vm_rep.is_bibo_safe,
        "dnam_vm audit_gra_bibo_hull_12ch_f32 must pass with 0 violations"
    );

    // 2. Exhaustive 10,000 random hypercube corners across observed physical bounds.
    let mut rng = seed;
    let mut cache = GraStaticCache::new();
    let mut phys = vec![0.0_f64; controls.len()];
    let mut xi_f32 = [0.0_f32; GRA_MAX_XI];
    for _ in 0..10_000 {
        for (k, desc) in controls.iter().enumerate() {
            let min_v = f64::from(desc.safe_min_base.get());
            let max_v = f64::from(desc.safe_max_base.get());
            phys[k] = if (next_prng_u64(&mut rng) & 1) == 0 {
                min_v
            } else {
                max_v
            };
        }
        let (xi_f64, _) = fill_xi_from_controls_f64(controls, &phys);
        for i in 0..GRA_MAX_XI {
            xi_f32[i] = xi_f64[i] as f32;
        }
        let out = eval_gra_forward_cached::<ScalarBackend, 16, 16, 16, 8>(
            &decoded,
            &xi_f32[..decoded.xi_dim as usize],
            [0.0; 4],
            [0.0; 4],
            0.0,
            false,
            &mut cache,
        );
        for (r, &val) in out.stage_targets.iter().enumerate() {
            assert!(val.is_finite(), "non-finite stage target {r}: {val}");
            assert!(
                val >= bounds.stage_bounds.min[r] - 1.0e-3
                    && val <= bounds.stage_bounds.max[r] + 1.0e-3,
                "stage target {r} exceeded BIBO bound: {val} not in [{}, {}]",
                bounds.stage_bounds.min[r],
                bounds.stage_bounds.max[r]
            );
        }
        for &val in out
            .z_stage
            .iter()
            .chain(out.z_head.iter())
            .chain(out.g_strip.iter())
            .chain(out.op_t_q.iter())
        {
            assert!(val.is_finite(), "non-finite GRA target: {val}");
        }
        assert!(out.slot31_lr[0].is_finite() && out.slot31_lr[1].is_finite());
    }
}
