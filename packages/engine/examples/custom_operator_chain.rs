//! Example 5: Host-Shell Patchbay & Standalone `SONA v5.0` Zero-`FDIV` Operator Chain
//! (`examples/custom_operator_chain.rs`).
//!
//! Demonstrates composing Layer 1 [`HostShellPatchbay`] with shared `dnam-kernels` and `dnam-vm`
//! 32-bit `SONA v5.0` operators inside a caller-held [`FtzDazGuard`]:
//! - `HostShellPatchbay` (`IoRoutingMode::FourCableMethod`, zero runtime crossovers, structural
//!   `S_{ret->send} == 0_{2x2}` isolation, and voltage-normalized M/S width)
//! - `Op-P` (`T1DcBlockerKernel` + `HilbertH1Kernel` + `T1SubHarmonicKernel` + `PhasorQ32Bank4`)
//! - `Q0_192Phase` + `contractive_rotor_f32` (`c^2 + s^2 <= 1.0`)
//! - `HB31_LIVE` `2x` oversampling (`HbFir31UpsamplerStereo` / `HbFir31Downsampler2Ch`)
//! - Homogeneous `SONA v5.0` strip (`StripParamsV5` + `step_strip_v5_stereo8` on
//!   `InterleavedStereo8<GpuVec4>`)
//! - AP-chained orthonormal modal bank (`ApModalBank8`)
//!
//! Run with:
//!   `cargo run -p dnam-engine --example custom_operator_chain`

#![forbid(unsafe_code)]

use dnam_engine::engine::patchbay::IoRoutingMode;
use dnam_engine::{FtzDazGuard, HostShellPatchbay};
use dnam_kernels::{
    ApModalBank8, GpuVec4, HbFir31Downsampler2Ch, HbFir31UpsamplerStereo, HilbertH1Kernel,
    InterleavedStereo8, KernelVec4, PhasorQ32Bank4, StereoVec8, StripCoreMode,
    StripHotStateStereo8, StripParamsV5, T1DcBlockerKernel, T1SubHarmonicKernel,
    compute_op_p_and_phasor_pair, prewarp_tan_pi_f_over_fs_f32, step_strip_v5_stereo8,
};
use dnam_vm::math::{Q0_192Phase, contractive_rotor_f32};

fn main() {
    let _audio_guard = FtzDazGuard::new();

    // 1. Layer 1 HostShellPatchbay in 4-Cable Method with structural S_{ret->send} == 0 isolation
    let mut patchbay = HostShellPatchbay::new();
    patchbay.set_routing_mode(IoRoutingMode::FourCableMethod);
    patchbay.set_ms_width(1.15);

    // 2. Op-P top-of-frame analytic phase tracker & Q0.32 phasor bank
    let mut dc_blocker = T1DcBlockerKernel::new();
    let mut hilbert = HilbertH1Kernel::new();
    let mut sub_tracker = T1SubHarmonicKernel::new();
    let mut phasors = PhasorQ32Bank4::from_freqs_hz([1.5, 3.0, 4.5, 6.0], 1.0 / 48_000.0);
    let mut lfo_phase = Q0_192Phase::default();

    // 3. HB31_LIVE 2x oversampler + SONA v5.0 homogeneous [L -> M -> D -> S] x 4 + L_4 strip
    let mut hb_up = HbFir31UpsamplerStereo::new();
    let mut hb_dn = HbFir31Downsampler2Ch::new();
    let mut strip_params = StripParamsV5::<GpuVec4>::identity_bypass();
    strip_params.w_in_mid = GpuVec4::splat(0.75);
    strip_params.w_in_side = GpuVec4::splat(0.5);
    strip_params.cells[0].l.g_base = GpuVec4::from_array([
        prewarp_tan_pi_f_over_fs_f32(0.02),
        prewarp_tan_pi_f_over_fs_f32(0.06),
        prewarp_tan_pi_f_over_fs_f32(0.14),
        prewarp_tan_pi_f_over_fs_f32(0.26),
    ]);
    strip_params.cells[0].s.drive = GpuVec4::splat(1.5);
    strip_params.cells[0].s.lin_mix = GpuVec4::splat(0.25);
    strip_params.cells[0].s.wf_mix = GpuVec4::splat(0.2);
    let mut strip_state = StripHotStateStereo8::<InterleavedStereo8<GpuVec4>>::zero();

    // 4. AP-chained orthonormal L_modal cabinet resonator bank
    let mut modal = ApModalBank8::new();
    modal.set_params(
        [
            prewarp_tan_pi_f_over_fs_f32(110.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(220.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(440.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(880.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(1_600.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(2_800.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(4_400.0 / 48_000.0),
            prewarp_tan_pi_f_over_fs_f32(6_500.0 / 48_000.0),
        ],
        [0.35; 8],
        [0.25, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.05],
        [0.10, 0.12, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04],
        [0.25, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.05],
        [-0.10, -0.12, -0.14, -0.12, -0.10, -0.08, -0.06, -0.04],
    );

    let mut peak_out = 0.0_f32;
    let mut max_rotor_norm = 0.0_f32;

    for n in 0..256 {
        let inst_l = 0.35 * ((n as f32) * 0.09).sin();
        let inst_r = 0.35 * ((n as f32) * 0.09).cos();
        let ret_l = 0.85 * inst_l;
        let ret_r = 0.85 * inst_r;

        let (vm_in, send_out, dry_tap) = patchbay.route_pre_vm([inst_l, inst_r, ret_l, ret_r]);

        lfo_phase.step_angle_bits(0.015_f32.to_bits()).unwrap();
        let (lfo_cos, lfo_sin) = contractive_rotor_f32((0.015 * (n as f32)) % 3.0).unwrap();
        max_rotor_norm = max_rotor_norm.max(lfo_cos * lfo_cos + lfo_sin * lfo_sin);

        let op_p = compute_op_p_and_phasor_pair(
            &mut dc_blocker,
            &mut hilbert,
            &mut sub_tracker,
            &mut phasors,
            vm_in[0] + 0.02 * lfo_sin,
        );

        let up_in = [
            vm_in[0] + 0.10 * op_p.features[0],
            vm_in[1] + 0.10 * op_p.features[1],
        ];
        let sub = hb_up.step(up_in);
        let y_sub0 = step_strip_v5_stereo8(
            sub[0],
            InterleavedStereo8::zero(),
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut strip_state,
            None,
            &strip_params,
        )
        .out;
        let y_sub1 = step_strip_v5_stereo8(
            sub[1],
            InterleavedStereo8::zero(),
            InterleavedStereo8::zero(),
            StripCoreMode::Live2x,
            &mut strip_state,
            None,
            &strip_params,
        )
        .out;
        let core_1x = hb_dn.step(y_sub0, y_sub1);
        let (modal_out, _) = modal.step_stereo(core_1x);

        let ports_out = patchbay.route_post_vm(modal_out, dry_tap, send_out);
        peak_out = peak_out.max(ports_out[2].abs()).max(ports_out[3].abs());
    }

    println!(
        "Patchbay + SONA v5.0 kernel chain processed 256 frames | Peak Main Out: {:.6} | Max Rotor Norm (<= 1.0): {:.8}",
        peak_out, max_rotor_norm,
    );
    assert!(max_rotor_norm <= 1.0);
    assert!(peak_out.is_finite() && peak_out > 0.0);
}
