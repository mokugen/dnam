#![forbid(unsafe_code)]
//! Integration tests verifying `DnamProjManifest::calibration_summary.loopback_inverse` persists
//! inside `.dnam-proj` containers with zero new FourCC chunk types and full legacy manifest
//! backward compatibility.

use std::f64::consts::PI;

use dnam_capture::proj::bundle::{DnamProjView, ProjChunkInput, build_dnam_proj_container};
use dnam_capture::proj::directory::ProjChunkKind;
use dnam_capture::proj::schema::DnamProjManifest;
use dnam_capture::{
    CaptureBitDepth, calibrate_loopback_calb, generate_calb_loopback_stimulus,
    realign_fractional_kaiser64,
};
use dnam_engine::provenance::DefaultCryptoProvider;

fn apply_butterworth(samples: &mut [f32], fc_hz: f64, sr_hz: f64, q: f64, highpass: bool) {
    let w0 = 2.0 * PI * fc_hz / sr_hz;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let (b0, b1, b2) = if highpass {
        let c = 0.5 * (1.0 + cos_w0);
        (c, -(1.0 + cos_w0), c)
    } else {
        let c = 0.5 * (1.0 - cos_w0);
        (c, 1.0 - cos_w0, c)
    };
    let a0 = 1.0 + alpha;
    let (nb0, nb1, nb2, na1, na2) = (
        b0 / a0,
        b1 / a0,
        b2 / a0,
        (-2.0 * cos_w0) / a0,
        (1.0 - alpha) / a0,
    );
    let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
    for s in samples.iter_mut() {
        let x = f64::from(*s);
        let y = nb0 * x + z1;
        z1 = nb1 * x - na1 * y + z2;
        z2 = nb2 * x - na2 * y;
        *s = y as f32;
    }
}

#[test]
fn test_proj_container_persists_loopback_inverse_with_zero_new_fourccs_and_legacy_compat() {
    let dry = generate_calb_loopback_stimulus(48_000).unwrap();
    let mut wet = realign_fractional_kaiser64(&dry, -11.25, 0.0, false);
    apply_butterworth(
        &mut wet,
        15.0,
        48_000.0,
        std::f64::consts::FRAC_1_SQRT_2,
        true,
    );
    apply_butterworth(&mut wet, 18_000.0, 48_000.0, 0.541_196_100_146_197, false);
    apply_butterworth(&mut wet, 18_000.0, 48_000.0, 1.306_562_964_876_376_6, false);

    let report =
        calibrate_loopback_calb(&dry, &wet, 48_000, CaptureBitDepth::Float32, -18.0, 256).unwrap();

    let mut manifest = DnamProjManifest::default_reference();
    manifest.calibration_summary = Some(report.to_calibration_summary());
    let chunks = vec![ProjChunkInput {
        kind: ProjChunkKind::Calb,
        chunk_id: 0,
        payload: report.calb.to_bytes().to_vec(),
    }];
    let proj_bytes = build_dnam_proj_container(&manifest, &chunks).unwrap();

    let view = DnamProjView::from_bytes(&proj_bytes, &DefaultCryptoProvider::default()).unwrap();
    // Strictly standard FourCCs only (CALB), zero new chunk kinds added.
    let kinds: Vec<ProjChunkKind> = view.directory.iter().map(|c| c.kind().unwrap()).collect();
    assert_eq!(kinds, vec![ProjChunkKind::Calb]);

    let restored_cal = view.manifest.calibration_summary.as_ref().unwrap();
    let restored_inv = restored_cal
        .loopback_inverse
        .expect("loopback_inverse must round-trip in DnamProjManifest");
    assert!(restored_inv.validate().is_ok());
    assert!(!restored_inv.is_identity());
    assert_eq!(
        restored_inv.sample_rate_hz,
        report.loopback_inverse.sample_rate_hz
    );
    assert!((restored_inv.gain - report.loopback_inverse.gain).abs() < 1.0e-12);
    assert!(
        (restored_inv.extra_delay_samples - report.loopback_inverse.extra_delay_samples).abs()
            < 1.0e-12
    );
    assert!(
        (restored_inv.loopback_null_db - report.loopback_inverse.loopback_null_db).abs() < 1.0e-12
    );
    for (a, b) in restored_inv
        .min_phase_biquads
        .iter()
        .chain(&restored_inv.allpass_biquads)
        .zip(
            report
                .loopback_inverse
                .min_phase_biquads
                .iter()
                .chain(&report.loopback_inverse.allpass_biquads),
        )
    {
        assert!((a.b0 - b.b0).abs() < 1.0e-12);
        assert!((a.b1 - b.b1).abs() < 1.0e-12);
        assert!((a.b2 - b.b2).abs() < 1.0e-12);
        assert!((a.a1 - b.a1).abs() < 1.0e-12);
        assert!((a.a2 - b.a2).abs() < 1.0e-12);
    }

    // Legacy manifest JSON without `loopback_inverse` deserializes cleanly with `None`.
    let mut legacy_val = serde_json::to_value(&view.manifest).unwrap();
    legacy_val["calibration_summary"]
        .as_object_mut()
        .unwrap()
        .remove("loopback_inverse");
    let legacy_manifest: DnamProjManifest = serde_json::from_value(legacy_val).unwrap();
    assert!(legacy_manifest.validate().is_ok());
    assert!(
        legacy_manifest
            .calibration_summary
            .unwrap()
            .loopback_inverse
            .is_none()
    );
}
