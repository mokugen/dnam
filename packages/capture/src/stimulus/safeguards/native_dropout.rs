//! Native-rate USB dropout detection executed before Kaiser-sinc multi-rate resampling.

#![forbid(unsafe_code)]

use super::{CaptureWarning, SafeguardState};

/// Detects contiguous zero/dropout runs on non-`48 kHz` responses prior to multi-rate Kaiser-sinc
/// upsampling, whose wide interpolation kernel can otherwise bridge across short native dropouts.
pub(crate) fn check_native_rate_usb_dropout(
    state: &mut SafeguardState,
    frame_index: usize,
    raw_wet: &[f32],
    sample_rate_hz: u32,
) -> bool {
    if sample_rate_hz == 48_000
        || sample_rate_hz == 0
        || state.sub_harmonic_glissando_handoff
        || raw_wet.len() < 64
    {
        return false;
    }
    let settle = ((raw_wet.len() as u64 * 512) / 4_608) as usize;
    let active = &raw_wet[settle.min(raw_wet.len())..];
    if active.is_empty() {
        return false;
    }

    let inv_len = 1.0 / (active.len() as f64);
    let mean = active.iter().map(|&s| f64::from(s)).sum::<f64>() * inv_len;
    let win_rms = (active
        .iter()
        .map(|&s| {
            let d = f64::from(s) - mean;
            d * d
        })
        .sum::<f64>()
        * inv_len)
        .sqrt();
    if win_rms <= 0.01 {
        return false;
    }

    let quiet_thr = 0.02 * win_rms;
    let mut best_native = 0_usize;
    let mut cur = 0_usize;
    for &s in active {
        if (f64::from(s) - mean).abs() <= quiet_thr {
            cur += 1;
            best_native = best_native.max(cur);
        } else {
            cur = 0;
        }
    }

    let dropout_48k = ((best_native as u64) * 48_000) / u64::from(sample_rate_hz);
    if dropout_48k >= 48 {
        state.warnings.push(CaptureWarning::ClockSlipOrUsbDropout {
            stem_id: state.stem_id.clone(),
            frame_index,
            delta_lag_samples: dropout_48k as f32,
            guard_crest: 0.0,
        });
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use core::f64::consts::TAU;

    use super::*;

    #[test]
    fn test_native_rate_usb_dropout_detection_and_guards() {
        let mut st = SafeguardState::new(String::from("native_test"), false, -96.0);
        let mut sig_8k: Vec<f32> = (0..768)
            .map(|i| 0.4 * ((TAU * 440.0 * (i as f64) / 8_000.0).sin() as f32))
            .collect();

        // Clean 8 kHz tone must not trigger.
        assert!(!check_native_rate_usb_dropout(&mut st, 0, &sig_8k, 8_000));
        assert!(st.warnings.is_empty());

        // Injecting a 24-sample dropout at 8 kHz (144 samples @ 48 kHz) must trigger.
        sig_8k[200..224].fill(0.0);
        assert!(check_native_rate_usb_dropout(&mut st, 0, &sig_8k, 8_000));
        assert_eq!(st.warnings.len(), 1);
        assert!(matches!(
            st.warnings[0],
            CaptureWarning::ClockSlipOrUsbDropout {
                frame_index: 0,
                delta_lag_samples,
                guard_crest,
                ..
            } if (delta_lag_samples - 144.0).abs() < 1.0e-3 && guard_crest == 0.0
        ));

        // 48 kHz path, short 384 kHz zero-crossings, and silent buffers must all skip.
        let mut st_48 = SafeguardState::new(String::from("skip_48k"), false, -96.0);
        let mut sig_48k = vec![0.4_f32; 4_608];
        sig_48k[1_000..1_200].fill(0.0);
        assert!(!check_native_rate_usb_dropout(
            &mut st_48, 0, &sig_48k, 48_000
        ));

        let sig_384k: Vec<f32> = (0..36_864)
            .map(|i| 0.4 * ((TAU * 120.0 * (i as f64) / 384_000.0).sin() as f32))
            .collect();
        assert!(!check_native_rate_usb_dropout(
            &mut st_48, 0, &sig_384k, 384_000
        ));

        assert!(!check_native_rate_usb_dropout(
            &mut st_48,
            0,
            &[0.0; 768],
            8_000
        ));
    }
}
