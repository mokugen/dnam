//! Sealing helpers for [`AdaptiveStimulusController`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use dnam_engine::schema::DnamError;

use crate::proj::directory::StmcTrajectoryWindow;
use crate::proj::vault::VaultCaptureSpec;

use super::sealing::CORESET_A5_FRAMES_48K;
use super::{ADAPTIVE_FRAME_SAMPLES, AdaptiveStimulusController, batch, sealing};

impl AdaptiveStimulusController {
    /// Seals the shared `INPC` dry stimulus capsule (`384,640 B` mono / `768,640 B` stereo `fp32`)
    /// and sub-sample-aligned [`VaultCaptureSpec`] (`STMC` `fp32`) from recorded audio.
    pub fn seal_inpc_and_vault_spec(
        &self,
        is_reference_pivot: bool,
        controls_meta: BTreeMap<String, serde_json::Value>,
    ) -> Result<(Vec<u8>, VaultCaptureSpec), DnamError> {
        let (bytes, spec, _, _) = self.seal_inpc_and_vault_spec_with_shared_align(
            is_reference_pivot,
            controls_meta,
            None,
        )?;
        Ok((bytes, spec))
    }

    pub(crate) fn seal_inpc_and_vault_spec_with_shared_align(
        &self,
        is_reference_pivot: bool,
        controls_meta: BTreeMap<String, serde_json::Value>,
        shared_align: Option<(f64, bool)>,
    ) -> Result<(Vec<u8>, VaultCaptureSpec, f64, bool), DnamError> {
        let raw_wet_l = if self.coreset_wet_l.len() >= CORESET_A5_FRAMES_48K {
            &self.coreset_wet_l[..self.coreset_wet_l.len().min(3 * ADAPTIVE_FRAME_SAMPLES)]
        } else {
            &self.recorded_wet_total_l
        };
        let windows = if self.trajectory_windows.is_empty() {
            let u0 = self
                .config
                .control_values
                .get(usize::from(self.config.active_control_id))
                .copied()
                .unwrap_or(0.0);
            vec![StmcTrajectoryWindow {
                control_id: self.config.active_control_id,
                ctrl_kind: 0,
                active_opt: 0,
                u_phys: u0,
                window_weight: 1.0,
                emr_velocity: 0.0,
            }]
        } else {
            self.trajectory_windows.clone()
        };
        batch::seal_coresets_to_inpc_and_vault_with_override(
            sealing::StemSealRequest {
                stem_id: &self.config.stem_id,
                is_reference_pivot,
                seed_256: &self.config.seed_256,
                carrier_bins: &self.schedule_l.carrier_bins,
                valid_frames: self.laws.valid_frames,
                dry_48k_l: &self.coreset_dry_l,
                dry_48k_r: self.coreset_dry_r.as_deref(),
                wet_48k_l: raw_wet_l,
                wet_48k_r: (!self.coreset_wet_r.is_empty())
                    .then_some(self.coreset_wet_r.as_slice()),
                windows,
                controls_meta,
                user_metadata: BTreeMap::new(),
                loopback_inverse: None,
            },
            shared_align,
        )
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn coreset_buffers_48k(&self) -> (&[f32], Option<&[f32]>, &[f32], Option<&[f32]>) {
        let raw_wet_l = if self.coreset_wet_l.len() >= CORESET_A5_FRAMES_48K {
            &self.coreset_wet_l[..self.coreset_wet_l.len().min(3 * ADAPTIVE_FRAME_SAMPLES)]
        } else {
            &self.recorded_wet_total_l
        };
        let raw_wet_r = (!self.coreset_wet_r.is_empty()).then_some(self.coreset_wet_r.as_slice());
        (
            &self.coreset_dry_l,
            self.coreset_dry_r.as_deref(),
            raw_wet_l,
            raw_wet_r,
        )
    }
}
