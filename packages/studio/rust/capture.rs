//! Native OS Audio Device Enumeration (`cpal`) and Lock-Free SPSC Ring Buffer.

pub mod backends;

pub use backends::{
    AtomicF32RingBuffer, AudioDeviceDescriptor, list_backend_devices, list_capture_backends,
    query_cpal_devices,
};
use serde::{Deserialize, Serialize};

/// Native desktop capture & training acceleration capabilities exposed over Studio IPC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureHostCapabilities {
    /// Active trainer acceleration label for desktop native capture runs.
    pub trainer_backend: String,
    /// Available hardware worker parallelism detected on this host.
    pub worker_threads: usize,
    /// True when host lock-free `AtomicF32RingBuffer` bridge requires zero COOP/COEP SAB gate.
    pub native_ring_buffer_ready: bool,
    /// Available capture backend identifiers (`software`, `usb`, `anagram`).
    pub backends: Vec<String>,
}

/// Returns native desktop capture and worker-parallelism metadata for IPC telemetry.
#[must_use]
pub fn describe_capture_host_capabilities() -> CaptureHostCapabilities {
    let worker_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let backends = list_capture_backends()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    CaptureHostCapabilities {
        trainer_backend: "Native Host SIMD".to_string(),
        worker_threads,
        native_ring_buffer_ready: true,
        backends,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_host_capabilities_and_ring_buffer_are_valid() {
        let caps = describe_capture_host_capabilities();
        assert_eq!(caps.trainer_backend, "Native Host SIMD");
        assert!(caps.worker_threads >= 1);
        assert!(caps.native_ring_buffer_ready);
        assert!(!caps.backends.is_empty());

        let ring = AtomicF32RingBuffer::with_capacity(16);
        assert_eq!(ring.push_slice(&[0.25, -0.5]), 2);
        let mut out = [0.0_f32; 2];
        assert_eq!(ring.pop_slice(&mut out), 2);
        assert_eq!(out, [0.25, -0.5]);
    }
}
