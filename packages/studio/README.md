# `@dnam-project/studio` (`dnam-studio`) — Tauri v2 Desktop Studio

Standalone Tauri v2 Desktop Studio for the **Dynamic Neural Audio Modeler (DNAM)**.

## Highlights

- **Tauri v2 Desktop Studio (`dnam-studio`):** Built on `@dnam-project/ui` (React 19, Tailwind CSS v4, `shadcn/ui` Base UI, `lucide-react`), `dnam-capture` (`.dnam-proj` `v5.0` `"sona"` `zerocopy` Capture Vault with `< 0.2 ms` `STAT` / `< 10 ms` `W_s × 7,104 B` `AFARS` `GRAS` zero-WAV stem toggles + `wgpu` `32-bit WebGPU` / async Worker Pool telemetry), and `TauriNativeAudioHost` backed by native Rust `dnam-engine` SIMD (`ARM SME`, `ARM64 NEON`, `x86_64 AVX2+FMA`) with `Live 2x` (`PDC = 20`) vs. `Master 4x` (`PDC = 38`) auditioning.
- **Tier 1 & Tier 2 Official Tauri v2 Plugins:**
  - **Tier 1:** `dialog` (native `.dnam`/`.dnam-proj`/`.wav` file pickers), `opener` (reveal exported `.dnam`/`.wav` in Finder/Explorer & open HTML convergence reports), `window-state` (multi-monitor window geometry persistence).
  - **Tier 2:** `single-instance` (exclusive USB audio interface protection), `deep-link` (`dnam://` Marketplace $\to$ Studio model handoff), `notification` (OS toasts on capture/fit completion), and `updater` + `process` (signed OTA desktop updates).
- **Tauri v2 IPC Isolation Pattern (`isolation/index.html` + `tauriIsolationHook`):** Enforces command allowlisting (including `set_render_mode`, `toggle_vault_stem`, and `resolve_vault_stat`), blocks `..` path traversal and `NaN`/`±Infinity` parameters, and encrypts IPC payloads with `AES-GCM` (`SubtleCrypto`) before forwarding to Rust.
