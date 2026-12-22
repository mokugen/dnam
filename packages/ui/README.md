# `@dnam-project/ui` — DNAM Unified Design System

Shared React 19, Tailwind CSS v4 (`@tailwindcss/vite`), `shadcn/ui`, and `lucide-react` design system for the **Dynamic Neural Audio Modeler (DNAM)** Tauri v2 Desktop Studio (`packages/studio`), WebAudio SDK (`packages/js`), and Astro/Starlight Documentation (`docs/`).

## Subpath Exports (Zero Barrel Files)

- `@dnam-project/ui/styles.css` — Shared Tailwind CSS v4 `@theme` and Starlight stylesheet.
- `@dnam-project/ui/tokens` — Design token constants and color/typography descriptors.
- `@dnam-project/ui/utils` — Class-name and decibel formatting utilities (`cn()`, `formatDecibels()`).
- `@dnam-project/ui/base/*` — `shadcn/ui` Base UI primitives (`badge`, `button`, `card`, `progress`, `tabs`).
- `@dnam-project/ui/controls/*` — `RotaryKnob`, `DiscreteSwitch`, `StatusBadges` (`AccelerationBadge`, `FidelityModeBadge` with `PDC = 20 / 38`, `StabilityAuditBadge`), and SVG `geometry`.
- `@dnam-project/ui/rack/*` — `DnamPluginRack` (`[1, 2, 4, 8]` strip tiers & `Live 2x` / `Master 4x` mode switcher), `SonaRealtimeTelemetry` (`SONA v5.0`), and rack model types.
- `@dnam-project/ui/workflows/*` — `CapturePlanPanel`, `TrainingTimelinePanel`, and musician-facing `TrainingFitVisualizer`.
- `@dnam-project/ui/visualizers/*` — Interactive `SONA v5.0` DSP (`AFARS` Control Plane `128`-target / `20`-curve / `4`-clique / `8`-mode `z_head`, `7,104 B` `CTLC` resume) and `TrainerTelemetryVisualizer` (`256 B` `DNPR` `32`-band `Q20 i8` ERBlet + `modal_poles_q8[16]` active strip `L` 16-pole resonance) components.
- `@dnam-project/ui/host/*` — `DnamAudioHost` (`types`, `SONA_V5_TIER_CAPABILITIES`, `computeSonaV5PdcSamples`), `DnamAudioHostProvider` (`context`), `WebAudioWorkletHost` (`web_worklet_host`), and `256 B` seqlock reader (`trainer-progress`).
