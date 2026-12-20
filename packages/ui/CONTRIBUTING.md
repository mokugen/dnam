# Contributing to `@dnam-project/ui` (`packages/ui/`)

This guide covers component architecture, Tailwind CSS v4 + `shadcn/ui` (Base UI / `@base-ui/react`) conventions, `DnamAudioHost` abstraction rules, strict TypeScript/Biome checks, and Vitest verification for **`@dnam-project/ui`**.

All contributions must also comply with the root [`CONTRIBUTING.md`](../../CONTRIBUTING.md) and [`CLA.md`](../../CLA.md) (`git commit -s`).

---

## 1. Architecture & Design System Stack

- **Tailwind CSS v4 (`@tailwindcss/vite` + `@astrojs/starlight-tailwind`):** [`src/styles.css`](src/styles.css) defines `@import "tailwindcss";` and `@theme` tokens (`--color-dnam-surface`, accent themes, `--color-dnam-control`, `--color-dnam-safe`, `--color-dnam-warn`, `--color-dnam-danger`, `--font-sans`, `--font-mono`).
- **`shadcn/ui` (Base UI / `@base-ui/react`) & `lucide-react`:** Base primitives follow [`components.json`](components.json) (`base-nova` style, `@base-ui/react` primitives with `render` composition, `class-variance-authority`, `clsx`, `tailwind-merge`), targeting `src/components/base/` exposed as `@dnam-project/ui/base/*` (`"ui": "@/components/base"`).
- **Host-Agnostic Audio Bridge (`DnamAudioHost`):** Components in `src/components/rack/` and `src/components/controls/` communicate exclusively through `useDnamAudioHost()` (exposing `SONA v5.0` `[1, 2, 4, 8]` strip tier capabilities, unified Arena 0 `AFARS` Control Plane `128`-target / `< 1.5 us` Bernstein BIBO safety state, `Live 2x` vs. `Master 4x` render fidelity modes with `PDC = 20 / 20 / 3` vs. `38 / 32 / 3`, and `256 B` `DNPR` `modal_poles_q8[16]` + `32`-band `Q20 i8` ERBlet telemetry) so the same components drive WebAudio `AudioWorklet` (`@dnam-project/dnam` in `packages/js` and `docs/`) and native Rust SIMD (`ARM SME` / `NEON` / `AVX2+FMA`) in `packages/studio`.
- **React Cosmos Workbench:** Develop and preview components in isolation via [`cosmos.config.json`](cosmos.config.json), [`src/cosmos.decorator.tsx`](src/cosmos.decorator.tsx), and co-located domain fixtures (`src/components/**/*.fixture.tsx`) (`moon run ui:dev` / `moon run ui:cosmos-export`).
- **Hierarchical Submodule Decomposition & 4-Tier Testing (`ref[repo.code.modular-decomposition-and-tests]`):** Keep components, hooks, and host bridges concise and well below `< 900` lines via nested domain trees (`src/<domain>/<aspect>.ts(x)` with **zero `index.ts` barrel files or `export *`** via Biome `noBarrelFile` + `noReExportAll`, direct concrete leaf imports internally, granular `package.json` subpath exports `@dnam-project/ui/{base,controls,rack,workflows,visualizers,host}/*`, `@dnam-project/ui/tokens`, and `@dnam-project/ui/utils`, and zero `\n\` code-golfing); co-locate unit/ARIA tests (`<component>.test.tsx`) and React Cosmos fixtures (`<component>.fixture.tsx`) beside components (never `src/**/__tests__/`, generic `test(s).ts(x)`, `src/**/*.spec.ts(x)`, or `*coverage*.test.ts(x)` grab-bags), and keep cross-feature workflows in `tests/integration/*.integration.test.tsx`.
- **Vitest Browser Mode + ARIA Snapshots + `axe-core`:** Co-located unit/component tests (`src/**/*.test.ts(x)`) and cross-feature integration tests (`tests/*.integration.test.tsx`) run in headless Chromium via `@vitest/browser-playwright` and `vitest-browser-react`, asserting semantic accessibility trees via `toMatchAriaInlineSnapshot` and WCAG 2.1 AA rules via `expectZeroAxeViolations` ([`tests/setup.ts`](tests/setup.ts)).

---

## 2. Local Development & Verification Commands

```bash
# Launch the React Cosmos interactive component & visualizer workbench (http://localhost:5000)
moon run ui:dev

# Export static React Cosmos workbench bundle (cosmos-export/)
moon run ui:cosmos-export

# Run UI quality gates, headless Chromium accessibility/component tests, and benchmarks
moon check ui
moon run ui:coverage
moon run ui:bench
```
