---
trigger: always_on
---

# Self-Descriptive Naming & Context-Proximity Limits

Every code symbol, comment, docstring, specification rule, commit message, handoff note, and persistent artifact must remain self-explanatory when read in isolation, without relying on conversation history or distant trade-off tables:

1. **Ban Contextual Shorthand & Planning-Thought Leakage Outside Adjacent ADR Discussions:**
   - Never use detached, non-descriptive placeholder or work-tracking labels—such as lettered or numbered labels (`Option <X>`, `Candidate <X>`, `Pattern <X>`, `Alternative <X>`, `Variant <X>`, `Approach <X>`, `Method <X>`, `Choice <X>`, `Strategy <X>`, `Case <X>`, `Way <N>`, bare `Stage <A–Z>`), relative nicknames (`New Path`, `Old Method`, `Attempt #2`), or internal campaign, wave, track, sprint, milestone, commit-queue, and ticket identifiers (`C<N>.<M>`, `Wave <N>`, `Track <X>`, lettered campaign sub-phases such as `Phase 0a` / `Phase 0b`, `Milestone <N>`, `Issue #<N>`, `PR #<N>`)—in **code identifiers, inline comments, docstrings, commit titles/bodies, requirements (`docs/requirements/`), canonical specifications (`docs/specs/`), `docs/adr/`, `AGENTS.md`, package guides (`CONTRIBUTING.md`, `README.md`), `spec_scope.toml`, playbooks, or artifacts**.
   - **Domain-Qualified Technical Nouns Are Encouraged:** Ordinary technical words such as `"stage"`, `"step"`, `"pass"`, and `"phase"` are completely valid when paired with what the mechanism does in the domain, math, or architecture (for example, `four-stage strip cascade`, `2× half-band decimation stage`, `anchor co-training stage`, `step 0 zero-readout initialization`, `Phase 0` `CALB` loopback calibration, `Phase 4` polyphase tap, `3-Phase` control clamping `Phase 1/2/3`, and `Pass 2A–2D`). Always cite durable identifiers (`ADR-NNNN`, `REQ-X.Y`, `ref[...]`) and name mechanisms after **what they are or do**.
   - **Timeless Present-Tense Isolation in Specs & Source Comments:** Write canonical `docs/specs/` and source docstrings/comments strictly in timeless present tense describing the system as it exists—never leak execution choreography (*"in this wave"*, *"next we will"*) or historical migration deltas (*"previously used..."*, *"we unified/replaced..."*), which belong exclusively in `docs/adr/` and git commit bodies.
   - Do not invent synthetic version-bucket nicknames (`v1`/`v2` as competing ideas) where concrete descriptive names belong; reserve version tokens strictly for actual binary wire formats (`DNAM v4.0`).

2. **Restrict Local Contextual Labels Strictly to Adjacent Sections in `docs/adr/`:**
   - Contextual trade-off shorthand belongs **only inside `docs/adr/`** during side-by-side alternative evaluation, and only when the defining context sits **immediately adjacent** to the usage (within the same compact subsection or comparison table).
   - Even inside `docs/adr/`, give every evaluated design alternative a descriptive domain title (`docs/templates/adr_template.md`, `docs/CONTRIBUTING.md`), never bare lettered or numbered placeholders—and never let any contextual shorthand escape into ADR titles/filenames, `docs/specs/`, requirements, code, comments, or git commits (`tests/code_guardrails.test.ts` enforces descriptive labeling mechanically across `docs/` and source trees).
