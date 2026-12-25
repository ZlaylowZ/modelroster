# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

Two version numbers matter:

* the **package version** (`modelroster.__version__`) — API/CLI compatibility;
* the **parser version** (`modelroster.PARSER_VERSION`, stamped into every
  record) — bumped whenever any adapter's output for the same input could change.

## [Unreleased]

## [0.1.63] — 2026-12-25

Data-only automatic release. Drift since v0.1.62:

- inception: -2 model(s)

## [0.1.62] — 2026-12-22

Data-only automatic release. Drift since v0.1.61:

- anthropic: +2 model(s)
- openai: 83 record(s) changed

## [0.1.61] — 2026-12-21

Data-only automatic release. Drift since v0.1.60:

- mistral: +4 model(s)
- openai: 9 record(s) changed

## [0.1.60] — 2026-12-19

Data-only automatic release. Drift since v0.1.59:

- google: +2 model(s)
- openai: +1 model(s), 83 record(s) changed

## [0.1.59] — 2026-12-18

Data-only automatic release. Drift since v0.1.58:

- mistral: +4 model(s)

## [0.1.58] — 2026-12-17

Data-only automatic release. Drift since v0.1.57:

- google: +2 model(s)

## [0.1.57] — 2026-12-16

Data-only automatic release. Drift since v0.1.56:

- cohere: +1 model(s)
- google: +2 model(s), -1 model(s)
- inception: +2 model(s)
- nvidia: +1 model(s), -2 model(s)

## [0.1.56] — 2026-12-15

Data-only automatic release. Drift since v0.1.55:

- inception: -2 model(s)
- nvidia: +1 model(s)

## [0.1.55] — 2026-12-11

Data-only automatic release. Drift since v0.1.54:

- openai: +4 model(s), -10 model(s), snapshots -5

## [0.1.54] — 2026-12-10

Data-only automatic release. Drift since v0.1.53:

- google: +2 model(s)
- inception: +2 model(s)

## [0.1.53] — 2026-12-09

Data-only automatic release. Drift since v0.1.52:

- anthropic: 14 record(s) changed
- inception: -2 model(s)
- mistral: 7 record(s) changed
- nvidia: +1 model(s)

## [0.1.52] — 2026-12-08

Data-only automatic release. Drift since v0.1.51:

- google: +1 model(s)

## [0.1.51] — 2026-12-07

Data-only automatic release. Drift since v0.1.50:

- cohere: +2 model(s)
- inception: +2 model(s)

## [0.1.50] — 2026-12-06

Data-only automatic release. Drift since v0.1.49:

- inception: -2 model(s)
- nvidia: +1 model(s)

## [0.1.49] — 2026-12-03

Data-only automatic release. Drift since v0.1.48:

- google: +2 model(s)
- mistral: +2 model(s), 4 record(s) changed
- nvidia: +1 model(s)
- openai: 2 record(s) changed

## [0.1.48] — 2026-12-02

Data-only automatic release. Drift since v0.1.47:

- google: 1 record(s) changed
- mistral: -2 model(s)
- openai: -3 model(s), 3 record(s) changed, snapshots -3

## [0.1.47] — 2026-11-30

Data-only automatic release. Drift since v0.1.46:

- anthropic: -1 model(s)

## [0.1.46] — 2026-11-27

Data-only automatic release. Drift since v0.1.45:

- mistral: 63 record(s) changed

## [0.1.45] — 2026-11-25

Data-only automatic release. Drift since v0.1.44:

- mistral: 1 record(s) changed
- nvidia: -2 model(s)
- xai: 2 record(s) changed

## [0.1.44] — 2026-11-24

Data-only automatic release. Drift since v0.1.43:

- openai: +4 model(s)

## [0.1.43] — 2026-11-23

Data-only automatic release. Drift since v0.1.42:

- mistral: +1 model(s), 3 record(s) changed
- nvidia: -1 model(s)

## [0.1.42] — 2026-11-21

Data-only automatic release. Drift since v0.1.41:

- google: -1 model(s)
- inception: +2 model(s)

## [0.1.41] — 2026-11-20

Data-only automatic release. Drift since v0.1.40:

- google: +1 model(s)
- inception: -2 model(s)
- nvidia: +1 model(s)
- openai: +1 model(s), snapshots +1
- xai: -1 model(s)

## [0.1.40] — 2026-11-19

### Fixed
- OpenAI discovery follows the `all.md` sub-catalog that models.md has linked
  since ~2026-11-03 (models.md itself now lists only featured models), ending
  the nightly "documentation catalog shrank" refusals; an unreachable
  sub-catalog degrades to a counted page failure behind the shrink gate.
  Parser 2026.11.19-1; OpenAI doc fixtures recaptured 2026-11-19 (107 pages).
- Snapshots bullets' new lifecycle annotations ("`id` — Deprecated" /
  "— Shut down") are parsed instead of dropped: snapshot lists are complete
  again, statuses land in `raw["snapshot_status"]`, and an annotated snapshot
  id is `deprecated` even when the listing carries no shutdown date.

### Added
- `modelroster update --accept-shrink`: the human acknowledgment that a
  smaller catalog is real — shrink refusals demote to warnings for that run
  only (every other gate still blocks). Used once to accept NVIDIA's cull of
  hosted third-party models (83 -> 32).

## [0.1.39] — 2026-10-31

Data-only automatic release. Drift since v0.1.38:

- inception: +2 model(s)
- mistral: 1 record(s) changed

## [0.1.38] — 2026-10-30

Data-only automatic release. Drift since v0.1.37:

- nvidia: +1 model(s)

## [0.1.37] — 2026-10-29

Data-only automatic release. Drift since v0.1.36:

- inception: -2 model(s)
- mistral: +1 model(s)

## [0.1.36] — 2026-10-28

Data-only automatic release. Drift since v0.1.35:

- cohere: +2 model(s), -2 model(s)
- inception: 1 record(s) changed
- nvidia: -1 model(s)
- openai: 2 record(s) changed

## [0.1.35] — 2026-10-27

Data-only automatic release. Drift since v0.1.34:

- openai: +1 model(s), 13 record(s) changed, snapshots +1

## [0.1.34] — 2026-10-24

Data-only automatic release. Drift since v0.1.33:

- google: 1 record(s) changed
- nvidia: +1 model(s)
- openai: 84 record(s) changed, snapshots -58

## [0.1.33] — 2026-10-23

Data-only automatic release. Drift since v0.1.32:

- google: -3 model(s)
- mistral: +1 model(s)
- nvidia: +1 model(s)

## [0.1.32] — 2026-10-21

Data-only automatic release. Drift since v0.1.31:

- cohere: +2 model(s)
- mistral: +8 model(s)
- nvidia: +2 model(s)
- xai: 3 record(s) changed

## [0.1.31] — 2026-10-20

Data-only automatic release. Drift since v0.1.30:

- inception: +1 model(s), 1 record(s) changed
- mistral: 2 record(s) changed

## [0.1.30] — 2026-10-16

Data-only automatic release. Drift since v0.1.29:

- anthropic: 1 record(s) changed
- nvidia: +1 model(s)
- openai: 16 record(s) changed

## [0.1.29] — 2026-10-15

Data-only automatic release. Drift since v0.1.28:

- inception: 1 record(s) changed
- mistral: -1 model(s), 13 record(s) changed
- nvidia: +1 model(s), -1 model(s)

## [0.1.28] — 2026-10-14

Data-only automatic release. Drift since v0.1.27:

- google: +1 model(s)

## [0.1.27] — 2026-10-11

Data-only automatic release. Drift since v0.1.26:

- openai: 1 record(s) changed

## [0.1.26] — 2026-10-09

Data-only automatic release. Drift since v0.1.25:

- inception: 1 record(s) changed

## [0.1.25] — 2026-10-08

Data-only automatic release. Drift since v0.1.24:

- anthropic: +1 model(s), 1 record(s) changed
- google: 1 record(s) changed
- mistral: 2 record(s) changed

## [0.1.24] — 2026-10-07

Data-only automatic release. Drift since v0.1.23:

- anthropic: 13 record(s) changed
- google: +1 model(s), 1 record(s) changed
- inception: +1 model(s)

## [0.1.23] — 2026-10-06

Data-only automatic release. Drift since v0.1.22:

- anthropic: 9 record(s) changed
- mistral: +2 model(s)

## [0.1.22] — 2026-10-05

Data-only automatic release. Drift since v0.1.21:

- nvidia: -1 model(s)

## [0.1.21] — 2026-10-04

Data-only automatic release. Drift since v0.1.20:

- nvidia: +1 model(s)

## [0.1.20] — 2026-10-03

Data-only automatic release. Drift since v0.1.19:

- nvidia: -1 model(s)

## [0.1.19] — 2026-10-02

Data-only automatic release. Drift since v0.1.18:

- xai: +1 model(s)

## [0.1.18] — 2026-10-01

Data-only automatic release. Drift since v0.1.17:

- openai: 4 record(s) changed

## [0.1.17] — 2026-09-30

Data-only automatic release. Drift since v0.1.16:

- cohere: +2 model(s)
- openai: +1 model(s), snapshots +1

## [0.1.16] — 2026-09-29

Data-only automatic release. Drift since v0.1.15:

- anthropic: +1 model(s)

## [0.1.15] — 2026-09-28

Data-only automatic release. Drift since v0.1.14:

- nvidia: -1 model(s)

## [0.1.14] — 2026-09-25

Data-only automatic release. Drift since v0.1.13:

- openai: 2 record(s) changed, snapshots -5

## [0.1.13] — 2026-09-24

Data-only automatic release. Drift since v0.1.12:

- google: +2 model(s)

## [0.1.12] — 2026-09-23

Data-only automatic release. Drift since v0.1.11:

- anthropic: +1 model(s)
- openai: +2 model(s), snapshots +2

## [0.1.11] — 2026-09-22

Data-only automatic release. Drift since v0.1.10:

- google: +1 model(s)
- nvidia: +1 model(s)
- xai: +1 model(s)

## [0.1.10] — 2026-09-21

Data-only automatic release. Drift since v0.1.9:

- nvidia: -1 model(s)

## [0.1.9] — 2026-09-17

Data-only automatic release. Drift since v0.1.8:

- mistral: +3 model(s)

## [0.1.8] — 2026-09-16

Data-only automatic release. Drift since v0.1.7:

- google: +2 model(s)
- nvidia: +1 model(s)

## [0.1.7] — 2026-09-15

Data-only automatic release. Drift since v0.1.6:

- google: 2 record(s) changed

## [0.1.6] — 2026-09-14

Data-only automatic release. Drift since v0.1.5:

- google: +1 model(s)
- nvidia: -1 model(s)

## [0.1.5] — 2026-09-12

Data-only automatic release. Drift since v0.1.4:

- cohere: 1 record(s) changed
- nvidia: +2 model(s)

## [0.1.4] — 2026-09-11

Data-only automatic release. Drift since v0.1.3:

- anthropic: +1 model(s)
- cohere: +2 model(s)
- google: +5 model(s), -1 model(s), 1 record(s) changed
- inception: +1 model(s)
- mistral: -6 model(s)
- nvidia: +1 model(s), -16 model(s)
- openai: +6 model(s), 120 record(s) changed, snapshots +6

### Added
- Automatic data-only releases: a fully-green nightly refresh whose data has
  really drifted since the last tag (models added/removed, records changed)
  now patch-bumps, tags, and publishes on its own. Auto-release pauses
  whenever code or packaging changes are pending a deliberate release.

## [0.1.3] — 2026-08-25

### Added
- Cohere is live: shipped data now covers eight providers (382 models). The
  first real listing brought 31 models with documented tool calling (15),
  structured outputs (15), reasoning (3), context windows, and endpoints —
  `r.models(tool_calling=True, reasoning=True)` now spans five providers,
  84 models.
- Cohere feature vocabulary extended (`logprobs`, `tool_choice`,
  `tool_images`, `vision`); parser 2026.08.25-1.

### Fixed
- A persistent nightly failure no longer opens a duplicate GitHub issue per
  day; one open refresh-failure issue is the single tracker.
## [0.1.2] — 2026-08-24

### Added
- xAI capabilities are now documented, not unknown: the adapter parses each
  model's official docs.x.ai page (`/developers/models/<id>.md`) — function
  calling, structured outputs, reasoning, Batch API, context window,
  modalities, aliases — joined by exact id, with a docs-regression gate.
  `r.models(tool_calling=True, reasoning=True)` now spans anthropic, openai,
  mistral, and xai. Parser 2026.08.24-2.
- xAI test fixtures upgraded to real captures (listing reconstructed from the
  2026-08-24 live data; docs pages verbatim).

### Changed
- README rewritten around the core value proposition, with a per-provider
  documented-capability coverage table explaining exactly which providers a
  capability filter can return.
## [0.1.1] — 2026-08-24

### Added
- Shipped data now covers seven providers: anthropic, openai, xai, mistral,
  google, nvidia, inception (refreshed live 2026-08-24). Cohere pends an
  account with billing enabled; ollama remains local-only.
- Mistral adapter maps the full capability vocabulary observed live
  (parser 2026.08.24-1): `reasoning` -> `capabilities.reasoning`; `audio` ->
  audio input modality; `audio_speech`/`audio_transcription`/
  `audio_transcription_realtime`/`ocr`/`moderation`/`classification` ->
  stable endpoint keys. Keys remain mirrored in `capabilities.extra`.

### Fixed
- Daily refresh commits the successful providers' data even when one
  provider fails, and failure issues are actually created (label existed
  check).
## [0.1.0] — 2026-08-23

Initial release, ported from the `model_registry` prototype.

### Added
- One normalized `ModelRecord` schema with tri-state capabilities, modalities,
  endpoints, built-in tools, pricing, provenance, and warnings.
- Providers: anthropic, openai (docs parser + listing), xai, mistral, google,
  cohere, nvidia, inception, ollama; `modelroster.providers` entry-point group.
- Discovery tier: huggingface, ollama_library, nvidia_nim.
- Consumer API: `load()`, `Registry.models(**filters)`, `ModelRef`, predicates.
- CLI: `update`, `list`, `show`, `diff`, `validate`, `emit`, `discover`,
  `providers`, `capture`.
- Shared HTTP layer with retries, caching, content-hash change detection,
  full `--offline` coverage, and fixture replay.
- Validation gates (page failures, parser regression, catalog shrink,
  header-fact loss, generic shrink) with byte-for-byte preservation on refusal.
- Shipped data for anthropic, openai, nvidia, inception (retrieved 2026-08-23);
  xai, mistral, cohere, google populate via `modelroster update` with keys.
- Runtime alias index: documented aliases, snapshots, and `ft:` bases resolve
  through `Registry.get`/`resolve`/`ModelRef` even when the listing does not
  carry them.
- `py.typed` marker for downstream type-checkers.
- GitHub Actions: offline tests on push, daily live refresh, PyPI publish on tags.
