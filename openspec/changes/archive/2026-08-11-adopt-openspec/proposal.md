## Why

Kinkajou's behavioral contracts currently live across implementation code,
tests, and narrative documentation. Adopting OpenSpec makes those contracts
reviewable before implementation and preserves the reasoning for statistical
and API changes alongside the code.

## What Changes

- Add the OpenSpec project structure and generated Codex core workflow skills.
- Establish a full baseline of current supported behavior and the private
  statistical behavior already protected by tests.
- Make OpenSpec proposals the implementation contract for features, behavior
  changes, and substantial refactors while keeping trivial fixes and
  documentation-only changes lightweight.
- Update contributor guidance, issue and pull-request templates, and local
  development commands for the proposal-to-archive workflow.
- Add characterization tests only where a baselined contract is not already
  protected.
- Preserve the public Python API, serialized result schemas, statistical
  algorithms, and supported inputs without breaking changes.

Non-goals are changing runtime behavior, converting future ideas from ignored
local notes into current requirements, introducing a custom OpenSpec schema,
or enforcing OpenSpec validation in GitHub Actions.

## Capabilities

### New Capabilities

- `experiment-data`: Unit-level eager and lazy data ingestion, normalization,
  validation, collection, SQL compilation, and materialization.
- `adjustment-pipelines`: Winsorization, CUPED, adjustment composition, and the
  tested private ANCOVA2 comparison behavior.
- `analysis-inference`: Effect estimation, bootstrap inference, comparison,
  diagnostics, reproducibility, and analysis result serialization.
- `power-planning`: Simulation-based power planning, baseline handling,
  adjusted-estimand calibration, detection, and result serialization.
- `package-surface`: Supported package exports and the boundary between public
  and private APIs.

### Modified Capabilities

None. This repository has no existing OpenSpec capabilities.

## Impact

The change adds versioned specification and Codex workflow files and updates
the contributor-facing workflow. It may add focused tests and documentation,
but does not change runtime modules, external APIs, Python dependencies, CI, or
release semantics. Contributors need a separately installed OpenSpec CLI to
run the new local validation commands.
