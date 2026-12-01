# package-surface Specification

## Purpose
Define the supported top-level API, typing and compatibility markers, public
record behavior, and the boundary around private statistical machinery.

## Requirements
### Requirement: Top-level public exports
The `kinkajou` package SHALL publicly export `Experiment`, `Cuped`,
`Winsorization`, `AdjustmentCoefficient`, `AnalysisResult`,
`AdjustmentComparisonResult`, and `PowerResult` through its declared package
surface.

#### Scenario: Import the supported API
- **WHEN** a caller imports each declared symbol from `kinkajou`
- **THEN** each name resolves to its supported implementation type

### Requirement: Private statistical boundary
Private helpers and `_RegressionAdjustment` MUST NOT be exported from the
top-level package. Baselining their tested numerical behavior SHALL NOT promote
them to supported public API.

#### Scenario: Inspect the top-level package
- **WHEN** a caller checks `kinkajou` for `_RegressionAdjustment` or legacy removed symbols such as `MetricSpec`
- **THEN** those names are absent

### Requirement: Typed package compatibility
The distribution SHALL declare Python 3.12 or newer, include its `py.typed`
marker, and maintain type-visible public signatures for the exported API.

#### Scenario: Build the distribution
- **WHEN** the package wheel is built from the repository metadata
- **THEN** its Python requirement is at least 3.12 and the installed package includes `py.typed`

### Requirement: Immutable result and configuration values
Public adjustment configuration and result record types SHALL behave as frozen
dataclasses so analysis outputs and adjustment definitions cannot be mutated in
place after construction.

#### Scenario: Attempt to mutate a public record
- **WHEN** a caller assigns to a field of a constructed public adjustment or result dataclass
- **THEN** dataclass immutability prevents the assignment

### Requirement: No runtime OpenSpec dependency
OpenSpec SHALL remain development workflow tooling and MUST NOT become a Python
runtime dependency or alter the import behavior of `kinkajou`.

#### Scenario: Install the runtime package without OpenSpec
- **WHEN** a user installs Kinkajou from its Python distribution
- **THEN** imports and runtime analysis work without Node.js or the OpenSpec CLI
