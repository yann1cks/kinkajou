# adjustment-pipelines Specification

## Purpose
Define the supported adjustment pipeline, winsorization and CUPED behavior, and
the numerical contracts intentionally shared with the private ANCOVA2 path.

## Requirements
### Requirement: Adjustment input and composition
An analysis SHALL accept no adjustment, the string `cuped`, one adjustment
object, or an ordered sequence of adjustment objects and `cuped`. A pipeline
MUST contain at most one winsorization and at most one covariate adjustment,
and any covariate adjustment MUST be last.

#### Scenario: Normalize supported convenience forms
- **WHEN** a caller supplies `None`, `cuped`, a `Winsorization`, a `Cuped`, or a valid ordered sequence
- **THEN** the system normalizes it to a stable ordered adjustment pipeline and reports stable adjustment names

#### Scenario: Reject an invalid pipeline
- **WHEN** a pipeline contains unknown strings, unsupported values, duplicate adjustment categories, or a covariate adjustment before another adjustment
- **THEN** the system raises `TypeError` or `ValueError`

### Requirement: Winsorization configuration
`Winsorization` SHALL support a symmetric fraction or explicit lower and upper
fractions. Fractions MUST each be in `[0, 1)` and their sum MUST be less than
one; symmetric and explicit forms MUST NOT be combined.

#### Scenario: Use symmetric winsorization shorthand
- **WHEN** a caller constructs `Winsorization(0.01)`
- **THEN** the configuration is equivalent to lower and upper fractions of `0.01`

#### Scenario: Reject invalid tail fractions
- **WHEN** fractions are outside the allowed range, sum to at least one, or combine symmetric and explicit forms
- **THEN** construction raises `ValueError`

### Requirement: Pooled fixed-cutoff winsorization
Winsorization SHALL fit common quantile cutoffs from pooled observed treatment
and control outcomes and apply those same numeric cutoffs to both arms.
Bootstrap inference MUST keep the fitted cutoffs fixed, and results MUST report
the configured fractions and fitted values.

#### Scenario: Analyze with an upper-tail cutoff
- **WHEN** a winsorized analysis caps the upper tail
- **THEN** one pooled upper quantile is fitted once, applied to both arms, and included in the result metadata

### Requirement: Winsorized estimand
Winsorization SHALL change the analyzed outcome definition. Reported arm means,
absolute and relative effects, and downstream covariate adjustment MUST use the
winsorized outcomes when winsorization precedes the covariate adjustment.

#### Scenario: Combine winsorization and CUPED
- **WHEN** a pipeline applies winsorization followed by CUPED
- **THEN** CUPED receives winsorized outcomes and the relative-effect denominator is the winsorized control mean before covariate adjustment

### Requirement: CUPED covariate selection
`Cuped()` SHALL select the sole configured covariate automatically. If multiple
covariates are available, the caller MUST select a non-empty, unique subset by
name; every selected name MUST exist.

#### Scenario: Use the sole configured covariate
- **WHEN** exactly one covariate is registered and the caller requests `Cuped()`
- **THEN** the system applies CUPED with that covariate

#### Scenario: Require explicit multivariate selection
- **WHEN** multiple covariates are registered but no subset is provided, or a requested name is unknown
- **THEN** the system raises `ValueError`

### Requirement: Variance-optimal CUPED adjustment
CUPED SHALL use the common coefficient vector that minimizes the variance of
the treatment-minus-control mean difference using within-arm sample covariance
terms weighted by inverse arm size. The adjusted effect MUST subtract the
coefficient-weighted realized covariate imbalance.

#### Scenario: Match the weighted covariance solution
- **WHEN** finite treatment and control outcomes and covariates are adjusted
- **THEN** coefficients and the adjusted difference match the weighted within-arm covariance equations

### Requirement: CUPED numerical stability
CUPED SHALL preserve adjusted estimates under changes of covariate measurement
scale, use a finite minimum-norm solution for collinear directions, and assign
zero to constant directions that provide no information.

#### Scenario: Rescale or rank-reduce covariates
- **WHEN** covariates are rescaled across extreme finite magnitudes or contain constant and collinear columns
- **THEN** adjusted outcomes remain equivalent, reported coefficients transform consistently, and all results remain finite

### Requirement: Resampled covariate fitting
The system SHALL refit CUPED coefficients independently in every bootstrap or
power-analysis resample while keeping a fitted winsorization cutoff fixed.

#### Scenario: Bootstrap a CUPED analysis
- **WHEN** an analysis uses CUPED with `n` bootstrap resamples
- **THEN** CUPED is fitted once for the observed estimate and once within each of the `n` resamples

### Requirement: Private interacted regression adjustment
The private `_RegressionAdjustment` path SHALL remain non-public while
implementing a fully treatment-interacted ANCOVA2 adjustment with pooled-mean
covariate centering and separate control and treatment slopes. Its adjusted
contrast MUST agree with the equivalent full OLS treatment coefficient and
Frisch-Waugh-Lovell residualization.

#### Scenario: Compare private ANCOVA2 with its OLS formulations
- **WHEN** the private regression adjustment analyzes finite multivariate data
- **THEN** its adjusted effect and arm slopes match full interacted OLS and FWL calculations

#### Scenario: Reuse analysis and power machinery
- **WHEN** the private adjustment is used by comparison, bootstrap, or power-planning internals
- **THEN** it uses the same transformations, resampling, effect definitions, and result structures as public adjustments while refitting both arm slopes in every resample
