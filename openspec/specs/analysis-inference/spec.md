# analysis-inference Specification

## Purpose
Define effect estimands, bootstrap inference and diagnostics, adjustment
comparison, reproducibility, and analysis result serialization.

## Requirements
### Requirement: Absolute and relative effect definitions
Analysis SHALL report the adjusted absolute effect as treatment mean minus
control mean. It SHALL report the relative effect as that adjusted absolute
effect divided by the positive control mean before covariate adjustment, using
the winsorized control mean when applicable.

#### Scenario: Analyze a positive-control experiment
- **WHEN** the analyzed control mean is positive
- **THEN** the system reports both the adjusted absolute effect and its ratio to the applicable control mean

#### Scenario: Analyze a non-positive control mean
- **WHEN** the applicable observed control mean is zero or negative
- **THEN** the absolute effect remains available, the relative point estimate is `None`, and its status is `undefined_control_mean`

### Requirement: Within-arm bootstrap
The system SHALL form bootstrap samples by sampling treatment and control units
independently with replacement while preserving each observed arm size. Each
unit's outcome and covariates MUST be selected together.

#### Scenario: Bootstrap an adjusted experiment
- **WHEN** confidence intervals are requested for an experiment with covariates
- **THEN** each replicate uses independent fixed-size arm draws and paired outcome/covariate rows

### Requirement: Percentile confidence intervals
Analysis SHALL return two-sided percentile bootstrap intervals at the requested
`alpha`. `alpha` MUST lie strictly between zero and one, and `n_resamples` MUST
be a positive integer with at least one expected draw in each interval tail.

#### Scenario: Enforce interval resolution
- **WHEN** `alpha=0.05` and fewer than 40 resamples are requested
- **THEN** the system raises `ValueError` explaining the minimum resample count

#### Scenario: Report a resolved interval
- **WHEN** valid analysis options supply enough resamples
- **THEN** the result identifies the interval method as `percentile` and the resampling scheme as `within_arm`

### Requirement: Relative interval stability diagnostics
Relative bootstrap estimates with a non-positive control mean SHALL be counted
as invalid. A relative interval SHALL remain available when invalid replicates
are rare and the lower central bound of bootstrapped control means is positive;
otherwise it SHALL be unavailable with status `unstable_control_mean`.

#### Scenario: Preserve an interval with rare invalid replicates
- **WHEN** a few tail replicates have zero control means but the central control-mean interval remains positive
- **THEN** the system reports the invalid count and fraction while retaining a finite relative interval with status `ok`

#### Scenario: Suppress an unstable relative interval
- **WHEN** the central control-mean interval reaches zero or no valid relative replicate exists
- **THEN** relative interval bounds are `None` and status is `unstable_control_mean`

### Requirement: Seeded reproducibility
Analysis SHALL use the supplied seed to make bootstrap estimates and serialized
results reproducible for identical data and options.

#### Scenario: Repeat an analysis with the same seed
- **WHEN** two analyses use identical inputs, adjustments, options, and seed
- **THEN** their complete dictionary representations are equal

### Requirement: Adjustment comparison
`compare_adjustments()` SHALL analyze one normalized experiment with each
requested strategy, reuse the supplied seed for every strategy, preserve
strategy order, and default to unadjusted and CUPED results.

#### Scenario: Compare default strategies
- **WHEN** a caller compares adjustments without overriding the strategy tuple
- **THEN** the result contains an unadjusted analysis followed by a CUPED analysis

### Requirement: Analysis result metadata
`AnalysisResult` SHALL contain arm means, absolute and relative estimates and
intervals, relative diagnostics, adjustment names and coefficients,
winsorization metadata, alpha, resample and arm counts, seed, interval method,
and resampling scheme.

#### Scenario: Serialize an analysis result
- **WHEN** a caller requests `as_dict()`, `summary()`, `to_polars()`, or `to_pandas()`
- **THEN** all result fields are represented, coefficients are nested serializable records, and dataframe conversions contain exactly one row

### Requirement: Comparison result serialization
`AdjustmentComparisonResult` SHALL preserve its ordered analysis results and
provide nested dictionary, list-summary, Polars, and pandas representations
with one row per adjustment strategy.

#### Scenario: Convert a comparison result
- **WHEN** a comparison containing multiple strategies is converted to a summary or dataframe
- **THEN** every strategy appears once in the original order with its complete analysis metadata
