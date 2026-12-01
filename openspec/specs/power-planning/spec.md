# power-planning Specification

## Purpose
Define simulation-based power planning, baseline and effect calibration
semantics, detection rules, preconditions, and result serialization.

## Requirements
### Requirement: Power-planning inputs
Power planning SHALL accept positive integer per-arm sample sizes, a finite
absolute or relative target effect, positive simulation and sufficiently
resolved bootstrap counts, a valid alpha, optional adjustments, and an optional
seed. A relative target effect MUST be at least `-1`.

#### Scenario: Reject invalid planning options
- **WHEN** a sample-size list is empty or invalid, a count is non-positive, an effect or mode is invalid, or bootstrap resolution is insufficient
- **THEN** the system raises `ValueError`

### Requirement: Centered baseline semantics
With `baseline="centered"`, the system SHALL remove the observed arm difference
before injecting the target, so the requested target is the total simulated
effect. Covariates SHALL also be centered when a covariate adjustment is used.

#### Scenario: Plan a total effect from a centered pilot
- **WHEN** power is planned with a centered baseline
- **THEN** the result labels the effect interpretation `total` and the analyzed baseline has no observed treatment contrast before injection

### Requirement: Centering methods
Additive centering SHALL shift both arms to their pooled mean. Multiplicative
centering SHALL scale both arms to that mean, preserving zeros and
nonnegativity, and MUST reject treatment or control means that are not positive.

#### Scenario: Multiplicatively center positive outcomes
- **WHEN** both arm means are positive and multiplicative centering is requested
- **THEN** both centered arm means equal the pooled mean while exact zero outcomes remain zero

#### Scenario: Reject invalid multiplicative centering
- **WHEN** either observed arm mean is non-positive
- **THEN** multiplicative centering raises `ValueError`

### Requirement: Observed baseline semantics
With `baseline="observed"`, the system SHALL retain the source arm difference
and interpret the target as incremental. Absolute targets SHALL add to the
observed absolute effect, while relative targets SHALL compound with the
observed relative effect.

#### Scenario: Plan an incremental relative effect
- **WHEN** a relative target is planned from the observed baseline
- **THEN** the simulated total relative effect compounds the observed effect with the requested increment and the result labels it `incremental`

### Requirement: Adjusted-estimand calibration
The system SHALL calibrate the raw treatment-outcome injection so the selected
adjustment pipeline produces the requested effect on the final analyzed
estimand. An unreachable or non-finite target MUST raise `ValueError`.

#### Scenario: Calibrate through winsorization
- **WHEN** winsorization attenuates a requested treatment injection
- **THEN** the system solves for a different raw injection whose winsorized analyzed effect equals the requested target

### Requirement: Simulation and detection
For each candidate sample size, power planning SHALL repeatedly sample both
baseline arms with replacement, inject the calibrated treatment effect, run the
same analysis machinery, and count rejection when the selected two-sided
confidence interval lies entirely above or below zero.

#### Scenario: Detect a negative effect
- **WHEN** a simulated confidence interval is entirely below zero
- **THEN** the simulation counts as a detection

### Requirement: Relative planning preconditions
Relative power planning MUST require positive treatment and control baseline
means after baseline preparation.

#### Scenario: Plan relative power with a non-positive baseline
- **WHEN** either prepared arm has a non-positive mean
- **THEN** the system raises `ValueError` rather than simulating an undefined relative effect

### Requirement: Power result metadata
`PowerResult` SHALL contain one row per requested sample size with estimated
power, its binomial Monte Carlo standard error, simulation and bootstrap counts,
target and calibrated effects, interpretation, baseline and centering,
adjustments, interval metadata, alpha, and seed.

#### Scenario: Serialize reproducible power estimates
- **WHEN** identical planning calls use the same seed
- **THEN** `as_dicts()`, Polars, and pandas representations are reproducible and preserve one ordered row per sample size
