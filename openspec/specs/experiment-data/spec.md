# experiment-data Specification

## Purpose
Define the unit-level input contract and the eager and lazy data lifecycle used
to normalize, validate, inspect, collect, and materialize experiments.

## Requirements
### Requirement: Unit-level experiment contract
The system SHALL accept one row per independently randomized unit, retain only
the requested control and treatment labels, and require at least one unit in
each arm.

#### Scenario: Normalize a valid two-arm experiment
- **WHEN** a caller identifies unit, treatment, outcome, control, and treatment values in valid unit-level data
- **THEN** the system retains the two requested arms and marks treatment membership in a normalized unit table

#### Scenario: Reject an invalid randomization table
- **WHEN** unit identifiers are missing or duplicated, an outcome is missing or non-finite, no rows match, or either requested arm is empty
- **THEN** the system raises `ValueError` instead of constructing analyzable data

### Requirement: Canonical normalized data
The system SHALL expose collected unit data as a Polars DataFrame whose columns
are ordered as `unit_id`, `variant`, `is_treatment`, `post_value`, followed by
configured covariates in their declared order. Outcomes and covariates MUST be
floating-point values and treatment membership MUST be boolean.

#### Scenario: Preserve valid zeros and covariate order
- **WHEN** valid input contains zero outcomes and multiple named covariates
- **THEN** collection preserves the zero values and returns the canonical columns with covariates in the requested order

### Requirement: Covariate configuration
Configured covariates MUST be a sequence of unique, non-empty column names that
exist in the input and do not overlap an input role or a reserved normalized
column. Every covariate value MUST be present and finite.

#### Scenario: Reject an ambiguous covariate definition
- **WHEN** covariates are passed as a string, contain duplicates, are missing, overlap unit/treatment/outcome roles, use reserved names, or contain missing or infinite values
- **THEN** the system raises `TypeError` or `ValueError` describing the invalid configuration

### Requirement: Eager dataframe interoperability
The system SHALL accept Polars DataFrames, Polars LazyFrames, eager
Narwhals-compatible dataframes, and Arrow-compatible tables. It SHALL normalize
eager inputs to Polars immediately and collect a Polars LazyFrame immediately.

#### Scenario: Ingest supported eager dataframe types
- **WHEN** equivalent valid data is supplied as Polars, pandas, or PyArrow input
- **THEN** each input produces equivalent normalized unit data

#### Scenario: Reject an unsupported eager object
- **WHEN** an input cannot be converted through the supported dataframe or Arrow paths
- **THEN** the system raises `TypeError`

### Requirement: Lazy Ibis lifecycle
The system SHALL preserve an Ibis table expression as a normalized lazy query
until collection or local analysis is requested. Filtering, aggregation, joins,
and selected covariates in the supplied expression MUST remain in the compiled
query.

#### Scenario: Inspect an Ibis-backed experiment without collection
- **WHEN** an experiment is created from a valid Ibis expression and the caller requests `query()` or `sql()`
- **THEN** the system returns the normalized expression or compiled backend SQL without collecting unit data

#### Scenario: Collect once for a multi-strategy analysis
- **WHEN** an Ibis-backed experiment compares multiple adjustment strategies in one call
- **THEN** the normalized query is collected and validated once before all strategies are evaluated

### Requirement: Source-specific access
Local experiments SHALL return normalized data from `collect()` and
`unit_data()`, and SHALL reject `query()`, `sql()`, and `materialize()` because
they have no backend relation.

#### Scenario: Request a query from local data
- **WHEN** a caller invokes `query()` on an experiment created from local unit data
- **THEN** the system raises `ValueError`

### Requirement: Ibis collection and materialization
An Ibis-backed experiment SHALL collect backend results into Polars and apply
the same unit-level validation as eager data. It SHALL allow its normalized
relation to be materialized through the connected backend, honoring the
`overwrite` flag and translating backend discovery or creation failures into
`RuntimeError`.

#### Scenario: Materialize and overwrite a normalized relation
- **WHEN** a caller materializes an Ibis-backed experiment to a new table and later repeats the operation with `overwrite=True`
- **THEN** the backend creates and then replaces the table using the normalized lazy relation

#### Scenario: Backend operation fails
- **WHEN** SQL compilation, collection, backend discovery, or table creation fails
- **THEN** the system raises a contextual `RuntimeError`
