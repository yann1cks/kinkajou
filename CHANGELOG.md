# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Add OpenSpec project workflows and a full baseline of current behavioral
  contracts for spec-driven development.
- Add this project changelog as the source of truth for notable release changes.
- Add support for multiple named pre-treatment covariates and multivariate
  variance-optimal CUPED adjustment.
- Add structured adjustment coefficients to analysis results.
- Add a private fully interacted ANCOVA2 path for CUPED sensitivity comparisons.

### Changed

- Use Contributor Covenant 2.1 for the project Code of Conduct.
- Enforce Google-style Python docstrings and format Python examples in docstrings
  with Ruff.
- Replace `covariate_col` with the plural `covariates` input and require an
  explicit CUPED subset when multiple covariates are available.
- Generalize the unit-level data, bootstrap, comparison, and power pipelines to
  covariate matrices.

### Removed

- Remove the console entry point and its CLI-only dependencies.
- Remove permutation inference and its public API options and result fields.
- Remove the scalar `cuped_theta` result field in favor of
  `adjustment_coefficients`.

[Unreleased]: https://github.com/yann1cks/kinkajou/commits/main
