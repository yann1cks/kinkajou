# Contributing

Contributions are welcome, and they are greatly appreciated! Every little bit helps, and credit will always be given.

You can contribute in many ways:

## Types of Contributions

### Report Bugs

Report bugs at https://github.com/yann1cks/kinkajou/issues.

If you are reporting a bug, please include:

- Your operating system name and version.
- Any details about your local setup that might be helpful in troubleshooting.
- Detailed steps to reproduce the bug.

### Fix Bugs

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help wanted" is open to whoever wants to implement it.

### Implement Features

Look through the GitHub issues for features. Anything tagged with "enhancement" and "help wanted" is open to whoever wants to implement it.

Features, user-visible behavior changes, and substantial refactors also need an
OpenSpec change before implementation begins. The issue captures the problem;
the OpenSpec proposal and delta specs are the reviewed implementation contract.

### Write Documentation

kinkajou could always use more documentation, whether as part of the official docs, in docstrings, or even on the web in blog posts, articles, and such.

To preview the docs locally:

```sh
just docs-serve
```

This starts a local server at http://localhost:8000 with live reload. Edit files in `docs/` or add docstrings to your code (the API reference page is auto-generated).

### Submit Feedback

The best way to send feedback is to file an issue at https://github.com/yann1cks/kinkajou/issues.

If you are proposing a feature:

- Explain in detail how it would work.
- Keep the scope as narrow as possible, to make it easier to implement.
- Remember that this is a volunteer-driven project, and that contributions are welcome :)

## Specification Workflow

This repository uses [OpenSpec](https://github.com/Fission-AI/OpenSpec) for
features, behavior changes, and substantial refactors. Trivial fixes and
documentation-only changes may go directly to a pull request; mark the OpenSpec
field in the pull request template as `N/A` and explain why.

Install the CLI separately from the Python environment:

```sh
npm install -g @fission-ai/openspec@1.6.0
openspec --version
```

For Codex, the core workflow is:

1. Use `$openspec-explore` when the problem or approach needs investigation.
2. Use `$openspec-propose` to create the proposal, delta specs, design, and
   implementation tasks under `openspec/changes/<change-name>/`.
3. Review those artifacts before changing code.
4. Use `$openspec-apply-change` to implement the approved tasks, keeping the
   artifacts current as the implementation evolves.
5. Use `$openspec-sync-specs` and `$openspec-archive-change` before the pull
   request is merged. The pull request must contain the final canonical specs
   and `openspec/changes/archive/YYYY-MM-DD-<change-name>/`.

Validate all active changes and canonical specs locally:

```sh
just spec-check
```

GitHub issues remain the source of problem intake, and `CHANGELOG.md` remains
the source of truth for release notes. OpenSpec sits between them: it records
the behavior agreed for one implementation. Future ideas are not current specs
until an approved change adds them.

When intentionally upgrading OpenSpec, upgrade the global CLI, run
`openspec update`, review the generated `.codex/skills/openspec-*` diff, and
commit that diff with the version update.

## Get Started!

Ready to contribute? Here's how to set up `kinkajou` for local development.

1. Fork the `kinkajou` repo on GitHub.
2. Clone your fork locally:

   ```sh
   git clone git@github.com:your_name_here/kinkajou.git
   ```

3. Install your local copy with uv:

   ```sh
   cd kinkajou/
   uv sync
   ```

4. Create a branch for local development:

   ```sh
   git checkout -b name-of-your-bugfix-or-feature
   ```

   Now you can make your changes locally.

5. For a feature, behavior change, or substantial refactor, create and review
   its OpenSpec change before implementation as described above.

6. When you're done making changes, check that your changes pass linting and the tests:

   ```sh
   just qa
   ```

   Or run the tests alone:

   ```sh
   just test
   ```

7. Commit your changes and push your branch to GitHub:

   ```sh
   git add .
   git commit -m "Your detailed description of your changes."
   git push origin name-of-your-bugfix-or-feature
   ```

8. Submit a pull request through the GitHub website.

## Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. Governed changes should include their OpenSpec proposal, final canonical
   specs, and archived change. Exempt changes should state `N/A` in the pull
   request template.
3. If the pull request adds functionality, the docs should be updated. Put your new functionality into a function with a docstring, and add the feature to the list in README.md.
4. Add user-visible changes to the appropriate category under
   [`Unreleased`](CHANGELOG.md#unreleased) in the changelog.
5. Public Python modules, classes, functions, and methods should use
   Google-style docstrings. Ruff checks the convention and formats Python
   examples inside docstrings.
6. The pull request should work for Python 3.12, 3.13, and 3.14. Tests run in GitHub Actions on every pull request to the main branch, make sure that the tests pass for all supported Python versions.

## Tips

To run a subset of tests:

```sh
uv run pytest tests/
```

## Releasing a New Version

[`CHANGELOG.md`](CHANGELOG.md) is the source of truth for notable changes.
Keep its `Unreleased` section current during development.

1. **Finalize the changelog.** Move the `Unreleased` entries into a versioned
   section using an ISO date, for example `## [0.1.0] - 2026-07-25`, and add a
   fresh `Unreleased` section at the top. Add comparison links at the bottom of
   the file.

2. **Bump the version:**

   ```bash
   uv version <version>  # or: uv version --bump minor
   ```

3. **Commit and push the release changes to `main`:**

   ```bash
   git add CHANGELOG.md pyproject.toml uv.lock
   git commit -m "Release <version>"
   git push origin main
   ```

4. **Create the release:**

   ```bash
   just release
   ```

   This creates the `v*` tag and a GitHub Release using the version in
   `pyproject.toml`. Use the matching changelog section as the release
   description. Publishing the release triggers
   `.github/workflows/publish.yml`, which builds the package, generates
   provenance attestations, and publishes to PyPI through trusted publishing.

## Code of Conduct

Please note that this project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project you agree to abide by its terms.
