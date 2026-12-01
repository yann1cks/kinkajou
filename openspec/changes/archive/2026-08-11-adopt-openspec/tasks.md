## 1. OpenSpec Setup and Baseline

- [x] 1.1 Install OpenSpec 1.6.0 and initialize the repository with Codex core workflow skills
- [x] 1.2 Configure project context, artifact rules, and apply/archive guidance
- [x] 1.3 Write and strictly validate delta specs for all five baseline capabilities

## 2. Contributor Workflow

- [x] 2.1 Document the hybrid OpenSpec policy and archive-inside-PR workflow in `CONTRIBUTING.md`
- [x] 2.2 Update the feature-request and pull-request templates with OpenSpec intake and review fields
- [x] 2.3 Add concise OpenSpec development guidance to `README.md`
- [x] 2.4 Add local `just spec-check` and `just spec-list` commands
- [x] 2.5 Record the workflow addition in `CHANGELOG.md`

## 3. Contract Coverage

- [x] 3.1 Map baseline scenarios to existing tests and add focused characterization coverage for unsupported gaps
- [x] 3.2 Confirm runtime modules, Python dependencies, and GitHub Actions remain unchanged

## 4. Verification and Archive

- [x] 4.1 Run the `just qa` recipe commands directly (`just` is unavailable in this environment)
- [x] 4.2 Run the `just docs-build` recipe command directly (`just` is unavailable in this environment)
- [x] 4.3 Run the `just spec-check` recipe command directly (`just` is unavailable in this environment)
- [x] 4.4 Sync canonical specs and archive `adopt-openspec` inside the migration change
