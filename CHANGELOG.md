# Changelog

## 0.2.0 (unreleased)

- [Choose a grouped splitter](docs/choosing.md) using a pipeline example,
  a [seven-dataset comparison](examples/coverage/README.md) and an independent
  infeasibility check on smartphone activity data.
- Reproduce a [HARTH case study](examples/harth/README.md) comparing wearer
  coverage in GroupKFold, StratifiedGroupKFold and FoldPlanner.
- Saved evaluation verification requires stable IDs for `valid`. Use
  `policy_valid` for positional checks. Replay rejects inconsistent repair
  records and reports limited identity explicitly.
- Audit an existing splitter once with `audit` and reuse the checked indices.
  Inspect contributing groups and concentration for each class.
- Save and verify assignments using stable row IDs. Replay retains the original
  policy and the history of any selected repair. See the [migration guide](docs/migration_v0.1_to_v0.2.md)
  for limitations of earlier files.
- Use NumPy alone for audits, replay, prechecks and constructive candidates.
  Install the `solver` extra for exact search and optimization.
- Generate audited candidates by default. Use `strategy="exact"` for direct
  CP-SAT feasibility search.
- Specify permitted changes, compare candidate costs and explicitly select
  an alternative. The original request keeps its own status.

## 0.1.0

Initial grouped classification planner with CP-SAT, linked groups, prechecks,
conflict diagnosis, repair menus, independent auditing, scikit-learn integration
and a CSV/JSON command line interface.
