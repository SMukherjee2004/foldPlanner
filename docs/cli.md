# Local CSV interface

From the project root, run these commands in a clean output directory.

```sh
foldplanner solve examples/example.csv --config examples/evaluation.json --output-dir trial
foldplanner audit examples/example.csv --splits trial/solve.json
foldplanner recommend examples/example.csv --config examples/repair.json --select 0 --output trial/accepted.json
foldplanner audit examples/example.csv --splits trial/accepted.json
```

CSV fields are strings. Multilabel targets are a list of binary columns. Use `--target`, `--group`, `--folds`, `--min-groups-per-class`, `--seed`, `--workers`, `--time-limit`, `--optimize`, `--sample-id`, `--dataset-version`, `--identity-columns` and `--require-full` as needed. Identity column arguments accept a list of column names. IDs should be unique persistent observation keys. CSV interval columns are recording, start and end. Supply linkage pairs and dataset versions again when verifying. Preserve the same column names.

Config keys use underscores, including `sample_id`, `identity_columns`, `interval_columns`, `links`, `group_links`, `rules`, `analysis`, `weights`, `private` and `deterministic`. The optional config schema remains `foldplanner/1`. Explicit flags take precedence. The CLI accepts external JSON train/test pairs and saved bundles. Successful solve JSON **files** are replay artifacts. Standard output with `--format json` is a diagnostic report. CSV export stores positional fold numbers only. Use the JSON file for verification. Avoid overwrites. Use `--overwrite` only to deliberately replace an output. The audit input cannot be its own output.

A supplied config is an extra policy check. Review original_passes, differences and alternative in the JSON report. A recommendation requires an explicit menu. Only `--select` with a zero-based candidate index exports an alternative. Inspect suggestions first. Deterministic search uses one worker. Use `--no-deterministic` for multiple workers.

Exit codes are 0 for success including a returned recommendation, 1 for proven infeasibility without a returned repair, 2 for input or integrity errors, 3 for unresolved, 4 for internal failures and 5 for failed or legacy-limited audits. A recommendation leaves the original request infeasible.

For saved evaluations, exit 0 can include a passing positional check marked
`PARTIAL`. Use `--require-full` to require stable sample IDs. In an audit JSON
report, top-level `valid` requires full identity and all requested policies.
`metrics.selected_policy_valid` records the underlying rule and structural
checks. For legacy files only the structure can be checked.
