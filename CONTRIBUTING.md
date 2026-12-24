# Contributing to FoldPlanner

## Set up a development environment

Use Python 3.10 or newer. Create a virtual environment with
`python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in
PowerShell or `source .venv/bin/activate` in a POSIX shell. From the project
root, run

```sh
python -m pip install -e ".[dev]"
python -m pytest --cov=foldplanner --cov-branch
ruff check src tests examples
ruff format --check src tests examples
python -m mypy src
python -m build
```

The test suite runs the examples in temporary directories. For a quick check
of the core installation, install the wheel in a fresh environment with no
extras and run `python examples/core_audit.py`.

## Report a problem

Include the Python and dependency versions, a small synthetic dataset, the
split indices or seed, the requirements and the expected and observed statuses.
Remove personal identifiers, private datasets, saved evaluations and reports.
A minimal failing test is especially useful.

## Change a rule or solver

Read the [architecture](docs/architecture.md) and [mathematical formulation](docs/mathematical_formulation.md).
Document the rule, its units and which changes users may explicitly allow.
Update both the solver model and the independent audit on original rows.
Test feasible and impossible cases, including an exhaustive small example where
practical. Keep timeout results distinct from proofs of infeasibility.

For changes to saved evaluations, test malformed inputs, reordered rows and
preservation of the original policy after a repair. Update the relevant guides,
examples and [changelog](CHANGELOG.md).
