# Project name

One sentence: what you found, with the headline number and its interval.

## Results

| System | Metric | Score | 95% CI | n |
|---|---|---|---|---|
| Baseline | accuracy | 0.62 | [0.58, 0.66] | 400 |
| This work | accuracy | 0.71 | [0.67, 0.75] | 400 |

Difference: +0.09, 95% CI [0.05, 0.13], paired bootstrap, 10,000 resamples.

## Reproduce

uv sync, then the exact commands, with seeds.

## What didn't work

## Costs

See COSTS.md.

## Notes

After creating a new repo from this template, rename the package:

1. Rename the `src/research_template` folder.
2. Change `name` in `pyproject.toml`.
3. Update the import in `tests/test_runlog.py`.
4. Update the greeting text in the package's `__init__.py`.
5. Run `uv lock`, and commit the updated `uv.lock` with the rest. CI fails without it.
6. Run `uv run pre-commit install`. Git hooks aren't copied into new clones.
