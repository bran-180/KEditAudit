# Contributing

Use Python 3.11 or later. Start with a small change and one measurable
acceptance criterion. Before opening a pull request:

```
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m mypy src
python scripts/check_beta_example.py
```

The default suite must run offline after dependency installation; external
model tests are explicitly marked. Add a test for each behavior change and
document any new public contract, metric, supported version, or limitation.
For reproducibility reports, include the commit, Python and OS, commands,
expected versus observed results, and redacted error text. Synthetic fixtures
are preferred; do not post private prompts, credentials, datasets, or weights.

Triage: reproduce on the reported commit, record the minimal fixture, link the
fix and regression test, and close only when the recorded steps pass. Ask the
reporter to confirm if the original environment matters.

See the [Code of Conduct](CODE_OF_CONDUCT.md) and [release-candidate guide](docs/BETA.md).
