# Reproduce the 0.1.0b1 release candidate

Use a clean virtual environment, clone this repository, and check out the
exact revision under review. From its root, run:

```
python -m venv .venv
```

Activate with `. .venv/bin/activate` (Linux/macOS) or
`.\.venv\Scripts\Activate.ps1` (PowerShell). Then:

```
python -m pip install .
kedit-audit --help
python scripts/check_beta_example.py
```

The check uses an installed console script outside the checkout and runs the
supplied synthetic audit twice. It validates the case, compares the three outputs
while allowing only execution timestamps to differ, exercises report comparison,
and checks five metric values and complete coverage against fixed expectations.
The example is synthetic supplied evidence. It does not run a checkpoint,
download a model, execute an editor, or establish actual model behavior.
Installing dependencies may require network access; the replay itself does not.

To retain the artifacts, run the [README example](../README.md#development-status)
instead of the temporary-directory check. For an independent reproduction,
use the Reproduction report issue template and record the commit, Python/OS,
and observed output even if it matches.

## Release gates still open

- Review the candidate and observe the GitHub CI results.
- Connect a pinned local model to the complete snapshot-to-report path and
  validate with an actual external editor output before claiming such support.
- Collect an independent reproduction and resolve a genuine issue through the
  maintainer workflow before declaring Milestone 6 closed.
- Publish a release only with evidence matching its stated scope; this source
  version does not imply a published tag or package.
