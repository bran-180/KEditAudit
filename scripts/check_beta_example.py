"""Exercise the installed CLI against repository-owned synthetic fixtures."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
CASE = FIXTURES / "audit_cases" / "valid" / "basic.json"
SNAPSHOTS = FIXTURES / "audit_snapshots" / "valid"
OUTPUT_FILES = {"run-manifest.json", "audit-report.json", "audit-report.md"}
EXPECTED = {
    "efficacy.mean_target_log_probability_delta": 2.0,
    "generality.mean_target_log_probability_delta": 0.75,
    "locality.mean_absolute_target_log_probability_delta": 0.1,
    "portability.mean_expected_target_log_probability_delta": 1.0,
    "control.mean_kl_divergence": 0.01195938299778164,
}


def without_run_times(path: Path) -> object:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return [line for line in text.splitlines() if not line.startswith("| Generated at |")]
    artifact = json.loads(text)
    if path.name == "audit-report.json":
        del artifact["generated_at"]
        del artifact["manifest"]["timestamps"]
    else:
        del artifact["timestamps"]
    return artifact


def check_example(work: Path) -> None:
    """Fail if either installed CLI run is incomplete or the reports disagree."""
    executable = shutil.which("kedit-audit")
    if executable is None:
        raise RuntimeError("Install kedit-audit; its console script is not on PATH")

    def run(*args: str) -> dict:
        completed = subprocess.run(
            [executable, *args],
            cwd=work,
            env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        if completed.stderr:
            raise RuntimeError(completed.stderr)
        return json.loads(completed.stdout)

    if run("validate-case", str(CASE)).get("status") != "valid":
        raise RuntimeError("Synthetic case did not validate")
    outputs = [work / "first", work / "second"]
    for output in outputs:
        response = run(
            "audit",
            "--baseline", str(SNAPSHOTS / "baseline.json"),
            "--edited", str(SNAPSHOTS / "edited.json"),
            "--case", str(CASE),
            "--out", str(output),
        )
        if response.get("status") != "completed":
            raise RuntimeError("Synthetic audit did not complete")
        if {path.name for path in output.iterdir()} != OUTPUT_FILES:
            raise RuntimeError("Synthetic audit emitted an unexpected artifact set")

    for name in sorted(OUTPUT_FILES):
        if without_run_times(outputs[0] / name) != without_run_times(outputs[1] / name):
            raise RuntimeError(f"Repeated runs differ: {name}")
    comparison = run("compare", *(str(output / "audit-report.json") for output in outputs))
    metrics = comparison["metrics"]
    if len(metrics) != len(EXPECTED) or {item["metric_id"] for item in metrics} != EXPECTED.keys():
        raise RuntimeError("Synthetic comparison emitted an unexpected metric set")
    for item in metrics:
        metric_id = item["metric_id"]
        if (
            item["comparable"] is not True
            or item["aggregate_delta_b_minus_a"] != 0
            or item["report_a"]["coverage"] != 1
            or not math.isclose(
                item["report_a"]["aggregate"], EXPECTED[metric_id], rel_tol=1e-10, abs_tol=1e-12
            )
        ):
            raise RuntimeError(f"Synthetic metric regressed: {metric_id}")


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="kedit-audit-beta-") as temporary:
        check_example(Path(temporary))
    print("Synthetic CLI replay passed (stable artifacts and five metric baselines).")
