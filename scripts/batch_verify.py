from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VERIFY_SCRIPT = ROOT / "scripts" / "verify_trajectories.py"

MISMATCH_RE = re.compile(r"MISMATCH\s+run=(\d+)\s+step=(\d+)")
STEP_FAIL_RE = re.compile(r"sim\.step failed\s+run=(\d+)\s+step=(\d+)")
ARTIFACT_RE = re.compile(r"wrote mismatch report:\s*(.+)")


@dataclass
class RunResult:
    run: int
    passed: bool
    step: int | None
    artifact_path: str | None
    returncode: int
    error: str | None = None


def _make_env(sim_factory: str, auto_resolve_neow: str) -> dict[str, str]:
    env = dict(os.environ)
    env["STS_SIM_FACTORY"] = sim_factory
    env["STS_AUTO_RESOLVE_NEOW"] = auto_resolve_neow

    # Always keep batch output clean from ad-hoc trace flags.
    for key in (
        "STS_TRACE_REDSLAVER",
        "STS_TRACE_AI",
        "STS_TRACE_ROLLMOVE",
        "STS_TRACE_SLIME_MOVES",
    ):
        env.pop(key, None)
    return env


def _extract_failure_details(output: str) -> tuple[int | None, str | None]:
    step: int | None = None
    artifact_path: str | None = None

    mismatch_matches = list(MISMATCH_RE.finditer(output))
    if mismatch_matches:
        step = int(mismatch_matches[-1].group(2))
    else:
        step_fail_matches = list(STEP_FAIL_RE.finditer(output))
        if step_fail_matches:
            step = int(step_fail_matches[-1].group(2))

    artifact_matches = list(ARTIFACT_RE.finditer(output))
    if artifact_matches:
        artifact_path = artifact_matches[-1].group(1).strip()

    return step, artifact_path


def _run_one(run_id: int, traj_path: Path, env: dict[str, str]) -> RunResult:
    cmd = [
        sys.executable,
        str(VERIFY_SCRIPT),
        str(traj_path),
        "--strict",
        "--run",
        str(run_id),
        "--write-mismatch-artifact",
    ]

    try:
        completed = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive path
        return RunResult(
            run=run_id,
            passed=False,
            step=None,
            artifact_path=None,
            returncode=999,
            error=f"Subprocess launch failed: {exc}",
        )

    output = "\n".join(
        part for part in (completed.stdout.strip(), completed.stderr.strip()) if part
    )
    step, artifact_path = _extract_failure_details(output)
    passed = completed.returncode == 0

    error: str | None = None
    if not passed and not output:
        error = "Verifier failed without output"

    return RunResult(
        run=run_id,
        passed=passed,
        step=step,
        artifact_path=artifact_path,
        returncode=completed.returncode,
        error=error,
    )


def _default_output_path() -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ROOT / "logs" / f"batch_verify_report_{ts}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-run strict trajectory verification for a run range.",
    )
    parser.add_argument("trajectory_file", type=Path)
    parser.add_argument("--start-run", type=int, default=0)
    parser.add_argument("--end-run", type=int, default=49)
    parser.add_argument(
        "--sim-factory",
        default=os.environ.get("STS_SIM_FACTORY", "spirezero.sim_factory:make_sim"),
    )
    parser.add_argument(
        "--auto-resolve-neow",
        default=os.environ.get("STS_AUTO_RESOLVE_NEOW", "0"),
    )
    parser.add_argument("--output", type=Path, default=_default_output_path())
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    traj_path = args.trajectory_file
    if not traj_path.is_absolute():
        traj_path = (ROOT / traj_path).resolve()

    if not traj_path.exists():
        print(f"ERROR: trajectory file not found: {traj_path}")
        return 2
    if args.end_run < args.start_run:
        print("ERROR: --end-run must be >= --start-run")
        return 2

    env = _make_env(args.sim_factory, args.auto_resolve_neow)
    results: list[RunResult] = []

    run_ids = list(range(args.start_run, args.end_run + 1))
    print(f"Running strict verification for runs {args.start_run}..{args.end_run} ({len(run_ids)} runs)")
    print(f"Trajectory file: {traj_path}")

    for run_id in run_ids:
        result = _run_one(run_id, traj_path, env)
        results.append(result)
        if result.passed:
            print(f"[PASS] run={run_id}")
        else:
            print(
                f"[FAIL] run={run_id} step={result.step} artifact={result.artifact_path} "
                f"returncode={result.returncode}"
            )

    passes = sum(1 for r in results if r.passed)
    failures = [r for r in results if not r.passed]

    print("\n=== Batch Summary ===")
    print(f"Total runs: {len(results)}")
    print(f"Passes: {passes}")
    print(f"Failures: {len(failures)}")

    if failures:
        print("\nFailing runs:")
        for fr in failures:
            print(f"- run={fr.run} step={fr.step} artifact={fr.artifact_path}")
        sortable = [f for f in failures if f.step is not None]
        if sortable:
            target = min(sortable, key=lambda x: x.step)
            print(
                "\nLowest-step failure: "
                f"run={target.run} step={target.step} artifact={target.artifact_path}"
            )
        else:
            print("\nLowest-step failure: unavailable (no step parsed)")

    report = {
        "trajectory_file": str(traj_path),
        "start_run": args.start_run,
        "end_run": args.end_run,
        "sim_factory": args.sim_factory,
        "auto_resolve_neow": args.auto_resolve_neow,
        "total_runs": len(results),
        "passes": passes,
        "failures": len(failures),
        "results": [asdict(r) for r in results],
    }

    output_path: Path = args.output
    if not output_path.is_absolute():
        output_path = (ROOT / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
