#!/usr/bin/env python3
"""Re-run a prepared model suite on macOS without generating assets again."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.common.model_support import runtime_environment

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--build", type=Path, default=ROOT / "build/release")
    p.add_argument("--output", type=Path, required=True, help="New report directory")
    p.add_argument(
        "--reference-only",
        action="store_true",
        help="Generate or verify cached ORT CPU baselines (v2); compare to fixture outputs (v1)",
    )
    p.add_argument("--policy", choices=["cpu_only", "default", "both"], default="both")
    p.add_argument(
        "--save-tensors",
        action="store_true",
        help="Save direct/EP FP32 output tensors for numerical diagnosis, including failed comparisons",
    )
    p.add_argument(
        "--low-memory",
        action="store_true",
        help="Disable ORT CPU arena/memory patterns and release Core AI models after each partition Run; iOS SAM3 uses this automatically",
    )
    p.add_argument(
        "--baseline-cache",
        type=Path,
        help="Reusable local CPU baseline directory for v2 suites",
    )

    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a new --output")
    fixtures, build = args.fixtures.resolve(), args.build.resolve()
    suite = json.loads((fixtures / "suite.json").read_text())
    if suite.get("schema_version") == 2:
        from tools.validation.validate_v2 import run_reference_only, run_suite

        if args.reference_only:
            return run_reference_only(fixtures, build, args.output, args.baseline_cache)
        policies = ["cpu_only", "default"] if args.policy == "both" else [args.policy]
        return run_suite(
            fixtures,
            build,
            args.output,
            policies,
            args.baseline_cache,
            low_memory=args.low_memory,
        )

    if args.baseline_cache:
        p.error("--baseline-cache requires a v2 suite")
    args.output.mkdir(parents=True)
    report = dict(
        completed=False,
        runtime_inference="failed",
        validation_id=suite.get("validation_id"),
        cases=[],
    )
    try:
        for policy in (
            ["cpu_reference"]
            if args.reference_only
            else (["cpu_only", "default"] if args.policy == "both" else [args.policy])
        ):
            target = args.output / (policy + ".json")
            cmd = [
                build / "coreai_model_validate",
                fixtures,
                build / "libonnxruntime_providers_coreai.dylib",
                policy,
                target.resolve(),
            ]
            if args.save_tensors:
                cmd.append("--save-tensors")
            if args.low_memory:
                cmd.append("--low-memory")

            with (args.output / (policy + ".log")).open("w") as log:
                result = subprocess.run(
                    list(map(str, cmd)),
                    env=runtime_environment(build),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                )

            report["cases"].append(
                dict(
                    policy=policy,
                    passed=result.returncode == 0,
                    returncode=result.returncode,
                )
            )
            print(
                "PASS" if result.returncode == 0 else "FAIL",
                policy,
                "see",
                args.output / (policy + ".log"),
                flush=True,
            )

        failed = [case["policy"] for case in report["cases"] if not case["passed"]]
        if failed:
            raise RuntimeError(
                f"{', '.join(failed)} failed; see logs and numerical_checks in {args.output}"
            )
        report.update(
            completed=True,
            runtime_inference="reference_only_passed"
            if args.reference_only
            else "passed",
        )
    finally:
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
