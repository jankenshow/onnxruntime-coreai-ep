"""Actual Core AI/ORT tests. Reference Python is used ONLY to prepare test assets."""
from pathlib import Path
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.fixtures.generate_onnx import generate

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument(
        "--reference-python",
        type=Path,
        default=ROOT / "reference/python/.venv/bin/python",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="new directory for assets, logs and report.json"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120,
        help="timeout in seconds for each subprocess (default: 120)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="capture graphs and validate artifacts without claiming runtime inference passed",
    )

    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    build = args.build.resolve()
    if args.output_dir:
        work = args.output_dir.absolute()
        work.mkdir(parents=True, exist_ok=False)
    else:
        work = Path(tempfile.mkdtemp(prefix="integration-", dir=build))
    assets = work / "reference"
    models = work / "models"
    tool = build / "coreai_ep_tool"
    smoke = build / "coreai_ep_smoke"
    plugin = build / "libonnxruntime_providers_coreai.dylib"
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cases = []
    completed = False

    def execute(label, command, expected_failure=None):
        try:
            result = subprocess.run(
                [str(x) for x in command],
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            (work / f"{len(cases):02d}-{label}.log").write_text(output + "\nTIMEOUT\n")
            cases.append(
                {
                    "name": label,
                    "returncode": None,
                    "passed": False,
                    "timeout": args.timeout,
                    "command": [str(x) for x in command],
                }
            )
            raise RuntimeError(
                f"{label}: timed out after {args.timeout} seconds"
            ) from None
        (work / f"{len(cases):02d}-{label}.log").write_text(result.stdout)
        passed = (
            (result.returncode != 0 and expected_failure in result.stdout)
            if expected_failure
            else result.returncode == 0
        )
        cases.append(
            {
                "name": label,
                "returncode": result.returncode,
                "passed": passed,
                "expected_failure": expected_failure,
                "command": [str(x) for x in command],
            }
        )
        if expected_failure:
            if result.returncode == 0 or expected_failure not in result.stdout:
                raise RuntimeError(
                    f"{label}: expected rejection containing {expected_failure!r}\n{result.stdout}"
                )
        elif result.returncode:
            raise RuntimeError(f"{label}: failed\n{result.stdout}")
        print(f"PASS {label}", flush=True)
        return result.stdout

    try:
        # Preserve the venv executable path: resolving its symlink loses pyvenv.cfg.
        execute(
            "reference-generation",
            [
                args.reference_python.absolute(),
                ROOT / "reference/python/generate_assets.py",
                assets,
            ],
        )

        generate(models)
        for kind in () if args.prepare_only else ("add", "matmul"):
            execute(
                f"bridge-{kind}-cpu",
                [
                    tool,
                    "run-reference",
                    assets / f"{kind}.aimodel",
                    kind,
                    5,
                    "cpu_only",
                ],
            )
            execute(
                f"bridge-{kind}-default",
                [tool, "run-reference", assets / f"{kind}.aimodel", kind, 3],
            )

        captures = {}

        for kind in (
            "add",
            "matmul",
            "matmul_weight",
            "matmul_weight_changed",
            "mixed",
            "diamond",
            "multi_output",
            "mlp",
            "unsupported",
        ):
            capture = work / "capture" / kind
            captures[kind] = capture
            execute(
                f"capture-{kind}",
                [
                    smoke,
                    plugin,
                    models / f"{kind}.onnx",
                    "--capture",
                    capture,
                    "--expected-partitions",
                    0,
                ],
            )

        execute(
            "cpp-ir-verification",
            [
                args.reference_python.absolute(),
                ROOT / "reference/python/validate_cpp_ir.py",
                *sorted((work / "capture").glob("*/*.mlir")),
            ],
        )

        def register(kind, asset_kind=None, singles=False):
            catalog = work / f"{kind}.catalog.json"
            snapshots = sorted(captures[kind].glob("*.json"))
            if singles:
                snapshots = [
                    p for p in snapshots if len(json.loads(p.read_text())["nodes"]) == 1
                ]
            else:
                snapshots = [
                    max(
                        snapshots, key=lambda p: len(json.loads(p.read_text())["nodes"])
                    )
                ]

            for index, snapshot in enumerate(snapshots):
                graph = json.loads(snapshot.read_text())
                name = asset_kind or (
                    "add" if graph["nodes"][0]["op"] == "Add" else "matmul"
                )
                input_names = (
                    "x"
                    if name in ("mlp", "matmul_weight", "matmul_weight_changed")
                    else "x,w"
                )
                execute(
                    f"register-{kind}-{index}",
                    [
                        tool,
                        "register",
                        snapshot,
                        assets / f"{name}.aimodel",
                        catalog,
                        input_names,
                        "y",
                    ],
                )
            return catalog

        catalogs = {}
        for kind in ("add", "matmul", "matmul_weight", "mlp"):
            catalogs[kind] = register(kind, kind)
            if not args.prepare_only:
                execute(
                    f"ep-{kind}",
                    [
                        smoke,
                        plugin,
                        models / f"{kind}.onnx",
                        "--manifest",
                        catalogs[kind],
                        "--expected-partitions",
                        1,
                        "--repeat",
                        5,
                        "--cpu-only",
                        1,
                    ],
                )
        # Same connection and shapes but different weights must NOT match the catalog.
        execute(
            "weight-change-fallback",
            [
                smoke,
                plugin,
                models / "matmul_weight_changed.onnx",
                "--manifest",
                catalogs["matmul_weight"],
                "--expected-partitions",
                0,
            ],
        )

        changed_catalog = register("matmul_weight_changed", "matmul_weight_changed")
        if not args.prepare_only:
            execute(
                "weight-change-new-asset",
                [
                    smoke,
                    plugin,
                    models / "matmul_weight_changed.onnx",
                    "--manifest",
                    changed_catalog,
                    "--expected-partitions",
                    1,
                    "--cpu-only",
                    1,
                ],
            )
        for kind in ("mixed", "diamond", "multi_output"):
            catalog = register(kind, singles=True)
            if not args.prepare_only:
                execute(
                    f"ep-{kind}",
                    [
                        smoke,
                        plugin,
                        models / f"{kind}.onnx",
                        "--manifest",
                        catalog,
                        "--expected-partitions",
                        2,
                        "--repeat",
                        5,
                        "--cpu-only",
                        1,
                    ],
                )
        if not args.prepare_only:
            execute(
                "ep-add-default",
                [
                    smoke,
                    plugin,
                    models / "add.onnx",
                    "--manifest",
                    catalogs["add"],
                    "--expected-partitions",
                    1,
                ],
            )

        # Runtime executables do not depend on the reference process or Python.
        dependencies = execute(
            "runtime-dependencies",
            ["otool", "-L", plugin, build / "libcoreai_bridge.dylib"],
        )
        if "python" in dependencies.lower():
            raise RuntimeError("runtime unexpectedly links Python")

        tampered = work / "tampered.aimodel"
        shutil.copytree(assets / "add.aimodel", tampered)
        snapshot = next(captures["add"].glob("*.json"))
        broken_catalog = work / "tampered.catalog.json"
        execute(
            "register-corruption-test",
            [tool, "register", snapshot, tampered, broken_catalog, "x,w", "y"],
        )
        (tampered / "metadata.json").write_text("{}")
        execute(
            "corrupt-asset-rejected",
            [smoke, plugin, models / "add.onnx", "--manifest", broken_catalog],
            expected_failure="checksum mismatch",
        )
        completed = True
    finally:
        (work / "report.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "runtime_tests": "not_run"
                    if args.prepare_only
                    else ("passed" if completed else "failed"),
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Evidence: {work}", flush=True)


if __name__ == "__main__":
    main()
