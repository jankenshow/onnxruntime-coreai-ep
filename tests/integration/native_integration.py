"""Native-only artifact generation, Apple import verification and real ORT/Core AI inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.fixtures.native_fixtures import generate

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument(
        "--reference-python",
        type=Path,
        default=ROOT / "reference/python/.venv/bin/python",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)

    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    build = args.build.resolve()
    if not (build / "coreai_ep_compile").is_file():
        parser.error(
            "coreai_ep_compile was not built; enable COREAI_BUILD_NATIVE_SERIALIZER and install MLIR 22"
        )

    work = (
        args.output_dir.absolute()
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="native-integration-", dir=build))
    )
    if args.output_dir:
        work.mkdir(parents=True, exist_ok=False)
    models = work / "models"
    assets = work / "assets"
    assets.mkdir()
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    # The serializer must work when no Python executable/installation can be found.
    native_environment = dict(
        environment,
        PATH=str(work / "no-executables"),
        PYTHONHOME=str(work / "no-python"),
        PYTHONPATH=str(work / "no-python"),
    )
    cases, snapshots, catalogs = [], {}, {}
    completed = False

    def execute(label, command, expected_failure=None, native=False):
        command = [str(x) for x in command]
        try:
            result = subprocess.run(
                command,
                env=native_environment if native else environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired as error:
            output = error.stdout or b""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            (work / f"{len(cases):02d}-{label}.log").write_text(output + "\nTIMEOUT\n")
            cases.append({"name": label, "passed": False, "timeout": args.timeout})
            raise RuntimeError(f"{label}: timeout") from None

        passed = (
            result.returncode != 0 and expected_failure in result.stdout
            if expected_failure
            else result.returncode == 0
        )
        (work / f"{len(cases):02d}-{label}.log").write_text(result.stdout)
        cases.append(
            {
                "name": label,
                "passed": passed,
                "returncode": result.returncode,
                "expected_failure": expected_failure,
                "python_unavailable": native,
                "command": command,
            }
        )
        if not passed:
            raise RuntimeError(
                f"{label} failed (exit {result.returncode}):\n{result.stdout}"
            )
        print(f"PASS {label}", flush=True)
        return result.stdout

    def smoke(kind, *options):
        return [
            build / "coreai_ep_smoke",
            build / "libonnxruntime_providers_coreai.dylib",
            models / f"{kind}.onnx",
            *options,
        ]

    try:
        generate(models)
        for kind in [p.stem for p in sorted(models.glob("*.onnx"))]:
            capture = work / "capture" / kind
            execute(
                f"capture-{kind}",
                smoke(kind, "--capture", capture, "--expected-partitions", 0),
            )

            candidates = sorted(capture.glob("*.json"))
            if kind == "unsupported":
                assert not candidates, "unsupported Sin was captured as a native graph"
                continue
            snapshots[kind] = (
                candidates
                if kind in ("mixed", "diamond")
                else [
                    max(
                        candidates,
                        key=lambda p: len(json.loads(p.read_text())["nodes"]),
                    )
                ]
            )

            catalog = work / f"{kind}.catalog.json"
            catalogs[kind] = catalog
            for index, snapshot in enumerate(snapshots[kind]):
                asset = assets / f"{kind}-{index}.aimodel"
                execute(
                    f"serialize-{kind}-{index}",
                    [
                        build / "coreai_ep_compile",
                        snapshot,
                        asset,
                        "--catalog",
                        catalog,
                        "--emit-ir",
                        work / f"{kind}-{index}.mlir",
                    ],
                    native=True,
                )
                graph = json.loads(snapshot.read_text())
                assert (asset / "main.hash").read_bytes() == hashlib.sha256(
                    (asset / "main.mlirb").read_bytes()
                ).digest()
                inspection = json.loads(
                    execute(
                        f"inspect-{kind}-{index}",
                        ["xcrun", "coreai-build", "inspect", asset, "--json"],
                    )
                )
                functions = inspection["summary"]["functions"]
                assert (
                    len(functions) == 1 and functions[0]["name"] == "main"
                ), "Core AI did not recognize main"
                for key in ("inputs", "outputs"):
                    assert [v["name"] for v in functions[0][key]] == graph[
                        key
                    ], "inspected I/O order mismatch"
                execute(
                    f"import-{kind}-{index}",
                    [
                        args.reference_python.absolute(),
                        ROOT / "reference/python/check_native_asset.py",
                        snapshot,
                        asset,
                        "--compile-dir",
                        work / "compiled" / f"{kind}-{index}",
                    ],
                )

        # Deterministic output and atomic publication: a failed second save must
        # leave the existing asset unchanged.
        second = assets / "add-repeat.aimodel"
        execute(
            "serialize-determinism",
            [build / "coreai_ep_compile", snapshots["add"][0], second],
            native=True,
        )
        first = assets / "add-0.aimodel"
        before = (first / "main.mlirb").read_bytes()
        assert (
            before == (second / "main.mlirb").read_bytes()
        ), "nondeterministic bytecode"
        execute(
            "overwrite-rejected",
            [build / "coreai_ep_compile", snapshots["add"][0], first],
            "new .aimodel",
            native=True,
        )
        assert before == (first / "main.mlirb").read_bytes(), "existing asset changed"
        assert (assets / "matmul_weight-0.aimodel/main.mlirb").read_bytes() != (
            assets / "matmul_weight_changed-0.aimodel/main.mlirb"
        ).read_bytes(), "changed weights did not change bytecode"
        execute(
            "weight-change-fallback",
            smoke(
                "matmul_weight_changed",
                "--manifest",
                catalogs["matmul_weight"],
                "--expected-partitions",
                0,
            ),
        )

        dependencies = execute(
            "native-dependencies", ["otool", "-L", build / "coreai_ep_compile"]
        )
        assert not re.search(
            r"libpython|Python\.framework|_mlir.*\.so", dependencies, re.I
        ), "native serializer depends on Python"

        if not args.prepare_only:
            for kind, catalog in catalogs.items():
                execute(
                    f"ep-native-{kind}",
                    smoke(
                        kind,
                        "--manifest",
                        catalog,
                        "--expected-partitions",
                        len(snapshots[kind]),
                        "--repeat",
                        5,
                        "--cpu-only",
                        1,
                        "--capture",
                        work / "runtime_capture" / kind,
                    ),
                )
            for kind in ("add", "matmul"):
                execute(
                    f"bridge-native-{kind}",
                    [
                        build / "coreai_ep_tool",
                        "run-reference",
                        assets / f"{kind}-0.aimodel",
                        kind,
                        5,
                        "cpu_only",
                    ],
                )
                execute(
                    f"ep-native-{kind}-default",
                    smoke(
                        kind, "--manifest", catalogs[kind], "--expected-partitions", 1
                    ),
                )

        tampered = work / "tampered.aimodel"
        shutil.copytree(first, tampered)
        document = json.loads(catalogs["add"].read_text())
        for entry in document["entries"].values():
            entry["asset"] = tampered.name
        broken = work / "broken.catalog.json"
        broken.write_text(json.dumps(document))
        (tampered / "metadata.json").write_text("{}")
        execute(
            "corruption-rejected",
            smoke("add", "--manifest", broken),
            "checksum mismatch",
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
                    "native_asset_serialization": (
                        "structure_verified" if args.prepare_only else "passed"
                    )
                    if completed
                    else "not_passed",
                    "profile": "aicode-20260204-fp32-v1",
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Evidence: {work}", flush=True)


if __name__ == "__main__":
    main()
