"""Automatic native EP compilation and cache tests; no Core AI Python environment required."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.fixtures.native_fixtures import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)

    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    build = args.build.resolve()
    work = (
        args.output_dir.absolute()
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="auto-compile-", dir=build))
    )
    if args.output_dir:
        work.mkdir(parents=True, exist_ok=False)
    models = work / "models"
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    native_environment = dict(
        environment,
        PATH=str(work / "no-executables"),
        PYTHONHOME=str(work / "no-python"),
        PYTHONPATH=str(work / "no-python"),
    )

    cases, snapshots = [], {}
    completed = False
    runtime_started = False

    def record(label, command, result, expected_failure=None, native=True):
        passed = (
            result.returncode != 0 and expected_failure in result.stdout
            if expected_failure
            else result.returncode == 0
        )
        (work / f"{len(cases):03d}-{label}.log").write_text(result.stdout)
        cases.append(
            {
                "name": label,
                "passed": passed,
                "returncode": result.returncode,
                "command": [str(v) for v in command],
                "expected_failure": expected_failure,
                "python_unavailable": native,
            }
        )
        if not passed:
            raise RuntimeError(
                f"{label} failed (exit {result.returncode}):\n{result.stdout}"
            )
        print(f"PASS {label}", flush=True)
        return result.stdout

    def execute(label, command, expected_failure=None, native=True):
        command = [str(v) for v in command]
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
            return record(
                label,
                command,
                subprocess.CompletedProcess(command, 124, output + "\nTIMEOUT\n"),
            )
        return record(label, command, result, expected_failure, native)

    def smoke(kind, *options):
        return [
            build / "coreai_ep_smoke",
            build / "libonnxruntime_providers_coreai.dylib",
            models / f"{kind}.onnx",
            *options,
        ]

    def cached(kind, directory, generated, hits, partitions=1, repairs=0, cpu_only=1):
        return smoke(
            kind,
            "--cache-dir",
            directory,
            "--expected-partitions",
            partitions,
            "--expected-generations",
            generated,
            "--expected-hits",
            hits,
            "--expected-repairs",
            repairs,
            "--repeat",
            5,
            "--cpu-only",
            cpu_only,
        )

    def compile_command(snapshot, directory):
        return [build / "coreai_ep_compile", snapshot, "--cache-dir", directory]

    try:
        generate(models)
        kinds = [p.stem for p in sorted(models.glob("*.onnx"))]
        # Preparation uses its own caches. The EP runtime tests below start with
        # different, empty directories and never receive an artifact manifest.
        for kind in kinds:
            capture = work / "capture" / kind
            execute(
                f"capture-{kind}",
                smoke(
                    kind,
                    "--capture",
                    capture,
                    "--expected-partitions",
                    0,
                    "--expected-generations",
                    0,
                    "--expected-hits",
                    0,
                ),
            )

            candidates = sorted(capture.glob("*.json"))
            if kind == "unsupported":
                assert not candidates, "unsupported Sin was captured"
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
            directory = work / "offline-cache" / kind
            for index, snapshot in enumerate(snapshots[kind]):
                command = compile_command(snapshot, directory)
                cold = json.loads(execute(f"cache-cold-{kind}-{index}", command))
                warm = json.loads(execute(f"cache-warm-{kind}-{index}", command))
                assert (
                    not cold["hit"]
                    and not cold["repaired"]
                    and warm["hit"]
                    and cold["key"] == warm["key"]
                )
                inspection = json.loads(
                    execute(
                        f"inspect-{kind}-{index}",
                        ["xcrun", "coreai-build", "inspect", cold["asset"], "--json"],
                        native=False,
                    )
                )
                functions = inspection["summary"]["functions"]
                graph = json.loads(snapshot.read_text())
                assert len(functions) == 1 and functions[0]["name"] == "main"
                for key in ("inputs", "outputs"):
                    assert [v["name"] for v in functions[0][key]] == graph[
                        key
                    ], "inspected I/O mismatch"

        shared = work / "concurrent-cache"

        command = [
            str(v) for v in compile_command(snapshots["multi_output"][0], shared)
        ]
        processes = [
            subprocess.Popen(
                command,
                env=native_environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            for _ in range(6)
        ]
        results = []
        try:
            for index, process in enumerate(processes):
                output, _ = process.communicate(timeout=args.timeout)
                results.append(
                    json.loads(
                        record(
                            f"concurrent-writer-{index}",
                            command,
                            subprocess.CompletedProcess(
                                command, process.returncode, output
                            ),
                        )
                    )
                )
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        assert (
            sum(not v["hit"] for v in results) == 1
        ), "concurrent writers generated more than once"
        assert len({v["key"] for v in results}) == 1
        assert not list(shared.glob(".stage-*")), "staging directory leaked"

        # File-system errors must remain explicit and must not replace user data.
        blocked = work / "cache-is-file"
        blocked.write_text("preserve")
        execute(
            "file-cache-rejected",
            compile_command(snapshots["add"][0], blocked),
            "filesystem error",
        )
        assert blocked.read_text() == "preserve"
        readonly = work / "readonly-cache"
        readonly.mkdir(mode=0o500)
        try:
            execute(
                "readonly-cache-rejected",
                compile_command(snapshots["add"][0], readonly),
                "Permission denied",
            )
        finally:
            readonly.chmod(0o700)

        dependency = execute(
            "plugin-dependencies",
            ["otool", "-L", build / "libonnxruntime_providers_coreai.dylib"],
            native=False,
        )
        assert not re.search(
            r"libpython|Python\.framework|_mlir.*\.so", dependency, re.I
        ), "EP depends on Python"

        for label, options, message in [
            ("missing-cache", ["--compile-mode", "native"], "requires cache_dir"),
            ("unknown-mode", ["--compile-mode", "invalid"], "compile_mode must be"),
            (
                "precompiled-cache",
                ["--compile-mode", "precompiled_only", "--cache-dir", work / "unused"],
                "cache_dir requires",
            ),
            (
                "conflicting-catalog",
                ["--cache-dir", work / "unused", "--manifest", work / "missing.json"],
                "cannot be combined",
            ),
        ]:
            execute(f"option-{label}", smoke("add", *options), message)
        unsupported_cache = work / "unsupported-cache"
        execute(
            "unsupported-falls-back",
            cached("unsupported", unsupported_cache, 0, 0, partitions=0),
        )
        assert (
            not unsupported_cache.exists()
        ), "GetCapability created a cache for an unsupported graph"

        if not args.prepare_only:
            runtime_started = True
            for kind in snapshots:
                directory = work / "ep-cache" / kind
                assert not directory.exists(), "cold EP test was pre-populated"
                partitions = len(snapshots[kind])
                execute(
                    f"ep-cold-{kind}",
                    cached(kind, directory, partitions, 0, partitions),
                )
                execute(
                    f"ep-warm-{kind}",
                    cached(kind, directory, 0, partitions, partitions),
                )

            weights = work / "ep-cache/matmul_weight"

            before = {p.name for p in weights.iterdir() if not p.name.startswith(".")}
            execute("ep-weight-change", cached("matmul_weight_changed", weights, 1, 0))
            after = {p.name for p in weights.iterdir() if not p.name.startswith(".")}
            assert (
                len(after - before) == 1
            ), "changed weights did not produce a new entry"
            execute(
                "ep-weight-change-warm", cached("matmul_weight_changed", weights, 0, 1)
            )

            model = onnx.load(models / "multi_output.onnx")
            for field in (model.graph.input, model.graph.output, model.graph.node):
                elements = list(field)
                del field[:]
                field.extend(reversed(elements))
            onnx.save(model, models / "multi_output_permuted.onnx")
            execute(
                "ep-permuted-bindings",
                cached("multi_output_permuted", work / "ep-cache/multi_output", 0, 1),
            )

            add_cache = work / "ep-cache/add"

            entries = [p for p in add_cache.iterdir() if not p.name.startswith(".")]
            assert len(entries) == 1
            (entries[0] / "model.aimodel/main.mlirb").write_bytes(b"corrupted")
            execute(
                "ep-corrupt-cache-rebuilt", cached("add", add_cache, 1, 0, repairs=1)
            )
            execute("ep-repaired-cache-warm", cached("add", add_cache, 0, 1))
            execute(
                "ep-cache-write-error",
                smoke("add", "--cache-dir", blocked),
                "filesystem error",
            )
            execute(
                "ep-native-default-policy", cached("add", add_cache, 0, 1, cpu_only=0)
            )
        completed = True
    finally:
        (work / "report.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "runtime_tests": "passed"
                    if completed and runtime_started
                    else ("failed" if runtime_started else "not_run"),
                    "native_auto_compile": "passed"
                    if completed and runtime_started
                    else ("failed" if runtime_started else "not_run"),
                    "native_asset_serialization": "passed"
                    if completed and runtime_started
                    else ("structure_verified" if completed else "not_passed"),
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Evidence: {work}", flush=True)


if __name__ == "__main__":
    main()
