"""Build and run the real Core AI integration suite from a normal local terminal.

Uses an existing CMake build; never installs dependencies.
Use --native for the native artifact serializer suite (requires reference venv).
Use --native-compile for automatic EP compilation and cache reuse (no reference venv).
Use --partitions for connected partition growth (no reference venv).
Use --context for EPContext export and compiler-free restoration (no reference venv).
"""
from pathlib import Path
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=root / "build/release")
    parser.add_argument(
        "--reference-python",
        type=Path,
        default=root / "reference/python/.venv/bin/python",
        help="Core AI reference venv (default: reference/python/.venv/bin/python)",
    )
    parser.add_argument("--fixture-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--prepare-only", action="store_true")
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument(
        "--native",
        action="store_true",
        help="generate assets with C++ and validate the native serializer",
    )
    suites.add_argument(
        "--native-compile",
        action="store_true",
        help="validate automatic native compilation inside the EP and cache reuse (no reference venv)",
    )
    suites.add_argument(
        "--partitions",
        action="store_true",
        help="validate connected native regions and safe mixed-graph fusion (no reference venv)",
    )
    suites.add_argument(
        "--context",
        action="store_true",
        help="validate EPContext export, relocation and compiler-free restoration",
    )
    parser.add_argument("--timeout", type=float, default=120)

    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    reference_required = not (args.native_compile or args.partitions or args.context)
    native_suite = args.native or args.native_compile or args.partitions or args.context
    if reference_required and not args.reference_python.is_file():
        parser.error(
            f"reference Python not found: {args.reference_python}; run `uv sync --project reference/python` first, "
            "or specify --reference-python"
        )

    build = args.build.absolute()
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        parser.error(f"configure CMake first: {cache} does not exist (see README.md)")
    values = {}
    for line in cache.read_text().splitlines():
        if (
            not line.startswith(("#", "//"))
            and "=" in line
            and ":" in line.split("=", 1)[0]
        ):
            key, value = line.split("=", 1)
            values[key.split(":", 1)[0]] = value

    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    library_dirs = []
    if values.get("ORT_ROOT"):
        ort = Path(values["ORT_ROOT"])
        library_dirs.append(ort / "lib")
        receipt = ort / "INSTALL_RECEIPT.json"
        if receipt.is_file():
            # Reuse the installed dependency versions, rather than a newer opt symlink.
            cellar = ort.parent.parent
            for dep in json.loads(receipt.read_text()).get("runtime_dependencies", []):
                directory = (
                    cellar
                    / dep["full_name"].rsplit("/", 1)[-1]
                    / dep["pkg_version"]
                    / "lib"
                )
                if directory.is_dir():
                    library_dirs.append(directory)
    inherited = environment.get("DYLD_LIBRARY_PATH", "")
    environment["DYLD_LIBRARY_PATH"] = os.pathsep.join(
        [str(p) for p in library_dirs] + ([inherited] if inherited else [])
    )

    work = Path(tempfile.mkdtemp(prefix="local-validation-", dir=build))
    summary = {
        "completed": False,
        "runtime_inference": "not_run",
        "native_asset_serialization": "not_validated_by_this_suite",
        "native_auto_compile": "not_run",
        "native_partitioning": "not_run",
        "ep_context": "not_run",
        "steps": [],
    }

    def execute(label, command):
        command = [str(x) for x in command]
        print(f"Running {label}: {shlex.join(command)}", flush=True)
        with (work / f"{label}.log").open("w") as log:
            with subprocess.Popen(
                command,
                cwd=root,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
        summary["steps"].append({"name": label, "returncode": code, "command": command})
        if code:
            raise RuntimeError(
                f"{label} failed (exit {code}); see {work / (label + '.log')}"
            )

    code = 0
    try:
        execute(
            "fixture-environment",
            [
                args.fixture_python.absolute(),
                "-c",
                "import sys, onnx, numpy; print(sys.version); print('onnx', onnx.__version__, 'numpy', numpy.__version__)",
            ],
        )
        if reference_required:
            execute(
                "reference-environment",
                [
                    args.reference_python.absolute(),
                    "-c",
                    "from importlib.metadata import version; print('coreai-core', version('coreai-core')); print('numpy', version('numpy'))",
                ],
            )

        execute("build", ["cmake", "--build", build, "--parallel", "4"])
        execute("ctest", ["ctest", "--test-dir", build, "--output-on-failure"])
        if args.context:
            runtime_build = build / "context-runtime"
            configure = [
                "cmake",
                "-S",
                root,
                "-B",
                runtime_build,
                "-G",
                values["CMAKE_GENERATOR"],
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCOREAI_ENABLE_NATIVE_COMPILATION=OFF",
                "-DCOREAI_BUILD_NATIVE_SERIALIZER=OFF",
                "-DCOREAI_BUILD_NATIVE_PROBE=OFF",
            ]
            for key in (
                "CMAKE_MAKE_PROGRAM",
                "ORT_ROOT",
                "ORT_INCLUDE_DIR",
                "ORT_LIBRARY",
                "CMAKE_PREFIX_PATH",
            ):
                if values.get(key):
                    configure.append(f"-D{key}={values[key]}")
            execute("runtime-configure", configure)
            execute(
                "runtime-build",
                [
                    "cmake",
                    "--build",
                    runtime_build,
                    "--target",
                    "coreai_ep",
                    "--parallel",
                    "4",
                ],
            )

        suite_name = "reference_integration.py"
        if args.context:
            suite_name = "context_integration.py"
        elif args.partitions:
            suite_name = "partition_integration.py"
        elif args.native_compile:
            suite_name = "auto_compile_integration.py"
        elif args.native:
            suite_name = "native_integration.py"
        suite = root / "tests" / "integration" / suite_name
        command = [
            args.fixture_python.absolute(),
            suite,
            "--build",
            build,
            "--output-dir",
            work / "integration",
            "--timeout",
            str(args.timeout),
        ]
        if reference_required:
            command.extend(["--reference-python", args.reference_python.absolute()])
        if args.context:
            command.extend(
                [
                    "--runtime-plugin",
                    runtime_build / "libonnxruntime_providers_coreai.dylib",
                ]
            )
        if args.prepare_only:
            command.append("--prepare-only")

        execute("integration", command)
        report = json.loads((work / "integration/report.json").read_text())
        if not report["completed"] or not all(
            case["passed"] for case in report["cases"]
        ):
            raise RuntimeError("integration report does not confirm completion")
        summary["runtime_inference"] = report["runtime_tests"]
        if native_suite:
            summary["native_asset_serialization"] = report["native_asset_serialization"]
        if args.native_compile or args.partitions:
            summary["native_auto_compile"] = report["native_auto_compile"]
        if args.partitions:
            summary["native_partitioning"] = report["native_partitioning"]
        if args.context:
            summary["ep_context"] = report["ep_context"]
        summary["completed"] = True
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        summary["error"] = str(error)
        report_path = work / "integration/report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            summary["runtime_inference"] = report["runtime_tests"]
            if native_suite:
                summary["native_asset_serialization"] = report[
                    "native_asset_serialization"
                ]
            if args.native_compile or args.partitions:
                summary["native_auto_compile"] = report["native_auto_compile"]
            if args.partitions:
                summary["native_partitioning"] = report["native_partitioning"]
            if args.context:
                summary["ep_context"] = report["ep_context"]
        print(f"FAILED: {error}", file=sys.stderr, flush=True)
        code = 1
    finally:
        (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Evidence: {work}", flush=True)
    if not code:
        if args.prepare_only:
            print("PASS: preparation only; Core AI inference was not run", flush=True)
        elif args.context:
            print(
                "PASS: EPContext export, relocation and compiler-free real Core AI inference",
                flush=True,
            )
        elif args.partitions:
            print(
                "PASS: connected native partitioning, cache reuse and real Core AI inference",
                flush=True,
            )
        elif args.native_compile:
            print(
                "PASS: automatic native EP compilation, cache reuse and real Core AI inference",
                flush=True,
            )
        elif args.native:
            print(
                "PASS: native artifact generation and real Core AI inference",
                flush=True,
            )
        else:
            print(
                "PASS: real Core AI integration suite; native artifact serializer remains unvalidated",
                flush=True,
            )
    return code


if __name__ == "__main__":
    sys.exit(main())
