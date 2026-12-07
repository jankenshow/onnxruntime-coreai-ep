"""Prepare portable native assets and numeric fixtures for the iOS device app.

Python generates ONNX fixtures and independent expected values on the Mac only.
The C++ serializer runs with Python unavailable. No Core AI inference is claimed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tests.fixtures.native_fixtures import generate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build/release")
    parser.add_argument("--output", type=Path, default=ROOT / "build/ios-fixtures")

    args = parser.parse_args()
    build, output = args.build.resolve(), args.output.resolve()
    for tool in (
        "coreai_ep_compile",
        "coreai_ep_smoke",
        "libonnxruntime_providers_coreai.dylib",
    ):
        if not (build / tool).is_file():
            parser.error(
                f"Missing {tool}; build the macOS native serializer and tools first"
            )
    if output.exists():
        parser.error("Output already exists; select a new --output directory")

    output.mkdir(parents=True)
    fixtures = output / "fixtures"
    fixtures.mkdir()
    (fixtures / "assets").mkdir()
    (fixtures / "catalogs").mkdir()
    models = fixtures / "models"
    generate(models)
    selected = {
        "add": 1,
        "matmul": 1,
        "relu": 1,
        "mlp": 1,
        "mixed": 2,
        "unsupported": 0,
    }
    for path in models.glob("*.onnx"):
        if path.stem not in selected:
            path.unlink()

    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cache = {}
    cache_path = build / "CMakeCache.txt"
    if cache_path.is_file():
        for line in cache_path.read_text().splitlines():
            if not line.startswith(("#", "//")) and ":" in line and "=" in line:
                key, value = line.split("=", 1)
                cache[key.split(":", 1)[0]] = value
    ort_root = (
        Path(cache["ORT_ROOT"])
        if cache.get("ORT_ROOT")
        else Path(cache.get("ORT_LIBRARY", "")).parent.parent
    )
    library_dirs = [ort_root / "lib"]
    receipt = ort_root / "INSTALL_RECEIPT.json"
    if receipt.is_file():
        for dependency in json.loads(receipt.read_text()).get(
            "runtime_dependencies", []
        ):
            directory = (
                ort_root.parent.parent
                / dependency["full_name"].rsplit("/", 1)[-1]
                / dependency["pkg_version"]
                / "lib"
            )
            if directory.is_dir():
                library_dirs.append(directory)
    inherited = environment.get("DYLD_LIBRARY_PATH", "")
    environment["DYLD_LIBRARY_PATH"] = os.pathsep.join(
        [str(p) for p in library_dirs] + ([inherited] if inherited else [])
    )
    native_environment = dict(
        environment,
        PATH=str(output / "no-executables"),
        PYTHONHOME=str(output / "no-python"),
        PYTHONPATH=str(output / "no-python"),
    )

    report = {"completed": False, "runtime_inference": "not_run", "cases": []}
    suite = {"schema_version": 1, "profile": "aicode-20260204-fp32-v1", "models": []}

    def execute(label, command, *, native=False):
        result = subprocess.run(
            [str(s) for s in command],
            env=native_environment if native else environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        (output / f"{label}.log").write_text(result.stdout)
        report["cases"].append(
            {
                "name": label,
                "passed": result.returncode == 0,
                "returncode": result.returncode,
                "python_unavailable": native,
            }
        )
        if result.returncode:
            raise RuntimeError(f"{label} failed:\n{result.stdout}")
        print(f"PASS {label}", flush=True)
        return result.stdout

    try:
        for kind, partitions in selected.items():
            capture = output / "capture" / kind
            execute(
                f"capture-{kind}",
                [
                    build / "coreai_ep_smoke",
                    build / "libonnxruntime_providers_coreai.dylib",
                    models / f"{kind}.onnx",
                    "--capture",
                    capture,
                    "--expected-partitions",
                    0,
                ],
            )

            snapshots = sorted(capture.glob("*.json"))
            if partitions == 1:
                snapshots = [
                    max(
                        snapshots, key=lambda p: len(json.loads(p.read_text())["nodes"])
                    )
                ]
            if len(snapshots) != partitions:
                raise RuntimeError(
                    f"{kind}: expected {partitions} captured regions, got {len(snapshots)}"
                )

            catalog = fixtures / "catalogs" / f"{kind}.json"
            assets = []
            for index, snapshot in enumerate(snapshots):
                asset = fixtures / "assets" / f"{kind}-{index}.aimodel"
                execute(
                    f"serialize-{kind}-{index}",
                    [
                        build / "coreai_ep_compile",
                        snapshot,
                        asset,
                        "--catalog",
                        catalog,
                    ],
                    native=True,
                )
                bytecode = (asset / "main.mlirb").read_bytes()
                if (asset / "main.hash").read_bytes() != hashlib.sha256(
                    bytecode
                ).digest():
                    raise RuntimeError("native asset bytecode checksum mismatch")
                inspection = json.loads(
                    execute(
                        f"inspect-{kind}-{index}",
                        ["xcrun", "coreai-build", "inspect", asset, "--json"],
                    )
                )
                functions = inspection["summary"]["functions"]
                graph = json.loads(snapshot.read_text())
                if len(functions) != 1 or functions[0]["name"] != "main":
                    raise RuntimeError("Core AI inspection did not recognize main")
                for field in ("inputs", "outputs"):
                    if [t["name"] for t in functions[0][field]] != graph[field]:
                        raise RuntimeError("Core AI inspection signature mismatch")
                assets.append(asset.relative_to(fixtures).as_posix())
            if not partitions:
                catalog.write_text(
                    json.dumps({"schema_version": 2, "entries": {}}) + "\n"
                )

            model = onnx.load(models / f"{kind}.onnx")
            reference = ReferenceEvaluator(model)
            runs = []
            for repeat in range(5):
                inputs, feed = [], {}
                for index, value in enumerate(model.graph.input):
                    shape = [d.dim_value for d in value.type.tensor_type.shape.dim]
                    count = int(np.prod(shape))
                    data = (
                        (np.arange(count) % 11 - 5).astype(np.float32)
                        * np.float32(0.25)
                        + np.float32(repeat * 0.1)
                        + np.float32(index)
                    ).reshape(shape)
                    feed[value.name] = data
                    inputs.append(
                        {
                            "name": value.name,
                            "shape": shape,
                            "data": data.reshape(-1).tolist(),
                        }
                    )
                values = reference.run(None, feed)
                outputs = [
                    {
                        "name": info.name,
                        "shape": list(value.shape),
                        "data": value.reshape(-1).tolist(),
                    }
                    for info, value in zip(model.graph.output, values)
                ]
                runs.append({"inputs": inputs, "outputs": outputs})
            suite["models"].append(
                {
                    "name": kind,
                    "model": f"models/{kind}.onnx",
                    "catalog": catalog.relative_to(fixtures).as_posix(),
                    "asset": assets[0] if assets else None,
                    "direct": kind in ("add", "matmul", "relu"),
                    "expected_partitions": partitions,
                    "runs": runs,
                }
            )

        (fixtures / "suite.json").write_text(
            json.dumps(suite, indent=2, allow_nan=False) + "\n"
        )
        report.update(
            completed=True,
            native_assets="generated_and_inspected",
            model_count=len(selected),
            direct_model_count=3,
            ort_model_count=len(selected),
        )
    finally:
        (output / "prepare-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Prepared:", os.path.relpath(fixtures, ROOT))
    print("Core AI iOS inference: NOT RUN; run the device validation app.")


if __name__ == "__main__":
    main()
