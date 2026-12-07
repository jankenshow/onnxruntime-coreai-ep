#!/usr/bin/env python3
"""Generate tiny operator fixtures, native assets, and optional numerical runs."""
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

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.fixtures.transformer_fixtures import generate
from tools.common.model_support import runtime_environment

ROOT = Path(__file__).resolve().parents[2]


def prepare_precision_cases(
    path, model, snapshot, fixtures, build, environment, execute
):
    def spec(value):
        return dict(
            name=value.name,
            dtype="float32",
            shape=[dim.dim_value for dim in value.type.tensor_type.shape.dim],
        )

    outputs = [spec(value) for value in model.graph.output]
    runs = []
    for input_id, scale in (("unit", 1.0), ("large", 1000.0)):
        inputs = []
        for i, value in enumerate(model.graph.input):
            feed = spec(value)
            data = (
                np.random.default_rng(91 + i)
                .uniform(-1.0, 1.0, feed["shape"])
                .astype(np.float32)
                * scale
            )
            inputs.append(dict(feed, data=data.ravel().tolist()))
        runs.append(dict(input_id=input_id, inputs=inputs, outputs=outputs, repeats=2))

    attributes = {
        a.name: onnx.helper.get_attribute_value(a)
        for a in model.graph.node[0].attribute
    }
    for lowering in ("primitive", "registered") if path.stem == "softmax" else (None,):
        label = path.stem if lowering is None else f"{path.stem}-{lowering}"
        asset = fixtures / "assets" / (label + ".aimodel")
        catalog = fixtures / "catalogs" / (label + ".json")
        command = [build / "coreai_ep_compile", snapshot, asset, "--catalog", catalog]
        if lowering:
            command.extend(["--softmax-lowering", lowering])
        execute(label + "-save", command, environment)
        (key,) = json.loads(catalog.read_text())["entries"]
        yield dict(
            name=label,
            model=path.relative_to(fixtures).as_posix(),
            catalog=catalog.relative_to(fixtures).as_posix(),
            profile_id="fp32-small-v1",
            scope="full",
            attributes=attributes,
            softmax_lowering=lowering,
            runs=runs,
            regions=[dict(id=label, catalog_key=key, nodes=[0], outputs=outputs)],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=ROOT / "build/release")
    p.add_argument("--output", type=Path, default=ROOT / "build/operator-validation")
    p.add_argument("--reference-python", type=Path)
    p.add_argument(
        "--suite", choices=["transformer", "sam3", "precision"], default="transformer"
    )
    p.add_argument("--run", action="store_true")

    args = p.parse_args()
    out, build = args.output.resolve(), args.build.resolve()
    if out.exists():
        p.error("Output exists; choose a new --output")
    out.mkdir(parents=True)
    fixtures = out / "fixtures"
    for directory in ["models", "assets", "catalogs"]:
        (fixtures / directory).mkdir(parents=True)

    if args.suite == "sam3":
        from tests.fixtures.sam3_fixtures import generate as generate_sam3

        generate_sam3(fixtures / "models")
    elif args.suite == "precision":
        generate(fixtures / "models", {"batch_matmul", "gemm", "softmax"})
    else:
        generate(fixtures / "models")

    env = runtime_environment(build)
    native = dict(
        env,
        PATH=str(out / "no-executables"),
        PYTHONHOME=str(out / "no-python"),
        PYTHONPATH=str(out / "no-python"),
    )
    report = dict(completed=False, runtime_inference="not_run", cases=[])
    suite = dict(
        schema_version=1,
        profile="aicode-20260204-fp32-v1",
        validation_id=(
            "sam3-operators-v1" if args.suite == "sam3" else "transformer-operators-v1"
        ),
        models=[],
    )
    if args.suite == "precision":
        suite = dict(
            schema_version=2,
            reference_role="onnx_cpu",
            validation_id="fp32-operator-precision-v2",
            asset_source="precompiled_catalog",
            models=[],
        )

    def execute(label, cmd, environment=env):
        result = subprocess.run(
            list(map(str, cmd)),
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
        (out / (label + ".log")).write_text(result.stdout)
        report["cases"].append(
            dict(
                name=label, passed=result.returncode == 0, returncode=result.returncode
            )
        )
        if result.returncode:
            raise RuntimeError(f"{label} failed:\n{result.stdout[-2500:]}")

    try:
        digest = hashlib.sha256()
        for path in sorted((fixtures / "models").glob("*.onnx")):
            name = path.stem
            digest.update(path.read_bytes())
            model = onnx.load(path)
            capture = out / "capture" / name
            execute(
                name + "-capture",
                [
                    build / "coreai_ep_smoke",
                    build / "libonnxruntime_providers_coreai.dylib",
                    path,
                    "--capture",
                    capture,
                    "--capture-scope",
                    "full",
                    "--expected-partitions",
                    0,
                    "--session-only",
                    1,
                ],
            )

            snapshots = list(capture.glob("*.json"))
            if not snapshots:
                raise RuntimeError(f"C++ reader rejected {name}")
            snapshot = max(
                snapshots, key=lambda path: len(json.loads(path.read_text())["nodes"])
            )
            if args.suite == "precision":
                suite["models"].extend(
                    prepare_precision_cases(
                        path, model, snapshot, fixtures, build, native, execute
                    )
                )
                continue

            asset = fixtures / "assets" / (name + ".aimodel")
            execute(
                name + "-save",
                [
                    build / "coreai_ep_compile",
                    snapshot,
                    asset,
                    "--catalog",
                    fixtures / "catalogs" / (name + ".json"),
                ],
                native,
            )
            if args.reference_python:
                execute(
                    name + "-import",
                    [
                        args.reference_python.absolute(),
                        ROOT / "reference/python/check_native_asset.py",
                        snapshot,
                        asset,
                        "--compile-dir",
                        out / "odix" / name,
                    ],
                )

            runs = []
            for repeat in range(3):
                feed = {}
                for i, v in enumerate(model.graph.input):
                    shape = [d.dim_value for d in v.type.tensor_type.shape.dim]
                    # Positive nonzero values exercise division, Pow and Sqrt.
                    data = (
                        np.random.default_rng(100 + repeat * 10 + i)
                        .uniform(0.1, 1.5, shape)
                        .astype(np.float32)
                    )
                    if name == "softmax":
                        data = (data - 0.5) * 1000  # stability/overflow probe
                    if name in ("erf", "tanh"):
                        data = (data - 0.5) * 4
                    feed[v.name] = data
                expected = ReferenceEvaluator(model).run(None, feed)
                runs.append(
                    dict(
                        inputs=[
                            dict(name=n, shape=list(v.shape), data=v.ravel().tolist())
                            for n, v in feed.items()
                        ],
                        outputs=[
                            dict(
                                name=v.name,
                                shape=list(a.shape),
                                data=a.ravel().tolist(),
                            )
                            for v, a in zip(model.graph.output, expected)
                        ],
                    )
                )
            suite["models"].append(
                dict(
                    name=name,
                    model=f"models/{name}.onnx",
                    catalog=f"catalogs/{name}.json",
                    asset=f"assets/{name}.aimodel",
                    direct=True,
                    expected_partitions=1,
                    runs=runs,
                )
            )
            print("PASS prepare", name, flush=True)

        suite.update(
            model_sha256=digest.hexdigest(), direct_model_count=len(suite["models"])
        )
        (fixtures / "suite.json").write_text(json.dumps(suite, allow_nan=False))
        if args.run:
            report["runtime_inference"] = "failed"
            execute(
                "numeric",
                [
                    sys.executable,
                    ROOT / "tools/validate_model.py",
                    "--fixtures",
                    fixtures,
                    "--build",
                    build,
                    "--output",
                    out / "mac",
                ],
            )
            report["runtime_inference"] = "passed"
        report["completed"] = True
    finally:
        (out / "prepare-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Evidence:", os.path.relpath(out, ROOT))
    print("Native inference:", report["runtime_inference"])


if __name__ == "__main__":
    main()
