#!/usr/bin/env python3
"""Prepare pretrained ViT ONNX -> native Core AI -> Mac/iOS numeric fixtures."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import specialize, runtime_environment

ROOT = Path(__file__).resolve().parents[2]

MODEL_URL = "https://huggingface.co/onnx-community/vit-tiny-patch16-224-ONNX/resolve/ebffd7b/onnx/model.onnx"
MODEL_SHA256 = "32f1cf3b4868cc44757814cbf6237ae5a3658a45980bf0fe93914dca77b815e3"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, default=ROOT / "build/models/vit-tiny-original.onnx"
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Download the pinned, checksum-verified pretrained model",
    )
    p.add_argument("--output", type=Path, default=ROOT / "build/vit-validation")
    p.add_argument("--build", type=Path, default=ROOT / "build/release")
    p.add_argument(
        "--run",
        action="store_true",
        help="Run Mac native direct and ORT EP numerical validation",
    )
    p.add_argument(
        "--reference-python",
        type=Path,
        help="Also verify Apple's versioned importer and ODIX compiler",
    )

    args = p.parse_args()
    model_path, output, build = (
        args.model.resolve(),
        args.output.resolve(),
        args.build.resolve(),
    )
    if args.download and not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = model_path.with_suffix(".download")
        try:
            urllib.request.urlretrieve(MODEL_URL, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != MODEL_SHA256:
                raise RuntimeError("Downloaded pretrained model checksum mismatch")
            temporary.replace(model_path)
        finally:
            temporary.unlink(missing_ok=True)
    if not model_path.is_file():
        p.error("Missing pretrained model; use --download or --model")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != MODEL_SHA256:
        p.error(
            "This fixed profile requires the documented ViT-Tiny weights (SHA-256 mismatch)"
        )

    if output.exists():
        p.error("Output exists; choose a new --output directory")
    output.mkdir(parents=True)
    report = dict(
        completed=False,
        validation_id="vit-tiny-fp32-static-v1",
        model_sha256=MODEL_SHA256,
        runtime_inference="not_run",
        cases=[],
    )
    env = runtime_environment(build)
    native_env = dict(
        env,
        PATH=str(output / "no-executables"),
        PYTHONHOME=str(output / "no-python"),
        PYTHONPATH=str(output / "no-python"),
    )

    def execute(label, command, *, native=False, timeout=600):
        result = subprocess.run(
            list(map(str, command)),
            env=native_env if native else env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        (output / (label + ".log")).write_text(result.stdout)
        report["cases"].append(
            dict(
                name=label,
                passed=result.returncode == 0,
                returncode=result.returncode,
                python_unavailable=native,
            )
        )
        if result.returncode:
            raise RuntimeError(
                f"{label} failed; see {output.name}/{label}.log:\n{result.stdout[-3000:]}"
            )
        print("PASS", label, flush=True)
        return result.stdout

    try:
        source = onnx.load(model_path)
        model = specialize(source, {"pixel_values": [1, 3, 224, 224]})
        fixtures = output / "fixtures"
        for directory in ("models", "assets", "catalogs"):
            (fixtures / directory).mkdir(parents=True, exist_ok=True)
        onnx.save(model, fixtures / "models/vit_tiny.onnx")

        # Capture through the actual C++ ORT graph reader, including defaults
        # materialized by ORT. Refuse partial coverage before native saving.
        capture = output / "capture"
        execute(
            "ort-capture",
            [
                build / "coreai_ep_smoke",
                build / "libonnxruntime_providers_coreai.dylib",
                fixtures / "models/vit_tiny.onnx",
                "--capture",
                capture,
                "--expected-partitions",
                0,
                "--session-only",
                1,
            ],
        )
        snapshots = list(capture.glob("*.json"))
        if not snapshots:
            raise RuntimeError("The C++ graph reader did not accept the model")
        captured = max(
            snapshots, key=lambda path: len(json.loads(path.read_text())["nodes"])
        )

        graph = json.loads(captured.read_text())
        if len(graph["nodes"]) != len(model.graph.node):
            raise RuntimeError(
                "Full ViT graph was not accepted; partial CPU fallback is not sufficient"
            )
        snapshot = output / "graph.json"
        snapshot.write_text(captured.read_text())
        report["cpp_graph_reader"] = "full_graph_accepted"
        report["node_count"] = len(graph["nodes"])
        report["operators"] = dict(
            collections.Counter(n.op_type for n in model.graph.node)
        )
        report["source_operators"] = dict(
            collections.Counter(n.op_type for n in source.graph.node)
        )
        report["specialized_sha256"] = hashlib.sha256(
            (fixtures / "models/vit_tiny.onnx").read_bytes()
        ).hexdigest()

        asset = fixtures / "assets/vit_tiny.aimodel"
        execute(
            "native-serialize",
            [
                build / "coreai_ep_compile",
                snapshot,
                asset,
                "--catalog",
                fixtures / "catalogs/vit_tiny.json",
            ],
            native=True,
        )
        raw = (asset / "main.mlirb").read_bytes()
        if (asset / "main.hash").read_bytes() != hashlib.sha256(raw).digest():
            raise RuntimeError("Native bytecode hash mismatch")
        execute("inspect", ["xcrun", "coreai-build", "inspect", asset, "--json"])
        if args.reference_python:
            execute(
                "versioned-import",
                [
                    args.reference_python.absolute(),
                    ROOT / "reference/python/check_native_asset.py",
                    snapshot,
                    asset,
                    "--compile-dir",
                    output / "odix",
                ],
            )

        runs = []
        original, fixed = ReferenceEvaluator(source), ReferenceEvaluator(model)
        for repeat in range(3):
            # Reproducible synthetic normalized image inputs; these are numerical
            # probes, not an ImageNet accuracy or preprocessing benchmark.
            data = (
                np.random.default_rng(20261122 + repeat)
                .uniform(-2, 2, (1, 3, 224, 224))
                .astype(np.float32)
            )
            feed = {"pixel_values": data}
            expected = original.run(None, feed)
            actual = fixed.run(None, feed)
            for a, b in zip(expected, actual):
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
            runs.append(
                dict(
                    inputs=[
                        dict(
                            name="pixel_values",
                            shape=list(data.shape),
                            data=data.ravel().tolist(),
                        )
                    ],
                    outputs=[
                        dict(name=v.name, shape=list(a.shape), data=a.ravel().tolist())
                        for v, a in zip(model.graph.output, expected)
                    ],
                )
            )

        suite = dict(
            schema_version=1,
            profile="aicode-20260204-fp32-v1",
            validation_id=report["validation_id"],
            model_sha256=MODEL_SHA256,
            direct_model_count=1,
            models=[
                dict(
                    name="vit_tiny",
                    model="models/vit_tiny.onnx",
                    catalog="catalogs/vit_tiny.json",
                    asset="assets/vit_tiny.aimodel",
                    direct=True,
                    expected_partitions=1,
                    runs=runs,
                    atol=1e-3,
                    rtol=1e-3,
                )
            ],
        )
        (fixtures / "suite.json").write_text(json.dumps(suite, allow_nan=False))
        report["source_specialization_numerical"] = "passed"
        report["native_assets"] = "generated_and_inspected"

        if args.run:
            report["runtime_inference"] = "failed"
            for policy in ("cpu_only", "default"):
                execute(
                    "mac-" + policy,
                    [
                        build / "coreai_model_validate",
                        fixtures,
                        build / "libonnxruntime_providers_coreai.dylib",
                        policy,
                        output / ("mac-" + policy + ".json"),
                    ],
                    timeout=1800,
                )
            report["runtime_inference"] = "passed"
        report["completed"] = True
    finally:
        (output / "prepare-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Evidence:", os.path.relpath(output, ROOT))
    print("Native inference:", report["runtime_inference"])


if __name__ == "__main__":
    main()
