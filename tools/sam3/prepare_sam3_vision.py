#!/usr/bin/env python3
"""Prepare complete SAM3 vision ONNX, 34 native assets and Mac/iOS fixtures."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import onnx
from onnx import compose, helper, numpy_helper, external_data_helper

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import (
    specialize,
    runtime_environment,
    fuse_static_linear,
)

ROOT = Path(__file__).resolve().parents[2]

PIN = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def rename(model, old, new):
    for v in [
        *model.graph.input,
        *model.graph.output,
        *model.graph.value_info,
        *model.graph.initializer,
    ]:
        if v.name == old:
            v.name = new
    for node in model.graph.node:
        for field in (node.input, node.output):
            for i, name in enumerate(field):
                if name == old:
                    field[i] = new


def reify_constant_outputs(model):
    initializers = {t.name: t for t in model.graph.initializer}
    for value in model.graph.output:
        if value.name not in initializers:
            continue
        name = value.name
        constant = name + "/constant_output"
        # An explicit Identity gives constant graph outputs producers, allowing
        # the ORT subgraph boundary to retain every FPN positional output.
        rename(model, name, constant)
        value.name = name
        model.graph.node.append(
            helper.make_node(
                "Identity", [constant], [name], name=name + "/output_identity"
            )
        )
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


def combine(models, destination):
    nodes = []
    initializers = []
    info = []
    inputs = None
    outputs = None
    weight_file = destination.with_name("sam3-vision-weights.bin")
    temporary_weights = weight_file.with_suffix(".bin.tmp")
    with temporary_weights.open("wb") as file:
        for path in models:
            model = onnx.load(path)
            if inputs is None:
                inputs = list(model.graph.input)
            outputs = list(model.graph.output)
            nodes.extend(model.graph.node)
            info.extend(model.graph.value_info)
            info.extend(model.graph.output)

            for tensor in model.graph.initializer:
                raw = tensor.raw_data or numpy_helper.to_array(tensor).tobytes()
                # Shape inference needs INT64 shape/index values inline. Keep
                # small constants inline too; externalize only large FP32 data.
                if tensor.data_type != onnx.TensorProto.FLOAT or len(raw) < 4096:
                    initializers.append(tensor)
                    continue
                offset = file.tell()
                file.write(raw)
                tensor.raw_data = raw
                external_data_helper.set_external_data(
                    tensor, weight_file.name, offset=offset, length=len(raw)
                )
                tensor.ClearField("raw_data")
                for field in [
                    "float_data",
                    "int32_data",
                    "int64_data",
                    "double_data",
                    "uint64_data",
                    "string_data",
                ]:
                    tensor.ClearField(field)
                initializers.append(tensor)

    output_names = {v.name for v in outputs}
    unique = {v.name: v for v in info if v.name not in output_names}
    graph = helper.make_graph(
        nodes,
        "sam3_vision",
        inputs,
        outputs,
        initializer=initializers,
        value_info=list(unique.values()),
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    )

    if weight_file.exists() and digest(weight_file) == digest(temporary_weights):
        temporary_weights.unlink()
    else:
        temporary_weights.replace(weight_file)
    temporary_model = destination.with_suffix(".onnx.tmp")
    onnx.save(model, temporary_model)
    temporary_model.replace(destination)
    onnx.checker.check_model(str(destination), full_check=True)
    return dict(
        nodes=len(nodes),
        weights_bytes=weight_file.stat().st_size,
        model_sha256=digest(destination),
        weights_sha256=digest(weight_file),
    )


def main():
    if sys.argv[1:2] == ["from-onnx"]:
        from tools.sam3.cpu_fixture import main as prepare_cpu_fixture

        return prepare_cpu_fixture(sys.argv[2:])
    p = argparse.ArgumentParser(
        description=__doc__, epilog="For v2 CPU baselines, use from-onnx --help."
    )
    p.add_argument(
        "--export",
        type=Path,
        required=True,
        help="Completed export_sam3_vision.py output",
    )
    p.add_argument(
        "--output", type=Path, default=ROOT / "build/sam3-vision-validation-ref64"
    )
    p.add_argument("--build", type=Path, default=ROOT / "build/release")
    p.add_argument(
        "--reference-python",
        type=Path,
        help="Apple importer / ODIX verification environment",
    )
    p.add_argument(
        "--linear-layout",
        choices=["gemm", "matmul"],
        default="gemm",
        help="Keep fused-bias Linear semantics using Gemm; matmul is diagnostic",
    )
    p.add_argument(
        "--softmax-lowering",
        choices=["primitive", "registered"],
        default="primitive",
        help="Diagnostic registered SDK Softmax lowering; primitive preserves the accepted cpu_only assets",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--reuse-prepared",
        type=Path,
        help="Reuse verified unchanged stage models/native assets in a new output; regenerate reference fixtures and full graph plan",
    )
    p.add_argument("--run", action="store_true")

    a = p.parse_args()
    source = a.export.resolve()
    out = a.output.resolve()
    build = a.build.resolve()
    export = json.loads((source / "export-report.json").read_text())
    expected = ["stem"] + [f"block_{i:02d}" for i in range(32)] + ["neck"]
    if (
        not export["completed"]
        or not export["full_encoder"]
        or export["source_numerical"] != "passed"
    ):
        p.error("Export must contain a verified complete encoder")
    if (
        export["checkpoint_sha256"] != PIN
        or [s["name"] for s in export["stages"]] != expected
    ):
        p.error("Expected pinned SAM3 and all 34 stages")
    if (
        export.get("reference_precision") != "float64"
        or export.get("reference_crosscheck") != "passed"
    ):
        p.error(
            "Regenerate independently cross-checked FP64 references with export_sam3_vision.py --resume --refresh-references"
        )
    if a.reuse_prepared and a.resume:
        p.error("--reuse-prepared creates a new output; cannot combine with --resume")
    if out.exists() and not a.resume:
        p.error("Output exists; choose a new directory or use --resume")

    out.mkdir(parents=True, exist_ok=a.resume)
    fixtures = out / "fixtures"
    for directory in ["models", "assets", "catalogs", "data"]:
        (fixtures / directory).mkdir(parents=True, exist_ok=a.resume)
    if (source / "SAM3_LICENSE").is_file():
        shutil.copyfile(source / "SAM3_LICENSE", fixtures / "SAM3_LICENSE")
    (out / "stage-models").mkdir(exist_ok=True)

    env = runtime_environment(build)
    native = dict(
        env,
        PATH=str(out / "no-executables"),
        PYTHONHOME=str(out / "no-python"),
        PYTHONPATH=str(out / "no-python"),
    )
    report = dict(
        completed=False,
        runtime_inference="not_run",
        validation_id=f"sam3-vision-fp32-{export['image_size']}-q{export['query_chunk']}-{a.linear_layout}-ref64-v3",
        model_sha256=PIN,
        stages=[],
        cases=[],
        pytorch_query_chunking="passed",
        onnx_cpu_numerical="not_run",
        linear_layout=a.linear_layout,
        full_encoder=True,
        reference_precision="float64",
        reference_crosscheck="passed",
        softmax_lowering=a.softmax_lowering,
    )
    if a.softmax_lowering == "registered":
        report["validation_id"] += "-registered-softmax-v1"

    if a.reuse_prepared:
        reuse = a.reuse_prepared.resolve()
        old = json.loads((reuse / "prepare-report.json").read_text())
        if (
            not old["completed"]
            or old["model_sha256"] != PIN
            or old.get("linear_layout") != a.linear_layout
            or [s["name"] for s in old["stages"]] != expected
        ):
            p.error("Reuse source must be a complete matching prepared SAM3 encoder")
        if old.get("softmax_lowering", "primitive") != a.softmax_lowering:
            p.error(
                "Cannot reuse native assets with a different Softmax lowering; prepare a new output without --reuse-prepared"
            )
        for stage in old["stages"]:
            name = stage["name"]
            path = reuse / "stage-models" / (name + ".onnx")
            asset = reuse / "fixtures/assets" / (name + ".aimodel")
            if (
                digest(path) != stage["model_sha256"]
                or (asset / "main.hash").read_bytes()
                != hashlib.sha256((asset / "main.mlirb").read_bytes()).digest()
            ):
                p.error("Reuse model/native bytecode checksum mismatch")
            shutil.copyfile(path, out / "stage-models" / path.name)
            shutil.copytree(asset, fixtures / "assets" / asset.name)
        shutil.copyfile(
            reuse / "fixtures/catalogs/sam3_vision.json",
            fixtures / "catalogs/sam3_vision.json",
        )
        report["stages"] = old["stages"]
        report["reused_native_assets"] = dict(
            validation_id=old["validation_id"],
            native_assets=old.get("native_assets"),
            cases=old.get("cases", []),
        )
    if a.resume:
        previous = json.loads((out / "prepare-report.json").read_text())
        if (
            previous["validation_id"] != report["validation_id"]
            or previous["model_sha256"] != PIN
        ):
            p.error("Resume profile mismatch")
        report.update(previous, completed=False)
        report.pop("error", None)

    def save():
        (out / "prepare-report.json").write_text(json.dumps(report, indent=2) + "\n")

    def execute(label, cmd, environment=env, timeout=900):
        result = subprocess.run(
            list(map(str, cmd)),
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        (out / (label + ".log")).write_text(result.stdout)
        report["cases"].append(
            dict(
                name=label,
                passed=result.returncode == 0,
                returncode=result.returncode,
                python_unavailable=environment is native,
            )
        )
        save()
        if result.returncode:
            raise RuntimeError(f"{label} failed:\n{result.stdout[-3000:]}")

    catalog = fixtures / "catalogs/sam3_vision.json"
    regions = []
    pipeline = []
    paths = []
    previous_output = None
    size = export["image_size"]
    shape = [1, 3, size, size]
    all_ops = collections.Counter()
    try:
        for index, stage in enumerate(export["stages"]):
            name = stage["name"]
            original = source / stage["model"]
            if digest(original) != stage["sha256"]:
                raise RuntimeError("Export stage checksum mismatch")
            prepared = out / "stage-models" / (name + ".onnx")
            legacy = fixtures / "models" / (name + ".onnx")
            if not prepared.exists() and legacy.exists():
                legacy.rename(prepared)
            saved = next((s for s in report["stages"] if s["name"] == name), None)
            asset = fixtures / "assets" / (name + ".aimodel")
            if saved is None:
                model = specialize(onnx.load(original), {"input": shape})
                if a.linear_layout == "gemm":
                    model = fuse_static_linear(model)
                model = reify_constant_outputs(model)
                model = compose.add_prefix(model, f"s{index:02d}_{name}/")
                rename(
                    model, model.graph.input[0].name, previous_output or "pixel_values"
                )
                if name == "neck":
                    for v, n in zip(list(model.graph.output), export["output_names"]):
                        rename(model, v.name, n)
                onnx.save(model, prepared)

                capture = out / "capture" / name
                execute(
                    name + "-capture",
                    [
                        build / "coreai_ep_smoke",
                        build / "libonnxruntime_providers_coreai.dylib",
                        prepared,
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
                if len(snapshots) != 1:
                    raise RuntimeError(
                        f"{name}: full C++ reader did not accept exactly one graph"
                    )
                snapshot = snapshots[0]
                graph = json.loads(snapshot.read_text())
                if len(graph["nodes"]) != len(model.graph.node):
                    raise RuntimeError(f"{name}: incomplete node coverage")

                if asset.exists():
                    raise RuntimeError(
                        "Unrecorded asset exists; select a new output directory"
                    )
                before = (
                    set(json.loads(catalog.read_text())["entries"])
                    if catalog.exists()
                    else set()
                )
                execute(
                    name + "-serialize",
                    [
                        build / "coreai_ep_compile",
                        snapshot,
                        asset,
                        "--catalog",
                        catalog,
                        "--softmax-lowering",
                        a.softmax_lowering,
                    ],
                    native,
                )

                entries = json.loads(catalog.read_text())["entries"]
                added = set(entries) - before
                if len(added) != 1:
                    raise RuntimeError("Expected a unique artifact catalog entry")
                key = added.pop()
                if (asset / "main.hash").read_bytes() != hashlib.sha256(
                    (asset / "main.mlirb").read_bytes()
                ).digest():
                    raise RuntimeError("Native bytecode digest mismatch")

                if a.reference_python:
                    execute(
                        name + "-import",
                        [
                            a.reference_python.absolute(),
                            ROOT / "reference/python/check_native_asset.py",
                            snapshot,
                            asset,
                            "--compile-dir",
                            out / "odix" / name,
                        ],
                    )
                else:
                    execute(
                        name + "-inspect",
                        ["xcrun", "coreai-build", "inspect", asset, "--json"],
                    )

                saved = dict(
                    name=name,
                    key=key,
                    node_outputs=[
                        n for node in graph["nodes"] for n in node["outputs"]
                    ],
                    node_count=len(graph["nodes"]),
                    model_sha256=digest(prepared),
                    asset_sha256=entries[key]["sha256"],
                    operators=dict(
                        collections.Counter(n.op_type for n in model.graph.node)
                    ),
                    inputs=graph["inputs"],
                    outputs=[
                        dict(name=n, shape=graph["values"][n]["shape"])
                        for n in graph["outputs"]
                    ],
                )
                report["stages"].append(saved)
                save()
                del graph, model
            else:
                if digest(prepared) != saved["model_sha256"]:
                    raise RuntimeError("Prepared stage changed during resume")
                if a.reuse_prepared:
                    # Reference-only changes must never reuse assets for a
                    # changed ONNX lowering, profile or learned parameter.
                    model = specialize(onnx.load(original), {"input": shape})
                    if a.linear_layout == "gemm":
                        model = fuse_static_linear(model)
                    model = compose.add_prefix(
                        reify_constant_outputs(model), f"s{index:02d}_{name}/"
                    )
                    rename(
                        model,
                        model.graph.input[0].name,
                        previous_output or "pixel_values",
                    )
                    if name == "neck":
                        for v, n in zip(
                            list(model.graph.output), export["output_names"]
                        ):
                            rename(model, v.name, n)
                    if (
                        hashlib.sha256(model.SerializeToString()).hexdigest()
                        != saved["model_sha256"]
                    ):
                        raise RuntimeError(
                            "Cannot reuse assets: newly prepared stage differs"
                        )
                    del model
                # Re-read metadata only; C++ compile validates asset digests at runtime.
                if not (asset / "main.mlirb").is_file():
                    raise RuntimeError("Missing previously prepared native asset")

            regions.append(dict(key=saved["key"], node_outputs=saved["node_outputs"]))
            pipeline.append(
                dict(
                    asset=asset.relative_to(fixtures).as_posix(),
                    inputs=saved["inputs"],
                    outputs=saved["outputs"],
                )
            )
            all_ops.update(saved["operators"])
            paths.append(prepared)
            previous_output = saved["outputs"][0]["name"]
            shape = saved["outputs"][0]["shape"]
            print("PASS prepare", name, flush=True)

        document = json.loads(catalog.read_text())
        document["regions"] = regions
        catalog.write_text(json.dumps(document, indent=2) + "\n")
        report["combined"] = combine(paths, fixtures / "models/sam3_vision.onnx")
        report["operators"] = dict(all_ops)
        execute(
            "full-ort-region-plan",
            [
                build / "coreai_ep_smoke",
                build / "libonnxruntime_providers_coreai.dylib",
                fixtures / "models/sam3_vision.onnx",
                "--manifest",
                catalog,
                "--capture",
                out / "full-capture",
                "--capture-scope",
                "regions",
                "--expected-partitions",
                0,
                "--session-only",
                1,
            ],
        )

        plan = json.loads((out / "full-capture/catalog-plan.json").read_text())
        if (
            not plan["complete_coverage"]
            or not plan["acyclic"]
            or len(plan["regions"]) != 34
        ):
            raise RuntimeError("Full ONNX region coverage is incomplete")
        report["full_ort_region_plan"] = "passed"

        runs = []
        for repeat, entry in enumerate(export["reference_runs"]):
            tensors = []
            for tensor in [entry["input"], *entry["outputs"]]:
                src = source / tensor["data_file"]
                if digest(src) != tensor["sha256"]:
                    raise RuntimeError("PyTorch reference tensor changed")
                if (
                    tensor["dtype"] != "float32"
                    or src.stat().st_size != int(np.prod(tensor["shape"])) * 4
                ):
                    raise RuntimeError("Reference tensor format mismatch")
                data = np.memmap(src, dtype="<f4", mode="r")
                if not np.isfinite(data).all():
                    raise RuntimeError("Nonfinite source reference tensor")
                del data
                dest = fixtures / "data" / src.name
                if not dest.exists():
                    shutil.copyfile(src, dest)
                if digest(dest) != tensor["sha256"]:
                    raise RuntimeError("Copied reference tensor checksum mismatch")
                tensors.append(
                    dict(
                        tensor,
                        name=tensor.get("name", "pixel_values"),
                        data_file=dest.relative_to(fixtures).as_posix(),
                    )
                )
            runs.append(dict(inputs=tensors[:1], outputs=tensors[1:]))

        suite = dict(
            schema_version=1,
            profile="aicode-20260204-fp32-v1",
            validation_id=report["validation_id"],
            model_sha256=PIN,
            direct_model_count=1,
            reference_precision="float64",
            reference_storage="float32",
            reference_crosscheck="passed",
            softmax_lowering=a.softmax_lowering,
            models=[
                dict(
                    name="sam3_vision",
                    model="models/sam3_vision.onnx",
                    catalog="catalogs/sam3_vision.json",
                    direct=True,
                    asset=None,
                    pipeline=pipeline,
                    expected_partitions=34,
                    sequential_cpu_reference=True,
                    runs=runs,
                    atol=1e-3,
                    rtol=1e-3,
                )
            ],
        )
        (fixtures / "suite.json").write_text(
            json.dumps(suite, indent=2, allow_nan=False) + "\n"
        )
        report["native_assets"] = (
            "reused_and_verified" if a.reuse_prepared else "generated_and_verified"
        )
        report["node_count"] = sum(s["node_count"] for s in report["stages"])

        if a.run:
            report["runtime_inference"] = "failed"
            save()
            execute(
                "mac-numerical",
                [
                    sys.executable,
                    ROOT / "tools/validate_model.py",
                    "--fixtures",
                    fixtures,
                    "--build",
                    build,
                    "--output",
                    out / "mac-results",
                ],
                timeout=7200,
            )
            report["runtime_inference"] = "passed"
        report["completed"] = True
        save()
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        save()
        raise
    print("Evidence:", os.path.relpath(out, ROOT))
    print("Native inference:", report["runtime_inference"])


if __name__ == "__main__":
    main()
