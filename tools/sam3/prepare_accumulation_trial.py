"""Recompile SAM3 vision regions for an FP32 accumulation experiment on the same ONNX."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import (
    runtime_environment,
    stage_external_weight,
    stage_file,
    static_shape,
)
from tools.validation.diagnose_partitions import region_model
from tools.validation.validate_v2 import write
from tools.validation.validation_contract import (
    digest,
    external_locations,
    load_suite,
    require,
    resource,
)


def compile_region(
    graph, region, values, entry, target, model_dir, build, env, layernorm_lowering
):
    inputs = [
        dict(name=n, shape=static_shape(values[n]), dtype="float32")
        for n in entry["graph_inputs"]
    ]
    piece = region_model(graph, region["nodes"], inputs, region["outputs"])
    piece.graph.value_info.extend(
        values[n]
        for node in piece.graph.node
        for n in node.output
        if n in values and n not in entry["graph_outputs"]
    )

    with (
        tempfile.TemporaryDirectory(dir=model_dir.parent) as working,
        tempfile.NamedTemporaryFile(dir=model_dir, suffix=".onnx") as region_file,
    ):
        work = Path(working)
        region_file.write(piece.SerializeToString())
        region_file.flush()
        local = Path(region_file.name)
        subprocess.run(
            [
                build / "coreai_ep_smoke",
                build / "libonnxruntime_providers_coreai.dylib",
                local,
                "--capture",
                work / "ir",
                "--capture-scope",
                "full",
                "--expected-partitions",
                "0",
                "--session-only",
                "1",
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        (snapshot,) = (work / "ir").glob("*.json")
        subprocess.run(
            [
                build / "coreai_ep_compile",
                snapshot,
                target,
                "--catalog",
                work / "entry.json",
                "--softmax-lowering",
                "registered",
                "--fp32-accumulation",
                "blocked",
                "--layernorm-lowering",
                layernorm_lowering,
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        new = json.loads((work / "entry.json").read_text())["entries"][
            region["catalog_key"]
        ]
        boundary = (
            "function",
            "graph_inputs",
            "graph_outputs",
            "input_names",
            "output_names",
        )
        require(
            all(entry[k] == new[k] for k in boundary),
            f"boundary changed for {target.name}",
        )
        return new["sha256"]


def prepare(source, build, output, layernorm_lowering, scope):
    suite, cases = load_suite(source)
    (model,) = suite["models"]
    require(
        model["name"] == "sam3_vision"
        and suite.get("softmax_lowering") == "registered",
        "expected a SAM3 vision v2 fixture with registered Softmax",
    )
    model_path = resource(source, model["model"])
    catalog_path = resource(source, model["catalog"])
    graph = onnx.load(model_path, load_external_data=False)
    values = {
        v.name: v
        for v in [*graph.graph.input, *graph.graph.value_info, *graph.graph.output]
    }
    catalog = json.loads(catalog_path.read_text())
    env = runtime_environment(build)

    require(not output.exists(), "choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        base = Path(scratch)
        fixture = base / "fixture"
        model_dir = fixture / model_path.parent.relative_to(source)
        for location in external_locations(graph):
            stage_external_weight(model_path.parent / location, model_dir / location)
        for path in [
            model_path,
            *(resource(source, t["data_file"]) for c in cases for t in c.run["inputs"]),
        ]:
            dest = fixture / path.relative_to(source)
            if not dest.exists():
                stage_file(path, dest)
        if (source / "SAM3_LICENSE").is_file():
            stage_file(source / "SAM3_LICENSE", fixture / "SAM3_LICENSE")

        receipt = []
        selected = {"Gemm", "MatMul"}
        if layernorm_lowering == "welford":
            selected.add("LayerNormalization")
        for region in sorted(model["regions"], key=lambda r: min(r["nodes"])):
            key = region["catalog_key"]
            entry = catalog["entries"][key]
            asset = (catalog_path.parent / entry["asset"]).resolve()
            target = fixture / asset.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            ops = {graph.graph.node[i].op_type for i in region["nodes"]}
            original_hash = entry["sha256"]
            if asset.name == "stem.aimodel" or (
                scope == "full" and ops.intersection(selected)
            ):
                entry["sha256"] = compile_region(
                    graph,
                    region,
                    values,
                    entry,
                    target,
                    model_dir,
                    build,
                    env,
                    layernorm_lowering,
                )
                region["native_lowering"] = {
                    "fp32_accumulation": "blocked",
                    "layernorm_lowering": layernorm_lowering,
                }
            else:
                for child in asset.rglob("*"):
                    if child.is_file():
                        stage_file(child, target / child.relative_to(asset))

            receipt.append(
                dict(
                    asset=asset.name, original=original_hash, candidate=entry["sha256"]
                )
            )
            print("Prepared", asset.name, flush=True)

        (fixture / model["catalog"]).parent.mkdir(parents=True, exist_ok=True)
        write(fixture / model["catalog"], catalog)
        suite[
            "validation_id"
        ] += f"-{scope}-blocked-{layernorm_lowering}-{digest(receipt)[:12]}"
        write(fixture / "suite.json", suite)

        _, candidate_cases = load_suite(fixture)
        require(
            [c.cpu_identity for c in candidate_cases]
            == [c.cpu_identity for c in cases],
            "ONNX, weights or inputs changed",
        )
        write(fixture / "accumulation-trial.json", receipt)
        fixture.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "build", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--layernorm-lowering", choices=["centered", "welford"], default="centered"
    )
    parser.add_argument(
        "--scope",
        choices=["full", "stem"],
        default="full",
        help="Recompile eligible regions, or change only the input patch embedding.",
    )
    args = parser.parse_args()
    prepare(
        args.fixtures.resolve(),
        args.build.resolve(),
        args.output.resolve(),
        args.layernorm_lowering,
        args.scope,
    )
