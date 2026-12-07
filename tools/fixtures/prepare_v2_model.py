"""Prepare v2 product runs from the inputs, ONNX and verified assets in a prepared fixture."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import onnx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import static_shape, stage_file
from tools.validation.validation_contract import (
    cpu_input_identity,
    external_locations,
    file_hash,
    load_suite,
    require,
    resource,
)


def prepare(source, name, destination, preparation=None):
    require(not destination.exists(), "output exists")
    old = json.loads((source / "suite.json").read_text())
    require(old.get("schema_version") == 1, "expected a prepared v1 fixture")
    (model,) = [m for m in old["models"] if m["name"] == name]
    path = resource(source, model["model"])
    graph = onnx.load(path, load_external_data=False)
    cp = resource(source, model["catalog"])
    catalog = json.loads(cp.read_text())
    values = {
        v.name: v
        for v in [*graph.graph.input, *graph.graph.value_info, *graph.graph.output]
    }
    producer = {
        out: i for i, node in enumerate(graph.graph.node) for out in node.output if out
    }
    initializers = {t.name for t in graph.graph.initializer}
    named = {r["key"]: r["node_outputs"] for r in catalog.get("regions", [])}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "fixture"
        root.mkdir()

        def stage(file):
            target = root / file.relative_to(source)
            if not target.exists():
                stage_file(file, target)

        stage(path)
        for loc in external_locations(graph):
            stage(resource(source, str(Path(model["model"]).parent / loc)))
        stage(cp)
        if (source / "SAM3_LICENSE").is_file():
            stage(source / "SAM3_LICENSE")

        regions = []
        mixed = name == "mixed"
        for i, (key, entry) in enumerate(catalog["entries"].items()):
            asset = (cp.parent / entry["asset"]).resolve()
            require(
                asset.is_relative_to(source) and asset.is_dir(), "invalid asset path"
            )
            for f in asset.rglob("*"):
                if f.is_file():
                    stage(f)

            def specs(names):
                return [
                    dict(name=n, dtype="float32", shape=static_shape(values[n]))
                    for n in names
                ]

            outs = entry["graph_outputs"]
            if mixed:
                indexes = [producer[outs[0]]]
                node = graph.graph.node[indexes[0]]
                require(
                    node.op_type == "Add" and list(node.output) == outs,
                    "expected a single Add partition",
                )
                # Cut the original ONNX at its own node inputs. Replay must not derive the CPU graph from the asset.
                ins = list(dict.fromkeys(node.input))
                local = f"reference-{i}.onnx"
                onnx.utils.extract_model(str(path), str(root / local), ins, outs)
                extra = dict(reference_model=local, inputs=specs(ins))
            else:
                indexes = (
                    sorted({producer[n] for n in named[key]})
                    if named
                    else list(range(len(graph.graph.node)))
                )
                extra = {}

            nodes = [graph.graph.node[j] for j in indexes]
            consumed = {n for node in nodes for n in node.input if n}
            produced = {n for node in nodes for n in node.output}
            require(
                set(entry["graph_inputs"]) == consumed - produced - initializers,
                f"catalog inputs differ from ONNX partition {i}",
            )
            regions.append(
                dict(
                    id=f"region-{i}",
                    catalog_key=key,
                    nodes=indexes,
                    outputs=specs(outs),
                    **extra,
                )
            )

        runs = []
        for i, r in enumerate(model["runs"]):
            feeds = []
            for t in r["inputs"]:
                feed = dict(name=t["name"], dtype="float32", shape=t["shape"])
                if "data_file" in t:
                    stage(resource(source, t["data_file"]))
                    feed["data_file"] = t["data_file"]
                else:
                    feed["data"] = t["data"]
                feeds.append(feed)
            runs.append(
                dict(
                    input_id=str(i),
                    repeats=2,
                    inputs=feeds,
                    outputs=[
                        dict(name=t["name"], dtype="float32", shape=t["shape"])
                        for t in r["outputs"]
                    ],
                )
            )

        real_model = name in ("vit_tiny", "sam3_vision")
        output_model = dict(
            name=name,
            model=model["model"],
            catalog=model["catalog"],
            regions=regions,
            runs=runs,
            scope="mixed" if mixed else "full",
            profile_id="fp32-model-v1" if real_model else "fp32-small-v1",
        )
        suite = dict(
            schema_version=2,
            validation_id=old.get("validation_id", name) + "-product-v2",
            reference_role="onnx_cpu",
            models=[output_model],
            asset_source="precompiled_catalog",
        )
        if name == "sam3_vision":
            require(
                old.get("softmax_lowering") == "registered",
                "expected registered SAM3 Softmax assets",
            )
            suite["softmax_lowering"] = "registered"

        if real_model:
            require(
                preparation is not None,
                "real models require a passing --preparation report",
            )
            report = json.loads(preparation.read_text())
            atol = 1e-5 if name == "vit_tiny" else 1e-3
            require(
                report["stage"] == "onnx_preparation"
                and report["completed"]
                and report["exit_code"] == 0
                and report["model"] == name
                and report["prepared_model_sha256"] == file_hash(path)
                and report["atol"] == report["rtol"] == atol
                and len(report["runs"]) == len(runs),
                "preparation comparison missing or failed",
            )
            for run, row in zip(runs, report["runs"]):
                require(
                    row["prepared_input_identity"]
                    == cpu_input_identity(root, dict(run, model=model["model"]))
                    and [t["output"] for t in row["outputs"]]
                    == [t["name"] for t in run["outputs"]]
                    and all(t["status"] == "pass" for t in row["outputs"]),
                    "preparation input/outputs mismatch",
                )
            suite["preparation_sha256"] = file_hash(preparation)

        load_suite(root, suite=suite)
        (root / "suite.json").write_text(json.dumps(suite) + "\n")
        root.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument(
        "--model", required=True, choices=["mixed", "vit_tiny", "sam3_vision"]
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--preparation",
        type=Path,
        help="ORT CPU comparison summary for the same original/prepared model and feeds",
    )
    a = p.parse_args()
    prepare(a.fixtures.resolve(), a.model, a.output, a.preparation)
