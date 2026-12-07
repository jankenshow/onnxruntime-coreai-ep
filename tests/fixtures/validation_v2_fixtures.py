"""Create small v2 acceptance fixtures. Optionally include the native Add asset from iOS preparation."""
import argparse
import json
from pathlib import Path
import shutil

import onnx
from onnx import helper as h, TensorProto


def tensor(name, shape, data=None):
    spec = dict(name=name, shape=shape, dtype="float32")
    if data is not None:
        spec["data"] = data
    return spec


def defaults(root):
    x = tensor("x", [1], [2.0])
    w = tensor("w", [1], [4.0])
    y = tensor("y", [1])

    def info(n):
        return h.make_tensor_value_info(n, TensorProto.FLOAT, [1])

    graph = h.make_graph(
        [h.make_node("Add", ["x", "w"], ["y"], name="overridable_add")],
        "defaults",
        [info("x"), info("w")],
        [info("y")],
        [h.make_tensor("w", TensorProto.FLOAT, [1], [1.0])],
    )
    onnx.save(
        h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]),
        root / "defaults.onnx",
    )
    (root / "catalog.json").write_text(json.dumps({"schema_version": 2, "entries": {}}))

    runs = [
        dict(input_id=label, inputs=feed, outputs=[y], repeats=2)
        for label, feed in (("default", [x]), ("override", [x, w]))
    ]
    return dict(
        name="defaults",
        model="defaults.onnx",
        catalog="catalog.json",
        scope="fallback",
        profile_id="fp32-small-v1",
        regions=[],
        runs=runs,
    )


def generate(root, prepared=None):
    root.mkdir(parents=True, exist_ok=False)
    models = [defaults(root)]
    if prepared:
        catalog = prepared / "catalogs/add.json"
        entries = json.loads(catalog.read_text())["entries"]
        if len(entries) != 1:
            raise ValueError("Expected one prepared Add asset")
        key, entry = next(iter(entries.items()))
        source_asset = (catalog.parent / entry["asset"]).resolve()
        if not source_asset.is_relative_to(prepared.resolve()):
            raise ValueError("Prepared asset is outside fixture directory")
        shutil.copytree(source_asset, root / "add.aimodel")
        shutil.copyfile(prepared / "models/add.onnx", root / "add.onnx")
        (root / "add.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "entries": {key: dict(entry, asset="add.aimodel")},
                }
            )
        )

        y = tensor("y", [2, 3])
        run = dict(
            input_id="ones",
            repeats=2,
            inputs=[tensor(n, [2, 3], [1.0] * 6) for n in ("x", "w")],
            outputs=[y],
        )
        models.append(
            dict(
                name="add",
                model="add.onnx",
                catalog="add.json",
                scope="full",
                profile_id="fp32-small-v1",
                regions=[dict(id="add", catalog_key=key, nodes=[0], outputs=[y])],
                runs=[run],
            )
        )

    suite = dict(
        schema_version=2,
        validation_id="small-fp32-contract-v2",
        reference_role="onnx_cpu",
        models=models,
    )
    (root / "suite.json").write_text(json.dumps(suite, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prepared",
        type=Path,
        help="Prepared iOS fixtures containing models/add.onnx and catalogs/add.json",
    )
    args = parser.parse_args()
    generate(args.output, args.prepared)
