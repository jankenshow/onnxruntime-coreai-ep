"""Build four native assets for a fork, join and a public intermediate output."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import onnx
from onnx import TensorProto, helper

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment
from tools.validation.validation_contract import load_suite, require


def prepare(build, destination):
    shape = [2, 3]
    stages = [
        ("Add", ["x", "w"], "a"),
        ("Mul", ["a", "w"], "b"),
        ("Sub", ["a", "w"], "c"),
        ("Add", ["b", "c"], "y"),
    ]

    def spec(name):
        return dict(name=name, dtype="float32", shape=shape)

    nodes = [helper.make_node(op, ins, [out]) for op, ins, out in stages]

    def infos(names):
        return [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in names
        ]

    graph = helper.make_graph(
        nodes,
        "fork_join",
        infos(["x", "w"]),
        infos(["y", "b"]),
        value_info=infos(["a", "c"]),
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), "output exists")
    env = runtime_environment(build)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "fixture"
        root.mkdir()
        original = root / "branch.onnx"
        onnx.save(model, original)

        catalog = root / "catalog.json"
        named, regions = [], []
        for i, (_, ins, out) in enumerate(stages):
            local = Path(temp) / f"{out}.onnx"
            capture = Path(temp) / out
            piece = helper.make_graph([nodes[i]], out, infos(ins), infos([out]))
            onnx.save(
                helper.make_model(
                    piece, ir_version=model.ir_version, opset_imports=model.opset_import
                ),
                local,
            )
            subprocess.run(
                [
                    build / "coreai_ep_smoke",
                    build / "libonnxruntime_providers_coreai.dylib",
                    local,
                    "--capture",
                    capture,
                    "--capture-scope",
                    "full",
                    "--expected-partitions",
                    "0",
                    "--session-only",
                    "1",
                ],
                check=True,
                env=env,
            )

            (snapshot,) = capture.glob("*.json")
            subprocess.run(
                [
                    build / "coreai_ep_compile",
                    snapshot,
                    root / (out + ".aimodel"),
                    "--catalog",
                    catalog,
                ],
                check=True,
                env=env,
            )

            keys = set(json.loads(catalog.read_text())["entries"])
            (key,) = keys.difference(r["key"] for r in named)
            named.append(dict(key=key, node_outputs=[out]))
            regions.append(
                dict(id=out, catalog_key=key, nodes=[i], outputs=[spec(out)])
            )
        document = json.loads(catalog.read_text())
        catalog.write_text(json.dumps(dict(document, regions=named)) + "\n")

        feeds = [
            dict(spec("x"), data=[1, 2, 3, -1, -2, -3]),
            dict(spec("w"), data=[2, 1, 3, 4, 0, 5]),
        ]
        run = dict(
            input_id="signed", repeats=2, inputs=feeds, outputs=[spec("y"), spec("b")]
        )
        fixture = dict(
            name="branch",
            model=original.name,
            catalog=catalog.name,
            scope="full",
            regions=regions[::-1],
            profile_id="fp32-small-v1",
            runs=[run],
        )
        suite = dict(
            schema_version=2,
            validation_id="fp32-fork-join-v2",
            reference_role="onnx_cpu",
            asset_source="precompiled_catalog",
            models=[fixture],
        )

        load_suite(root, suite=suite)
        (root / "suite.json").write_text(json.dumps(suite, indent=2) + "\n")
        root.rename(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prepare(a.build.resolve(), a.output.resolve())
