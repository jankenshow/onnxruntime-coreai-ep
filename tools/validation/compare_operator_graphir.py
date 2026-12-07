"""Check the reader's MatMul, Gemm and Softmax snapshots against their source ONNX on ORT CPU."""
import argparse
import json
import math
from pathlib import Path
import sys

import onnx
from onnx import helper

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment
from tools.validation.validate_v2 import (
    ERRORS,
    compare_tensors,
    environment_info,
    native,
    write,
)
from tools.validation.validation_contract import file_hash, require, resource


def reconstruct(snapshot):
    """Independent ONNX writer for single-node, standard-domain FP32 operator probes."""
    require(
        snapshot["schema_version"] == 1 and snapshot["opset"] == 17,
        "unexpected GraphIR version",
    )
    (spec,) = snapshot["nodes"]
    require(
        spec["domain"] == "" and spec["op"] in ("MatMul", "Gemm", "Softmax"),
        "unsupported operator probe",
    )
    require(
        spec["schema"] == onnx.defs.get_schema(spec["op"], 17).since_version,
        "operator schema mismatch",
    )

    declarations = {}
    weights = []
    for name, value in snapshot["values"].items():
        require(
            value["dtype"] == onnx.TensorProto.FLOAT and not value["overridable"],
            "expected fixed FP32",
        )
        shape = value["shape"]
        declarations[name] = helper.make_tensor_value_info(name, value["dtype"], shape)
        if value["constant"]:
            weights.append(
                helper.make_tensor(
                    name,
                    value["dtype"],
                    shape,
                    bytes.fromhex(value["data_hex"]),
                    raw=True,
                )
            )
        else:
            require(not value["data_hex"], "unexpected data in a runtime value")

    node = helper.make_node(
        spec["op"], spec["inputs"], spec["outputs"], **spec["attributes"]
    )
    graph = helper.make_graph(
        [node],
        "reader_check",
        [declarations[n] for n in snapshot["inputs"]],
        [declarations[n] for n in snapshot["outputs"]],
        weights,
    )
    result = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]
    )
    onnx.checker.check_model(result)
    return result


def signature(model):
    graph = model.graph
    (node,) = graph.node
    schema = onnx.defs.get_schema(
        node.op_type, model.opset_import[0].version, node.domain
    )
    attrs = {
        k: helper.get_attribute_value(a.default_value)
        for k, a in schema.attributes.items()
        if a.default_value.type != onnx.AttributeProto.UNDEFINED
    }
    attrs.update({a.name: helper.get_attribute_value(a) for a in node.attribute})

    def declarations(items):
        return {v.name: v.type.SerializeToString() for v in items}

    return (
        [(d.domain, d.version) for d in model.opset_import],
        node.domain,
        node.op_type,
        list(node.input),
        list(node.output),
        attrs,
        declarations(graph.input),
        declarations(graph.output),
        {
            v.name: (list(v.dims), v.data_type, onnx.numpy_helper.to_array(v).tobytes())
            for v in graph.initializer
        },
    )


def measure(fixtures, captures, build, output):
    output.mkdir(parents=True, exist_ok=False)
    report = dict(stage="graphir_reader", comparisons=[], completed=False, exit_code=2)
    try:
        suite = json.loads((fixtures / "suite.json").read_text())
        require(
            suite.get("validation_id") == "fp32-operator-precision-v2",
            "expected precision suite",
        )

        env = runtime_environment(build)
        report["environment"] = environment_info(build, env)
        seen = set()
        for model in suite["models"]:
            source = resource(fixtures, model["model"])
            if (
                source in seen
            ):  # The two Softmax lowerings share the same input GraphIR.
                continue
            seen.add(source)
            (captured,) = (captures / source.stem).glob("*.json")
            rebuilt = reconstruct(json.loads(captured.read_text()))
            require(
                signature(onnx.load(source)) == signature(rebuilt),
                "GraphIR structure mismatch: " + source.name,
            )

            directory = output / source.stem
            directory.mkdir()
            rebuilt_file = directory / "reconstructed.onnx"
            onnx.save(rebuilt, rebuilt_file)
            for index, run in enumerate(model["runs"]):
                row = dict(
                    operator=source.stem,
                    input_id=run["input_id"],
                    original_sha256=file_hash(source),
                    graphir_sha256=file_hash(captured),
                    reconstructed_sha256=file_hash(rebuilt_file),
                    outputs=[],
                )
                report["comparisons"].append(row)
                observed = []
                for role, path in (("original", source), ("graphir", rebuilt_file)):
                    job = dict(
                        schema_version=2,
                        role="onnx_cpu",
                        repeats=1,
                        inputs=run["inputs"],
                        outputs=run["outputs"],
                        model=path.name,
                    )
                    folder = directory / str(index) / role
                    obs = native(build, path.parent, job, folder, env)
                    observed.append((folder / "tensors", obs["input_sha256"]))
                (original, feeds), (actual, other) = observed
                require(feeds == other, "different executed inputs")
                row["input_sha256"] = feeds
                for i, spec in enumerate(run["outputs"]):
                    name = f"0-{i}.bin"
                    check = compare_tensors(
                        build,
                        actual / name,
                        original / name,
                        math.prod(spec["shape"]),
                        "bits",
                        0.0,
                        0.0,
                    )
                    row["outputs"].append(dict(output=spec["name"], **check))

        require(
            {p.stem for p in seen} == {"batch_matmul", "gemm", "softmax"},
            "incomplete operator suite",
        )
        report["completed"] = True
        report["exit_code"] = int(
            any(
                t["status"] != "pass"
                for r in report["comparisons"]
                for t in r["outputs"]
            )
        )
    except ERRORS as error:
        report["error"] = str(error)
        print(error, file=sys.stderr)
    finally:
        write(output / "summary.json", report)
    print("GraphIR comparison exit", report["exit_code"], output / "summary.json")
    return report["exit_code"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    raise SystemExit(
        measure(a.fixtures.resolve(), a.captures.resolve(), a.build.resolve(), a.output)
    )
