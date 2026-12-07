"""Prepare a v2 CPU baseline fixture from a combined SAM3 vision ONNX and FP32 feeds."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import onnx
from google.protobuf.message import DecodeError

from tools.common.model_support import static_shape, stage_file
from tools.sam3.sam3_reference import NAMES
from tools.validation.validation_contract import external_locations, require, resource


def prepare(model_path, inputs, output):
    require(not output.exists(), f"Output already exists: {output}")
    model = onnx.load(model_path, load_external_data=False)
    graph = model.graph
    require(
        [v.name for v in graph.input] == ["pixel_values"],
        "Expected SAM3 vision input pixel_values",
    )
    require(
        sorted(v.name for v in graph.output) == sorted(NAMES),
        "Expected all nine SAM3 vision outputs",
    )

    def spec(value):
        require(
            value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT,
            f"Expected FP32 tensor: {value.name}",
        )
        return dict(name=value.name, dtype="float32", shape=static_shape(value))

    feed = spec(graph.input[0])
    outputs = [spec(value) for value in graph.output]
    require(
        inputs and len({p.stem for p in inputs}) == len(inputs),
        "Input file stems must be unique",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "fixture"
        model_dir = root / "models"
        stage_file(model_path, model_dir / model_path.name)
        for name in external_locations(model):
            source = resource(model_path.parent, name)
            target = (model_dir / name).resolve()
            require(
                target.is_relative_to(model_dir.resolve()),
                "External weights outside model directory",
            )
            stage_file(source, target)

        runs = []
        for path in inputs:
            require(
                path.is_file() and path.stat().st_size == math.prod(feed["shape"]) * 4,
                f"FP32 input size mismatch: {path.name}",
            )
            name = Path("data") / path.name
            stage_file(path, root / name)
            runs.append(
                dict(
                    input_id=path.stem,
                    inputs=[dict(feed, data_file=name.as_posix())],
                    outputs=outputs,
                )
            )

        entry = dict(name="sam3_vision", model=f"models/{model_path.name}", runs=runs)
        suite = dict(
            schema_version=2,
            purpose="cpu_baseline",
            reference_role="onnx_cpu",
            validation_id="sam3-vision-fp32-cpu-v2",
            models=[entry],
        )

        (root / "suite.json").write_text(json.dumps(suite, indent=2) + "\n")
        root.rename(output)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Combined ONNX with its external weights alongside",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Preprocessed little-endian FP32 tensors",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New fixture directory"
    )
    args = parser.parse_args(argv)
    try:
        prepare(args.model, args.inputs, args.output)
    except (ValueError, OSError, DecodeError) as error:
        parser.error(str(error))
    print("Prepared ORT CPU fixture:", args.output)
