"""Compare the original ViT or SAM3 stage sequence with the prepared ONNX, using ORT CPU on both sides."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import onnx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment, static_shape
from tools.fixtures.prepare_vit_validation import MODEL_SHA256
from tools.sam3.sam3_reference import NAMES, PIN
from tools.validation.validate_v2 import (
    ERRORS,
    compare_tensors,
    cpu_baseline,
    environment_info,
    native,
    write,
)
from tools.validation.validation_contract import (
    cpu_input_identity,
    file_hash,
    inline_bytes,
    require,
    resource,
)


def original_sequence(original, name):
    if name == "vit_tiny":
        require(
            file_hash(original) == MODEL_SHA256, "original ViT weight identity mismatch"
        )
        return [original]
    require(name == "sam3_vision", "expected ViT or SAM3 vision")
    report = json.loads((original / "export-report.json").read_text())
    require(
        report["checkpoint_sha256"] == PIN
        and [s["name"] for s in report["stages"]]
        == ["stem", *[f"block_{i:02d}" for i in range(32)], "neck"],
        "expected complete SAM3 vision export",
    )

    paths = []
    for stage in report["stages"]:
        path = resource(original, stage["model"])
        require(file_hash(path) == stage["sha256"], "original stage hash mismatch")
        paths.append(path)
    return paths


def tensor_spec(value, shape):
    require(
        value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT,
        "expected original FP32 tensor",
    )
    return dict(name=value.name, shape=shape, dtype="float32")


def measure(fixtures, original, build, output, cache):
    output.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, stage="onnx_preparation", runs=[], exit_code=2)
    try:
        (model,) = json.loads((fixtures / "suite.json").read_text())["models"]
        name = model["name"]
        paths = original_sequence(original, name)
        # Keep declarations only. Each stage can release its weights before loading the next.
        layouts = []
        for path in paths:
            graph = onnx.load(path, load_external_data=False).graph
            (v,) = graph.input
            layouts.append((v, list(graph.output)))

        names = ["logits"] if name == "vit_tiny" else NAMES
        atol = 1e-5 if name == "vit_tiny" else 1e-3
        require(
            [v.name for v in layouts[-1][1]] == names, "original model output contract"
        )

        env = runtime_environment(build)
        environment = environment_info(build, env)
        report.update(
            model=name,
            original_stage_sha256=[file_hash(p) for p in paths],
            prepared_model_sha256=file_hash(resource(fixtures, model["model"])),
            environment=environment,
            atol=atol,
            rtol=atol,
        )
        require(model["runs"], "no preparation inputs")

        for index, run in enumerate(model["runs"]):
            (feed,) = run["inputs"]
            data = (
                resource(fixtures, feed["data_file"]).read_bytes()
                if "data_file" in feed
                else inline_bytes(feed)
            )
            outputs = [
                dict(name=t["name"], shape=t["shape"], dtype="float32")
                for t in run["outputs"]
            ]
            require([t["name"] for t in outputs] == names, "prepared output contract")
            inputs = [
                dict(name=feed["name"], shape=feed["shape"], dtype="float32", data=data)
            ]

            job = dict(
                schema_version=2, model=model["model"], inputs=inputs, outputs=outputs
            )
            identity = cpu_input_identity(fixtures, job)
            prepared, manifest = cpu_baseline(
                cache, build, fixtures, job, identity, environment, env
            )
            row = dict(
                input_index=index,
                input_sha256=hashlib.sha256(data).hexdigest(),
                prepared_input_identity=identity,
                prepared_baseline_sha256=manifest,
                outputs=[],
            )
            report["runs"].append(row)

            for i, path in enumerate(paths):
                arg, results = layouts[i]
                if i + 1 < len(paths):
                    (result,) = results
                    specs = [tensor_spec(result, static_shape(layouts[i + 1][0]))]
                else:
                    specs = outputs
                shape = static_shape(arg) if i else feed["shape"]
                original_job = dict(
                    schema_version=2,
                    role="onnx_cpu",
                    repeats=1,
                    model=path.name,
                    inputs=[dict(tensor_spec(arg, shape), data=data)],
                    outputs=specs,
                )
                with tempfile.TemporaryDirectory(dir=output) as temporary:
                    stage = Path(temporary) / "stage"
                    obs = native(build, path.parent, original_job, stage, env)
                    require(
                        obs["input_sha256"][arg.name]
                        == hashlib.sha256(data).hexdigest(),
                        "original stage input mismatch",
                    )
                    if i + 1 < len(paths):
                        data = (stage / "tensors/0-0.bin").read_bytes()
                    else:
                        for n, t in enumerate(outputs):
                            file = f"0-{n}.bin"
                            check = compare_tensors(
                                build,
                                prepared / file,
                                stage / "tensors" / file,
                                math.prod(t["shape"]),
                                "numeric",
                                atol,
                                atol,
                            )
                            row["outputs"].append(dict(output=t["name"], **check))
            print(name, index, [t["status"] for t in row["outputs"]], flush=True)

        report["completed"] = True
        report["exit_code"] = int(
            any(t["status"] != "pass" for r in report["runs"] for t in r["outputs"])
        )
    except ERRORS as error:
        report["error"] = str(error)
        print(error, file=sys.stderr)
    finally:
        write(output / "summary.json", report)
    return report["exit_code"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fixtures",
        required=True,
        type=Path,
        help="Prepared model fixture with FP32 feeds",
    )
    p.add_argument(
        "--original",
        required=True,
        type=Path,
        help="Original ViT ONNX or SAM3 stage export directory",
    )
    p.add_argument("--build", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--baseline-cache", type=Path)
    a = p.parse_args()
    raise SystemExit(
        measure(
            a.fixtures.resolve(),
            a.original.resolve(),
            a.build.resolve(),
            a.output,
            a.baseline_cache or a.output / "baselines",
        )
    )
