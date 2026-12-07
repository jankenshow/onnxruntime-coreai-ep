#!/usr/bin/env python3
"""Isolate SAM3 stage semantics using DOUBLE ONNX arithmetic and fixed inputs."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment
from tools.common.onnx_numerics import promote_fp64
from tools.sam3.diagnose_sam3 import metrics, read_tensor
from tools.sam3.sam3_reference import (
    load_model,
    register_chunked_attention,
    set_attention,
    fp64_reference,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--diagnosis",
        type=Path,
        required=True,
        help="Same-input files from diagnose_sam3.py",
    )
    parser.add_argument("--build", type=Path, default=Path("build/release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", default="0,7,31")

    args = parser.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    if args.output.exists() or any(not 0 <= x < 32 for x in layers):
        parser.error("New output and layer indices 0..31 required")
    import torch

    torch.set_num_threads(4)

    args.output.mkdir(parents=True)
    model = load_model(args.checkpoint)
    register_chunked_attention(256)
    set_attention(model, "coreai_onnx_chunked")
    report = dict(
        completed=False, kind="diagnostic_DOUBLE_not_product_precision", stages=[]
    )

    def save():
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    def probe(path, manifest, out):
        with out.with_suffix(".log").open("w") as log:
            subprocess.run(
                [
                    str((args.build / "coreai_onnx_probe").resolve()),
                    str(path.resolve()),
                    str(manifest.resolve()),
                    str(out.resolve()),
                ],
                env=runtime_environment(args.build.resolve()),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
        spec = json.loads((out / "outputs.json").read_text())
        report["ort_version"] = spec["ort_version"]
        return read_tensor(out, spec["outputs"][0])

    save()
    with fp64_reference(model), torch.inference_mode():
        set_attention(model, "coreai_onnx_chunked")
        for index in layers:
            name = f"block_{index:02d}"
            directory = args.output / name
            directory.mkdir()
            spec = json.loads(
                (args.diagnosis / name / "prepared-input.json").read_text()
            )
            x = np.array(
                read_tensor(args.diagnosis / name, spec["inputs"][0]), dtype=np.float64
            )
            spec["inputs"][0].update(dtype="float64", data_file="input.bin")
            x.astype("<f8").tofile(directory / "input.bin")
            manifest = directory / "input.json"
            manifest.write_text(json.dumps(spec))

            expected = model.backbone.layers[index](torch.from_numpy(x)).numpy()
            source = onnx.load(args.prepared / "stage-models" / (name + ".onnx"))
            entry = dict(name=name, comparisons={})
            report["stages"].append(entry)

            for analytic in [False, True]:
                label = "analytic_gelu" if analytic else "literal_constants"
                variant, changes = promote_fp64(source, analytic_gelu=analytic)
                path = directory / (label + ".onnx")
                onnx.save(variant, path)
                del variant
                actual = probe(path, manifest, directory / label)
                entry["comparisons"][label] = dict(
                    changes=changes,
                    vs_torch_fp64=metrics(actual, expected, atol=1e-8, rtol=1e-8),
                )
                print(
                    name,
                    label,
                    entry["comparisons"][label]["vs_torch_fp64"]["max_abs_error"],
                    flush=True,
                )
                save()
                del actual
                gc.collect()
            del source, expected
            gc.collect()

    report["completed"] = True
    save()


if __name__ == "__main__":
    main()
