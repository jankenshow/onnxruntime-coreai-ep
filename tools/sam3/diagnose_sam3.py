#!/usr/bin/env python3
"""Host-only PyTorch/ONNX SAM3 operator and stage numerical diagnosis."""
import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment
from tools.sam3.sam3_images import digest
from tools.sam3.sam3_reference import (
    load_model,
    NAMES,
    PIN,
    register_chunked_attention,
    set_attention,
)


def metrics(actual, expected, atol=1e-3, rtol=1e-3):
    if np.shape(actual) != np.shape(expected):
        raise ValueError("Comparison shape mismatch")
    a = np.asarray(actual).astype(np.float64).reshape(-1)
    b = np.asarray(expected).astype(np.float64).reshape(-1)
    if not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite or empty diagnostic tensor")

    delta = np.abs(a - b)
    allowed = atol + rtol * np.abs(b)
    invalid = ~np.isfinite(a) | ~np.isfinite(b)
    failed = (delta > allowed) | invalid
    index = int(np.argmax(delta / allowed))
    return dict(
        elements=a.size,
        failed_elements=int(failed.sum()),
        nonfinite_elements=int(invalid.sum()),
        passed=not bool(failed.any()),
        max_abs_error=float(delta.max()),
        rms_error=float(np.sqrt(np.mean((a - b) ** 2))),
        max_tolerance_ratio=float(np.max(delta / allowed)),
        worst_ratio=dict(index=index, actual=float(a[index]), expected=float(b[index])),
        atol=atol,
        rtol=rtol,
    )


def read_tensor(root, tensor):
    if tensor["dtype"] not in ["float32", "float64"]:
        raise ValueError("Diagnostic tensors must be float32 or float64")
    return np.memmap(
        root / tensor["data_file"],
        dtype="<f4" if tensor["dtype"] == "float32" else "<f8",
        mode="r",
    ).reshape(tensor["shape"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--prepared",
        type=Path,
        required=True,
        help="Existing source and prepared stage models",
    )
    parser.add_argument(
        "--export",
        type=Path,
        required=True,
        help="Original unprepared ONNX stage export",
    )
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path("build/release"))
    parser.add_argument(
        "--output", type=Path, required=True, help="New evidence directory"
    )
    parser.add_argument("--run-index", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--profiles-only", action="store_true", help="Skip per-stage ONNX probes"
    )

    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    if args.threads < 1:
        parser.error("Positive --threads required")

    suite = json.loads((args.fixtures / "suite.json").read_text())
    case = suite["models"][0]
    if not 0 <= args.run_index < len(case["runs"]):
        parser.error("Invalid --run-index")
    if (
        suite.get("model_sha256") != PIN
        or len(case.get("pipeline", [])) != 34
        or case["runs"][args.run_index]["inputs"][0]["shape"] != [1, 3, 1008, 1008]
    ):
        parser.error("Expected pinned SAM3 1008 FP32 fixture with all 34 stages")

    exported = json.loads((args.export / "export-report.json").read_text())
    prepared = json.loads((args.prepared / "prepare-report.json").read_text())
    if exported.get("checkpoint_sha256") != PIN or prepared.get("model_sha256") != PIN:
        parser.error("Export/prepared checkpoint identity differs")
    import torch

    torch.set_num_threads(args.threads)

    args.output.mkdir(parents=True)
    report = dict(
        completed=False,
        validation_id=suite["validation_id"],
        run=args.run_index,
        profiles={},
        stages=[],
        model_sha256=PIN,
        torch_version=importlib.metadata.version("torch"),
        threads=args.threads,
        input_sha256=digest(
            args.fixtures / case["runs"][args.run_index]["inputs"][0]["data_file"]
        ),
    )

    def save():
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    def checks(outputs):
        return [
            dict(
                name=name,
                **metrics(
                    t.detach().float().numpy(), read_tensor(args.fixtures, expected)
                ),
            )
            for name, t, expected in zip(NAMES, outputs, run["outputs"])
        ]

    def probe(model, manifest, destination):
        with destination.with_suffix(".log").open("w") as log:
            subprocess.run(
                [
                    str((args.build / "coreai_onnx_probe").resolve()),
                    str(model.resolve()),
                    str(manifest.resolve()),
                    str(destination.resolve()),
                ],
                env=runtime_environment(args.build.resolve()),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
        spec = json.loads((destination / "outputs.json").read_text())
        report["ort_version"] = spec["ort_version"]
        return [read_tensor(destination, t) for t in spec["outputs"]]

    save()
    try:
        run = case["runs"][args.run_index]
        x = torch.from_numpy(np.array(read_tensor(args.fixtures, run["inputs"][0])))
        model = load_model(args.checkpoint)
        register_chunked_attention(256)
        with torch.inference_mode():
            for backend in ["sdpa", "coreai_onnx_chunked"]:
                set_attention(model, backend)
                t0 = time.monotonic()
                result = model(x)
                outputs = (
                    result.last_hidden_state,
                    *result.fpn_hidden_states,
                    *result.fpn_position_encoding,
                )
                report["profiles"][backend] = dict(
                    seconds=time.monotonic() - t0, vs_fp64_fixture=checks(outputs)
                )
                for name, tensor in zip(NAMES, outputs):
                    tensor.numpy().astype("<f4", copy=False).tofile(
                        args.output / f"{backend}-{name}.bin"
                    )
                del result, outputs
                save()
                gc.collect()
                print(
                    "PyTorch FP32",
                    backend,
                    "failed elements",
                    sum(
                        c["failed_elements"]
                        for c in report["profiles"][backend]["vs_fp64_fixture"]
                    ),
                    flush=True,
                )

            if not args.profiles_only:
                # Each ONNX layer receives the identical PyTorch FP32 layer input.
                # Upstream accumulated differences cannot contaminate this comparison.
                set_attention(model, "coreai_onnx_chunked")
                current = x
                modules = [
                    (
                        "stem",
                        lambda z: model.backbone.layer_norm(
                            model.backbone.embeddings(z).reshape(1, 72, 72, 1024)
                        ),
                    )
                ] + [
                    (f"block_{i:02d}", layer)
                    for i, layer in enumerate(model.backbone.layers)
                ]
                for stage_index, (name, module) in enumerate(modules):
                    print("same-input layer", name, flush=True)
                    directory = args.output / name
                    directory.mkdir()
                    source = directory / "input.bin"
                    current.numpy().astype("<f4", copy=False).tofile(source)
                    expected = module(current)
                    original_path = args.export / "models" / (name + ".onnx")
                    prepared_path = args.prepared / "stage-models" / (name + ".onnx")
                    original_sha = digest(original_path)
                    prepared_sha = digest(prepared_path)
                    if original_sha != next(
                        t["sha256"] for t in exported["stages"] if t["name"] == name
                    ):
                        raise ValueError("Original stage checksum mismatch")
                    if prepared_sha != next(
                        t["model_sha256"]
                        for t in prepared["stages"]
                        if t["name"] == name
                    ):
                        raise ValueError("Prepared stage checksum mismatch")
                    manifest = directory / "input.json"
                    manifest.write_text(
                        json.dumps(
                            dict(
                                inputs=[
                                    dict(
                                        name="input",
                                        shape=list(current.shape),
                                        dtype="float32",
                                        data_file="input.bin",
                                    )
                                ],
                                outputs=["output"],
                            )
                        )
                    )
                    original = probe(original_path, manifest, directory / "original")
                    stage = case["pipeline"][stage_index]
                    prepared_manifest = directory / "prepared-input.json"
                    prepared_manifest.write_text(
                        json.dumps(
                            dict(
                                inputs=[
                                    dict(
                                        name=stage["inputs"][0],
                                        shape=list(current.shape),
                                        dtype="float32",
                                        data_file="input.bin",
                                    )
                                ],
                                outputs=[stage["outputs"][0]["name"]],
                            )
                        )
                    )
                    prepared_outputs = probe(
                        prepared_path, prepared_manifest, directory / "prepared"
                    )
                    entry = dict(
                        name=name,
                        original_sha256=original_sha,
                        prepared_sha256=prepared_sha,
                        original_vs_torch=metrics(original[0], expected.numpy()),
                        prepared_vs_torch=metrics(
                            prepared_outputs[0], expected.numpy()
                        ),
                        prepared_vs_original=metrics(prepared_outputs[0], original[0]),
                    )
                    report["stages"].append(entry)
                    save()
                    current = expected
                    del original, prepared_outputs
                    gc.collect()
        report["completed"] = True
        save()
    except BaseException:
        report["error"] = traceback.format_exc()
        save()
        raise
    print("Evidence:", args.output)


if __name__ == "__main__":
    main()
