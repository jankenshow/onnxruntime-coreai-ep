#!/usr/bin/env python3
"""Build real-photo FP32 fixtures using unchanged, verified SAM3 native assets."""
import argparse
import copy
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.sam3.sam3_images import RECIPE, corpus, digest, preprocess
from tools.sam3.sam3_reference import (
    PIN,
    NAMES,
    fp64_reference,
    load_model,
    output_tensors,
    register_chunked_attention,
    set_attention,
)

SOURCE_ID = "sam3-vision-fp32-1008-q256-gemm-ref64-v3-registered-softmax-v1"


def relative_file(root, value):
    path = root / value
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Resource outside fixture directory")
    return path


def asset_digest(asset):
    if asset.is_symlink() or not asset.is_dir():
        raise ValueError("Expected regular native asset directory")
    index = []
    for path in sorted(asset.rglob("*")):
        if path.is_symlink():
            raise ValueError("Asset symlinks unsupported")
        if path.is_file():
            index.append([path.relative_to(asset).as_posix(), digest(path)])
    return hashlib.sha256(
        json.dumps(index, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def verify_source(prepared):
    report = json.loads((prepared / "prepare-report.json").read_text())
    root = prepared / "fixtures"
    suite = json.loads((root / "suite.json").read_text())
    if (
        not report.get("completed")
        or not report.get("full_encoder")
        or report.get("model_sha256") != PIN
    ):
        raise ValueError("Complete prepared pinned SAM3 required")
    if suite.get("validation_id") != SOURCE_ID or suite.get("model_sha256") != PIN:
        raise ValueError(
            "Expected accepted FP32 1008/q256/Gemm/registered-Softmax source"
        )
    if suite.get("reference_crosscheck") != "passed" or len(suite["models"]) != 1:
        raise ValueError("Expected cross-checked full encoder source")

    model = suite["models"][0]
    if len(model["pipeline"]) != 34 or model["expected_partitions"] != 34:
        raise ValueError("Expected all 34 encoder stages")
    combined = report["combined"]
    if digest(relative_file(root, model["model"])) != combined["model_sha256"]:
        raise ValueError("Full ONNX checksum mismatch")
    if digest(root / "models/sam3-vision-weights.bin") != combined["weights_sha256"]:
        raise ValueError("Full ONNX external weights checksum mismatch")

    catalog_path = relative_file(root, model["catalog"])
    catalog = json.loads(catalog_path.read_text())
    entries = catalog["entries"]
    if len(entries) != 34:
        raise ValueError("Expected 34 native catalog entries")
    verified = set()
    for entry in entries.values():
        asset = relative_file(
            root, (catalog_path.parent / entry["asset"]).relative_to(root).as_posix()
        )
        if asset_digest(asset) != entry["sha256"]:
            raise ValueError("Native asset checksum mismatch: " + asset.name)
        verified.add(asset.resolve())
    if {
        relative_file(root, stage["asset"]).resolve() for stage in model["pipeline"]
    } != verified:
        raise ValueError("Direct pipeline and catalog assets differ")
    return suite, combined


def copy_resources(source, destination):
    for directory in ("models", "assets", "catalogs"):
        shutil.copytree(source / directory, destination / directory)
    if (source / "SAM3_LICENSE").exists():
        shutil.copyfile(source / "SAM3_LICENSE", destination / "SAM3_LICENSE")


def main():
    if sys.argv[1:2] == ["from-onnx"]:
        from tools.sam3.cpu_fixture import main as prepare_cpu_fixture

        return prepare_cpu_fixture(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="For v2 CPU baselines, use from-onnx --help."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="User-prepared pinned SAM3 directory",
    )
    parser.add_argument(
        "--prepared",
        type=Path,
        required=True,
        help="Complete registered-Softmax prepared source (parent of fixtures)",
    )
    parser.add_argument(
        "--images",
        type=Path,
        required=True,
        help="Verified astronaut/chelsea/coffee PNG corpus directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("build/sam3-vision-real-images"),
        help="New output directory",
    )
    parser.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new --output")
    if args.threads < 1:
        parser.error("Positive --threads required")
    images = corpus(args.images)
    suite, combined = verify_source(args.prepared)
    import numpy as np
    import torch
    from PIL import Image
    from transformers.models.sam3.image_processing_sam3 import Sam3ImageProcessor

    torch.set_num_threads(args.threads)
    versions = {
        name: importlib.metadata.version(name)
        for name in [
            "torch",
            "torchvision",
            "transformers",
            "safetensors",
            "numpy",
            "Pillow",
        ]
    }
    for name, expected in dict(
        torch="2.9.0",
        torchvision="0.24.0",
        transformers="5.9.0",
        safetensors="0.8.0",
        numpy="2.4.6",
        Pillow="13.0.0",
    ).items():
        if versions[name].split("+")[0] != expected:
            parser.error("Reference environment version mismatch: " + name)

    identity = dict(
        source_validation_id=suite["validation_id"],
        images=images,
        preprocessing=RECIPE,
        versions=versions,
    )
    suffix = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    validation_id = "sam3-vision-real-rgb-fp32-v1-" + suffix

    args.output.mkdir(parents=True)
    fixtures = args.output / "fixtures"
    fixtures.mkdir()
    data = fixtures / "data"
    data.mkdir()
    report = dict(
        completed=False,
        runtime_inference="not_run",
        validation_id=validation_id,
        model_sha256=PIN,
        config_sha256=digest(args.checkpoint / "config.json"),
        reference_precision="float64",
        reference_storage="float32",
        reference_method="fp64-sdpa-crosschecked-explicit-attention-v1",
        reference_crosscheck_atol=1e-8,
        reference_crosscheck_rtol=1e-8,
        provenance=identity,
        combined=combined,
        images=[],
    )

    def save():
        (args.output / "prepare-report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    def tensor_file(tensor, name, filename):
        value = tensor.detach().cpu().float().numpy().astype("<f4", copy=False)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite reference tensor: " + name)
        path = data / filename
        value.tofile(path)
        return dict(
            name=name,
            shape=list(value.shape),
            dtype="float32",
            data_file=path.relative_to(fixtures).as_posix(),
            sha256=digest(path),
        )

    save()
    try:
        processor = Sam3ImageProcessor()
        inputs = []
        for photo in images:
            with Image.open(args.images / photo["file"]) as image:
                x, rgb = preprocess(image)
                official = processor(images=rgb, return_tensors="pt")["pixel_values"]
                torch.testing.assert_close(x, official, atol=0, rtol=0, equal_nan=False)
                inputs.append(x)
                report["images"].append(
                    dict(
                        photo,
                        original_size=list(rgb.size),
                        preprocessing_exact_match=True,
                        preprocessing_max_abs_error=0,
                        input=tensor_file(
                            x, "pixel_values", photo["file"] + "-input.bin"
                        ),
                    )
                )
        save()
        print(
            "PASS preprocessing: all three images exactly match Sam3ImageProcessor",
            flush=True,
        )

        model = load_model(args.checkpoint)
        report["vision_parameter_count"] = sum(t.numel() for t in model.parameters())
        register_chunked_attention(256)
        runs = []
        with fp64_reference(model), torch.inference_mode():
            for run, (x, photo) in enumerate(zip(inputs, report["images"])):
                print("FP64 reference", run, photo["file"], flush=True)
                start = time.monotonic()
                set_attention(model, "sdpa")
                baseline = output_tensors(model(x.double()))
                # Save before the explicit route to bound simultaneous FP64 outputs.
                outputs = [
                    tensor_file(t, name, f"{run}-{name}.bin")
                    for name, t in zip(NAMES, baseline)
                ]
                set_attention(model, "coreai_onnx_chunked")
                alternate = output_tensors(model(x.double()))
                checks = []
                for name, expected, actual in zip(NAMES, baseline, alternate):
                    torch.testing.assert_close(
                        actual, expected, atol=1e-8, rtol=1e-8, equal_nan=False
                    )
                    checks.append(
                        dict(
                            name=name,
                            max_abs_error=float((actual - expected).abs().max()),
                        )
                    )
                photo.update(
                    outputs=outputs,
                    reference_crosscheck=checks,
                    seconds=time.monotonic() - start,
                )
                runs.append(dict(inputs=[photo["input"]], outputs=outputs))
                save()
                del baseline, alternate
                gc.collect()
                print(
                    "PASS FP64 cross-check",
                    run,
                    "seconds",
                    round(photo["seconds"], 1),
                    flush=True,
                )
        del model
        gc.collect()
        print("Copying unchanged ONNX, weights and native assets", flush=True)

        copy_resources(args.prepared / "fixtures", fixtures)
        # Verify byte-for-byte transfer independently of source catalog validation.
        for directory in ("models", "assets", "catalogs"):
            for path in (fixtures / directory).rglob("*"):
                if path.is_file() and digest(path) != digest(
                    args.prepared / "fixtures" / path.relative_to(fixtures)
                ):
                    raise ValueError("Copied model/asset differs from source")

        updated = copy.deepcopy(suite)
        updated.update(validation_id=validation_id, image_provenance=identity)
        updated["models"][0]["runs"] = runs
        (fixtures / "suite.json").write_text(
            json.dumps(updated, indent=2, allow_nan=False) + "\n"
        )
        report.update(
            completed=True,
            reference_crosscheck="passed",
            native_assets="reused_unchanged_and_verified",
            full_encoder=True,
            expected_partitions=34,
        )
        save()
    except BaseException:
        report["error"] = traceback.format_exc()
        save()
        raise
    print("Evidence:", args.output)
    print("PASS fixture preparation; Core AI inference NOT RUN")


if __name__ == "__main__":
    main()
