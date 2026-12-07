#!/usr/bin/env python3
"""Host-only export of every pretrained SAM3 vision stage, preserving all 32 layers."""
import argparse
import collections
import gc
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="User-prepared facebook/sam3 directory; never SAM3.1",
    )
    p.add_argument("--output", type=Path, default=Path("build/sam3-vision-export"))
    p.add_argument("--image-size", type=int, choices=[336, 672, 1008], default=1008)
    p.add_argument(
        "--query-chunk",
        type=int,
        default=256,
        help="Exact attention query chunking to bound score memory",
    )
    p.add_argument(
        "--stage",
        default="all",
        help="all, stem, block_00 ... block_31, or neck; subsets are diagnostic only",
    )
    p.add_argument(
        "--save-boundaries",
        action="store_true",
        help="Save first-input PyTorch stage boundaries for numerical diagnosis",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume the same checksummed export after interruption",
    )
    p.add_argument(
        "--reference-precision",
        choices=["float64", "float32"],
        default="float64",
        help="Reference computation precision; product and stored fixtures remain FP32",
    )
    p.add_argument(
        "--refresh-references",
        action="store_true",
        help="With --resume, replace reference provenance without re-exporting checksummed stage models",
    )
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)

    a = p.parse_args()
    if a.refresh_references and (not a.resume or a.stage != "all"):
        p.error("--refresh-references requires --resume and --stage all")
    if a.output.exists() and not a.resume:
        p.error("Output must be a new directory, or use --resume")
    if a.query_chunk < 1 or a.runs < 1 or a.threads < 1:
        p.error("chunk, runs and threads must be positive")

    config_path = a.checkpoint / "config.json"
    weights = a.checkpoint / "model.safetensors"
    if not config_path.is_file() or not weights.is_file():
        p.error("Missing config.json or model.safetensors")
    raw = json.loads(config_path.read_text())
    if raw.get("model_type") != "sam3_video":
        p.error(
            "Expected the SAM3 video checkpoint containing shared detector vision weights"
        )
    vc = raw["detector_config"]["vision_config"]
    bc = vc["backbone_config"]
    if (bc["num_hidden_layers"], bc["hidden_size"], bc["patch_size"]) != (32, 1024, 14):
        p.error("Checkpoint does not match the documented SAM3 vision architecture")
    required = {
        "num_attention_heads": 16,
        "intermediate_size": 4736,
        "window_size": 24,
        "pretrain_image_size": 336,
        "global_attn_indexes": [7, 15, 23, 31],
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-6,
        "num_channels": 3,
    }
    if any(bc.get(key) != value for key, value in required.items()):
        p.error("Checkpoint vision configuration differs from the SAM3 profile")
    if vc.get("fpn_hidden_size") != 256 or vc.get("scale_factors") != [
        4.0,
        2.0,
        1.0,
        0.5,
    ]:
        p.error("Unexpected SAM3 FPN configuration")

    a.output.mkdir(parents=True, exist_ok=a.resume)

    models = a.output / "models"
    models.mkdir(exist_ok=a.resume)
    references = a.output / "reference"
    references.mkdir(exist_ok=a.resume)
    if (a.checkpoint / "LICENSE").is_file():
        shutil.copyfile(a.checkpoint / "LICENSE", a.output / "SAM3_LICENSE")
    report = dict(
        completed=False,
        full_encoder=False,
        precision="float32",
        image_size=a.image_size,
        query_chunk=a.query_chunk,
        checkpoint_sha256=digest(weights),
        config_sha256=digest(config_path),
        stages=[],
        source_numerical="not_run",
        reference_precision=a.reference_precision,
    )

    expected_sha = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"
    if report["checkpoint_sha256"] != expected_sha:
        p.error("Checkpoint differs from the pinned SAM3 weights; SAM3.1 is excluded")
    if a.resume:
        previous = json.loads((a.output / "export-report.json").read_text())
        for field in [
            "checkpoint_sha256",
            "config_sha256",
            "image_size",
            "query_chunk",
        ]:
            if previous[field] != report[field]:
                p.error("Resume configuration or checkpoint mismatch")
        if (
            previous.get("reference_precision", "float32") != a.reference_precision
            and not a.refresh_references
        ):
            p.error(
                "Reference precision changed; use --refresh-references to explicitly regenerate references"
            )
        if a.refresh_references:
            backup = (
                a.output
                / f"export-report.{previous.get('reference_precision','float32')}.json"
            )
            if not backup.exists():
                shutil.copyfile(a.output / "export-report.json", backup)
            previous.pop("reference_runs", None)
            previous.update(
                reference_precision=a.reference_precision,
                source_numerical="not_run",
                reference_crosscheck="not_run",
            )
        report.update(previous, completed=False, full_encoder=False)
        report.pop("error", None)

    def save():
        (a.output / "export-report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    save()
    try:
        import numpy as np
        import torch
        import onnx
        from safetensors import safe_open
        from transformers import AttentionInterface
        from transformers.models.sam3.configuration_sam3 import Sam3VisionConfig
        from transformers.models.sam3.modeling_sam3 import (
            Sam3VisionModel,
            Sam3ViTRotaryEmbedding,
        )
        from transformers.models.sam3 import modeling_sam3

        torch.set_num_threads(a.threads)
        torch.manual_seed(20261122)
        report["versions"] = {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "safetensors", "onnx", "numpy"]
        }

        vc["backbone_config"]["image_size"] = a.image_size
        vc["backbone_feature_sizes"] = [
            [a.image_size // 14 * s, a.image_size // 14 * s] for s in [4, 2, 1]
        ]
        config = Sam3VisionConfig.from_dict(vc)
        config._attn_implementation = "sdpa"
        config.backbone_config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = Sam3VisionModel(config)

        prefix = "detector_model.vision_encoder."
        with safe_open(weights, framework="pt", device="cpu") as f:
            tensors = {
                k[len(prefix) :]: f.get_tensor(k)
                for k in f.keys()
                if k.startswith(prefix)
            }
        missing, unexpected = model.load_state_dict(tensors, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Incomplete vision weights: missing={missing}, unexpected={unexpected}"
            )
        if any(t.dtype != torch.float32 for t in model.parameters()):
            raise RuntimeError("FP32 checkpoint required")
        report["vision_parameter_count"] = sum(t.numel() for t in model.parameters())
        report["loaded_parameter_keys"] = len(tensors)

        # Nonpersistent RoPE buffers created on meta must be regenerated on CPU.
        for layer in model.backbone.layers:
            size = a.image_size // 14 if layer.window_size == 0 else layer.window_size
            layer.rotary_emb = Sam3ViTRotaryEmbedding(
                config.backbone_config,
                size,
                size,
                scale=config.backbone_config.window_size / size,
            )
        model.eval().requires_grad_(False)

        class Stem(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = model.backbone.embeddings
                self.norm = model.backbone.layer_norm

            def forward(self, x):
                y = self.embeddings(x)
                return self.norm(
                    y.reshape(1, a.image_size // 14, a.image_size // 14, 1024)
                )

        class Neck(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.neck = model.neck

            def forward(self, x):
                features, positions = self.neck(x.permute(0, 3, 1, 2))
                return (x.reshape(1, -1, 1024), *features, *positions)

        stages = (
            [("stem", Stem())]
            + [
                (f"block_{i:02d}", layer)
                for i, layer in enumerate(model.backbone.layers)
            ]
            + [("neck", Neck())]
        )
        if a.stage != "all" and a.stage not in dict(stages):
            p.error("Invalid stage")
        names = (
            ["last_hidden_state"]
            + [f"fpn_{i}" for i in range(4)]
            + [f"position_{i}" for i in range(4)]
        )
        report["expected_stages"] = [name for name, _ in stages]
        report["output_names"] = names
        chunk = a.query_chunk

        def chunked_attention(
            module,
            query,
            key,
            value,
            attention_mask=None,
            dropout=0.0,
            scaling=None,
            **kwargs,
        ):
            if attention_mask is not None or dropout:
                raise RuntimeError("Only unmasked inference attention is supported")
            scale = scaling if scaling is not None else query.shape[-1] ** -0.5
            outputs = []
            for start in range(0, query.shape[-2], chunk):
                scores = torch.matmul(
                    query[..., start : start + chunk, :] * scale, key.transpose(-1, -2)
                )
                probabilities = torch.softmax(scores, dim=-1, dtype=query.dtype)
                outputs.append(torch.matmul(probabilities, value))
            return torch.cat(outputs, dim=-2).transpose(1, 2).contiguous(), None

        AttentionInterface.register("coreai_onnx_chunked", chunked_attention)

        def attention_implementation(name):
            config.backbone_config._attn_implementation = name
            for layer in model.backbone.layers:
                layer.attention.config._attn_implementation = name

        def tensor_file(tensor, path):
            value = tensor.detach().cpu().float().numpy()
            if not np.isfinite(value).all():
                raise RuntimeError("Nonfinite source reference tensor")
            value.astype("<f4").tofile(path)
            return dict(
                shape=list(value.shape),
                dtype="float32",
                data_file=path.relative_to(a.output).as_posix(),
                sha256=digest(path),
            )

        # Preserve an independent unmodified SDPA end-to-end baseline when all
        # stages are requested. A subset never counts as full-encoder acceptance.
        if a.stage == "all" and len(report.get("reference_runs", [])) < a.runs:
            report.setdefault("reference_runs", [])
            original_rope = modeling_sam3.apply_rotary_pos_emb_2d
            if a.reference_precision == "float64":
                model.double()

                # The upstream FP32 RoPE helper explicitly casts q/k to float.
                # That cast is a no-op for the product, but would inject FP32
                # rounding into a double-precision reference. Preserve the
                # same formula and original precomputed constants in FP64.
                def reference_rope(q, k, cos, sin):
                    if q.dtype != torch.float64 or k.dtype != torch.float64:
                        raise RuntimeError("FP64 reference RoPE requires double inputs")
                    return (
                        q * cos + modeling_sam3.rotate_pairwise(q) * sin,
                        k * cos + modeling_sam3.rotate_pairwise(k) * sin,
                    )

                modeling_sam3.apply_rotary_pos_emb_2d = reference_rope
                report[
                    "reference_method"
                ] = "fp64-sdpa-crosschecked-explicit-attention-v1"

            with torch.no_grad():
                for run in range(len(report["reference_runs"]), a.runs):
                    print("reference", a.reference_precision, run, flush=True)
                    x = torch.from_numpy(
                        np.random.default_rng(20261122 + run)
                        .uniform(-2, 2, (1, 3, a.image_size, a.image_size))
                        .astype(np.float32)
                    )
                    t0 = time.monotonic()
                    attention_implementation("sdpa")
                    r = model(x.to(next(model.parameters()).dtype))
                    outputs = (
                        r.last_hidden_state,
                        *r.fpn_hidden_states,
                        *r.fpn_position_encoding,
                    )
                    crosscheck = []
                    if a.reference_precision == "float64":
                        # An independent explicit matmul/softmax FP64 path must
                        # agree before either baseline is used to judge FP32.
                        attention_implementation("coreai_onnx_chunked")
                        other = model(x.double())
                        alternate = (
                            other.last_hidden_state,
                            *other.fpn_hidden_states,
                            *other.fpn_position_encoding,
                        )
                        for name, expected, actual in zip(names, outputs, alternate):
                            torch.testing.assert_close(
                                actual, expected, atol=1e-8, rtol=1e-8, equal_nan=False
                            )
                            crosscheck.append(
                                dict(
                                    name=name,
                                    max_abs_error=float(
                                        (actual - expected).abs().max()
                                    ),
                                )
                            )
                        del other, alternate
                    entry = dict(
                        input=tensor_file(x, references / f"input-{run}.bin"),
                        outputs=[
                            dict(
                                name=n,
                                **tensor_file(
                                    t,
                                    references
                                    / f"sdpa-{a.reference_precision}-{n}-{run}.bin",
                                ),
                            )
                            for n, t in zip(names, outputs)
                        ],
                        seconds=time.monotonic() - t0,
                        reference_crosscheck=crosscheck,
                    )
                    report["reference_runs"].append(entry)
                    save()
                    del r, outputs
                    gc.collect()
            if a.reference_precision == "float64":
                report["reference_crosscheck"] = "passed"
                report["reference_crosscheck_atol"] = 1e-8
                report["reference_crosscheck_rtol"] = 1e-8
                model.float()
                modeling_sam3.apply_rotary_pos_emb_2d = original_rope
            attention_implementation("sdpa")
        if a.stage == "all" and a.reference_precision == "float64":
            if not all(
                len(entry.get("reference_crosscheck", [])) == len(names)
                for entry in report.get("reference_runs", [])
            ):
                raise RuntimeError(
                    "Missing independent high-precision reference cross-check"
                )
            report["reference_crosscheck"] = "passed"
            report["reference_crosscheck_atol"] = 1e-8
            report["reference_crosscheck_rtol"] = 1e-8

        # Only the attention implementation changes; every learned parameter,
        # resolution, layer and window/global schedule is preserved.
        attention_implementation("coreai_onnx_chunked")
        with torch.no_grad():
            x = torch.zeros((1, 3, a.image_size, a.image_size), dtype=torch.float32)
            for index, (name, module) in enumerate(stages):
                selected = a.stage in ("all", name)
                if name != "stem":
                    x = torch.zeros(
                        (1, a.image_size // 14, a.image_size // 14, 1024),
                        dtype=torch.float32,
                    )
                if not selected:
                    continue
                existing = next(
                    (entry for entry in report["stages"] if entry["name"] == name), None
                )
                if existing is not None:
                    if digest(a.output / existing["model"]) != existing["sha256"]:
                        raise RuntimeError("Existing stage checksum mismatch")
                    print("reuse", name, flush=True)
                    continue
                print("export", name, flush=True)
                t0 = time.monotonic()
                path = models / (name + ".onnx")
                output_names = names if name == "neck" else ["output"]
                torch.onnx.export(
                    module,
                    (x,),
                    path,
                    input_names=["input"],
                    output_names=output_names,
                    opset_version=17,
                    dynamo=False,
                    do_constant_folding=True,
                    export_params=True,
                )
                exported = onnx.load(path)
                report["stages"].append(
                    dict(
                        name=name,
                        model=path.relative_to(a.output).as_posix(),
                        sha256=digest(path),
                        operators=dict(
                            collections.Counter(n.op_type for n in exported.graph.node)
                        ),
                        node_count=len(exported.graph.node),
                        seconds=time.monotonic() - t0,
                    )
                )
                save()
                del exported
                gc.collect()

        if a.stage == "all":
            report["source_numerical"] = "checking"
            with torch.no_grad():
                for run, entry in enumerate(report["reference_runs"]):
                    x = torch.from_numpy(
                        np.fromfile(
                            a.output / entry["input"]["data_file"], dtype="<f4"
                        ).reshape(entry["input"]["shape"])
                    )
                    for boundary_index, (name, module) in enumerate(stages):
                        x = module(x)
                        if a.save_boundaries and run == 0:
                            if isinstance(x, tuple):
                                entry["chunked_outputs"] = [
                                    dict(
                                        name=n,
                                        **tensor_file(
                                            t, references / f"chunked-{n}-0.bin"
                                        ),
                                    )
                                    for n, t in zip(names, x)
                                ]
                            else:
                                entry.setdefault("boundaries", {})[name] = tensor_file(
                                    x, references / f"boundary-{name}-0.bin"
                                )
                    errors = []
                    for actual, expected in zip(x, entry["outputs"]):
                        ref = np.fromfile(
                            a.output / expected["data_file"], dtype="<f4"
                        ).reshape(expected["shape"])
                        value = actual.numpy()
                        delta = value.astype(np.float64) - ref
                        metric = dict(
                            name=expected["name"],
                            max_abs_error=float(np.max(np.abs(delta))),
                            rms_error=float(np.sqrt(np.mean(delta * delta))),
                            reference_rms=float(
                                np.sqrt(np.mean(ref.astype(np.float64) ** 2))
                            ),
                        )
                        errors.append(metric)
                        entry["chunked_errors"] = errors
                        save()
                        np.testing.assert_allclose(
                            value, ref, atol=1e-3, rtol=1e-3, equal_nan=False
                        )
                    entry["chunked_errors"] = errors
                    save()
            report["source_numerical"] = "passed"
            report["full_encoder"] = True

        report["completed"] = True
        save()
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        save()
        raise
    print("Evidence:", a.output)
    print("Full encoder:", report["full_encoder"], "native inference: NOT RUN")


if __name__ == "__main__":
    main()
