# Pretrained ViT-Tiny validation

[日本語](../../ja/user/vit.md) | [English](vit.md) · [Contents](../README.md)

Use a 12-layer, hidden-size-192 ViT-Tiny as a step toward SAM3 (excluding 3.1). The fixed target is the FP32 `onnx/model.onnx` from [onnx-community/vit-tiny-patch16-224-ONNX](https://huggingface.co/onnx-community/vit-tiny-patch16-224-ONNX), based on [WinKawaks/vit-tiny-patch16-224](https://huggingface.co/WinKawaks/vit-tiny-patch16-224). Review the upstream terms before obtaining weights. Weights are excluded from this repository.

The required SHA-256 is `32f1cf3b4868cc44757814cbf6237ae5a3658a45980bf0fe93914dca77b815e3`. The download helper pins revision `ebffd7b` and checks the digest. This profile does not establish compatibility with other ViT exports or SAM3 weights.

## Numerically validated scope

On 2026-11-22, the full 616-node FP32 model with input `[1,3,224,224]` passed on Mac (ORT 1.27.0 / API 27) and an iOS 27.2.1 device (ORT 1.25.1 / API 25). Both environments passed `cpu_only` and `default`, directly through Core AI and through ORT EP: eight cases and 24 Core AI runs in total. Each EP case executed one partition three times. The largest absolute error was below approximately `1.4e-5`. Signing, installation, and report collection also succeeded on iOS.

This establishes numerical agreement for a fixed profile and three synthetic inputs. It does not establish GPU / ANE placement, speedups, or compatibility with the complete SAM3 model. It also does not establish numerical acceptance of every one of the 22 additional small cases.

## Prepare on Mac

Complete the [macOS build](../developer/build.md) and root `uv sync`. Prepare the [reference environment](../developer/testing.md) for optional Apple importer / ODIX checks.

```sh
cmake --build build/release --parallel 4
uv run python tools/fixtures/prepare_operator_validation.py --reference-python reference/python/.venv/bin/python
uv run python tools/fixtures/prepare_vit_validation.py --download --reference-python reference/python/.venv/bin/python
```

An existing `build/models/vit-tiny-original.onnx` is reused. `--model path/to/model.onnx` accepts another file with the same digest. Outputs must be new directories; use `--output build/vit-validation-next` for another run. Omitting `--reference-python` skips versioned importer / ODIX checks.

Preparation fixes the input to `[1,3,224,224]`, converts opset 14 to 17, and folds static shape calculations. It compares the original and fixed ONNX outputs on three distinct synthetic inputs. The actual C++ ORT graph reader must accept all 616 nodes. The C++ serializer then creates `.aimodel` weights and a catalog with Python executables unavailable. The model includes patch projection, all 12 Attention / MLP layers, and the 1000-class classifier head.

Input specialization and constant folding are development Python tools. Product ONNX-to-Core AI lowering, weight saving, and execution remain native. Direct product conversion of the original dynamically shaped ONNX is outside this profile.

## Run Mac numerical inference

```sh
uv run python tools/validate_model.py --fixtures build/operator-validation/fixtures --output build/operator-mac-results
uv run python tools/validate_model.py --fixtures build/vit-validation/fixtures --output build/vit-mac-results
```

Both `cpu_only` and `default` run. Preparation also accepts `--run`. The validator exercises Core AI directly and through ORT EP, comparing against ONNX reference and ORT CPU results. ViT tolerances are `atol=1e-3, rtol=1e-3`; small cases use `atol=1e-5, rtol=1e-4`. Nonfinite outputs fail. ViT must execute one partition and three Core AI EP runs per policy. CPU-only fallback cannot pass.

## Run on an iOS device

Prepare [external iOS dependencies and signing](ios.md) and the [device CLI](../reference/ios-cli.md), then select the same fixtures. Supply device and team identifiers through arguments, environment variables, or ignored local settings.

```sh
uv run python scripts/ios_device.py deploy --device DEVICE_ID --fixtures build/vit-validation/fixtures
uv run python scripts/ios_device.py smoke --device DEVICE_ID --fixtures build/vit-validation/fixtures --timeout 600
```

`deploy` packages the selected fixtures, signs, and installs the app. `smoke` runs CPU only / default and collects reports. Pass `--fixtures` to both commands. Collection checks validation identity, weight digest, all cases, and execution counts, so an older basic-operator report cannot count as a ViT pass.

To test all 22 small cases on device, replace the fixtures path in both commands with `build/operator-validation/fixtures`. To restore the original six-model suite, omit `--fixtures` from both `deploy` and `smoke`.

## Evidence and limits

- `prepare-report.json`: specialization equivalence, native saving, and inspection. `runtime_inference: not_run` is not a numerical inference pass.
- `fixtures/suite.json`: tensors, expected values, tolerances, required partitions, and model identity.
- Mac output directory: per-policy reports and `summary.json`.
- `build/ios-device/<run>/`: device command logs and collected reports. Check `completed`, individual cases, and partition / Run counts.

Cases record numerical errors and Run timings. Three synthetic images do not establish ImageNet accuracy, real-image preprocessing, controlled performance comparisons, or GPU / ANE placement. Preparation, importing, compilation, app building, and device numerical acceptance are separate gates. Complete SAM3 weights, FP16, variable resolution, mask decoder, and text encoder remain future work.
