# Preparing and validating the SAM3 vision encoder

[日本語](../../ja/user/sam3-vision.md) | [English](sam3-vision.md) · [Contents](../README.md)

**SAM3 vision passed Mac v2 on all three real images.** The precompiled assets use blocked FP32 dot products and Welford LayerNormalization. All nine outputs met tolerance against the combined ONNX running on ORT CPU under both `cpu_only` and `default`. Direct Core AI and the EP matched bit for bit on all 54 tensors per policy. The earlier assets exceeded tolerance on eight and 35 elements per repeat, respectively. Reproduction steps for the new assets are below. [Numerical validation design](../developer/validation-design.md)

We compared every FP32 output element from the EP with ORT CPU on the same Mac across all three images. Each element has a tolerance of `0.001 + 0.001 × abs(CPU output)`. The last column gives the largest ratio of an element's absolute error to its own tolerance. A value of 1 or less passes.

| Policy | Maximum absolute error | Maximum error-to-tolerance ratio |
| --- | ---: | ---: |
| `cpu_only` | 0.00413513 | 0.98043 |
| `default` | 0.00427246 | 0.35671 |

The target is the **SAM3 detector vision encoder, excluding SAM3.1**: all 32 pretrained backbone layers, patch embeddings, four FPN neck levels, and positional encodings. Its nine outputs are `last_hidden_state`, `fpn_0` through `fpn_3`, and `position_0` through `position_3`. Text, geometry/prompt encoders, mask decoder, and the separate tracker neck are excluded.

The initial profile is FP32 with input `[1,3,1008,1008]`, patch size 14, hidden size 1024, and 32 layers. Attention processes queries in chunks of 256 while preserving every layer, key/value token, and local/global window schedule. In v1, for three distinct synthetic inputs, FP64 SDPA and explicit chunked attention are cross-checked, then FP32 execution is compared with that high-precision reference. Real-image preprocessing and segmentation accuracy require separate evaluation.

## Generate v2 CPU baselines from ONNX

Supply the combined ONNX model, its referenced external weights, and preprocessed little-endian FP32 inputs. The Mac needs the root Python environment and `coreai_contract_run` built against the chosen ORT. This path runs without a PyTorch checkpoint, FP64 references, Core AI assets or a catalog.

```sh
uv run python tools/sam3/prepare_sam3_images.py from-onnx \
  --model build/sam3-vision-real-images/fixtures/models/sam3_vision.onnx \
  --inputs build/sam3-vision-real-images/fixtures/data/*-input.bin \
  --output build/sam3-cpu-v2/fixtures

uv run python tools/validate_model.py --reference-only \
  --fixtures build/sam3-cpu-v2/fixtures --build build/mac-ort-1.32 \
  --output build/sam3-cpu-v2/run
```

Substitute your model, input and Mac build paths. For synthetic inputs, `prepare_sam3_vision.py from-onnx` accepts the same arguments. Preparation hard-links the model, weights and inputs, with a one-time copy on filesystems that cannot hard-link them.

Each input in `run/summary.json` points to its manifest. The manifest lists output names, types, shapes and SHA-256 hashes in ONNX declaration order. Each FP32 file is stored at `native/tensors/0-<index>.bin` relative to its manifest. Pass `--baseline-cache build/sam3-cpu-v2/run/baselines` to a subsequent v2 product run with the same model, weights, inputs and ORT environment. Exit 0 for this command means the CPU baselines were generated or verified.

## Compare FP32 accumulation and normalization on Mac

Start from a registered-Softmax SAM3 v2 product fixture that passed the before/after ONNX preparation check on ORT CPU. The input fixture must include its catalog and 34 assets. Use fresh output directories.

To create the v2 product fixture for the first time, use the real-image fixture and the 34 exported ONNX stages described below.

```sh
uv run python tools/validation/compare_model_preparation.py \
  --fixtures build/sam3-vision-real-images/fixtures --original build/sam3-vision-export \
  --baseline-cache build/sam3-cpu-v2/run/baselines --build build/mac-validation \
  --output build/mac-v2-proof/sam3-preparation
uv run python tools/fixtures/prepare_v2_model.py \
  --fixtures build/sam3-vision-real-images/fixtures --model sam3_vision \
  --preparation build/mac-v2-proof/sam3-preparation/summary.json --output build/mac-v2-proof/sam3
```

```sh
cmake --build build/mac-validation --parallel 4
uv run python tools/sam3/prepare_accumulation_trial.py \
  --fixtures build/mac-v2-proof/sam3 --build build/mac-validation \
  --scope full --layernorm-lowering welford --output build/sam3-step4-ordered/fixtures
uv run python tools/validate_model.py \
  --fixtures build/sam3-step4-ordered/fixtures --build build/mac-validation \
  --baseline-cache build/sam3-cpu-v2/run/baselines \
  --output build/sam3-step4-ordered/product --policy both --low-memory
```

The native compiler divides the patch convolution into 128-term dot products and eligible Gemm and MatMul operations into 256-term dot products. It adds the partial products in order. For normalization widths up to 1,024, Welford updates the mean and accumulated variance in channel order. A private function advances up to 32 channels at a time and passes the result to the next group. Larger widths use the centered sum of squares. Use `--scope stem` to change only the stem asset or `--layernorm-lowering centered` to keep the original normalization. `accumulation-trial.json` records the original and candidate SHA-256 for each asset. `product/summary.json` gives the combined verdict for the two policies.

## Dependencies and weights

See [Meta SAM3](https://github.com/facebookresearch/sam3), the [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/sam3), and [facebook/sam3](https://huggingface.co/facebook/sam3). Prepare your own checkpoint under its upstream terms. This repository does not configure paths to another project or store credentials. Pass `--checkpoint path/to/sam3`, containing `config.json`, `model.safetensors`, and optionally `LICENSE`.

The tested checkpoint SHA-256 is `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`. Other weights are rejected, keeping SAM3.1 out of this profile. The checkpoint covers the complete model; export extracts exactly 454,038,784 vision parameters. Weights and generated artifacts are excluded from Git.

## Export ONNX on the host

Complete root `uv sync` and the [macOS native tools build](../developer/build.md), then prepare the separate export environment. Product EP inference does not require PyTorch or Transformers.

```sh
uv sync --project reference/sam3
uv run --project reference/sam3 python tools/sam3/export_sam3_vision.py --checkpoint path/to/sam3 --output build/sam3-vision-export
```

The environment pins torch 2.9.0, torchvision 0.24.0, transformers 5.9.0, safetensors 0.8.0, onnx 1.16.1, numpy 2.4.6, and Pillow 13.0.0. `--image-size` defaults to standard 1008, with explicit 336/672 profiles available. Defaults are `--query-chunk 256`, `--runs 3`, and `--threads 4`. `--resume` continues an export with the same checkpoint and profile.

`--stage block_00` and similar selections are diagnostic only. A single layer cannot establish complete encoder acceptance; complete preparation requires `--stage all`, the default.

Reference computation defaults to `--reference-precision float64`. Original FP32 weights and precomputed constants are promoted to FP64. During reference computation only, RoPE's explicit FP32 cast is removed, and SDPA is checked against explicit matmul/softmax attention with `atol=rtol=1e-8`. Stored reference values are rounded to FP32. Product operations, ONNX and native assets remain FP32. `--reference-precision float32` is diagnostic and is rejected by normal fixture preparation.

With the previous FP32 reference, accumulated error across 32 layers caused original PyTorch itself to fail one element against the high-precision reference. To refresh references while preserving existing models, use the following commands. Previous `gemm-v2` and updated `gemm-ref64-v3` use distinct validation IDs.

```sh
uv run --project reference/sam3 python tools/sam3/export_sam3_vision.py --checkpoint path/to/sam3 --output build/sam3-vision-export --resume --refresh-references
uv run python tools/sam3/prepare_sam3_vision.py --export build/sam3-vision-export --reuse-prepared build/sam3-vision-validation-gemm --output build/sam3-vision-validation-ref64
```

Reuse still regenerates and compares all 34 prepared ONNX stages byte for byte, checks native checksums, and verifies the complete graph partition plan. Original fixtures are retained.

## Prepare native assets and fixtures

```sh
cmake --build build/release --parallel 4
uv sync --project reference/python
uv run python tools/fixtures/prepare_operator_validation.py --suite sam3 --output build/sam3-operator-validation --reference-python reference/python/.venv/bin/python
uv run python tools/sam3/prepare_sam3_vision.py --export build/sam3-vision-export --reference-python reference/python/.venv/bin/python
```

To bound memory use, native saving creates 34 `.aimodel` assets: stem, 32 layers, and neck. The C++ serializer runs with Python executables unavailable. Every asset is checked with Apple's importer and ODIX compiler. Preparation also creates **one complete 3478-node ONNX model** with external weights. Omitting `--reference-python` replaces importer / ODIX checks with inspection only.

Product ORT EP reads this complete ONNX and uses catalog named regions to assign 34 Core AI partitions. Host C++ ORT APIs verify full node coverage, fingerprints, asset checksums, and the contracted DAG. Leaving unsupported nodes on CPU cannot establish complete acceptance. Named-region execution requires **ORT_DISABLE_ALL**; optimizations that change node/value names or operators are outside this profile. EPContext export is disabled for named-region catalogs.

`--resume` continues preparation from the same export and output. `--output` and `--build` are configurable. Linear with its bias is preserved as static `Reshape → Gemm → Reshape`. The default `--linear-layout gemm` is the validated profile; `matmul` is diagnostic. Export, fixed-input specialization, constant folding, and constant-condition If selection are host development tools. Product ONNX lowering, weight saving, and inference remain native.

## Numerical validation

```sh
uv run python tools/validate_model.py --fixtures build/sam3-vision-validation-ref64/fixtures --output build/sam3-onnx-cpu-ref64-results --reference-only
uv run python tools/validate_model.py --fixtures build/sam3-vision-validation-ref64/fixtures --output build/sam3-mac-ref64-results
```

The first command compares ONNX CPU outputs with the high-precision PyTorch reference; it does not establish Core AI acceptance. The second exercises direct Core AI and ORT EP under both CPU only and default policies. Tolerances remain `atol=1e-3, rtol=1e-3`; nonfinite values fail.

Numerical mismatches do not skip remaining inputs, outputs or the other policy. Each case's `numerical_checks` records input index, output name, reference, failing element count, maximum error and first failing values before returning failure. Add `--save-tensors` to save actual outputs under `<policy>-tensors/{coreai_direct,ort_ep}/<model>/<run>-<output_index>.bin` in the report directory. Tensors use little-endian FP32 and the corresponding suite output shapes. SAM3 requires additional free disk space for these files.

Direct execution chains all 34 stages and checks nine outputs. ORT EP runs the complete ONNX. Each policy requires three inputs, 34×3 direct stage runs, and 34 partitions×3 EP runs. To avoid retaining CPU and Core AI weights simultaneously, CPU reference outputs are saved temporarily, the CPU session is released, and EP outputs are compared directly with those files. Temporary files are deleted afterward.

CPU numerical mismatches are recorded for all outputs before EP execution continues. In each EP case, `numerical_checks` compares EP with the PyTorch reference, `cpu_reference.numerical_checks` compares CPU with that reference, and `cpu_comparison_checks` compares EP with CPU. `ort_ep` reports EP's own numerical and execution-counter checks; `ort_cpu_reference` reports the CPU-related checks. **Overall `completed=true` requires both to pass.** A CPU failure remains an overall failure while EP's own results can be assessed separately.

Binary references are compared in 64 KiB chunks, aggregating element counts, first failing index, maximum error and RMS without copying an entire large reference output into a vector. iOS also requests allocator memory-pressure relief before CPU session creation and after its release.

### Investigating default-policy numerical differences

On macOS, `gemm-ref64-v3` passed complete `cpu_only` comparisons and the 34-partition / 102-run checks. Under `default`, three raw `last_hidden_state` elements failed, while every FPN and positional output passed. Direct and EP outputs were bit-identical under both policies. These results alone do not identify GPU / ANE placement.

The diagnostic `--softmax-lowering registered` option enables a comparison variant. Default `primitive` lowering emits max, exp, sum and divide; `registered` saves the SDK's registered Softmax operation with a stable primitive fallback using native code. The registered variant passed macOS numerical checks under both policies for three inputs and all nine outputs, with 34×3 direct stage runs and 34×3 EP partition runs. Tolerances and the FP64 reference are shared, and previously accepted assets are retained. Core AI's internal placement, kernels and rounding order remain unidentified.

```sh
uv run python tools/sam3/prepare_sam3_vision.py --export build/sam3-vision-export --output build/sam3-vision-validation-softmax --softmax-lowering registered --reference-python reference/python/.venv/bin/python
uv run python tools/validate_model.py --fixtures build/sam3-vision-validation-softmax/fixtures --output build/sam3-mac-softmax-results --save-tensors
```

The registered variant's validation ID ends with `gemm-ref64-v3-registered-softmax-v1`. `--reuse-prepared` rejects mixing different lowerings. Mac acceptance covers this fixed model and three inputs. iOS results are detailed below; other models require separate validation. Registered lowering remains an explicit selection.

## Real-photo vision fixtures

After completing the registered-Softmax preparation above, create a separate suite for three photographs. Models, external weights, all 34 native assets and the catalog are copied unchanged after checksum verification. No ONNX export or native serialization is repeated. The previous synthetic suite remains available.

```sh
uv run python tools/sam3/sam3_images.py --output build/sam3-real-images --download
uv run --project reference/sam3 python tools/sam3/prepare_sam3_images.py \
  --checkpoint path/to/sam3 \
  --prepared build/sam3-vision-validation-softmax \
  --images build/sam3-real-images \
  --output build/sam3-vision-real-images
uv run python tools/validate_model.py \
  --fixtures build/sam3-vision-real-images/fixtures \
  --output build/sam3-real-mac-results --low-memory
```

The downloader pins scikit-image v0.25.2's `astronaut.png` (NASA, public domain), `chelsea.png` (Stefan van der Walt, CC0), and `coffee.png` (Rachel Michetti, CC0), using the upstream [SHA-256 registry](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_registry.py) and [credits](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py). It downloads missing files only and rejects changed files. For offline use, prepare those exact PNGs in `--images`; omit `--download` to verify them without networking. Images stay in ignored build output.

The explicit preprocessing contract is:

1. Apply EXIF orientation, then Pillow RGB conversion. Alpha is discarded; no ICC conversion is performed.
2. Convert RGB bytes to CHW uint8 and resize directly to 1008×1008 using torchvision bilinear interpolation with antialiasing. Aspect ratio is stretched; no crop or padding is applied.
3. Convert resized bytes to FP32 and calculate `(value - 127.5) / 127.5`. Produce contiguous `[1,3,1008,1008]` NCHW FP32, in [-1,1].

The tool requires exact equality with Transformers 5.9.0 `Sam3ImageProcessor` for every input element. This reflects its fused rescale/normalization order, including uint8 resize rounding. Applying EXIF/RGB conversion first gives both paths the same canonical image.

For each photo, the same FP32 input is promoted to FP64 and evaluated using SDPA and explicit query-chunked attention. Both paths use the same weights and vision implementation; their attention computation differs. Every one of nine outputs must agree at `atol=rtol=1e-8`. SDPA outputs are then rounded to FP32 and saved as expected tensors. `prepare-report.json` records source photo hashes/credits, library versions, recipe, input/output hashes, cross-check errors, checkpoint/configuration hashes, and unchanged ONNX hashes. A separate validation ID includes a hash of the corpus, recipe and versions. Preparation is complete only when all references and copied resources are verified; `runtime_inference: not_run` still requires the validation command.

Use a new `--output` for each preparation; it does not resume partial output. Allow approximately 5 GiB for the independent fixture copy. `--threads` defaults to 4. Add `--reference-only` to `validate_model.py` for ONNX CPU versus stored references only, or `--build path/to/mac-build` for an explicitly selected build. Reports include the actual ORT runtime version; CPU and Core AI results from different ORT versions must retain that distinction. Image preparation is host Python tooling; native model saving and EP inference retain their existing native implementation. This suite validates vision features for three photos, not final masks or complete SAM3 segmentation.

For device testing, use `build/sam3-vision-real-images/fixtures` as `--fixtures` in both `deploy` and `smoke` below. Existing CPU-reference failures remain a separate unresolved item; creating this suite does not remove acceptance checks or change tolerances.

## Investigating PyTorch versus ONNX arithmetic

An end-to-end mismatch alone cannot distinguish export semantics from FP32 operation order and rounding. [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html) explain why mathematically equivalent computations may differ. These tools separate pre-export discrepancies from differences introduced within individual stages.

```sh
cmake --build build/release --target coreai_onnx_probe --parallel 4
uv run --project reference/sam3 python tools/sam3/diagnose_sam3.py \
  --checkpoint path/to/sam3 \
  --export build/sam3-vision-export \
  --prepared build/sam3-vision-validation-softmax \
  --fixtures build/sam3-vision-real-images/fixtures \
  --build build/release --output build/sam3-operator-diagnosis --run-index 1
uv run --project reference/sam3 python tools/sam3/probe_sam3_fp64.py \
  --checkpoint path/to/sam3 \
  --prepared build/sam3-vision-validation-softmax \
  --diagnosis build/sam3-operator-diagnosis \
  --build build/release --output build/sam3-fp64-stage-probe --layers 0,7,31
```

Replace `--build` with the Mac build actually used. For one input, `diagnose_sam3.py` compares original PyTorch FP32 SDPA and chunked attention with the existing FP64-derived fixtures. It then sends the identical PyTorch FP32 input to each original and Gemm-prepared ONNX stage to measure local differences across the stem and all 32 layers. These 33 stages exclude the FPN neck. `--profiles-only` skips stage ONNX execution. Defaults are `--run-index 1` and `--threads 4`; output directories must be new. The host reference environment, original/prepared ONNX stages and C++ `coreai_onnx_probe` are required. Core AI inference is not exercised. Saved stage tensors require several GiB.

`probe_sam3_fp64.py` promotes those saved layer inputs to FP64 and compares PyTorch/ONNX semantics for selected layers. Its graphs are diagnostic: [ONNX LayerNormalization](https://onnx.ai/onnx/operators/onnx__LayerNormalization.html) is replaced with explicit DOUBLE mean/variance/affine operations, and a diagnostic C++ custom op provides DOUBLE Erf using `std::erf`. It compares literal FP32 constants promoted to FP64 against a variant reconstructing GELU's square-root-of-two constant in FP64, separating constant rounding from other differences. Both paths receive the same promoted FP32 boundary input. This does not validate a full FP64 encoder path or FP64 support in Core AI.

Each comparison in `report.json` includes maximum absolute error, RMS, tolerance ratio and failing element count. Local agreement does not resolve accumulation through 32 layers. Experimental `tools/common/onnx_numerics.py` also provides a GELU division-to-reciprocal-multiplication variant; it is not applied automatically to accepted models. Existing suite references and acceptance conditions remain in force.

## iOS device

Prepare [iOS dependencies and signing](ios.md). FP32 runtime fixtures occupy approximately 5 GiB. The complete ONNX external weights occupy approximately 1.85 GiB and must remain beside the ONNX file. Initial compilation and CPU comparisons take time; use longer timeouts.

```sh
uv run python scripts/ios_device.py deploy --device DEVICE_ID --fixtures build/sam3-vision-validation-softmax/fixtures --timeout 1800
uv run python scripts/ios_device.py smoke --device DEVICE_ID --fixtures build/sam3-vision-validation-softmax/fixtures --timeout 3600
```

Collection checks validation identity, weight digest, every case, and all 34-stage / 34-partition execution counts. An older ViT or basic-operator report cannot count as a SAM3 pass. Switching suites replaces bundled fixtures.

iOS SAM3 validation automatically uses low-memory settings: ORT CPU arena / memory patterns are disabled, and EP uses `model_cache=per_run` to load each Core AI partition model at execution and release it afterward. Numerical tolerances and the same device ONNX CPU comparison are preserved. Runs now include loading, so timings are not directly comparable with retained models. Use `validate_model.py --low-memory` to examine the same settings on Mac.

The app creates a report before inference, then checkpoints each phase, completed cases, `physical_footprint_bytes`, and iOS `available_memory_bytes`. After termination such as `signal 9`, partial evidence can be collected from `Documents/Validation/<run_id>/report.json`. Partial reports have `completed=false` and fail acceptance. CLI errors retain the original launch/run log instead of masking it with a collection failure. Run `deploy` after updating the app.

## Evidence and limits

On iOS27.2.1 / ORT1.25.1, registered Softmax passed all 27 comparisons (three inputs×nine outputs) with the PyTorch reference for each direct/EP route and each policy, with 34 EP partitions×3 Runs per policy. Two hidden elements differ between iOS CPU and the reference; one differs between default EP and iOS CPU. **The overall CLI remains FAILED.** Distinguish EP's own reference agreement from acceptance of every check. These results cover the fixed model and three synthetic inputs.

- `build/sam3-vision-export/export-report.json`: all 34 stages, weight identity, and original SDPA versus chunked PyTorch results. Require `full_encoder: true` and `source_numerical: passed`.
- `build/sam3-vision-validation-ref64/prepare-report.json`: native saving, importer, ODIX, and complete ONNX coverage. `runtime_inference: not_run` does not establish numerical inference.
- `full-capture/catalog-plan.json`: coverage of 3478 nodes / 34 regions and quotient cycle checks. Planning mode does not execute Core AI.
- `fixtures/models/sam3_vision.onnx` and `sam3-vision-weights.bin`: the complete encoder ONNX; both files are required.
- `fixtures/assets` and `fixtures/catalogs`: native assets and their named-region catalog.
- `fixtures/data`: little-endian FP32 reference inputs/outputs. JSON contains relative paths, shapes, and checksums.
- Mac result directories and `build/ios-device/<run>`: actual numerical acceptance reports.

Saving, compilation, app building, CPU reference equivalence, Core AI inference, and device numerical acceptance are separate gates. GPU / ANE placement, speedups, cross-device memory comparisons, FP16, dynamic inputs, and complete SAM3 segmentation are excluded. Direct timings include stage loading and cannot be compared directly with ORT Run timings.
