# Tool reference

[日本語](../../ja/reference/tools.md) | [English](tools.md)

[Contents](../README.md) · [Tool directory layout](../../../tools/README.md)

Run commands from the repository root. Build C++ CLIs with the [Mac build](../developer/build.md). `graph.json` is a GraphIR snapshot emitted by the C++ graph reader, not an ONNX file.

## C++ CLIs

### coreai_onnx_probe

`coreai_onnx_probe model.onnx input.json new-output-directory` executes an ONNX CPU model with optimizations, CPU arena and memory patterns disabled, using one intra/inter-op thread. The input JSON contains `inputs` (name, shape, float32/float64 dtype and binary `data_file` relative to that JSON) and requested output names in `outputs`. It writes binary tensors and `outputs.json`, including the actual ORT version. The diagnostic `coreai.ep.probe::ErfDouble` custom op uses C++ `std::erf` for promoted graphs; it is not a product EP operator. See [SAM3 arithmetic diagnosis](../user/sam3-vision.md#investigating-pytorch-versus-onnx-arithmetic).

### coreai_ep_tool

```sh
build/release/coreai_ep_tool inspect graph.json
build/release/coreai_ep_tool emit graph.json build/graph.mlir
build/release/coreai_ep_tool register graph.json model.aimodel build/catalog.json x,w y
build/release/coreai_ep_tool run-reference model.aimodel add 5 cpu_only
```

| Subcommand | Input/output |
| --- | --- |
| `inspect graph.json` | Validate GraphIR and print its fingerprint/JSON |
| `emit graph.json output.mlir` | Emit diagnostic Core AI IR; does not serialize `.aimodel` |
| `register graph.json asset.aimodel catalog.json [input,names] [output,names]` | Register a caller-attested equivalent pair; omitted aliases default to graph boundary names |
| `run-reference asset.aimodel add\|matmul [repeats] [cpu_only]` | Bridge check using names `x,w,y` and small fixed shapes; default 3 repeats, maximum 10000; omitted policy means default |

The register example uses Add aliases `x,w` / `y`; supply the actual graph boundary and asset aliases.

### coreai_ep_compile (requires MLIR 22)

```sh
build/release/coreai_ep_compile graph.json build/model.aimodel \
  --catalog build/catalog.json --emit-ir build/native.mlir
build/release/coreai_ep_compile graph.json --cache-dir build/compiler-cache
```

The first form writes a new `.aimodel` directory, optionally a catalog and serializer IR. It refuses to overwrite assets. The cache form checks/reuses/repairs entries and prints key/asset/hit/repaired/I/O names as JSON. It does not read `.onnx` directly.

The first form also accepts diagnostic `--softmax-lowering primitive|registered`. Default `primitive` preserves existing lowering. `registered` saves the SDK's registered Softmax with a stable fallback and uses a distinct compiler identity and asset digest. Cache mode and runtime native compilation retain existing lowering. The candidate still requires numerical inference acceptance.

Offline asset generation also accepts `--fp32-accumulation blocked` for eligible patch Conv, constant-weight Gemm and long MatMul dot products, and `--layernorm-lowering welford` for channel-ordered statistics at normalization widths up to 1,024. The defaults are `default` and `centered`. [SAM3 profile and validation](../user/sam3-vision.md)

### coreai_ep_smoke

```sh
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib model.onnx \
  --capture build/capture --expected-partitions 0
```

This captures candidates without configuring a compiler/catalog. Inspect the JSON files and select the snapshot for your intended graph. Smoke generates small static FP32 inputs and compares against ORT CPU; it is not a general input-data CLI.

| Option | Purpose |
| --- | --- |
| `--manifest file` | Precompiled catalog |
| `--cache-dir dir`, `--compile-mode mode` | Native cache/mode; a cache implies native mode |
| `--capture dir` | GraphIR/MLIR/Compile diagnostics |
| `--expected-partitions N` | Expected Core AI partitions |
| `--expected-generations N`, `--expected-hits N`, `--expected-repairs N` | Expected native cache statistics |
| `--repeat N`, `--cpu-only 0\|1` | Repeats (default 3), Core AI policy (default automatic policy) |
| `--optimization disabled\|basic` | ORT optimization; default disabled |
| `--export-context file`, `--context-embed 0\|1` | Export context using Compile API |
| `--session-context file` | Export using session configuration; incompatible with export/base |
| `--context-base file`, `--from-memory 0\|1` | External-context base path / memory load |
| `--reference-model file` | Original ONNX CPU reference for restored-model validation |
| `--context-prefix value` | Context partition-name prefix |
| `--session-only 0\|1` | Create a session without numerical inference |

All options use `--key value`. Export/session-only expects zero Runs.

### coreai_native_probe (experimental)

```sh
build/release/coreai_native_probe input.mlir build/candidate.aimodel
```

A development target for investigating upstream MLIR writer limitations. Do not treat its output as a valid Core AI asset. Use `coreai_ep_compile` for normal serialization.

## Host Python tools

| Tool | Arguments/purpose |
| --- | --- |
| `tools/validate_local.py` | `--build` (default build/release), `--fixture-python` (current Python), `--reference-python`, `--prepare-only`, `--timeout` (default 120 seconds), mutually exclusive `--native` / `--native-compile` / `--partitions` / `--context`; see [testing](../developer/testing.md) |
| `tools/fixtures/prepare_ios_validation.py` | `--build` (default build/release), `--output` (default build/ios-fixtures); prepare six models, native assets, and expected values in a new output |
| `tools/validation/validate_v2.py` | `--fixtures DIR --request request.json REPORT...` checks saved policy reports against the original request. Exit codes are 0 for pass, 1 for failure and 2 for incomplete or inconsistent records |
| `tools/fixtures/prepare_branch_validation.py` | `--build DIR --output NEW_DIR`. Build a v2 fork/join fixture with four native assets and two public outputs. |
| `tools/fixtures/prepare_operator_validation.py --suite precision` | Build v2 fixtures and native assets for MatMul, Gemm and two Softmax lowerings over two input ranges. Use `--build DIR --output NEW_DIR`. |
| `tools/validation/compare_operator_graphir.py` | `--fixtures DIR --captures DIR --build DIR --output NEW_DIR`. Reconstruct ONNX from the precision snapshots and check attributes, connectivity and CPU outputs against the original operators. |
| `tools/validation/compare_model_preparation.py` | `--fixtures DIR --original PATH --build DIR --output NEW_DIR`. Compare the original ViT ONNX or SAM3 export directory with the prepared ONNX on identical inputs using ORT CPU. Reuse existing references via `--baseline-cache DIR`. |
| `tools/fixtures/prepare_v2_model.py` | `--fixtures V1_DIR --model mixed\|vit_tiny\|sam3_vision --output NEW_DIR`. Reuse the assets and inputs. Real models require `--preparation PATH/summary.json` from the previous comparison. |
| `tools/validation/record_environment.py` | Required `--ort-root`, `--output`; optional `--reference-python`; record Mac SDK/ORT/reference-package versions and hashes, targeting the default ORT-1.27.0 layout |
| `tests/fixtures/generate_onnx.py output` | Generate basic ONNX fixtures without importing the Core AI converter |

```sh
uv run python tools/validate_local.py --native-compile --timeout 240
uv run python tools/fixtures/prepare_ios_validation.py --output build/ios-fixtures-next
uv run python tools/validation/record_environment.py \
  --ort-root path/to/onnxruntime-1.27.0 --output build/environment.json
```

`record_environment.py` defaults to `reference/python/.venv/bin/python` for the reference environment. Create its output parent directory first. Provenance recording does not demonstrate inference success.

## Reference Python (development only)

```sh
uv sync --project reference/python
uv run --project reference/python python reference/python/generate_assets.py build/reference-assets
uv run --project reference/python python reference/python/validate_cpp_ir.py build/graph.mlir
uv run --project reference/python python reference/python/check_native_asset.py \
  graph.json build/model.aimodel --compile-dir build/odix-check
```

`validate_cpp_ir.py` accepts one or more inputs; `--reference-asset path` saves a reference asset only with a single input. `check_native_asset.py` checks bytecode/versioned import/I/O/constants, and optionally ODIX lowering into a new `--compile-dir`. Run these in the reference venv; they are not part of the product runtime.

See [iOS CLI reference](ios-cli.md) for preparation, signing, and device scripts.

## ViT / transformer validation

| Tool | Purpose |
| --- | --- |
| `tools/fixtures/prepare_vit_validation.py` | Checksum-verified pretrained ViT, fixed input specialization, C++ graph capture and native saving; `--download`, `--model`, `--build`, `--output`, optional `--reference-python`, `--run` |
| `tools/fixtures/prepare_operator_validation.py` | 22 small numerical fixtures and native assets; `--build`, `--output`, optional `--reference-python`, `--run` |
| `tools/validate_model.py` | Mac direct / ORT numerical rerun; `--fixtures`, `--output`, `--build`, `--policy cpu_only|default|both`, `--save-tensors`, `--low-memory` |
| `coreai_model_validate` | `fixtures plugin cpu_only|default|cpu_reference report.json [--save-tensors] [--low-memory]`; shared Mac / iOS numerical harness |
| `tools/common/model_support.py` | Host-only specialization / constant folding and local ORT library environment |

See [validation instructions](../user/vit.md). Pass the same `--fixtures` to `ios_device.py` build / deploy and smoke / run / collect.

## SAM3 vision tools

| Tool | Purpose / options |
| --- | --- |
| `tools/sam3/export_sam3_vision.py` | Full pretrained vision stages and source references; `--checkpoint`, `--output`, `--image-size`, `--query-chunk`, `--runs`, `--threads`, `--resume`, `--reference-precision`, `--refresh-references`; diagnostic `--stage`, `--save-boundaries` |
| `tools/sam3/prepare_sam3_vision.py` | Complete ONNX external weights, 34 native assets, named-region catalog and binary fixtures; `--export`, `--output`, `--build`, `--reference-python`, `--resume`, `--reuse-prepared`, `--linear-layout`, `--softmax-lowering primitive|registered`, `--run` |
| `tools/sam3/sam3_images.py` | Verify three pinned public photos; `--output`, optional `--download` for missing files; writes photo credits and preprocessing recipe |
| `tools/sam3/prepare_sam3_images.py` | New real-photo suite with exact official-preprocessor agreement and two FP64 attention routes; `--checkpoint`, `--prepared`, `--images`, `--output`, `--threads`; reuses unchanged verified native assets |
| `tools/sam3/prepare_accumulation_trial.py` | Builds a catalog and native assets with the selected FP32 accumulation and normalization from an existing SAM3 v2 product fixture. Records before/after SHA-256 for each asset. [Options and commands](../user/sam3-vision.md) |
| `tools/sam3/diagnose_sam3.py` | PyTorch FP32 SDPA/chunked profiles and same-input original/prepared ONNX stage comparisons; `--checkpoint`, `--export`, `--prepared`, `--fixtures`, `--build`, `--output`, `--run-index`, `--threads`, `--profiles-only` |
| `tools/sam3/probe_sam3_fp64.py` | Diagnostic FP64 stage semantics and GELU constant rounding; `--checkpoint`, `--prepared`, `--diagnosis`, `--build`, `--output`, `--layers` |
| `tools/fixtures/prepare_operator_validation.py --suite sam3` | 12 additional small operator probes |
| SAM3 `prepare_sam3_vision.py from-onnx` / `prepare_sam3_images.py from-onnx` | Prepare a CPU-only v2 fixture from a combined ONNX, external weights and preprocessed FP32 inputs. `--model`, `--inputs`, `--output` |
| `tools/validate_model.py --reference-only` | V2 publishes or verifies all ORT CPU output tensors and manifests. V1 compares CPU outputs with stored references. |
| `coreai_ep_smoke --capture-scope regions` | Named-region coverage / quotient DAG verification without claiming partitions |

See the [complete workflow and acceptance gates](../user/sam3-vision.md). Binary fixture `data_file` paths are relative to the suite root.

## Diagnosing a Mac v2 partition

To investigate a numerical failure, replay one product case under the same policy and capture the actual EP partition inputs and outputs. This example selects SAM3 vision image input `0`.

```sh
uv run python tools/validation/diagnose_partitions.py \
  --fixtures build/mac-v2-proof/sam3 --build build/mac-validation \
  --result build/mac-v2-sam3-check --baseline-cache build/sam3-cpu-v2/run/baselines \
  --model sam3_vision --input-id 0 --policy cpu_only --output build/sam3-region-diagnosis
```

`local` compares each captured EP output with ORT CPU running the original ONNX partition on **the exact bytes that partition received from the EP**. `accumulated` compares the same EP output with the corresponding named tensor from the complete prepared ONNX model running on ORT CPU **from the original image input**. For a branched graph, `first_exceedance` identifies the first out-of-tolerance output in the reported dependency order. The diagnostic verifies that all public outputs from both instrumented runs match their respective product-run outputs bit for bit.

To examine individual operations, pass zero-based source ONNX node indices, for example `--probe-node 0 --probe-node 1`. The diagnostic recompiles the region with those static FP32 outputs exposed. It verifies the original region outputs on both Core AI and ORT CPU before reporting the intermediate comparisons. If exposing an intermediate changes a region output, the diagnosis is incomplete.

A new output directory contains `summary.json` with maximum absolute errors, out-of-tolerance counts and first failing elements. Temporary tensors are removed on exit. Diagnostic exit codes are 0 for all comparisons within tolerance, 1 for a numerical exceedance and 2 for an incomplete diagnosis. The original product run retains its own verdict.

## Tracing an incoming difference through a SAM3 window attention block

Use a completed Mac v2 run to capture the block inputs produced by the ORT CPU and Core AI EP paths for the same image. The trace checks the full block output and follows the attention, MLP and residual additions at each out-of-tolerance coordinate, applying both inputs to the same weights.

```sh
uv run python tools/sam3/trace_block_drift.py \
  --fixtures build/mac-v2-proof/sam3 --build build/mac-validation \
  --result build/mac-v2-sam3-check --baseline-cache build/sam3-cpu-v2/run/baselines \
  --input-id 0 --policy default --block block_16 --output build/sam3-block-trace/block_16-default
```

For `block_20`, use `--policy cpu_only --block block_20` and a new output directory. In `summary.json`, `failing_coordinates` uses NHWC order. Within `coreai` or `cpu`, each signed difference is the value on the EP-path input minus the value on the CPU-path input, holding that backend fixed. `product_delta` compares the actual EP block output with the original ORT CPU block output. `delta_with_cpu_input_mlp` substitutes only the MLP term from the CPU-path input at the final residual addition and compares the resulting value with the original CPU output. Diagnostic exit code 0 indicates a completed measurement.
