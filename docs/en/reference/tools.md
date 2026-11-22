# Tool reference

[日本語](../../ja/reference/tools.md) | [English](tools.md)

[Contents](../README.md)

Run commands from the repository root. Build C++ CLIs with the [Mac build](../developer/build.md). `graph.json` is a GraphIR snapshot emitted by the C++ graph reader, not an ONNX file.

## C++ CLIs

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
| `tools/prepare_ios_validation.py` | `--build` (default build/release), `--output` (default build/ios-fixtures); prepare six models, native assets, and expected values in a new output |
| `tools/record_environment.py` | Required `--ort-root`, `--output`; optional `--reference-python`; record Mac SDK/ORT/reference-package versions and hashes, targeting the default ORT-1.27.0 layout |
| `tests/generate_onnx.py output` | Generate basic ONNX fixtures without importing the Core AI converter |

```sh
uv run python tools/validate_local.py --native-compile --timeout 240
uv run python tools/prepare_ios_validation.py --output build/ios-fixtures-next
uv run python tools/record_environment.py \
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
