# Architecture and execution flow

[日本語](../../ja/developer/architecture.md) | [English](architecture.md)

[Contents](../README.md)

## Directories

| Location | Responsibility |
| --- | --- |
| `src/plugin` | ORT factory, capability checks, graph reader, Compile/Compute, EPContext nodes |
| `src/graph` | GraphIR, shape validation, fingerprints, safe DAG partitioning |
| `src/compiler` | C++ native AICode / `.aimodel` serializer |
| `src/artifact` | Catalog, native cache, and EPContext bundle verification/storage |
| `src/runtime` | Synchronous Swift-bridge wrapper and model lifetime |
| `swift/CoreAIRuntimeBridge` | Core AI async load/run, tensor conversion, C ABI |
| `include/coreai_ep` | GraphIR, runtime, bridge, and statistics declarations |
| [`tools/`](../../../tools/README.md) | C++ CLIs and host validation/preparation tools |
| `scripts` | ORT checkout/import/build, signing, and device operations |
| `examples` | C++ ORT client and iOS validation app |
| `tests` | Contracts, partitions, serialization, real ORT/Core AI integration |
| `reference/python` | Development-only reference writer/importer/checker |
| `docs/ja`, `docs/en` | Public documentation |
| `build`, `third_packages` | Ignored generated artifacts, dependency sources, and binaries |
| `etc/plans`, `etc/reports` | Ignored local plans and execution evidence |

## Regular inference

```mermaid
flowchart LR
  O["ONNX"] --> R["ORT graph"]
  R --> G["C++ GraphIR"]
  G --> B["native compiler or catalog"]
  B --> A[".aimodel"]
  A --> S["Swift C ABI"]
  S --> I["Core AI"]
  I --> T["ORT output tensors"]
  R --> C["CPU EP: unsupported nodes"]
```

1. `GetCapability` reads types, shapes, and constants from the ORT graph and checks support. It does not update the native cache.
2. Native mode grows supported regions only when the contracted graph remains acyclic. It uses explicit/implicit inputs and actual node IDs, without assuming contiguous IDs.
3. `Compile` revalidates fused boundaries, then resolves native generation/cache hits or catalog matches. Precompiled mode claims a matching whole graph or individual nodes.
4. `Compute` passes ORT inputs through the C ABI and copies Core AI results into ORT outputs. Unsupported nodes remain with ORT CPU EP.

Semantic conversion does not pass through PyTorch. Product compilation/inference does not invoke Python or conversion-CLI subprocesses.

The [validation design](validation-design.md) uses the received ONNX's CPU outputs to test GraphIR ingestion, native lowering and EP integration separately. ONNX→PyTorch→Core AI, if used, is an optional reference path, not the current product path.

## GraphIR and serializer

GraphIR stores connectivity, types/shapes, constant bytes, and boundaries. It validates operator attributes, arity, schema, and shapes before emission. Snapshot fingerprints retain original boundary order; catalog fingerprints preserve operand order while normalizing boundary arrays and independent-node ordering.

Diagnostic Core AI IR emission and runtime-readable `.aimodel` serialization are separate paths. The native serializer writes the restricted `aicode-20260204-fp32-v1` layout and bytecode. Arbitrary MLIR bytecode is not automatically a valid asset.

## Runtime lifetime and memory

Opaque handles retain Swift models. C++ STL objects and Swift Arrays do not cross the ABI. [bridge.h](../../../include/coreai_ep/bridge.h) requires FP32, row-major host buffers, and positive static shapes.

Descriptors/names are copied at entry and input data is copied into Swift storage. Callers retain output buffers until completion. Output copying respects strides. Zero-copy is unimplemented.

C++ waits for Swift async completion with a condition variable. Model Runs are serialized, and the EP reports concurrent Run unsupported. The product bridge has no cancellation/timeout; validation adds process timeouts. The EP device represents host tensors and does not claim to always be ANE.

## EPContext

API-27 export creates `com.microsoft::EPContext` nodes through ORT Model Editor API and stores asset directories in a versioned bundle. Relative sidecars and embedded attributes are supported. Checksums, bindings, and paths are checked before temporary extraction. ComputeInfo shares ownership of context storage, removed after model release.

iOS API 25 explicitly disables this path and uses catalog-based precompiled inference. See [configuration reference](../reference/options.md).

## External API references

- [Apple Core AI](https://developer.apple.com/documentation/coreai)
- [ORT Plugin EP development](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/development.html)
- [ORT iOS builds](https://onnxruntime.ai/docs/build/ios.html)

Distinguish upstream capabilities from the subset currently implemented and validated by this EP.

ViT shape and attribute contracts live in `src/graph/operators.cc`. Runtime tensors remain FP32; INT64 constants are shape/index metadata only. Catalog fingerprints also normalize schema defaults materialized by ORT. See [ViT validation](../user/vit.md) for the boundary between host ONNX specialization / constant folding and native serialization.

SAM3 vision maps one complete ONNX to 34 precompiled assets. See [SAM3 vision](../user/sam3-vision.md) for named-region catalogs, quotient DAG checks, binary fixtures, direct stage chaining, and sequential CPU reference lifetime.

Weight fingerprints and asset checksums are streamed while preserving existing canonical JSON / catalog keys. After Compile verifies an artifact, runtime state keeps only boundary names, shapes and dtypes in `RuntimeSignature`, without retaining initializer copies or internal graphs. EPContext export graphs remain separate until saving completes. `model_cache=per_run` avoids retaining loaded Core AI models.
