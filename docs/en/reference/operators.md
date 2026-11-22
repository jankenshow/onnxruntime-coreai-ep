# Operator support and restrictions

[日本語](../../ja/reference/operators.md) | [English](operators.md)

[Contents](../README.md)

## Operators validated through conversion and inference

| ONNX operator | Supported subset | Validation coverage |
| --- | --- | --- |
| `Add` | Multidirectional broadcast, including scalars | Same shape, different ranks, singleton expansion, scalar addition |
| `MatMul` | Two rank-2 inputs with matching inner dimensions | Runtime inputs, immutable weights, constant-only function |
| `Relu` | Tensors and scalars within the supported profile | Standalone, inside MLPs, and fused with other operators |

Mac validation covers native generation and real inference. iOS device validation covers the three basic operators, MLPs, and mixed CPU execution; it does not repeat every Mac scalar/broadcast fixture.

Common requirements: **model opset 17, standard domain, FP32, positive static shapes, rank at most 16, and non-overridable initializers**. Scalars use rank 0. Native serialization requires each dimension to fit a positive int32. Accepted operator schemas are Add 14 / MatMul 13 / Relu 14; these do not mean models with opset 14 or 13 are accepted.

## Unsupported operators and tested CPU paths

| Operator | Current handling |
| --- | --- |
| `Sin` | No Core AI lowering; standalone and mixed CPU fallback validated on Mac and iOS |
| `If` | Stays on CPU; implicit dependencies and both branches tested on Mac; nested graphs are not claimed |
| `Identity` | No dedicated lowering; Mac partition tests include removal by ORT |
| Other ONNX operators | Unimplemented; individual Core AI feasibility has not been established |

FP16, integer/quantized types, dynamic shapes, zero dimensions, vector/batched MatMul, custom domains, extra attributes, and overridable initializers are outside the profile. Exact NaN/Inf/signed-zero semantics are not guaranteed.

## Validated environments and limits

| Environment | Validated scope |
| --- | --- |
| macOS 27 / Apple silicon, ORT 1.27.0 / API 27 | Numerical inference for native serialization, automatic compilation, caching, partitioning, and EPContext |
| iOS 27.2.1 / arm64, ORT 1.25.1 / API 25 | Nine cases per CPU-only/default policy; 30 direct and 60 EP Core AI Runs |

Acceptance uses finite FP32 numerical comparisons and Core AI counters. It is not exhaustive coverage of shapes, ranks, devices, or OS versions. Real-model speedups and GPU/ANE utilization need separate evaluation. The iOS API-25 configuration disables EPContext and on-device native compilation.

Implementation: [graph.cc](../../../src/graph/graph.cc), [graph_reader.cc](../../../src/plugin/graph_reader.cc), [native_serializer.cc](../../../src/compiler/native_serializer.cc).
