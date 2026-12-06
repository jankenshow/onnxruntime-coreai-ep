# Operator support and restrictions

[日本語](../../ja/reference/operators.md) | [English](operators.md)

[Contents](../README.md)

Validation statements apply only to their stated environments, shapes, attributes and baselines. Under the [revised design](../developer/validation-design.md), FP64 diagnostic agreement alone does not establish ONNX conformance. Preserve historical evidence; unmigrated checks do not become v2 passes by reinterpretation.

## Operators validated through conversion and inference

| ONNX operator | Supported subset | Validation coverage |
| --- | --- | --- |
| `Add` | Multidirectional broadcast, including scalars | Same shape, different ranks, singleton expansion, scalar addition |
| `MatMul` | Rank-2 inputs with matching inner dimensions; see below for ViT rank-3 / rank-4 inference | Runtime inputs, immutable weights, constant-only function |
| `Relu` | Tensors and scalars within the supported profile | Standalone, inside MLPs, and fused with other operators |

Mac validation covers native generation and real inference. iOS device validation covers the three basic operators, MLPs, and mixed CPU execution; it does not repeat every Mac scalar/broadcast fixture.

Common requirements: **model opset 17, standard domain, FP32, positive static shapes, rank at most 16, and non-overridable initializers**. Scalars use rank 0. Native serialization requires each dimension to fit a positive int32. Accepted operator schemas are Add 14 / MatMul 13 / Relu 14; these do not mean models with opset 14 or 13 are accepted.

## ViT additions and validation status

The 22 small cases pass the C++ graph reader, native saving, Apple importer, and ODIX compilation. On 2026-11-22, the complete 616-node pretrained ViT passed numerical validation on Mac and an iOS device: CPU only / default, direct / ORT EP, eight cases and 24 Core AI runs. Each EP case executes one partition three times.

Operators exercised numerically inside ViT are `Add`, `MatMul`, `Conv`, `Reshape`, `Transpose`, `Concat`, `ReduceMean`, `Sub`, `Pow`, `Sqrt`, `Div`, `Mul`, `Softmax`, `Erf`, `Gather`, and `Gemm`. Additional small cases for `Expand`, `Flatten`, `Identity`, `LayerNormalization`, and `Tanh` have compilation evidence only; numerical acceptance remains unverified. ViT normalization uses decomposed arithmetic rather than a `LayerNormalization` node. This does not cover every shape or attribute combination. See [validation instructions and scope](../user/vit.md).

| Operator (schema) | Implemented scope |
| --- | --- |
| `MatMul` (13), expanded | Rank >= 2 with batch broadcasting; rank 1 unsupported |
| `Sub`, `Mul`, `Div` (14), `Pow` (15) | FP32 broadcasting |
| `Erf`, `Sqrt`, `Tanh` (13), `Identity` (16) | FP32; Identity forwards its input |
| `Transpose` (13) | Static permutation, including default reverse order |
| `Reshape` (14) | Constant INT64 shape, copied dimensions via 0, one inferred -1, allowzero=0 |
| `Expand` (13), `Flatten` (13) | Constant INT64 target / static axis |
| `Softmax` (13) | Static axis; stable max-subtraction decomposition |
| `ReduceMean` (13) | Static axes, keepdims 0 / 1 |
| `LayerNormalization` (17) | FP32, axis / epsilon, required Scale and Bias, one output, stash_type=1 |
| `Concat` (13) | FP32, static axis |
| `Gather` (13) | Immutable INT64 scalar index only, including negative indices |
| `Conv` (11) | NCHW 2D, group=1, no padding, positive strides / dilations, optional bias |
| `Gemm` (13) | Rank 2, transA / transB, alpha / beta, broadcast bias |

INT64 is immutable shape / axes / index / padding metadata, not a runtime integer tensor type. Only allowed attributes are read; shapes and schemas are checked. Fingerprints normalize schema defaults materialized by ORT. The host preparation tool folds the ViT export's Shape / Slice / Unsqueeze / Equal / Where shape calculations; general runtime conversion for those operators is not implemented.

## SAM3 vision additions awaiting Core AI numerical acceptance

Native saving, Apple importing, and ODIX compilation cover all 32 layers and the FPN, plus 12 small operator probes. PyTorch SDPA, chunked PyTorch, ONNX CPU, and Core AI numerical gates remain separate. Check execution reports for the latest status. See [SAM3 vision instructions](../user/sam3-vision.md).

| Operator (schema) | Implemented scope |
| --- | --- |
| `Split` (13) | Static axis, constant INT64 sizes or equal parts, multiple outputs |
| `Squeeze`, `Unsqueeze` (13) | Constant INT64 axes; omitted Squeeze axes |
| `Slice` (13) | Constant INT64 starts / ends / axes / steps, positive steps, negative indices and end clamping; no empty output |
| `Neg` (13), `Cast` (13) | FP32 Neg; FLOAT-to-FLOAT Cast only |
| `Pad` (13) | Constant nonnegative INT64 pads, constant mode, scalar FP32 padding value |
| `Conv` (11), expanded | Group-1 2D with static nonnegative padding |
| `ConvTranspose` (11) | 2D, group=1, zero padding / output_padding, optional bias |
| `MaxPool` (12) | 2D, no padding, floor mode, no indices output |

Native runtime `If` is not supported. Host fixed-input preparation inlines only constant-condition branches, retaining captured runtime values. Runtime conditions stay on CPU.

## Unsupported operators and tested CPU paths

| Operator | Current handling |
| --- | --- |
| `Sin` | No Core AI lowering; standalone and mixed CPU fallback validated on Mac and iOS |
| `If` | Stays on CPU; implicit dependencies and both branches tested on Mac; nested graphs are not claimed |
| Other ONNX operators | Unimplemented; individual Core AI feasibility has not been established |

FP16, runtime integer/quantized types, dynamic shapes, zero dimensions, vector MatMul, custom domains, unapproved attributes, and overridable initializers are outside the profile. Exact NaN/Inf/signed-zero semantics are not guaranteed.

## Validated environments and limits

| Environment | Validated scope |
| --- | --- |
| macOS 27 / Apple silicon, ORT 1.27.0 / API 27 | Numerical inference for native serialization, automatic compilation, caching, partitioning, and EPContext; complete ViT direct / precompiled EP inference |
| iOS 27.2.1 / arm64, ORT 1.25.1 / API 25 | Basic suite: 30 direct and 60 EP runs. ViT: two cases per CPU-only/default policy, six direct and six EP Core AI runs |

Acceptance uses finite FP32 numerical comparisons and Core AI counters. It is not exhaustive coverage of shapes, ranks, devices, or OS versions. Real-model speedups and GPU/ANE utilization need separate evaluation. The iOS API-25 configuration disables EPContext and on-device native compilation.

Implementation: [operators.cc](../../../src/graph/operators.cc), [graph.cc](../../../src/graph/graph.cc), [graph_reader.cc](../../../src/plugin/graph_reader.cc), [native_serializer.cc](../../../src/compiler/native_serializer.cc).
