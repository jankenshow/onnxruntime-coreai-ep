# Supported ONNX operators and measured FP32 output errors

[日本語](../../ja/reference/operators.md) · [English contents](../README.md)

As of 2026-12-06, the Core AI EP supports 31 standard ONNX operators. On Mac, we measured all 31 against ORT CPU using 37 single-node models. Every model ran as one Core AI partition. No output element exceeded tolerance under either the `cpu_only` or the `default` policy.

## Reading the measurements

- The **reference output** is the FP32 output of the same ONNX model run with ONNX Runtime’s CPU Execution Provider alone. The **measured output** is the FP32 output of ONNX Runtime using the Core AI EP on the same Mac, with the same inputs and weights. `cpu_only` and `default` name the Core AI compute policy on the measured side. This comparison uses no PyTorch output.
- Each cell reports `max(abs(EP − ORT CPU))` over every tested input, output tensor and element for that operator. Values are rounded to six significant digits. A zero means every measured absolute difference was zero. This metric does not distinguish signed zeros or give an error bound for other inputs.
- A single-node test passes when each element is finite and satisfies `abs(EP − CPU) <= 1e-5 + 1e-4 × abs(CPU)`. For the same absolute error, a reference value closer to zero has a tighter tolerance. [Validation design](../developer/validation-design.md)

## Supported configurations and single-node measurements

All entries require the standard domain, **model opset 17**, FP32 data and static shapes of rank 0–16. Scalars are supported. Each dimension must fit in a positive int32. The schema column gives the operator version selected by opset 17. INT64 inputs are limited to immutable metadata such as shapes, axes and indices. FP16, runtime integer inputs, quantization, dynamic or empty dimensions and overridable initializers are outside this profile. [Operator and attribute checks](../../../src/graph/operators.cc) · [Graph constraints](../../../src/graph/graph.cc) · [Native serialization](../../../src/compiler/native_serializer.cc)

Measurements used Apple silicon, macOS 27.2.1 (26B131), ORT 1.32.0 / C API 27. Each of the three basic models ran with five inputs. Each of the 22 Transformer and 12 SAM3 models ran with three inputs, for 117 Core AI EP executions per policy. Both outputs of each `Split` case were compared.

ORT graph optimizations were disabled, with one intra-op and one inter-op thread. The three basic models used deterministic signed input patterns. The other 34 used seeded uniform samples `x ∈ [0.1, 1.5)`, transformed to `(x − 0.5) × 1000` for `Softmax` and `(x − 0.5) × 4` for `Erf` and `Tanh`.

| ONNX operator | Schema | Supported subset | Example tested | Max absolute error `cpu_only` | Max absolute error `default` |
|---|---:|---|---|---:|---:|
| `Add` | 14 | FP32 addition with multidirectional broadcasting, including scalars | `[2,3] + [2,3]` | 0 | 0 |
| `Cast` | 13 | FP32 input with FLOAT as the only target | `[2,3]` FP32 → FP32 | 0 | 0 |
| `Concat` | 13 | 1–1,024 inputs with matching dimensions outside the specified axis | `[2,3], [2,4]`, `axis=-1` | 0 | 0 |
| `Conv` | 11 | NCHW 2D, group 1, static nonnegative pads, positive strides and dilations, optional bias, auto_pad=NOTSET | `2×2, stride=2, pad=0` / `3×3, pad=1` | 0 | 1.90735e-06 |
| `ConvTranspose` | 11 | NCHW 2D, group 1, zero pads and output_padding, auto_pad=NOTSET, optional bias | `2×2, stride=2` | 0 | 2.38419e-07 |
| `Div` | 14 | FP32 division with multidirectional broadcasting | `[2,1,3], [4,3]` | 0 | 0 |
| `Erf` | 13 | Elementwise FP32 error function | `[2,3]` | 2.83122e-07 | 1.19209e-07 |
| `Expand` | 13 | Broadcast input shape with a constant INT64 target vector | `[1,3] → [2,4,3]` | 0 | 0 |
| `Flatten` | 13 | Static axis, including negative axes, rank-2 output | `[2,3,4], axis=-1` | 0 | 0 |
| `Gather` | 13 | One immutable INT64 scalar index, including in-range negative indices | `axis=-1, index=-1` | 0 | 0 |
| `Gemm` | 13 | Rank 2, transA/B, finite alpha/beta, optional broadcastable C | `transA=transB=1, alpha=0.5, beta=2` | 2.38419e-07 | 2.38419e-07 |
| `Identity` | 16 | Forward the FP32 input | `[2,3]` | 0 | 0 |
| `LayerNormalization` | 17 | Normalize from axis to the last dimension, matching scale and bias required, finite nonnegative epsilon, one output, stash_type=1 | `[2,3,4], axis=1, epsilon=1e-5` | 4.76837e-07 | 2.98023e-07 |
| `MatMul` | 13 | Both ranks ≥2, matching inner dimensions, broadcastable batch dimensions | `[2,3] × [3,2]` / `[2,1,3,4] × [5,4,6]` | 0 | 4.76837e-07 |
| `MaxPool` | 12 | NCHW 2D, zero padding, floor mode, storage_order=0, values-only output | `2×2, stride=2` | 0 | 0 |
| `Mul` | 14 | FP32 multiplication with multidirectional broadcasting | `[2,1,3], [4,3]` | 0 | 0 |
| `Neg` | 13 | Elementwise FP32 negation | `[2,3]` | 0 | 0 |
| `Pad` | 13 | Constant mode, immutable nonnegative INT64 pads, optional FP32 scalar fill | 1 at each H end, 2 at each W end (fill 0 / 2.5) | 0 | 0 |
| `Pow` | 15 | FP32 base and exponent with multidirectional broadcasting | `[2,1,3], [4,3]` | 1.19209e-07 | 1.19209e-07 |
| `ReduceMean` | 13 | Static axes, keepdims 0 or 1 | `axes=[0,-1], keepdims=0` / `axes=[-1], keepdims=1` | 1.19209e-07 | 1.19209e-07 |
| `Relu` | 14 | Elementwise FP32 ReLU, including scalars | `[2,3]` | 0 | 0 |
| `Reshape` | 14 | Constant INT64 vector, allowzero=0, copy a dimension with 0, at most one inferred -1 | `[2,3,4] → [2,6,2]` (`[0,-1,2]`) | 0 | 0 |
| `Slice` | 13 | Immutable INT64 starts and ends, optional constant axes and steps, positive step, nonempty result | `axis=-1, start=-5, step=2` | 0 | 0 |
| `Softmax` | 13 | Static axis (default -1), primitive or registered lowering | `[2,3,4], axis=1, primitive` | 5.96046e-08 | 5.96046e-08 |
| `Split` | 13 | Static axis, constant INT64 sizes or equal parts, multiple outputs | `axis=-1, sizes=[2,1]` / 2 equal parts on axis 0 | 0 | 0 |
| `Sqrt` | 13 | Elementwise FP32 square root | `[2,3]` | 0 | 0 |
| `Squeeze` | 13 | Remove singleton dimensions, constant INT64 axes or all singleton dimensions if omitted | `[1,2,1,3], axes=[0,-2]` | 0 | 0 |
| `Sub` | 14 | FP32 subtraction with multidirectional broadcasting | `[2,1,3], [4,3]` | 0 | 0 |
| `Tanh` | 13 | Elementwise FP32 hyperbolic tangent | `[2,3]` | 1.19209e-07 | 1.19209e-07 |
| `Transpose` | 13 | Static permutation, reverse dimensions if omitted | `perm=[2,0,1]` / omitted (reverse) | 0 | 0 |
| `Unsqueeze` | 13 | Insert singleton dimensions at distinct constant INT64 axes | `[2,3], axes=[0,-1]` | 0 | 0 |

## Input scale and Softmax implementation

The table gives the maximum absolute error for fixed FP32 inputs drawn from a uniform distribution over `[-1, 1)` and for the same inputs multiplied by 1,000. Scaling applies to both matrices for `MatMul` and to both matrices and the bias for `Gemm`. The `MatMul` shapes were `[2,1,3,4] × [5,4,6]`. The `Gemm` shapes were `[3,2] × [4,3]` with bias `[4]`, both transpose flags set, `alpha=0.5, beta=2`. Both `Softmax` assets used `[2,3,4]` and `axis=1`. The `primitive` asset subtracts the maximum and uses elementary operations. The `registered` asset requests the SDK’s registered Softmax implementation.

| Operator or implementation | `cpu_only` original | `cpu_only` ×1,000 | `default` original | `default` ×1,000 |
|---|---:|---:|---:|---:|
| `MatMul` | 0 | 0 | 2.38419e-07 | 0.25 |
| `Gemm` | 1.49012e-08 | 0.03125 | 5.96046e-08 | 0.03125 |
| `Softmax` (primitive) | 2.98023e-08 | 9.09495e-13 | 5.96046e-08 | 1.81899e-12 |
| `Softmax` (registered) | 8.9407e-08 | 0 | 5.96046e-08 | 1.81899e-12 |

For `MatMul` under `default`, scaling the inputs raised the maximum absolute error to 0.25. Every element still satisfied the tolerance above, which includes a relative term. A separate check compared direct Core AI execution of the same asset against execution through the EP. Their outputs were bit-identical in both repeats for all four assets, two inputs and two policies.

## Isolated FC and GELU measurements with SAM3 weights and activations

We ran the prepared SAM3 vision encoder ONNX on ORT CPU with the `astronaut` image and captured the FP32 tensor **immediately before** each operation. We fed that same tensor and the original weights to ORT CPU and the Core AI EP, then compared the outputs **immediately after** the operation. The isolated ORT CPU output was bit-identical to the corresponding intermediate output of the original graph.

`fc1` and `fc2` are each one `Gemm` with bias. The shape for `fc1` is `[5184,1024] → [5184,4736]`, and `fc2` reverses those dimensions. GELU is a `Div → Erf → Add → Mul → Mul` subgraph on `[1,72,72,4736]`. The ONNX operator named `Gelu` is outside the 31 entries above.

| Block | Core AI policy | fc1 max absolute error | GELU max absolute error | fc2 max absolute error |
|---|---|---:|---:|---:|
| `block_16` | `cpu_only` | 1.33514e-05 | 4.76837e-07 | 0.000106812 |
| `block_16` | `default` | 2.47955e-05 | 4.76837e-07 | 0.000137329 |
| `block_20` | `cpu_only` | 5.24521e-06 | 4.76837e-07 | 1.10865e-05 |
| `block_20` | `default` | 8.58307e-06 | 4.76837e-07 | 2.38419e-05 |

**Both the FC layers and GELU produced different FP32 outputs on ORT CPU and the Core AI EP when given identical inputs.** All 12 cases had bit differences between these two paths. Zero elements exceeded the single-node tolerance above. Direct Core AI and the EP were bit-identical in all 12 cases. Propagation of differences from preceding layers is measured separately. [SAM3 vision validation](../user/sam3-vision.md)

## FP32 accumulation in SAM3 attention MatMul

The original ONNX on ORT CPU and a single-operation Core AI asset received the same FP32 attention probabilities and values. Both source blocks received the same stem output on ORT CPU. This exercises the global attention geometry of `block_07` as well as the window attention of `block_00`. The table gives the maximum absolute error over each complete output.

| Dot-product length / output elements | Original cpu_only | Original default | 256-term partials cpu_only | 256-term partials default |
| --- | ---: | ---: | ---: | ---: |
| 576 / 2,359,296 | 5.72e-6 | 5.72e-6 | 0 | 0 |
| 5,184 / 262,144 | 2.72e-5 | 5.20e-5 | 0 | 0 |

In these two cases every output bit matched ORT CPU with the blocked reduction. [Whole-model reproduction](../user/sam3-vision.md)

## Whole-model and iOS coverage

The Mac whole-model checks use `abs(EP − CPU) <= 1e-3 + 1e-3 × abs(CPU)` for each output element. [Numerical profiles](../../../tools/validation/validation_contract.py)

- **ViT on Mac** passed on three inputs with 1,000 logits each and two repeats per policy. Maximum EP versus ORT CPU absolute error was `1.31130e-5` for `cpu_only` and `1.02520e-5` for `default`. [ViT validation](../user/vit.md)
- **SAM3 vision encoder on Mac** passed both policies with the blocked-accumulation and Welford assets. All nine outputs on three real photos, repeated twice, met tolerance against ORT CPU. Direct Core AI and the EP matched byte for byte. The original assets exceeded tolerance on eight elements per repeat under `cpu_only` and 35 under `default`. [SAM3 vision results](../user/sam3-vision.md)
- **iOS 27.2.1 / arm64 / ORT 1.25.1** device runs cover the three basic operators, an MLP, mixed CPU execution and ViT. A comparable per-operator device error table for all 31 operators is still pending. [iOS validation](../user/ios.md)
- CPU fallback for `Sin` has been tested on Mac and iOS, and both CPU branches of runtime `If` on Mac. Operations such as `Shape`, `Equal` and `Where` that the host folds during model preparation are outside the count of operators the EP accepts at runtime.

## Reproducing the single-node and input-scale tables on Mac

Build the macOS EP, native serializer and validation tools. Set `b` to that build directory and choose a fresh directory for each `--output`. [Build instructions](../developer/build.md)

```sh
b=build/mac-validation
uv run python tools/fixtures/prepare_ios_validation.py --build "$b" --output build/reference-basic-fixtures
uv run python tools/validate_model.py --build "$b" --fixtures build/reference-basic-fixtures/fixtures --output build/reference-basic-results
uv run python tools/fixtures/prepare_operator_validation.py --suite transformer --build "$b" --output build/reference-transformer --run
uv run python tools/fixtures/prepare_operator_validation.py --suite sam3 --build "$b" --output build/reference-sam3 --run
uv run python tools/fixtures/prepare_operator_validation.py --suite precision --build "$b" --output build/reference-precision --run
```

For the first table, select `add`, `matmul` and `relu` from the basic suite and all single-node cases from the Transformer and SAM3 suites. In each policy JSON, take `max_abs_error` from `cpu_comparison_checks` with `stage=ort_ep` on the case and `reference=onnx_cpu` on the check. Use `partitions` and `coreai_runs` to confirm execution. For the v2 scale comparison, read `max_absolute_error` from `checks` where `comparison_id=ep_numeric`. [Basic fixtures](../../../tools/fixtures/prepare_ios_validation.py) · [Operator fixtures and input generation](../../../tools/fixtures/prepare_operator_validation.py) · [ORT CPU comparison](../../../examples/ios/OrtValidation.cc)
