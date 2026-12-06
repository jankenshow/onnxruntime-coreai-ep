# Validation and test design

[日本語](../../ja/developer/validation-design.md) | [English](validation-design.md) · [Contents](../README.md)

**ViT and SAM3 vision passed Mac v2 under both policies.** SAM3 used the same 34 precompiled assets with ordered FP32 accumulation and registered Softmax for three real photos, nine outputs and two repeats. No element exceeded tolerance against ORT CPU. Direct Core AI and EP outputs were bit-identical. The next step is the iOS v2 runner and evaluation against device CPU baselines. [SAM3 conditions and reproduction](../user/sam3-vision.md)

## 1. Product boundary

This EP must **reproduce the computation of the ONNX model it receives on Core AI**. External PyTorch-to-ONNX export quality is not an EP acceptance criterion. Primary validation must work for ONNX models without an original PyTorch model.

The product path is `ONNX → ORT graph reader → C++ GraphIR → native serializer → .aimodel → Core AI`. It does not convert ONNX to PyTorch and then to Core AI. PyTorch serves host export and auxiliary diagnosis. GraphIR preserves operations, attributes, edges and constants; it is not a PyTorch model.

Use these identities, recording actual hashes rather than names alone:

| Symbol | Meaning |
| --- | --- |
| P | Optional original PyTorch FP32 output, with implementation, attention settings and weights fixed |
| O_export | ORT CPU output of the ONNX immediately after external export |
| O | ORT CPU-only output of **the exact ONNX supplied to the EP**, in the target environment; the primary product baseline |
| G | GraphIR read from that ONNX; an internal representation, not an output tensor |
| O_G | ORT CPU output of the independent GraphIR-to-ONNX reconstruction. Structure and execution have been checked for single-node MatMul, Gemm and Softmax. |
| D | Direct Core AI output of assets saved natively from G, without ORT execution |
| E | Output of the same ONNX under ORT plus the Core AI EP |
| R | Optional FP32 output of an ONNX-to-PyTorch reference converter; not part of the current product path |
| C_sdk | Output of separate assets generated from R with the official PyTorch-to-Core-AI converter; optional, not implemented |

O_export and O can differ. Repository preparation tools may specialize shapes, fuse Gemm or combine stages. Their output becomes O. Those transformations require their own preparation-tool tests; EP conformance still uses the ONNX actually received. Current SAM3 O is `fixtures/models/sam3_vision.onnx` plus its external weights. A checkpoint hash alone does not identify O.

```mermaid
flowchart LR
  P["P: original PyTorch / optional"] --> X["External export"] --> OX["O_export"]
  OX --> H["Optional preparation"] --> O["ONNX supplied to EP / CPU output O"]
  O --> G["C++ GraphIR G"] --> A["Native .aimodel"] --> D["Core AI direct D"]
  O --> EP["ORT + Core AI EP"]
  A --> EP --> E["EP output E"]
  O -. "Optional reference conversion" .-> R["PyTorch reference R"] -.-> S["SDK converter / C_sdk"]
```

## 2. Responsibility and comparisons

| Comparison ID | Pair | Responsibility and purpose | Acceptance role |
| --- | --- | --- | --- |
| export_quality (1) | P ↔ O_export | Measure external export error | Informational; excluded from EP acceptance |
| preparation | O_export ↔ O | Validate transformations performed by repository preparation tools | Required for those tools when applied |
| reference_onnx_torch (2) | O ↔ R | Validate the ONNX-to-PyTorch reference path | Required when that reference path is used, separate from product conversion |
| reference_torch_coreai (3) | R ↔ C_sdk | Validate the reference converter's Core AI output | Required when using that optional path; its assets are not D's assets |
| frontend | O ↔ O_G and G's structure | Validate ONNX reading and internal representation | Required for frontend changes |
| native_conversion | **O ↔ D** | Native lowering, saving and Core AI execution | **Primary product numerical gate** |
| ep_numeric | **O ↔ E** | End-to-end ONNX reproduction | **Required; local comparisons cannot substitute** |
| application_target (4) | P ↔ D | Original-model approximation and application goals | Informational; an application may set a separate quality target |
| ep_identity (5) | **D ↔ E** | Binding, partition boundaries, copies and execution management | **Required bit equality under matching conditions** |
| numeric_diagnostic | Optional FP64 and operator comparisons | Investigate rounding and conditioning | Auxiliary, never a primary gate |

Numbers 1–5 correspond to the user's comparisons. Product stages 2 and 3 do not exist in the current implementation. Its corresponding internal boundaries are frontend and native_conversion. Adding R/C_sdk references must not make the product depend on PyTorch.

R must be checked against O before being used as an oracle. C_sdk is another comparison implementation, not an assumed ground truth. Missing reference routes are explicitly `not_run`; never invent a PASS. Primary O/D/E checks must run without PyTorch or the SDK converter.

Elementwise signed differences can be recorded as `D - P = (O - P) + (D - O)`. D−O is the product's own difference. Do not subtract maximum absolute errors or RMS values to estimate an export-adjusted error. Errors can cancel; improving P↔D alone does not prove improved product conversion.

## 3. Conditions that must match

Checks use identical input bytes, weights, shapes, dtypes, output names/order and meaning. Preprocess once and share the saved input tensors across implementations; test preprocessing separately. D/E use identical asset hashes, functions, boundary bindings, policies and execution settings controllable through public APIs.

- Configure CPU baselines with only the CPU EP, without Core AI/CoreML providers. Record ORT version, library hash, optimization level, intra/inter-op threads and arena/memory-pattern settings. The reference profile disables optimization and uses one thread for each.
- `cpu_only` and `default` are distinct conditions. Cross-policy bit equality is not required. Different OS/SDK/runtime/assets remain different conditions even under the same policy name.
- Mac and iOS use their own O. Host gold files do not automatically define device CPU correctness. Host CPU ↔ device CPU differences are informational environment comparisons.
- Record Core AI internal GPU/ANE placement as `unknown` when public APIs do not establish it. Do not infer placement from policy names.
- The independent G→ONNX test reconstructor must not call native lowering. Reconstruct operations, attributes and constants without approximating unsupported G. Test structure and execution; an implementation's own output cannot serve as its oracle.

Unverifiable received ONNX outputs, names, external weights or input bytes cause `error`. Tolerances cannot make different model identities acceptable.

Read every output name, position, dtype and shape from the ONNX declaration. Distinguish required inputs from overridable initializers. Bind the supplied/default state and input bytes to each baseline. Run each Core AI input/policy at least twice with identical bytes, comparing D against E for each repetition and each path against its first repetition. Intentional all-CPU fallback requires O↔E and zero Core AI assignments and runs.

## 4. Numerical and bit acceptance

### O↔D, O↔E and local comparisons

O is the numerical reference. Every element of every output must satisfy:

`abs(actual - O) <= atol + rtol * abs(O)`

Widen FP32 inputs exactly to binary64 and read decimal tolerances as binary64. Round multiplication and addition separately to nearest, ties to even. Failure counts and tolerance ratios use the same difference and bound.

First require exact output set/order, shape, dtype and element counts, and no NaN/Inf in the current finite FP32 profile. Atol governs values near zero. Record maximum absolute error, RMS, relative differences, tolerance ratios and ULP diagnostics. A small average error cannot erase individual failures.

| Initial migration profile | Numerical tolerance | Scope |
| --- | --- | --- |
| Small FP32 operators | atol=1e-5, rtol=1e-4 | Starting point for existing small, bounded-input cases; not automatically valid for large reductions |
| Current ViT/SAM3 FP32 | atol=rtol=1e-3 | Preserve the tolerance values while explicitly changing the baseline to O and re-evaluating; do not assume this makes results pass |
| Frontend round trips preserving connections/constants/names only | Bit equality | Same ORT, optimization disabled and operation structure preserved; arithmetic restructuring such as Gemm fusion is excluded |

Version profiles by dtype, attributes, shapes/reduction lengths, input ranges, outputs and policy. A deep model's tolerance is not a universal operator-level tolerance. Changes require a new profile with scope and rationale, preserving prior failures. Choose profiles using development/calibration inputs, then check a fixed evaluation set that was not used for tuning. Never automatically raise tolerances just enough to fit failed observations.

### D↔E

Require **canonical tensor byte equality after dtype, shape and name/order checks**, not numerical tolerance. Read strided buffers in logical row-major order without casting values. Different signed zeros fail bit equality. Matching NaN payloads still fail the finite-value contract. Compare every output; never downgrade silently to allclose.

Also check repeated D↔D and E↔E runs. Self-repeat differences indicate backend reproducibility issues and prevent attributing D/E differences solely to EP integration; they do not allow gate 5 to PASS. Different asset identities produce a comparison-precondition `error`.

## 5. Full graphs and partitions

Full O↔D/E checks run continuously from input to final outputs. Never replace intermediate results with O's correct boundaries. This is the mandatory accumulated-error test.

Local checks feed identical inputs to an ONNX subgraph and its D asset. They investigate local lowering error and cannot establish whole-model acceptance. Capture actual boundaries from accumulated runs as well, separating local differences from inherited differences.

For fully supported models, apply gate 5 to the final outputs of the direct DAG and EP. SAM3 uses the same 34 assets. Verify node/value mappings, complete coverage, quotient DAG and asset identity, not just expected partition counts.

When frontend G represents an assigned region rather than the full model, O↔O_G means that ONNX region versus its reconstruction, using identical boundary tensors and constants. Do not assume unsupported CPU nodes belong to G; record region boundaries and original node IDs.

For mixed CPU/Core AI models, use O↔E for the full model. Apply gate 5 by replaying **the same actual EP boundary inputs** through each direct Core AI asset and comparing partition outputs bitwise. An independent whole direct DAG with intervening CPU computation cannot replace this same-input partition check. CPU fallback does not establish full-model Core AI support.

An intentionally CPU-only fallback case declares zero expected partitions and marks native comparisons inapplicable before execution. Passing that case validates fallback, not Core AI inference. Unexpected complete CPU fallback in a case requiring Core AI assignment fails.

Mixed models also require local O↔D on each assigned partition. After E captures its boundary inputs, run the corresponding original ONNX region on CPU. Reuse requires matching region, weights, environment and captured names, dtypes, shapes and byte hashes. Trace original dependencies from the outputs, including operations removed by ORT optimization when needed. For EPContext retain the pre-export O and both declarations, match restored outputs by name and inject a value swap between equal-shaped, distinct outputs.

## 6. Test layers and ownership

| Layer | Required coverage | Oracle and acceptance |
| --- | --- | --- |
| L0 evaluator | Numerical formula, bit comparison, names/shapes/dtypes, all-element traversal, aggregation, missing evidence | Hand-computable tensors and fixed truth tables, with 1 ULP, signed zero, NaN and interrupted-run injections |
| L1 frontend/contracts | Opsets, defaults/negative axes, constant bytes, mutable initializers, I/O and capability rejection | ONNX contracts plus independent G round trips; executing a malformed graph does not establish correctness |
| L2 operator lowering | Individual operations and edge cases | ONNX CPU O↔native D and same-asset D↔EP E; Python writer/import success is not numerical acceptance |
| L3 subgraphs | Linear/bias, normalization, MLP, attention, fan-out, diamonds, multiple outputs and mixed execution | Same-input local checks, continuous full execution, partition mappings, coverage and gate 5 |
| L4 runtime/persistence | C ABI, strides, lifetime, multiple runs/sessions, cache, EPContext and compiler-free restoration | Numerical agreement with the same O, gate 5, identity, execution counters and errors |
| L5 real models | ViT, SAM3, real photos, later text/decoder/tracker | Same-environment O↔D/E, every output, gate 5 and declared coverage; P comparisons remain informational |
| L6 platform/deployment | Mac/iOS, ORT versions, SDK, packaging and low memory | Required checks on the target environment, without substitution from another platform |

Start operator additions at L1/L2, then add relevant L3/L5 coverage. Keep serializer IR goldens, importer/ODIX, shape checks and actual inference as distinct evidence. Portable contracts run without Apple devices. Checks requiring real Core AI remain unexecuted when hardware is unavailable.

### Minimum operator matrix

| Family | Required variations and boundaries |
| --- | --- |
| Elementwise/Cast | Broadcasting on each axis, scalars, signs/zero and dtype boundaries; reject unsupported casts |
| MatMul/Gemm/Linear | Rank-2/batched, supported transpose and alpha/beta, bias shape, K length, cancellation and mixed magnitudes; change one weight |
| LayerNorm/reductions | Axis/default/negative axis, epsilon, reduction length, large mean/small variance, constant input and output arity |
| Softmax/attention | Large signed/equal logits, axis, chunk boundaries 255/256/257, window/global and unsupported mask/dropout conditions |
| GELU/Erf | Signs, values near zero, tails, exact/tanh choice and separately identified constant-rounding/reassociation candidates |
| Shape/index/layout | Reshape, Transpose, Slice, Split/Concat, Pad, INT64 metadata and I/O order; reject or separately test dynamic/empty shapes according to the support contract |
| Conv/ConvTranspose/Pool | Layout, kernel, stride, padding, dilation, groups, bias and edge pixels; reject or fall back outside supported conditions |

Include hand-computable inputs, attribute combinations, cancellation/edge inputs and fixed bug regressions, alongside seeded randomness. Zero/identity-only inputs must not hide transposition or output-binding bugs.

## 7. Acceptance of the test infrastructure itself

Inject each condition and establish the expected outcome before trusting the runner:

| Injection | Required outcome |
| --- | --- |
| Only P↔O differs; O/D/E agree | Informational export mismatch; product gates can PASS |
| O/D/E agree; only FP64 diagnosis differs | Product can PASS; schema also rejects FP64 as a required primary reference |
| D/E agree on wrong values, differing from O | native_conversion/ep_numeric FAIL; gate 5 alone passes; product FAIL |
| D/E differ by 1 ULP within numerical tolerance | Gate 5 FAIL; allclose is insufficient |
| Dropped nodes, or complete CPU fallback in a case requiring Core AI assignment, numerically correct | Coverage/counter FAIL; not Core AI acceptance |
| Swapped names/order or same-shaped output values | Contract or numerical FAIL; shapes alone are insufficient |
| Changed weights/assets under the same checkpoint name | Identity error; reject stale cache |
| Matching NaNs, opposite signed zeros, missing output | Finite-value FAIL, bit FAIL and missing-evidence error, respectively |
| First output fails; later inputs and policy are valid | Record all results, then product FAIL; do not skip later work and report success |
| Baseline from another OS/ORT, or different input hash | `reference_environment_mismatch` / `input_identity_mismatch` error |
| Missing baseline, crash, timeout, SIG9 or collection failure | error/not_run, no product acceptance; distinct from numerical failure |
| Required check removed, duplicate case or legacy schema | Collector rejects; do not trust a report's self-declared check list alone |

Feed the same small report-contract cases to C++ execution/comparison, Python CLI and iOS collection logic, requiring identical decisions. Assertions that mirror implementation or mocked PASS results are insufficient.

Test baseline generation by actually running a small, hand-computable ONNX with ORT CPU and checking that persisted values, model/input hashes, producer and environment correspond. A schema `producer` label alone must not allow unrelated expected values to be reused.

## 8. Inputs, references and provenance

Fixture v2 separates roles `onnx_cpu`, `pytorch_fp32`, `fp64_diagnostic` and `coreai_direct`. Generic `expected` must not erase producer identity. Only `ort_cpu` produces the primary numerical reference. Gate 5 uses D from the same assets as its bit-comparison reference. Relabeling old FP64 files does not migrate them.

Record ONNX byte hash and all external-weight hashes, GraphIR fingerprint, serializer identity/options, asset hashes/functions/partition mappings, input/output names/shapes/dtypes/byte counts/hashes, preprocessing recipe, ORT runtime/API/library, OS/SDK/architecture, execution settings and comparison-profile version. Checkpoint identity is additional metadata. Exclude personal absolute paths, device identifiers and credentials.

Separate development, threshold-calibration and fixed evaluation inputs. The current three photos have already been used for development and are regression data, not an untouched evaluation set. Maintain fixed operator regressions and unused real-image evaluation inputs, sharing preprocessed tensors across paths.

Generate a CPU baseline once per model/input/environment/settings combination, persist it, release the CPU session, then run D/E. Do not recompute the same baseline for every Core AI policy. Stream comparisons rather than keeping all outputs resident. Reuse historical baselines only when their original model/input/environment hash linkage is established; validation ID alone is insufficient.

If iOS cannot produce its own baseline because of memory or other constraints, D/E and gate 5 can be checked separately, but full device product acceptance remains incomplete. Do not silently insert a host baseline. Increased-memory-limit entitlement remains optional and OFF by default.

## 9. Report v2 and CLI contract

Example macOS v2 summary. Per-policy reports store the complete checks in `cases[].checks[]`.

```json
{
  "schema_version": 2,
  "validation_id": "small-fp32-contract-v2",
  "request_id": "example-request",
  "requested_policies": [
    "cpu_only",
    "default"
  ],
  "execution_completed": true,
  "checks_completed": true,
  "product_passed": false,
  "exit_code": 1
}
```

[fixture schema](../../../tools/schemas/validation-fixture-v2.schema.json) · [policy report schema](../../../tools/schemas/validation-report-v2.schema.json)

- `execution_completed`: All planned inference calls returned valid tensors. Numerical failure can coexist with true.
- `checks_completed`: Every required check reached pass/fail; false for errors, not_run or missing evidence.
- `product_passed`: Every required check for the declared environment, policies and scope passed. Auxiliary comparisons do not contribute.
- Coverage, artifact identity and expected run counts are independent required checks.
- Give local and full-graph comparisons separate IDs.

CLI failures identify comparison/model/input/output/policy/reference role/failure kind and relative evidence paths, instead of only `cpu_only, default failed`. The new contract uses exit 1 for comparison failures, exit 2 for execution/contract errors, and exit 0 only for all required checks passing. Prepare-only success leaves `product_passed` null and must not aggregate as inference acceptance.

Run reference/FP64 diagnostics separately so their failures cannot interrupt primary checks. Migrate Mac and iOS collectors together rather than renaming legacy `completed` to `product_passed`. Never claim acceptance for policies that were not executed.

## 10. Migration order and completion

1. **Evaluator and schema v2**: Implement L0 injected-fault truth tables first. Reject FP64 as a required primary baseline. Preserve existing reports as legacy evidence.
2. **Baseline generation and runner**: Acquire O on the target environment once; separate D/E execution, numerical/bit comparisons and coverage. Implement shared Mac/iOS contract cases.
3. **Frontend, operators and subgraphs**: Add independent G round trips, L1–L4, actual-boundary replay, cache/context checks. Retain useful contract tests and add the primary comparisons.
4. **ViT/SAM3 migration**: Create O-derived fixtures under new validation IDs; re-evaluate every output and gate 5 on Mac/iOS. Separate old CPU↔FP64 failures from new O↔D/E failures. Baseline changes do not automatically establish PASS.
5. **Evaluation and expansion**: Complete unused evaluation inputs and operator-attribute coverage before FP16 or more submodels. FP16 needs its own dtype/numerical profiles.

Migration is complete when ONNX alone suffices for primary validation, injected faults are reliably detected, CLI/reports explain all cases/policies and ownership, and required device checks have actual evidence. Test counts and successful builds do not establish completion. The implementation status above identifies the outstanding device and model work.
