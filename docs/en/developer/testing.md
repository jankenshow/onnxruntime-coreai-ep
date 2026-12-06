# Testing and acceptance

[日本語](../../ja/developer/testing.md) | [English](testing.md)

[Contents](../README.md) · [Test directory layout](../../../tests/README.md)

The P1 evaluator runs on macOS. The example exercises actual EP registration, intentional CPU fallback for an overridable initializer, CPU baseline generation and offline collection. [Validation design](validation-design.md)

```sh
cmake --build build/release --parallel 4
uv run python tests/fixtures/validation_v2_fixtures.py --output build/validation-v2/fixtures
uv run python tools/validate_model.py --fixtures build/validation-v2/fixtures --output build/validation-v2/results
uv run python tools/validation/validate_v2.py --fixtures build/validation-v2/fixtures --request build/validation-v2/results/request.json build/validation-v2/results/default.json build/validation-v2/results/cpu_only.json
uv run python -m unittest discover -s tests -p 'test_validation_v2.py' -v
```

To include native Add, generate a second fixture in a new directory and pass `--prepared build/ios-fixtures/fixtures` to the fixture generator. For another build directory set the runner’s `--build` and the tests’ `COREAI_TEST_BUILD_DIR`. V2 always saves raw output tensors and disables the ORT CPU arena and memory pattern. Use `--baseline-cache` to reuse verified CPU baselines across launches. Offline collection requires every policy from the original request. Exit 0 means all required checks passed, 1 a completed comparison failed, and 2 missing evidence, execution failure or a contract error. Existing ViT/SAM3 numerical results below use legacy v1 fixtures.

Mac v2 reads ONNX models and external weights directly from the prepared fixture. Update these files between runs. Each run uses their content hashes to select the CPU baseline, so updating weights at the same path selects the baseline for the new contents. A graph input with a sparse initializer uses its ONNX default when omitted and the supplied value when overridden. Inline inputs are converted to little-endian FP32. Each worker records the SHA-256 of the input buffers it used.

Each compiled partition is matched to its declared fixture region using its boundary outputs, selected asset SHA-256 and function, and original ONNX nodes together. When collecting a numerical failure, the judge recomputes the first failing element from its FP32 bits and checks the recorded tolerance ratio. Inconsistent evidence returns exit 2. With `--low-memory`, the request and EP execution record `model_cache` as `per_run`. The default is `retain`. For older v2 reports missing required partition bindings, rerun the same fixture into a new output directory to obtain a current verdict.

In v2, `--reference-only` generates or verifies CPU baselines. It can run before a catalog or Core AI assets exist. Exit 0 in this mode indicates successful baseline preparation. [SAM3 example](../user/sam3-vision.md)

## Host contract tests

```sh
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
uv run python -m unittest discover -s tests -p 'test_*ios*.py' -v
```

CTest covers operators, graph/catalog contracts, partitioning, context, the bridge, ORT registration and the validation comparator. Serializer-enabled builds also run the serializer and cache tests. Use `uv run python -m unittest discover -s tests -v` for the full Python host suite. The filename pattern above selects iOS-related host tests.

## Mac integration suites

[Configure CMake](build.md) first. Suite flags are mutually exclusive.

| Command suffix | Main purpose | Reference venv |
| --- | --- | --- |
| None | Python reference assets and real EP/bridge | Required |
| `--native` | C++ serialization, versioned import, ODIX, real inference | Required |
| `--native-compile` | In-EP generation, cold/warm, changes/corruption/concurrency | Not required |
| `--partitions` | Safe connected fusion, mixed CPU graphs, boundaries/dependencies | Not required |
| `--context` | Export, relocation, memory load, compiler-free restoration | Not required |

The `cases` array in each run’s `integration/report.json` lists the individual cases executed.

```sh
uv run python tools/validate_local.py --native-compile --prepare-only
uv run python tools/validate_local.py --native-compile
uv run python tools/validate_local.py --partitions
uv run python tools/validate_local.py --context
# Prepare the reference environment first
uv sync --project reference/python
uv run python tools/validate_local.py --native
uv run python tools/validate_local.py
```

`--context` also builds a compiler-free plugin under `build/release/context-runtime`. The runner updates an existing CMake build but does not install dependencies.

## iOS acceptance

```sh
uv run python scripts/ios_device.py deploy --team YOUR_TEAM_ID --device DEVICE_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID
```

Each policy runs three direct and six ORT cases, five model Runs each. Expected partitions: mixed = 2, basic operators/MLP = 1, Sin-only = 0. The 18-case acceptance uses precompiled assets with zero runtime generation and conversion-cache hits.

## Reading results

| Output | Interpretation |
| --- | --- |
| Successful CTest/build | Contract/build success, not proof of inference |
| `--prepare-only` | Format/structure checks; retains `runtime_inference: not_run` |
| Mac `summary.json` | Require `completed: true`, `runtime_inference: passed`, and selected-suite status |
| iOS report | Require `coreai_direct: passed`, `ort_ep: passed`, `completed: true`, matching run ID/policy, and all nine cases |
| Core AI statistics | Partition/Run counts match expectations, excluding CPU-only success |

Numerical checks use finite FP32 and tolerance `1e-5 + 1e-4 * abs(expected)`. The iOS EP compares against both on-device ORT CPU and fixture outputs.

Mac evidence goes under `build/release/local-validation-*`; iOS evidence under `build/ios-device/<timestamp>-<id>`. Record conditions, outcomes, and source-file hashes in `etc/reports` when retaining evidence. Do not copy device IDs/personal paths into public docs.

## Selecting tests

For graph/lowering changes, run relevant contracts and native numerical suites; use `--partitions` for partitioning, `--context` for context, and host tests plus device `smoke` for iOS CLI/app changes. Documentation-only changes need link, command, and translation checks, without repeating inference or signing unnecessarily.

## Calling individual integration suites

Normally use `validate_local.py`. Direct suites share required `--build` and optional `--output-dir`, `--prepare-only`, and `--timeout`. Choose a fresh output directory.

| Entry point | Additional requirement |
| --- | --- |
| `tests/integration/reference_integration.py` | Uses `--reference-python` |
| `tests/integration/native_integration.py` | Native compile CLI and `--reference-python` |
| `tests/integration/auto_compile_integration.py` | EP with native compiler |
| `tests/integration/partition_integration.py` | EP with native compiler |
| `tests/integration/context_integration.py` | Required `--runtime-plugin` points to a separately built compiler-free plugin |

The wrapper also selects ORT dependency dylibs, runs build/CTest, prepares context runtime, and writes a summary. Prepare these yourself when invoking suites directly.

See [ViT validation](../user/vit.md) for 22 operator probes, pretrained weights, and device checks. `operator_contracts` checks shapes, attributes, metadata, and catalog identity with schema defaults. `uv run python -m unittest discover -s tests -p 'test_*.py'` also tests ONNX specialization equivalence.

`fixture_contracts` covers inline/binary tensors and path/size checks. Contracts also cover named-region overlap and quotient cycles, captured values in constant If, and static Linear-to-Gemm preservation. Verify the [SAM3 vision gates](../user/sam3-vision.md) using separate reports.

SAM3 real-photo preprocessing tests require the host reference environment, but no checkpoint or Core AI inference:

```sh
uv run --project reference/sam3 python -m unittest discover -s tests -p test_sam3_images.py -v
```

These check known RGB normalization, channel order, portrait/landscape and downsampling agreement with the official processor, grayscale/alpha/EXIF policy, photo download integrity, native asset digest tampering, and fixture path containment. The root environment runs the integrity cases and skips image operations when PyTorch is unavailable. Full photo preparation separately checks all pixels and all nine reference outputs for each photograph.

Arithmetic probe tests exercise GELU pattern matching, preservation of source graphs, literal versus analytic FP64 constants, strict comparison shapes and actual DOUBLE LayerNorm/Erf execution against NumPy/libm. Build the probe first and select the matching Mac build:

```sh
cmake --build build/release --target coreai_onnx_probe --parallel 4
COREAI_TEST_BUILD_DIR=build/release uv run python -m unittest discover -s tests -p test_onnx_numerics.py -v
```

The native probe case skips if the executable is unavailable. It checks binary input sizes as well as computed values. These diagnostic tests do not establish Core AI inference acceptance.

The CPU-reference integration test requires `build/release/coreai_model_validate`. A three-input, two-output model with only the first output deliberately mismatched verifies all six comparisons, saved outputs and failure retention. This one test is skipped when the tool has not been built.
