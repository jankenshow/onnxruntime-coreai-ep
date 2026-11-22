# Testing and acceptance

[日本語](../../ja/developer/testing.md) | [English](testing.md)

[Contents](../README.md)

## Host contract tests

```sh
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
uv run python -m unittest discover -s tests -p 'test_*ios*.py' -v
```

With the serializer present, CTest has seven tests covering graph/catalog contracts, DAG partitioning, context, bridge failures, ORT registration, serializer, and cache behavior. The 14 Python tests cover checkout/package preservation, CLI signing guards, and report acceptance; they do not replace device inference.

## Mac integration suites

[Configure CMake](build.md) first. Suite flags are mutually exclusive.

| Command suffix | Main purpose | Reference venv | Full / prepare integration cases |
| --- | --- | --- | --- |
| None | Python reference assets and real EP/bridge | Required | 39 / 26 |
| `--native` | C++ serialization, versioned import, ODIX, real inference | Required | 86 / 68 |
| `--native-compile` | In-EP generation, cold/warm, changes/corruption/concurrency | Not required | 112 / 77 |
| `--partitions` | Safe connected fusion, mixed CPU graphs, boundaries/dependencies | Not required | 84 / 58 |
| `--context` | Export, relocation, memory load, compiler-free restoration | Not required | 141 / 91 |

Counts describe the current fixtures and exclude CTest. They are not operator counts.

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
| `tests/integration.py` | Uses `--reference-python` |
| `tests/native_integration.py` | Native compile CLI and `--reference-python` |
| `tests/auto_compile_integration.py` | EP with native compiler |
| `tests/partition_integration.py` | EP with native compiler |
| `tests/context_integration.py` | Required `--runtime-plugin` points to a separately built compiler-free plugin |

The wrapper also selects ORT dependency dylibs, runs build/CTest, prepares context runtime, and writes a summary. Prepare these yourself when invoking suites directly.
