# Troubleshooting

[日本語](../../ja/user/troubleshooting.md) | [English](troubleshooting.md)

[Contents](../README.md)

Start with `summary.json` and the failing stage's log under the printed `Evidence:` directory. See [device CLI](../reference/ios-cli.md) and [Mac testing](../developer/testing.md) for output locations.

| Symptom | Check/action |
| --- | --- |
| Ninja not found | Fix PATH or configure `CMAKE_MAKE_PROGRAM` |
| MLIR missing / no compile CLI | Check LLVM/MLIR 22, `MLIR_DIR`, serializer options, and configure messages |
| `this build does not include native compilation` | Use a compiler-enabled build or precompiled assets |
| `native compile_mode requires cache_dir` | Set writable `ep.CoreAIExecutionProvider.cache_dir` |
| API-25 framework/API-27 header mismatch | Point `ORT_INCLUDE_DIR` at the iOS framework's `Headers`; do not edit version defines |
| `assigned graph has no matching Core AI artifact` | Check connectivity/constants/boundaries/schema and catalog; compare candidate snapshots with `capture_dir/compile`; regenerate schema-2 catalog |
| Checksum/corruption failure | Regenerate correct assets; swapping a different `.aimodel` into an existing catalog does not match |
| `--output` / `.aimodel` already exists | Use a fresh destination; tools do not overwrite existing assets |
| ONNX starts building from source | Use `uv sync` and the root lock; check Python 3.12 / ONNX 1.16.1 |
| `Library not loaded` / protobuf dependency mismatch | Check the Mac ORT SDK and dependent dylibs; set `ORT_ROOT` correctly so validate_local can use Homebrew receipt versions |

## Core AI cache and execution environment

`Operation not permitted` on Core AI specialization caches or sandbox stops do not count as numerical acceptance. Repeat the same validation from a normal terminal and check cache/app writable storage. EP `cache_dir` and Core AI's standard cache are distinct.

Increasing CLI timeout does not add product-bridge cancellation. For slow first specialization, use the Mac `--timeout` option or iOS `--timeout 600`. After a hang, inspect logs and whether a report was saved.

## iOS signing and connection

| Symptom | Check/action |
| --- | --- |
| `No Accounts` / missing signing certificate/profile | Run in the normal signing environment; check team, Apple account, and certificate with private key; review `--team`, `COREAI_TEAM`, and local JSON |
| Bundle ID registration conflict | Use a unique `--bundle-id` or `COREAI_BUNDLE_ID` |
| Install rejects ad-hoc/unsigned app | Run build/deploy with a team; an unsigned build is a different result |
| CoreDevice initialization timeout / no device | Check connection, unlock, trust, Developer Mode, and `devices` from a normal terminal |
| Run exits but collect fails | Inspect console/run ID/bundle and crashes before saving; retry `collect --run-id` |
| `coreai_direct: passed`, `ort_ep: not_included` | Direct-only app; import ORT and rebuild with `--with-validation-app` or deploy |

## More CPU execution than expected

Check [operator restrictions](../reference/operators.md) and [session configuration](../reference/options.md). An operator is not claimed when its dtype, shape, domain, schema, or attributes fall outside the profile. Inspect `capture_dir/partitioning/plan.json` for native partition diagnostics and `capture_dir/compile` for fused boundaries.

`default` delegates engine choice to Core AI; it does not force GPU/ANE. Measure speed and utilization separately from numerical correctness.
