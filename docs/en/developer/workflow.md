# Development workflow

[日本語](../../ja/developer/workflow.md) | [English](workflow.md)

[Contents](../README.md)

## Working sequence

1. Match the [build configuration](build.md) and define a reproducing model and expected behavior.
2. Use [architecture](architecture.md) to locate capability, conversion, storage, or execution changes.
3. Check a small fixture against an independent CPU reference, then run relevant contract/integration tests.
4. Verify partition/Run counts as well as numbers. Preparation-only success is not inference acceptance.
5. Update matching Japanese/English pages, options, support restrictions, and instructions.

See the [testing guide](testing.md) and [tool reference](../reference/tools.md) for commands.

## Formatting and static analysis

Run these commands from the repository root to format tracked sources. Use LLVM 22's `clang-format` for C/C++, Black for Python, and Xcode's `swift-format` for Swift.

```sh
git ls-files -z '*.cc' '*.h' | xargs -0 clang-format -i
git ls-files -z '*.py' | xargs -0 uvx --python 3.12 black@23.12.1
git ls-files -z '*.swift' | xargs -0 xcrun swift-format format --in-place
```

Use Ruff to lint Python. For C++, export the compilation database from a configured macOS Ninja build so that `clang-tidy` uses the same headers and definitions as each target.

```sh
git ls-files -z '*.py' | xargs -0 uvx ruff@0.15.15 check
cmake -S . -B build/release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
SDKROOT="$(xcrun --sdk macosx --show-sdk-path)" \
  "$(brew --prefix llvm)/bin/run-clang-tidy" -p build/release -j 4 '.*\.cc$'
```

## Adding an operator

| Stage | Main changes/checks |
| --- | --- |
| Contract | `src/graph/operators.cc` / `src/graph/graph.cc`: define domain, schema, arity, attributes, types, and shapes |
| ORT reader | `src/plugin/graph_reader.cc`: read required attributes/constants/optional inputs; read allowed attribute types and immutable INT64 metadata; reject unapproved attributes in the validator |
| IR emission | Implement both diagnostic GraphIR emission and `src/compiler/native_serializer.cc` |
| Capability | Check whole/partial graphs, fused boundaries, CPU dependencies, and implicit inputs |
| Fixtures | Include standalone/chained/broadcast/constant/multiple-output cases, unsupported neighbors, and rejection cases |
| Validation | Core AI import/inspect, real serialization/inference, CPU comparison, cache invalidation |
| Public scope | Update both operator tables and type/shape restrictions; identify unvalidated cases |

Do not widen capability by adding an operator name alone. Do not generalize existing ReLU lowering's numerical properties to other operators; check dtype, broadcasting, special values, and opset semantics. Official/third-party Python converters are references, not a reason to require PyTorch as the product IR.

## Formats, caches, and ABI changes

GraphIR fingerprints, catalog schema, serializer profile, compiler identity, and context compatibility interact. Revisit relevant identifiers when changing layout or output semantics so incompatible data is not reused. Document versioning and compatibility behavior.

Preserve lifetime/size contracts in [bridge.h](../../../include/coreai_ep/bridge.h) and [stats.h](../../../include/coreai_ep/stats.h). Do not silently change an existing public structure's size; add a versioned ABI entry point when needed. Match ORT headers, API table, and runtime versions.

## iOS changes

Keep host compilation separate from device runtime; preserve framework platform/architecture and signing behavior. Do not pass API-27 tables or headers to API 25. Preserve manual behavior on normal app launch; automatic validation/exit is enabled only by explicit CLI environment variables.

## Artifacts and documentation

- Keep matching files in `docs/ja` and `docs/en`, including commands, defaults, and restrictions.
- Keep the top README as an overview/navigation page; link to canonical detail under `docs/`.
- Ignore `build`, `third_packages`, local team/device settings, and execution logs.
- Store local plans in `etc/plans` and implementation/execution/validation reports in `etc/reports`; public instructions must not depend on them.
- Use repository-relative paths. Do not hardcode personal paths, team/device IDs, or credentials in public examples.
