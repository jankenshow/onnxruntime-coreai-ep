# Getting started

[日本語](../../ja/user/quickstart.md) | [English](quickstart.md)

[Contents](../README.md)

## Choose an execution mode

| Goal | Environment and dependencies | Guide |
| --- | --- | --- |
| Run a regular ONNX model directly | macOS 27 / Apple silicon, ORT 1.27.0 / API 27, EP with native compiler | [macOS](macos.md) |
| Load precompiled assets | Compiler-free EP, catalog/assets matching the supported graph | [macOS](macos.md) / [Options](../reference/options.md) |
| Restore a converted model | macOS, API 27, EPContext with sidecar or embedded assets | [macOS](macos.md) |
| Run on an iOS device | iOS 27+ / arm64, ORT 1.25.1 / API 25, precompiled assets | [iOS](ios.md) |

If binaries are unavailable, start with [build setup](../developer/build.md). The project currently provides build-tree libraries and a validation app, rather than a pip package, general XCFramework/Swift Package, or packaged production SDK.

## First validation

After configuring the Mac CMake build, exercise automatic native compilation without the reference Python environment:

```sh
uv sync
uv run python tools/validate_local.py --native-compile
```

For iOS, prepare assets on the Mac, import the ORT XCFramework, then run `deploy` and `smoke` using the [device CLI](../reference/ios-cli.md). No Xcode GUI is needed, but its toolchain and a working signing environment are required.

## What success means

`--prepare-only`, session creation, builds, and installation alone do not establish Core AI inference success. Require numerical comparisons and expected Core AI partition/Run counts. `cpu_only` still executes the Core AI runtime. Success with `default` does not prove GPU/ANE use.

ORT's CPU EP handles unsupported parts of a model. Check [operator restrictions](../reference/operators.md) before trying a real model.
