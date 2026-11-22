# Development environment and builds

[日本語](../../ja/developer/build.md) | [English](build.md)

[Contents](../README.md)

Run commands from the repository root. Builds and generated artifacts are ignored by Git.

## Validated dependency configuration

| Purpose | Configuration |
| --- | --- |
| Mac | Apple silicon, macOS 27, Xcode 27.2 / macOS SDK 27.2, Swift 6.4.2 |
| Shared C++ | CMake 3.26+, C++20, nlohmann-json 3.11+ |
| Mac ORT | Existing ORT 1.27.0 SDK / C API 27, headers and dylib |
| Native compiler | LLVM / MLIR 22 (validated with 22.1.8) |
| iOS | iOS SDK 27.2, device arm64, ORT 1.25.1 / C API 25 |
| Fixture Python | Python 3.12, ONNX 1.16.1, NumPy 1.26.2 |
| Reference Python | Python 3.12, coreai-core 1.0.0b3, NumPy 2.4.6 |

These are the repository's validated configurations. Supply an existing compatible Mac ORT 1.27.0 SDK; do not assume its public tag is available. An iOS 1.25.1 binary cannot be linked as a Mac library.

## Python environments

```sh
uv sync
# Only for the reference writer/importer/IR checker
uv sync --project reference/python
```

The root and `reference/python` use separate venvs because they pin different NumPy versions. Keep both lock files tracked. ONNX is pinned to 1.16.1 with wheels available, and source builds are disabled.

## Mac build with compiler

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/homebrew \
  -DORT_ROOT=path/to/onnxruntime-1.27.0
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
```

`ORT_ROOT` contains `include/onnxruntime/*.h` and `lib/libonnxruntime*.dylib`. For other layouts, set `ORT_INCLUDE_DIR` and `ORT_LIBRARY`. If Ninja is not on PATH, add `-DCMAKE_MAKE_PROGRAM=path/to/ninja`.

If MLIR is not found automatically, add `-DMLIR_DIR=path/to/llvm/lib/cmake/mlir`. Missing MLIR disables serializer/compiler targets, so inspect configure messages and generated targets. An ON option alone does not guarantee that a native compiler was built.

Main outputs: `libonnxruntime_providers_coreai.dylib`, `libcoreai_bridge.dylib`, `coreai_ep_smoke`, `coreai_ep_tool`, and `coreai_ep_compile` when the compiler is available.

## Compiler-free Mac build

```sh
cmake -S . -B build/runtime -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/homebrew \
  -DORT_ROOT=path/to/onnxruntime-1.27.0 \
  -DCOREAI_ENABLE_NATIVE_COMPILATION=OFF \
  -DCOREAI_BUILD_NATIVE_SERIALIZER=OFF \
  -DCOREAI_BUILD_NATIVE_PROBE=OFF
cmake --build build/runtime --parallel 4
```

Use it for precompiled assets or API-27 EPContext restoration. It rejects `compile_mode=native`. An ORT SDK and Core AI runtime are still required.

## iOS build

Prepare Mac fixtures using the [user guide](../user/ios.md), then supply an XCFramework you obtained or built. `third_packages/onnxruntime-ios` stores user-prepared local dependencies; it is not bundled with the repository. Defaults and relative references do not point to another project.

```sh
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework path/to/onnxruntime.xcframework \
  --with-validation-app
```

The script pairs the runtime with its bundled headers and creates `build/ios-app`. The API-25 iOS build uses precompiled assets and disables EPContext. Combining API-27 headers with an API-25 runtime fails configuration.

Omit `--xcframework` to build ORT 1.25.1 from source. That path needs network access; the successful device validation used an existing XCFramework. See the [script reference](../reference/ios-cli.md).

## CMake options

| Option | Mac default | iOS default | Purpose |
| --- | --- | --- | --- |
| `COREAI_BUILD_TOOLS` | ON | OFF | Tool/smoke CLIs |
| `COREAI_BUILD_NATIVE_SERIALIZER` | ON | OFF | Native serializer and compile CLI; requires MLIR 22 |
| `COREAI_ENABLE_NATIVE_COMPILATION` | ON | OFF | Link native compiler into the EP |
| `COREAI_BUILD_NATIVE_PROBE` | ON | OFF | Experimental MLIR writer probe |
| `COREAI_BUILD_IOS_VALIDATION` | OFF | OFF | iOS validation app with Xcode generator |
| `BUILD_TESTING` | ON | Set OFF explicitly | CTest; no host tests are created for iOS |

iOS rejects tools/serializer/probe/native-compilation options set to ON. `COREAI_IOS_FIXTURES` points to a prepared `fixtures` directory, `COREAI_IOS_ORT_FRAMEWORK` to the device framework slice, and `COREAI_IOS_BUNDLE_ID` sets the app identifier.

Continue with [testing](testing.md) and [architecture](architecture.md).

## Select iOS fixtures manually

Automatic build/deploy reset the fixture location to `build/ios-fixtures/fixtures`. After initially configuring a normal iOS build, use the following for a custom `--output`, then install rather than deploy:

```sh
cmake -S . -B build/ios-app \
  -DCOREAI_IOS_FIXTURES=build/ios-fixtures-next/fixtures
xcodebuild -project build/ios-app/onnx_coreai_ep.xcodeproj \
  -scheme coreai_ios_validation -configuration Release \
  -destination 'generic/platform=iOS' \
  -derivedDataPath build/ios-app/DerivedData \
  DEVELOPMENT_TEAM=YOUR_TEAM_ID CODE_SIGN_STYLE=Automatic \
  -allowProvisioningUpdates build
uv run python scripts/ios_device.py install --device DEVICE_ID
```

Configure CMake directly for a static ORT framework as well; the automatic import helper only accepts dynamic packages. Static integration is outside the device-validated configuration.
