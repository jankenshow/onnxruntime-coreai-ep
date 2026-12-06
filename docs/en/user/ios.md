# Using the EP on iOS

[日本語](../../ja/user/ios.md) | [English](ios.md)

[Contents](../README.md)

The device-validated configuration is iOS 27.2.1 / arm64, ORT 1.25.1 / C API 25, and precompiled `.aimodel` assets. The Core AI app deployment target is 27.0. An ORT binary with minimum OS 18.0 does not make the Core AI app runnable on iOS 18.

**Each user must prepare ONNX Runtime for iOS as an external dependency.** `third_packages/onnxruntime-ios` is a local destination inside this repository, excluded from Git and distribution. No configuration automatically refers to another local project. Supply your own ORT 1.25.1 / C API 25 dynamic XCFramework: a full build containing device arm64 and headers.

## 1. Prepare assets on the Mac

Build the [Mac compiler-enabled configuration](../developer/build.md) into `build/release`, then run from the repository root:

```sh
uv sync
uv run python tools/fixtures/prepare_ios_validation.py
```

`build/ios-fixtures/fixtures` contains six models, six assets, relative catalogs, inputs, and independent expected outputs. Python generates Mac fixtures/reference values only; the C++ serializer runs with Python unavailable. Preparation alone does not establish iOS inference success. Reuse an existing output, or select a fresh path such as `--output build/ios-fixtures-next`.

## 2. Prepare ORT and build the app

Replace `path/to/onnxruntime.xcframework` with the package you obtained or built. It is a placeholder, not a path tied to another project's layout.

```sh
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework path/to/onnxruntime.xcframework \
  --with-validation-app
```

This copies your specified XCFramework into `third_packages/onnxruntime-ios`, selects the device slice and matching headers, and creates an unsigned app under `build/ios-app`. After initial preparation, later runs can reuse `third_packages/onnxruntime-ios/onnxruntime.xcframework`; it does not exist automatically in a fresh clone. See the [script reference](../reference/ios-cli.md) for the source-build alternative.

Automatic build/deploy explicitly select the default fixture path. For a custom `--output`, follow [manual fixture selection](../developer/build.md), configure/build directly with CMake and xcodebuild, then use `install`. The default app is [ValidationApp.swift](../../../examples/ios/ValidationApp.swift).

## 3. Sign, install, and validate from the CLI

```sh
uv run python scripts/ios_device.py devices
uv run python scripts/ios_device.py deploy --team YOUR_TEAM_ID --device DEVICE_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID
```

No Xcode GUI is needed. A development account, certificate, provisioning, device Developer Mode, and trust relationship with the Mac are required. Set the team with `COREAI_TEAM`, the device with `COREAI_DEVICE`, or use ignored `build/ios-device.json`. See [all CLI options](../reference/ios-cli.md).

`smoke` launches CPU-only and default policies separately, validating three direct and six ORT cases per policy and collecting JSON. The successful 18-case device validation included 30 direct and 60 EP Core AI Runs. Default-policy success does not prove GPU/ANE use.

## Integrate into an app

The validation app is not a packaged production SDK. Start with [OrtValidation.cc](../../../examples/ios/OrtValidation.cc) and [iOS CMake](../../../examples/ios/CMakeLists.txt).

1. Link/package the iOS EP, bridge, and device ORT framework. Sign dynamic frameworks when embedding them; link a static ORT framework without embedding it.
2. Keep matching `.aimodel` assets and catalogs in resources. Assets are directories; preserve all files and relative layout.
3. Compile the EP and client with matching API-25 headers. Pass the bundled framework's plugin path to `RegisterExecutionProviderLibrary`, select its device, and append it with the V2 API.
4. Point `artifact_manifest` at the bundled catalog and create a `precompiled_only` session. Replace validation inputs/outputs with application tensors.
5. Destroy sessions before unregistering the EP. Core AI caches/temporary extraction need writable app storage.

This configuration does not bundle Python/LLVM/MLIR on the device. On-device native ONNX compilation and API-25 EPContext are disabled. The simulator is outside the validated scope.
