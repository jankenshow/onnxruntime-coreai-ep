# ONNX Runtime Core AI EP

[日本語](README.md)

An ONNX Runtime Plugin Execution Provider for Apple Core AI. C++ converts graphs and serializes assets; a Swift bridge runs Core AI. The product libraries do not invoke Python or PyTorch.

ONNX Runtime SDKs/XCFrameworks are not bundled. Prepare your own and specify their locations using the [build guide](docs/en/developer/build.md).

- Operators: `Add`, rank-2 `MatMul`, and `Relu`, limited to opset 17, FP32, and static shapes.
- macOS: automatic compilation, caching, and EPContext validated with ORT 1.27.0 / C API 27.
- iOS: precompiled inference validated on an iOS 27.2.1 device with ORT 1.25.1 / C API 25.

## Documentation

| Topic | English | 日本語 |
| --- | --- | --- |
| Contents and reading guide | [English](docs/en/README.md) | [日本語版](docs/ja/README.md) |
| Using the EP | [Getting started](docs/en/user/quickstart.md) | [はじめに](docs/ja/user/quickstart.md) |
| Development and builds | [Build](docs/en/developer/build.md) | [開発環境](docs/ja/developer/build.md) |
| iOS signing and device operations | [Device CLI](docs/en/reference/ios-cli.md) | [CLI 手順](docs/ja/reference/ios-cli.md) |
| Configuration and tools | [Options](docs/en/reference/options.md) / [Tools](docs/en/reference/tools.md) | [設定](docs/ja/reference/options.md) / [ツール](docs/ja/reference/tools.md) |

See [operator support](docs/en/reference/operators.md) for restrictions. Real-model performance, GPU/ANE utilization, and general distribution packages have not been evaluated.
