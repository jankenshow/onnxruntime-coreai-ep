# Documentation contents

[日本語](../ja/README.md) | [English](README.md)

Run commands from the repository root unless stated otherwise. Replace `path/to/...`, `YOUR_TEAM_ID`, and `DEVICE_ID` with local values. Product inference does not require Python; fixture generation, validation, and operation scripts use the uv Python environment.

## Users

1. [Getting started and choosing an execution mode](user/quickstart.md)
2. [macOS usage, C++ integration, and EPContext](user/macos.md)
3. [iOS preparation, device operation, and app integration](user/ios.md)
4. [Troubleshooting](user/troubleshooting.md)
5. [Pretrained ViT-Tiny conversion, numerical validation, and iOS execution](user/vit.md)

6. [Complete SAM3 vision encoder export and validation](user/sam3-vision.md)

## Developers

1. [Environment, builds, and CMake options](developer/build.md)
2. [Architecture, directories, and data flow](developer/architecture.md)
3. [Implementation changes, operator additions, and documentation](developer/workflow.md)
4. [Tests, acceptance criteria, and results](developer/testing.md)
5. [Validation design: ownership, baselines and migration](developer/validation-design.md)

## Reference

- [Supported ONNX operators, types, shapes and measured errors by operator](reference/operators.md)
- [Session options, catalogs, caches, and statistics ABI](reference/options.md)
- [C++ CLIs, Python validation tools, and scripts](reference/tools.md)
- [All iOS CLI stages, arguments, signing, and collection](reference/ios-cli.md)

Start with Getting started; follow the build guide if binaries are unavailable. Read architecture and the development workflow before changing implementation.

Public instructions live in `docs/` with the [repository](../../README.en.md). Local plans and evidence are ignored under `etc/plans` / `etc/reports`; generated files live under `build` / `third_packages`. Public instructions remain usable without local evidence files.
