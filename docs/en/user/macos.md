# Using the EP on macOS

[日本語](../../ja/user/macos.md) | [English](macos.md)

[Contents](../README.md)

Use `build/release` from the [build guide](../developer/build.md), and run commands from the repository root. Models must satisfy the [supported profile](../reference/operators.md).

## Automatically compile a regular ONNX model

```sh
mkdir -p build/models
uv run python tests/fixtures/generate_onnx.py build/models
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib \
  build/models/mlp.onnx \
  --cache-dir build/coreai-cache \
  --expected-partitions 1 --repeat 5 --cpu-only 1
```

`--cache-dir` also selects `compile_mode=native`. An empty cache triggers in-EP `.aimodel` generation; later runs reuse it. The check passes only if outputs match ORT CPU reference and the expected Core AI counters increase. Use `--cpu-only 0` for the default policy.

This CLI validates small static FP32 models, rather than serving as a general inference client for arbitrary input formats. Use the [complete example](../../../examples/ort_smoke.cc) and the registration example below to implement application I/O.

## Integrate into a C++ app

The example covers registration, device selection, session creation, and lifetime. See the full example for tensors and `Run`. Link the app to ORT and use plugin/bridge libraries from the same build.

```cpp
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "coreai-app");
  const auto& api = Ort::GetApi();
  Ort::ThrowOnError(api.RegisterExecutionProviderLibrary(
      env, "coreai", "build/release/libonnxruntime_providers_coreai.dylib"));
  struct Registration {
    const OrtApi& api;
    OrtEnv* env;
    ~Registration() {
      if (auto* error = api.UnregisterExecutionProviderLibrary(env, "coreai"))
        api.ReleaseStatus(error);
    }
  } registration{api, env};
  const OrtEpDevice* const* devices = nullptr;
  size_t count = 0;
  Ort::ThrowOnError(api.GetEpDevices(env, &devices, &count));
  std::vector<const OrtEpDevice*> selected;
  for (size_t i = 0; i < count; ++i)
    if (std::string(api.EpDevice_EpName(devices[i])) == "CoreAIExecutionProvider")
      selected.push_back(devices[i]);
  if (selected.size() != 1) throw std::runtime_error("Core AI device not found");
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  options.AddConfigEntry("ep.CoreAIExecutionProvider.compile_mode", "native");
  options.AddConfigEntry("ep.CoreAIExecutionProvider.cache_dir", "build/coreai-cache");
  Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_V2(
      options, env, selected.data(), selected.size(), nullptr, nullptr, 0));
  Ort::Session session(env, "build/models/mlp.onnx", options);
  // Prepare tensors and call session.Run(...) here.
}
```

Unregister after sessions and EP-device usage have ended. If the app also resolves plugin statistics with `dlopen`/`dlsym`, keep that library handle alive while sessions exist.

## Use precompiled assets

Prepare a catalog for a matching snapshot and `.aimodel`, then pass it explicitly:

```sh
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib \
  build/models/mlp.onnx \
  --manifest build/mlp.catalog.json --expected-partitions 1 --repeat 5
```

See the [C++ CLI reference](../reference/tools.md) for catalog creation. Arbitrary ONNX and `.aimodel` files do not match simply because both paths were supplied. This mode also works in a compiler-free build.

## Export and restore EPContext (API 27)

```sh
mkdir -p build/package
# Use a new destination; existing output models are not overwritten
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib \
  build/models/mlp.onnx --cache-dir build/coreai-cache \
  --export-context build/package/mlp_ctx.onnx --context-embed 0 \
  --expected-partitions 1

build/runtime/coreai_ep_smoke \
  build/runtime/libonnxruntime_providers_coreai.dylib \
  build/package/mlp_ctx.onnx --reference-model build/models/mlp.onnx \
  --expected-partitions 1 --repeat 5
```

`build/runtime` is the [compiler-free build](../developer/build.md). Move external-mode ONNX and its `*_coreai.bin` sidecar together. `--context-embed 1` embeds assets in ONNX.

`--reference-model` is only for the CLI's numerical comparison; EP restoration does not read the source model. Applications restore with session options that do not set native mode or a manifest. When loading external context from memory, set `ep.context_file_path` (`--context-base` in smoke) to the relocated model's base path. Successful export or `--session-only 1` does not establish numerical inference success.
