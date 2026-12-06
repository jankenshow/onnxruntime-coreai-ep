# macOS で利用する

[日本語](macos.md) | [English](../../en/user/macos.md)

[目次](../README.md)

[ビルド](../developer/build.md)済みの `build/release` を使い、コマンドはリポジトリのルートで実行します。対象モデルは [対応条件](../reference/operators.md)を満たす必要があります。

## 通常 ONNX を自動変換して実行

```sh
mkdir -p build/models
uv run python tests/fixtures/generate_onnx.py build/models
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib \
  build/models/mlp.onnx \
  --cache-dir build/coreai-cache \
  --expected-partitions 1 --repeat 5 --cpu-only 1
```

`--cache-dir` は `compile_mode=native` も設定します。空の cache なら `.aimodel` を EP 内で生成し、以後再利用します。出力が ORT CPU reference と一致し、Core AI の期待実行回数が増えた場合だけ合格します。default policy を試す場合は `--cpu-only 0` にします。

このサンプルは静的 FP32 モデル向けの検証 CLI です。任意のデータ形式を扱う汎用推論クライアントではありません。実アプリでの入出力処理は [サンプル全体](../../../examples/ort_smoke.cc)と以下の登録例を参考に実装します。

## C++ アプリへ組み込む

下のコードは登録・device 選択・Session 作成・寿命の例です。`Run` と tensor の準備は上記サンプルを参照してください。アプリは ORT とリンクし、plugin / bridge は同じ build のものを利用します。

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

Session と EP device の利用を終えてから登録を解除します。アプリ側で plugin の統計 export を `dlopen` / `dlsym` する場合も、Session が存在する間は library handle を保持してください。

## 事前アセットを使う

対応 snapshot と `.aimodel` に対して catalog を用意し、次のように指定します。

```sh
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib \
  build/models/mlp.onnx \
  --manifest build/mlp.catalog.json --expected-partitions 1 --repeat 5
```

catalog の作成は [C++ CLI](../reference/tools.md)を参照。任意の ONNX と任意の `.aimodel` を指定するだけでは一致しません。compiler なし build でもこの方式は利用できます。

## EPContext を保存・復元する（API 27）

```sh
mkdir -p build/package
# 新しい出力先を使う。既存モデルを上書きしない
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

復元例の `build/runtime` は [compiler なしビルド](../developer/build.md)です。外部方式は出力 ONNX と `*_coreai.bin` を一緒に移動します。`--context-embed 1` ならアセットを ONNX に埋め込みます。

`--reference-model` は検証 CLI の数値比較専用で、EP の復元処理は元モデルを読みません。実アプリでの復元は native / manifest 設定なしの Session を使います。外部 context をメモリから読む場合は `ep.context_file_path`（smoke は `--context-base`）で移動後のモデル基準パスを指定します。`--session-only 1` と export の成功は数値推論を意味しません。
