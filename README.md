# ONNX Runtime Core AI EP

Apple Core AI を呼び出す独立 Plugin EP の初期実装です。C++ の ORT 接続・グラフ読取り・限定 lowering、Swift の C ABI / tensor adapter、事前アセットの catalog、EP 内の native 自動変換とアセットキャッシュを実装しています。

ONNX の自動変換、Core AI アセットの native 生成、CPU 混在グラフの分割、EPContext の保存・復元に対応しています。

## 対応範囲

- macOS 27 / Apple silicon、検証用 SDK と runtime は ONNX Runtime 1.27.0 / C API 27。
- モデル opset 17、標準 domain、静的な正の shape、FP32、rank 16 以下。
- `Add`（broadcast を含む）、rank 2 `MatMul`、`Relu`、immutable initializer のグラフ読取りと IR 出力。
- `precompiled_only` は catalog の全体 / 単一ノード一致、`native` は安全に融合した対応領域を割り当てる。未対応部分は ORT に残す。
- EP の成功した実行回数とコピーした byte 数を取得可能。CPU だけの成功を Core AI の成功として数えない。

製品側ライブラリは Python / PyTorch を呼び出しません。`reference/python` はテスト用アセット生成・IR 検証に限定しています。

## ビルド

Xcode 27.2 / macOS SDK 27.2 / Swift 6.4.2、CMake 3.26 以降、Ninja、nlohmann-json 3.11 以降、ORT 1.27.0 の header と dylib が必要です。native serializer / EP 内変換には MLIR / LLVM 22 を使います。Ninja が PATH にない場合は `-DCMAKE_MAKE_PROGRAM=/path/to/ninja` を追加してください。

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/homebrew \
  -DORT_ROOT=/path/to/onnxruntime/1.27.0
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
```

`ORT_ROOT` の構成は `include/onnxruntime/*.h` と `lib/libonnxruntime*.dylib` です。異なる配置には `ORT_INCLUDE_DIR` / `ORT_LIBRARY` を指定できます。default test は graph / catalog、DAG 分割、context bundle、C ABI のエラー処理、実 ORT による登録・再登録・device 列挙を検証し、serializer があれば native 保存・キャッシュのテストも含む 7 件です。Core AI の数値推論は下記の統合テストで別途検証します。

`COREAI_ENABLE_NATIVE_COMPILATION=ON`（既定）と serializer が有効なら、EP にも MLIR / LLVM をリンクします。`-DCOREAI_ENABLE_NATIVE_COMPILATION=OFF` で EP を事前アセット専用にできます。CLI も不要なら `-DCOREAI_BUILD_NATIVE_SERIALIZER=OFF -DCOREAI_BUILD_NATIVE_PROBE=OFF` を併用してください。事前アセット専用 build は `compile_mode=native` を明示的に拒否します。

生成物は `libonnxruntime_providers_coreai.dylib` と `libcoreai_bridge.dylib` です。利用例は [examples/ort_smoke.cc](examples/ort_smoke.cc) にあり、登録 → device 選択 → V2 追加 → session 破棄 → 登録解除を実装しています。現段階は build tree での利用を対象とします。

## 統合テスト

Python の依存は uv で管理します。[ルートの pyproject.toml](pyproject.toml) が ONNX fixture・検証ツール用、[参照側の pyproject.toml](reference/python/pyproject.toml) が Core AI 参照アセットの生成・IR 検証用です。NumPy の固定版が異なるため、独立した二つの環境にしています。どちらも既定の Python は 3.12 です。

fixture 用の ONNX は **1.16.1** です。1.15.0 には Python 3.12 用 wheel がなくソースビルドに進むため、macOS universal2 の CPython 3.12 wheel がある版へ変更しました。`no-build-package = ["onnx"]` により ONNX のソースビルドを禁止しています。[配布ファイル](https://pypi.org/project/onnx/1.16.1/#files)

```sh
uv sync
uv sync --project reference/python
uv run python tools/validate_local.py --prepare-only
```

環境は `.venv` と `reference/python/.venv` に作られます。参照 Python の既定値もリポジトリ内の venv に変更しており、別プロジェクトの環境は必要ありません。別の参照環境を使う場合は `--reference-python /path/to/venv/bin/python` で変更できます。

`--prepare-only` は fixture、実 ORT の capability / CPU 実行、C++ IR の Core AI dialect 検証、catalog、重み変更、アセット破損、リンク依存を検証します。Core AI 推論を成功扱いにしません。生成アセット・ログ・`summary.json` は `build/release/local-validation-*`、個別の `report.json` はその `integration/` 以下に残ります。

Core AI の標準キャッシュが書込み可能な通常のターミナルでは、次のコマンドで実推論を検証してください。

```sh
uv run python tools/validate_local.py
```

Add / MatMul の bridge 単体、MLP、CPU との混在・diamond・複数出力、入力を変えた反復実行を CPU reference と比較します。期待する EP 実行カウンタが増えなければ失敗します。実行待ちにはテスト側で timeout を設けていますが、製品 bridge に cancellation / timeout は未実装です。

`tools/validate_local.py` は既存 build の更新、依存版の選択、基本・実推論テスト、ログ保存をまとめて行います。native 生成物を検証する場合は次を実行します。

```sh
uv run python tools/validate_local.py --native
```

`--native --prepare-only` では Python が使えない環境での生成、Core AI inspect / versioned import、重みの一致、ODIX lowering 等を検証し、実推論は行いません。native CLI のビルドには MLIR / LLVM 22 が必要です。`COREAI_BUILD_NATIVE_SERIALIZER=OFF` で除外できます。

ここでの **native アセット保存** は、C++ で作ったグラフと重みを、Core AI が読める `.aimodel` へ Python なしでシリアライズする処理を指します。`coreai_ep_compile graph.json model.aimodel --catalog catalog.json` で保存できます。現在のプロファイルは SDK 27.2 / `coreai-core==1.0.0b3` の形式に合わせた実験的実装です。CLI の入力は C++ Graph reader の snapshot です。通常 `.onnx` は ORT に渡し、`compile_mode=native` で EP 内変換します。

自動変換とキャッシュの実推論検証には、通常ターミナルで次を実行します。このモードは参照 Python 環境を必要とせず、EP の子プロセスでは Python を起動できない環境にします。

```sh
uv run python tools/validate_local.py --native-compile
```

空の EP キャッシュからの生成、別プロセスでの再利用、重み変更、I/O 順変更、破損からの再生成、CPU 混在など全 112 件を検証します。`--native-compile --prepare-only` は 77 件の準備検証で、EP 自動変換後の実推論合格を意味しません。

CPU 混在グラフでは、依存関係を確認しながら接続した対応ノードを安全に融合します。分岐、複数出力、暗黙入力、欠番 node ID に対応しています。

```sh
uv run python tools/validate_local.py --partitions
```

全 84 件で融合数・境界・CPU 数値一致・cold / warm を検証します。`--partitions --prepare-only` は推論なしの 58 件です。参照 Python 環境は不要です。

EPContext は外部ファイル方式と埋込み方式に対応しています。元 ONNX・weights・変換 cache を使用せずに移動後のモデルを復元でき、復元用 plugin は LLVM / MLIR を必要としません。

```sh
uv run python tools/validate_local.py --context
```

全 141 件（準備 91 + 数値 50）を検証します。復元用の compiler を除外した plugin を `build/release/context-runtime` に自動ビルドします。参照 Python 環境は不要です。`--context --prepare-only` は Core AI 推論を行いません。

## 現在の option とツール

Session config entry は `ep.CoreAIExecutionProvider.` を prefix にします。

| option | 内容 |
| --- | --- |
| `compile_mode` | `precompiled_only`（既定）または `native`。native は EP 内で直接変換 |
| `artifact_manifest` | `precompiled_only` 用の catalog JSON。未指定なら取得しない。native と併用不可 |
| `cache_dir` | `native` で必須の変換アセット保存先。Core AI 内部の特殊化 cache とは別 |
| `compute_policy` | `default` または `cpu_only`。後者も Core AI runtime を使う |
| `capture_dir` | 対応候補の JSON / MLIR を保存する開発用ディレクトリ。定数・重みを含む |

EPContext は標準の Session config entry を使い、provider prefix を付けません。

| option | 内容 |
| --- | --- |
| `ep.context_enable` | `1` で EPContext モデル生成 |
| `ep.context_file_path` | 保存する ONNX のパス、またはメモリ読込み時の外部 context の基準モデルパス |
| `ep.context_embed_mode` | `0` は相対パスの外部 bundle、`1` はノード属性へ埋込み |

自動変換の C++ 設定例:

```cpp
options.AddConfigEntry("ep.CoreAIExecutionProvider.compile_mode", "native");
options.AddConfigEntry("ep.CoreAIExecutionProvider.cache_dir", "/path/to/writable/coreai-assets");
```

既存の `SessionOptionsAppendExecutionProvider_V2` 呼出しに上記を追加します。smoke の `--cache-dir` は `compile_mode=native` も設定します。キャッシュ生成・再利用・修復数は、新しい `coreai_ep_get_compile_stats_v1` から取得できます。既存の実行カウンタ ABI は維持しています。

`coreai_ep_tool inspect graph.json` は fingerprint とグラフを表示し、`emit graph.json output.mlir` は診断用の Core AI IR を出力します。

```sh
build/release/coreai_ep_tool register graph.json model.aimodel catalog.json x,w y
```

`register` は、同じ演算・接続・重みを持つことを呼出し側が確認した graph / asset の組を登録する開発ツールです。**アセットの意味的同値性を自動証明しません。** 入出力名は graph 境界順に渡します。catalog はグラフ全体と重みの fingerprint、アセット全ファイルの SHA-256、関数・I/O mapping を保存し、capability と Compile の両方で照合します。catalog の同時更新は未対応です。

新規 catalog は schema 2 です。照合キーは名前付きの接続・operand 順・型・全重みを保持し、境界配列と独立ノードの並び順を正規化します。`graph_inputs` / `graph_outputs` と Core AI の入出力名を対応付け、ORT 融合後の順に binding を並べ直します。snapshot 用 `fingerprint()` は元の順序を保持します。schema 1 は順序まで一致する場合のみ読めます。旧 catalog を更新する場合は再生成してください。検証コマンドは毎回新しい catalog を生成します。

`capture_dir/compile/` には Compile 時の snapshot も保存します。対応判定時と融合後の境界・接続の比較に使えます。

native compiler を有効にした build は `capture_dir/partitioning/plan.json` に node ID・対応可否・拒否理由・依存辺・region の境界を保存します。事前アセット mode では native 分割の診断のみで、割当ては従来の catalog に従います。

任意の native MLIR bytecode を `.aimodel` に置くだけでは Apple の writer を置き換えられません。`coreai_native_probe` はその制約を再現する実験用ターゲットで、出力を利用可能なアセットと扱わないでください。`-DCOREAI_BUILD_NATIVE_PROBE=OFF` で除外できます。

部分グラフの拡張は実装し、全 84 件の数値ゲートに合格しました。EPContext の保存・移動・復元も全 141 件の数値ゲートに合格しました。clean machine の配布・性能評価は残作業です。キャッシュの同時生成・破損修復は実装しましたが、実行中の外部 purge や移動、電源断に対する永続性は保証していません。
