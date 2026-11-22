# ツール一覧と使い方

[日本語](tools.md) | [English](../../en/reference/tools.md)

[目次](../README.md)

コマンドはリポジトリのルートで実行します。C++ CLI は [Mac build](../developer/build.md)で作ります。`graph.json` は ONNX そのものではなく、C++ Graph reader が出す GraphIR snapshot です。

## C++ CLI

### coreai_ep_tool

```sh
build/release/coreai_ep_tool inspect graph.json
build/release/coreai_ep_tool emit graph.json build/graph.mlir
build/release/coreai_ep_tool register graph.json model.aimodel build/catalog.json x,w y
build/release/coreai_ep_tool run-reference model.aimodel add 5 cpu_only
```

| サブコマンド | 入力・出力 |
| --- | --- |
| `inspect graph.json` | GraphIR を検査し、fingerprint と JSON を表示 |
| `emit graph.json output.mlir` | 診断用 Core AI IR を出力。`.aimodel` の保存ではない |
| `register graph.json asset.aimodel catalog.json [input,names] [output,names]` | 意味的一致を呼出し側が確認した組を catalog 登録。I/O alias 省略時は graph 境界名 |
| `run-reference asset.aimodel add\|matmul [repeats] [cpu_only]` | 名前 `x,w,y` と小さい固定 shape を使う bridge 検証。既定3回、最大10000回。policy 省略時は default |

上の register の `x,w` / `y` は Add の例です。実際の graph 境界とアセット alias に合わせて指定します。

### coreai_ep_compile（MLIR 22 が必要）

```sh
build/release/coreai_ep_compile graph.json build/model.aimodel \
  --catalog build/catalog.json --emit-ir build/native.mlir
build/release/coreai_ep_compile graph.json --cache-dir build/compiler-cache
```

最初の形式は新規 `.aimodel` directory を保存し、任意で catalog と serializer 用 IR を出力します。既存アセットは上書きしません。cache 形式は既存エントリを検査して再利用・修復し、key / asset / hit / repaired / I/O 名を JSON 出力します。CLI は `.onnx` を直接読みません。

### coreai_ep_smoke

```sh
build/release/coreai_ep_smoke \
  build/release/libonnxruntime_providers_coreai.dylib model.onnx \
  --capture build/capture --expected-partitions 0
```

compiler / catalog 設定なしで候補 snapshot を取得する例です。capture directory の JSON を確認して、対象 graph の snapshot を選んでください。smoke 自体は汎用入力 CLI ではなく、小さい静的 FP32 入力を生成し ORT CPU と比較します。

| オプション | 役割 |
| --- | --- |
| `--manifest file` | 事前 catalog |
| `--cache-dir dir`, `--compile-mode mode` | native cache / mode。cache 指定で native を推定 |
| `--capture dir` | GraphIR / MLIR / Compile 診断 |
| `--expected-partitions N` | 期待 Core AI partition 数 |
| `--expected-generations N`, `--expected-hits N`, `--expected-repairs N` | native cache 統計の期待値 |
| `--repeat N`, `--cpu-only 0\|1` | 反復数（既定3）、Core AI policy（既定default） |
| `--optimization disabled\|basic` | ORT 最適化。既定disabled |
| `--export-context file`, `--context-embed 0\|1` | Compile API による context 保存 |
| `--session-context file` | Session config による context 保存。export/base と併用不可 |
| `--context-base file`, `--from-memory 0\|1` | 外部 context の基準パス / メモリロード |
| `--reference-model file` | 復元モデル検証時の元 ONNX CPU reference |
| `--context-prefix value` | context の partition name prefix |
| `--session-only 0\|1` | Session 作成だけ。数値推論なし |

すべて `--key value` 形式です。export / session-only 時の期待 Run 数は0です。

### coreai_native_probe（実験用）

```sh
build/release/coreai_native_probe input.mlir build/candidate.aimodel
```

upstream MLIR writer の制約を調べる開発用ターゲットです。出力を有効な Core AI アセットとみなしません。通常の保存には `coreai_ep_compile` を使います。

## Host Python ツール

| ツール | 引数と用途 |
| --- | --- |
| `tools/validate_local.py` | `--build`（既定build/release）、`--fixture-python`（現在のPython）、`--reference-python`、`--prepare-only`、`--timeout`（既定120秒）、相互排他の `--native` / `--native-compile` / `--partitions` / `--context`。詳細は [テスト](../developer/testing.md) |
| `tools/prepare_ios_validation.py` | `--build`（既定build/release）、`--output`（既定build/ios-fixtures）。新規出力に6モデルと native アセット・期待値を準備 |
| `tools/record_environment.py` | 必須 `--ort-root`, `--output`、任意 `--reference-python`。Mac SDK・ORT・参照 package の版と hash を記録。ORT1.27.0 の既定 layout 向け |
| `tests/generate_onnx.py output` | 基本の ONNX fixture を生成。Core AI converter は import しない |

```sh
uv run python tools/validate_local.py --native-compile --timeout 240
uv run python tools/prepare_ios_validation.py --output build/ios-fixtures-next
uv run python tools/record_environment.py \
  --ort-root path/to/onnxruntime-1.27.0 --output build/environment.json
```

`record_environment.py` の参照環境は既定 `reference/python/.venv/bin/python`。出力先の親 directory は事前に用意します。記録だけで推論合格を示しません。

## 参照 Python（開発用）

```sh
uv sync --project reference/python
uv run --project reference/python python reference/python/generate_assets.py build/reference-assets
uv run --project reference/python python reference/python/validate_cpp_ir.py build/graph.mlir
uv run --project reference/python python reference/python/check_native_asset.py \
  graph.json build/model.aimodel --compile-dir build/odix-check
```

`validate_cpp_ir.py` は1つ以上の入力を受け、`--reference-asset path` は1入力の場合のみ参照アセットを保存します。`check_native_asset.py` は bytecode / versioned import / I/O / 定数を検証し、`--compile-dir` で新規 directory への ODIX lowering も確認します。これらは製品 runtime に組み込まず、参照 venv で実行します。

iOS の準備・署名・配置スクリプトは [iOS CLI リファレンス](ios-cli.md)にまとめています。
