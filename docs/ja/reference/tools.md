# ツール一覧と使い方

[日本語](tools.md) | [English](../../en/reference/tools.md)

[目次](../README.md) · [ツールのディレクトリ構成](../../../tools/README.md)

コマンドはリポジトリのルートで実行します。C++ CLI は [Mac build](../developer/build.md)で作ります。`graph.json` は ONNX そのものではなく、C++ Graph reader が出す GraphIR snapshot です。

## C++ CLI

### coreai_onnx_probe

`coreai_onnx_probe model.onnx input.json new-output-directory` はONNX CPUで指定したモデルを実行します。最適化・CPU arena・memory patternは無効、intra/inter-opは各1 threadです。入力JSONの `inputs` に名前・shape・float32/float64のdtype・JSONから相対指定したバイナリ `data_file`、`outputs` に取得する出力名の配列を渡します。バイナリ出力と実際のORT版を含む `outputs.json` を保存します。診断用custom op `coreai.ep.probe::ErfDouble` は昇格したグラフでC++の `std::erf` を使うためのもので、製品EPの対応演算ではありません。[SAM3の演算差の診断](../user/sam3-vision.md#pytorchとonnxの演算差を調べる)を参照してください。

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

最初の形式には診断用の `--softmax-lowering primitive|registered` も指定できます。既定は従来の `primitive`。`registered` は登録済み SDK Softmax と安定化 fallback を保存し、異なる compiler identity とアセット digest を持ちます。cache 形式と runtime native compilation は従来方式を使います。候補の実推論合格は別途必要です。

同じ保存形式で `--fp32-accumulation blocked` と `--layernorm-lowering welford` を選べます。前者は対応するパッチConv、定数重みGemm、長いMatMulの内積を分割し、後者は正規化幅1,024以下でチャネル順に平均・分散を計算します。引数を省略するとそれぞれ `default`、`centered` になります。[SAM3での組み合わせと検証手順](../user/sam3-vision.md)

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
| `tools/fixtures/prepare_ios_validation.py` | `--build`（既定build/release）、`--output`（既定build/ios-fixtures）。新規出力に6モデルと native アセット・期待値を準備 |
| `tools/validation/validate_v2.py` | `--fixtures DIR --request request.json REPORT...` で元の検証要求と各policyの保存済み結果を照合。終了値は合格が0、不合格が1、記録の欠落・不整合が2 |
| `tools/fixtures/prepare_branch_validation.py` | `--build DIR --output NEW_DIR`。4つのnativeアセットと2出力を持つ分岐・合流のv2 fixtureを作る |
| `tools/fixtures/prepare_operator_validation.py --suite precision` | MatMul・Gemm・2方式のSoftmaxのv2 fixtureとnativeアセットを作成。各ケースを2種類の入力範囲で検証する。`--build DIR --output NEW_DIR` |
| `tools/validation/compare_operator_graphir.py` | `--fixtures DIR --captures DIR --build DIR --output NEW_DIR`。precisionのGraphIRからONNXを独立再構成し、元のONNXと演算属性・接続・ORT CPU出力を照合 |
| `tools/validation/compare_model_preparation.py` | `--fixtures DIR --original PATH --build DIR --output NEW_DIR`。元のViT ONNXまたはSAM3のexportディレクトリを指定して準備済みONNXと同じ入力でCPU比較する。任意の `--baseline-cache DIR` で既存のCPU基準を利用 |
| `tools/fixtures/prepare_v2_model.py` | `--fixtures V1_DIR --model mixed\|vit_tiny\|sam3_vision --output NEW_DIR`。アセットと入力を再利用する。実モデルには上の比較で得た `--preparation PATH/summary.json` が必要 |
| `tools/validation/record_environment.py` | 必須 `--ort-root`, `--output`、任意 `--reference-python`。Mac SDK・ORT・参照 package の版と hash を記録。ORT1.27.0 の既定 layout 向け |
| `tests/fixtures/generate_onnx.py output` | 基本の ONNX fixture を生成。Core AI converter は import しない |

```sh
uv run python tools/validate_local.py --native-compile --timeout 240
uv run python tools/fixtures/prepare_ios_validation.py --output build/ios-fixtures-next
uv run python tools/validation/record_environment.py \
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

## ViT / transformer validation

| Tool | Purpose |
| --- | --- |
| `tools/fixtures/prepare_vit_validation.py` | Checksum-verified pretrained ViT, fixed input specialization, C++ graph capture and native saving; `--download`, `--model`, `--build`, `--output`, optional `--reference-python`, `--run` |
| `tools/fixtures/prepare_operator_validation.py` | 22 small numerical fixtures and native assets; `--build`, `--output`, optional `--reference-python`, `--run` |
| `tools/validate_model.py` | Mac direct / ORT numerical rerun; `--fixtures`, `--output`, `--build`, `--policy cpu_only|default|both`, `--save-tensors`, `--low-memory` |
| `coreai_model_validate` | `fixtures plugin cpu_only|default|cpu_reference report.json [--save-tensors] [--low-memory]`; shared Mac / iOS numerical harness |
| `tools/common/model_support.py` | Host-only specialization / constant folding and local ORT library environment |

[検証手順](../user/vit.md)。`ios_device.py` の `--fixtures` は build / deploy と smoke / run / collect の両方で同じものを指定します。

## SAM3 vision ツール

| Tool | Purpose / options |
| --- | --- |
| `tools/sam3/export_sam3_vision.py` | Full pretrained vision stages and source references; `--checkpoint`, `--output`, `--image-size`, `--query-chunk`, `--runs`, `--threads`, `--resume`, `--reference-precision`, `--refresh-references`; diagnostic `--stage`, `--save-boundaries` |
| `tools/sam3/prepare_sam3_vision.py` | Complete ONNX external weights, 34 native assets, named-region catalog and binary fixtures; `--export`, `--output`, `--build`, `--reference-python`, `--resume`, `--reuse-prepared`, `--linear-layout`, `--softmax-lowering primitive|registered`, `--run` |
| `tools/sam3/sam3_images.py` | 公開写真3枚のハッシュを確認。`--output`、不足分を取得する `--download`。クレジットと前処理を記録 |
| `tools/sam3/prepare_sam3_images.py` | 公式前処理との完全一致・FP64のAttention 2経路を確認し、実画像の別suiteを作成。`--checkpoint`、`--prepared`、`--images`、`--output`、`--threads`。検証済みnativeアセットを変更せず再利用 |
| `tools/sam3/prepare_accumulation_trial.py` | 既存のSAM3 v2製品fixtureから、積和分割・正規化方式を指定してnativeアセットとcatalogを再生成します。各アセットの変更前後のSHA-256を記録します。[条件とコマンド](../user/sam3-vision.md) |
| `tools/sam3/diagnose_sam3.py` | PyTorch FP32のSDPA/分割Attentionと同じ層入力での元ONNX/prepared ONNXを比較。`--checkpoint`、`--export`、`--prepared`、`--fixtures`、`--build`、`--output`、`--run-index`、`--threads`、`--profiles-only` |
| `tools/sam3/probe_sam3_fp64.py` | FP64で層の数学的意味とGELU定数の丸めを診断。`--checkpoint`、`--prepared`、`--diagnosis`、`--build`、`--output`、`--layers` |
| `tools/fixtures/prepare_operator_validation.py --suite sam3` | 12 additional small operator probes |
| SAM3 `prepare_sam3_vision.py from-onnx` / `prepare_sam3_images.py from-onnx` | 結合済みONNX・外部重み・前処理済みFP32入力からCPU基準用のv2 fixtureを作成。`--model`, `--inputs`, `--output` |
| `tools/validate_model.py --reference-only` | v2はORT CPUの全出力・manifestを生成／再検証。v1は保存済み参照と比較する。 |
| `coreai_ep_smoke --capture-scope regions` | Named-region coverage / quotient DAG verification without claiming partitions |

[全手順と合格条件](../user/sam3-vision.md)。バイナリfixtureのdata_fileはsuite rootからの相対パスです。

## Mac v2の区間別診断

製品検証で数値が合わないとき、同じ入力とpolicyでEPを1回再実行して各区間の入出力を採取します。次の例はSAM3 visionの実画像入力 `0` を対象にします。

```sh
uv run python tools/validation/diagnose_partitions.py \
  --fixtures build/mac-v2-proof/sam3 --build build/mac-validation \
  --result build/mac-v2-sam3-check --baseline-cache build/sam3-cpu-v2/run/baselines \
  --model sam3_vision --input-id 0 --policy cpu_only --output build/sam3-region-diagnosis
```

`local` は、EPがその区間で出力した値と、**EPがその区間で受け取ったバイト列**を元のONNX区間に与えてORT CPUで計算した値との差です。`accumulated` は、同じEP区間出力と、**元の画像入力から**結合済みONNXをORT CPUで通して計算した同じ名前のテンソルとの差です。分岐のあるモデルでは、`first_exceedance` は記録に表示された依存順で最初に許容値を超えた区間を示します。両実行の全公開出力が元の製品検証とそれぞれビット一致したことも確認します。

特定演算まで調べる場合は、元ONNXのゼロ始まりノード番号を `--probe-node 0 --probe-node 1` のように指定します。対象区間を追加出力付きでコンパイルし、その区間の元の出力がCore AIとORT CPUの各経路で再現した場合に、指定ノードの固定shape・FP32出力を照合します。中間値の公開で区間出力が変化した場合は診断未完了です。

新規出力ディレクトリの `summary.json` に最大絶対誤差、許容値超過数、最初の超過要素を保存します。一時テンソルは終了時に削除します。診断の終了0は全比較が許容内、1は超過あり、2は診断未完了を示します。製品の合否は元の製品検証の `summary.json` で確認します。

## SAM3のwindow attentionブロックに入った差を追跡する

完走済みMac v2検証から、同じ画像のORT CPU経路とCore AI EP経路が対象ブロックに渡した入力を採取します。ブロックの全出力を照合し、許容値を超えた各座標について、2つの入力を同じ重みで計算したときのAttention・MLP・残差加算を調べます。

```sh
uv run python tools/sam3/trace_block_drift.py \
  --fixtures build/mac-v2-proof/sam3 --build build/mac-validation \
  --result build/mac-v2-sam3-check --baseline-cache build/sam3-cpu-v2/run/baselines \
  --input-id 0 --policy default --block block_16 --output build/sam3-block-trace/block_16-default
```

`block_20` は `--policy cpu_only --block block_20` と新規の出力先で実行します。`summary.json` の `failing_coordinates` はNHWC順の座標です。`coreai` と `cpu` の各欄の差は、それぞれのバックエンドを固定して「EP経路の入力での値 − CPU経路の入力での値」を表します。`product_delta` は実際のEPブロック出力と元のORT CPUブロック出力の差です。`delta_with_cpu_input_mlp` は最後の残差加算でMLP項だけをCPU経路の入力で得た値に置き換えた場合の差です。診断の終了0は測定完了を示します。
