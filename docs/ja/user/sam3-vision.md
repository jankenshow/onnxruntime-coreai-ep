# SAM3 vision encoder の準備と検証

[日本語](sam3-vision.md) | [English](../../en/user/sam3-vision.md) · [目次](../README.md)

**Mac v2でSAM3 visionの実画像3枚が合格しました。** FP32積和を分割し、LayerNormalizationをWelford方式で計算する事前生成アセットを使いました。`cpu_only`・`default` とも、結合済みONNXをORT CPUで実行した結果に対して全9出力が許容値内です。Core AI直接実行とEPは各ポリシーで54/54テンソルがビット一致しました。累積方法を変更する前は、1反復あたりそれぞれ8要素・35要素が許容値を超えていました。下記に新アセットの生成・検証手順を記載します。[数値判定の設計](../developer/validation-design.md)

同じMacのORT CPUとCore AI EPについて、3画像・全出力のFP32要素を比較しました。各要素の許容値は `0.001 + 0.001 × abs(CPU出力)` です。右列は各要素の絶対差をその要素の許容値で割り、最大値を取ったもので、1以下が合格です。

| ポリシー | 最大絶対差 | 絶対差 ÷ 許容値の最大 |
| --- | ---: | ---: |
| `cpu_only` | 0.00413513 | 0.98043 |
| `default` | 0.00427246 | 0.35671 |

対象は **SAM3（3.1を除く）の detector vision encoder** です。学習済みの32層 backbone、patch embedding、4段の FPN neck と位置エンコーディングを含みます。出力は `last_hidden_state` と `fpn_0`〜`fpn_3`、`position_0`〜`position_3` の9個です。text encoder、geometry/prompt encoder、mask decoder、別モジュールの tracker neck は含みません。

初期プロファイルは FP32、入力 `[1,3,1008,1008]`、patch14、hidden1024、32層です。全層を維持し、Attention の query だけを256個ずつ分けて計算します。各 query はすべての key/value を参照し、local/global window の構成も保持します。v1では3つの異なる合成入力について、FP64 の SDPA と明示的な分割 Attention を照合し、その高精度基準と FP32 実行結果を比較します。実画像の前処理・セグメンテーション精度は別の検証です。

## v2でONNXからCPU基準を作る

結合済みONNX、ONNXが参照する外部重み、前処理済みのリトルエンディアンFP32入力を用意します。MacにはrootのPython環境と、使うORTでビルドした `coreai_contract_run` が必要です。PyTorchのcheckpoint、FP64参照、Core AIアセット、catalogは不要です。

```sh
uv run python tools/sam3/prepare_sam3_images.py from-onnx \
  --model build/sam3-vision-real-images/fixtures/models/sam3_vision.onnx \
  --inputs build/sam3-vision-real-images/fixtures/data/*-input.bin \
  --output build/sam3-cpu-v2/fixtures

uv run python tools/validate_model.py --reference-only \
  --fixtures build/sam3-cpu-v2/fixtures --build build/mac-ort-1.32 \
  --output build/sam3-cpu-v2/run
```

モデル・入力・Macビルドのパスは手元のものに置き換えてください。合成入力にも `prepare_sam3_vision.py from-onnx` で同じ手順を使えます。準備時はモデル・重み・入力へのハードリンクを作り、ファイルシステムが対応しない場合は一度コピーします。

`run/summary.json` は各入力に対応するmanifestを示します。manifestの `tensors` はONNXの公開出力順で、各出力の名前・型・shape・SHA-256を持ちます。FP32データはmanifestを基点とする `native/tensors/0-<添字>.bin` に保存します。後日、同じモデル・重み・入力・ORT環境で通常のv2製品検証を行うときは、`--baseline-cache build/sam3-cpu-v2/run/baselines` で再利用できます。ここでの終了0はCPU基準の生成または照合の成功を示します。

## MacでFP32の積和と正規化を変更して比較する

入力には、準備前後のORT CPU比較を終えた、登録済みSoftmaxのSAM3 v2製品検証fixtureを指定します。上記のCPU基準専用fixtureにはCore AIアセットが含まれないため、ここではcatalogと34アセットを持つfixtureが必要です。出力には新しいディレクトリを指定してください。

v2製品検証fixtureを初めて用意する場合は、下記の実画像fixtureとexport済みの34段から生成します。

```sh
uv run python tools/validation/compare_model_preparation.py \
  --fixtures build/sam3-vision-real-images/fixtures --original build/sam3-vision-export \
  --baseline-cache build/sam3-cpu-v2/run/baselines --build build/mac-validation \
  --output build/mac-v2-proof/sam3-preparation
uv run python tools/fixtures/prepare_v2_model.py \
  --fixtures build/sam3-vision-real-images/fixtures --model sam3_vision \
  --preparation build/mac-v2-proof/sam3-preparation/summary.json --output build/mac-v2-proof/sam3
```

```sh
cmake --build build/mac-validation --parallel 4
uv run python tools/sam3/prepare_accumulation_trial.py \
  --fixtures build/mac-v2-proof/sam3 --build build/mac-validation \
  --scope full --layernorm-lowering welford --output build/sam3-step4-ordered/fixtures
uv run python tools/validate_model.py \
  --fixtures build/sam3-step4-ordered/fixtures --build build/mac-validation \
  --baseline-cache build/sam3-cpu-v2/run/baselines \
  --output build/sam3-step4-ordered/product --policy both --low-memory
```

準備ツールは先頭のConvの積和を128項、対象のGemmとMatMulを256項に分け、分割した積和の結果を順に加算するアセットをnativeコンパイラで生成します。Welford方式は正規化幅1,024以下のLayerNormalizationで、平均と分散の累積値をチャネル順に更新します。32チャネル分の更新をprivate関数にまとめ、その結果を次の32チャネルへ渡します。幅1,024を超える場合は中心化後の二乗平均を使います。`--scope stem` は先頭アセットだけの実験、`--layernorm-lowering centered` は元の正規化方式との比較に使います。`accumulation-trial.json` には変更前後の各アセットのSHA-256が残ります。`product/summary.json` が両ポリシーの総合判定です。

## 外部依存と重み

[Meta の SAM3](https://github.com/facebookresearch/sam3)、[Hugging Face のモデル説明](https://huggingface.co/docs/transformers/model_doc/sam3)、[facebook/sam3](https://huggingface.co/facebook/sam3) を参照し、利用条件に従って checkpoint を各自で準備してください。別プロジェクトへの相対パスや認証情報をリポジトリで設定しません。`--checkpoint path/to/sam3` に `config.json`、`model.safetensors`、あれば `LICENSE` を含む directory を指定します。

検証対象 checkpoint の SHA-256 は `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a` です。異なる重みは拒否し、SAM3.1を混在させません。checkpoint は全モデルのもので、vision 部分の454,038,784パラメータを過不足なく取り出します。重み・生成物は Git 管理対象外です。

## ホストで ONNX を作る

Root の `uv sync` と [macOS native tools のビルド](../developer/build.md)に加えて、書き出し専用の Python 環境を用意します。製品 EP に PyTorch / Transformers は不要です。

```sh
uv sync --project reference/sam3
uv run --project reference/sam3 python tools/sam3/export_sam3_vision.py --checkpoint path/to/sam3 --output build/sam3-vision-export
```

専用環境は torch 2.9.0、torchvision 0.24.0、transformers 5.9.0、safetensors 0.8.0、onnx 1.16.1、numpy 2.4.6、Pillow 13.0.0 です。`--image-size` は標準の1008を初期値に336/672も明示的に選べます。`--query-chunk` は256、`--runs` は3、`--threads` は4が初期値です。`--resume` は同一 checkpoint / profile の再開用です。

`--stage block_00` 等は調査専用で、単層の成功を全 encoder の成功として扱いません。全体の準備には `--stage all`（初期値）が必要です。

参照計算は既定の `--reference-precision float64` を使います。元の FP32 重みと事前計算定数を FP64 に昇格し、参照計算中だけ RoPE の明示的な FP32 cast を外して、SDPA と明示的な matmul/softmax 経路を `atol=rtol=1e-8` で照合します。保存する参照値は FP32 へ丸めます。製品の演算・ONNX・native アセットは FP32 のままです。`--reference-precision float32` は調査用で、通常の fixture 準備では受け付けません。

従来の FP32 基準では、32層の累積誤差により元の PyTorch 自身が高精度基準との比較で1要素不合格になりました。既存モデルを保ったまま参照を更新する場合は次を使います。旧 `gemm-v2` と更新後の `gemm-ref64-v3` は別の validation ID です。

```sh
uv run --project reference/sam3 python tools/sam3/export_sam3_vision.py --checkpoint path/to/sam3 --output build/sam3-vision-export --resume --refresh-references
uv run python tools/sam3/prepare_sam3_vision.py --export build/sam3-vision-export --reuse-prepared build/sam3-vision-validation-gemm --output build/sam3-vision-validation-ref64
```

再利用時も全34段を再生成した ONNX と byte 単位で照合し、native checksum と全体 graph の partition 計画を確認します。元の fixtures は保持します。

## native アセットと実行 fixture を作る

```sh
cmake --build build/release --parallel 4
uv sync --project reference/python
uv run python tools/fixtures/prepare_operator_validation.py --suite sam3 --output build/sam3-operator-validation --reference-python reference/python/.venv/bin/python
uv run python tools/sam3/prepare_sam3_vision.py --export build/sam3-vision-export --reference-python reference/python/.venv/bin/python
```

メモリ使用量を抑えるため、stem・32層・neck の34個をそれぞれ native `.aimodel` として保存します。C++ serializer は Python が利用できない環境で動かします。34個すべてについて Apple importer / ODIX コンパイルを検査し、同時に **全3478ノードを含む1つの ONNX** と external weights を作ります。`--reference-python` を省略すると importer / ODIX 検査は inspect のみに変わります。

製品 ORT EP はこの1つの ONNX を読み、catalog の named regions を使って34個の Core AI partition に割り当てます。ホストの C++ ORT API で全ノードの被覆・fingerprint・アセット checksum・融合後の DAG を確認します。未対応ノードを CPU に残しただけの結果は全体合格になりません。named regions の実行は **ORT_DISABLE_ALL** が前提で、最適化によって node/value 名や演算が変わる設定は対象外です。named-region catalog の EPContext export は無効です。

`--resume` で同じ export / 出力の準備を再開できます。`--output`、`--build` も指定できます。Linear の bias を含む演算は固定shapeの `Reshape → Gemm → Reshape` として保持します。`--linear-layout matmul` は診断用で、標準版は `gemm` です。書き出し・入力固定・定数化・固定条件の If 選択はホスト専用ツールです。製品の ONNX lowering・重み保存・推論は native コードです。

## 数値比較

```sh
uv run python tools/validate_model.py --fixtures build/sam3-vision-validation-ref64/fixtures --output build/sam3-onnx-cpu-ref64-results --reference-only
uv run python tools/validate_model.py --fixtures build/sam3-vision-validation-ref64/fixtures --output build/sam3-mac-ref64-results
```

最初のコマンドは ONNX CPU 出力と高精度 PyTorch 基準を照合するもので、Core AI の合格ではありません。次のコマンドは CPU only / default の両方で Core AI 直接呼出しと ORT EP を検証します。許容誤差は従来と同じ `atol=1e-3, rtol=1e-3`、非有限値は不合格です。

数値不一致があっても残りの入力・出力と両 policy を検査し、各 case の `numerical_checks` に入力番号、出力名、比較相手、失敗要素数、最大誤差、最初の失敗値を記録してから不合格を返します。`--save-tensors` を付けると、結果 directory の `<policy>-tensors/{coreai_direct,ort_ep}/<model>/<run>-<output_index>.bin` に実出力も保存します。FP32 little-endian で shape は suite の各出力に従います。SAM3 では追加の空き容量が必要です。

直接呼出しは34段を順番に実行し、前段の結果を次段に渡して9出力を確認します。ORT EP は同じ全体 ONNX を使います。各 policy で3入力、直接経路は34段×3回、EPも34 partition×3回を要求します。ORT CPU の重みと Core AI の重みを同時保持しないよう、CPU参照出力を一時ファイルへ保存し、CPU session 解放後に EP を実行して直接比較します。一時ファイルは終了時に削除します。

CPU参照に数値不一致があっても全出力を記録してからEPを実行します。EP case の `numerical_checks` は EP対PyTorch参照、`cpu_reference.numerical_checks` は CPU対PyTorch参照、`cpu_comparison_checks` は EP対CPUです。`ort_ep` はEP自身の比較と実行カウンタの合否、`ort_cpu_reference` はCPU関連の検査の合否を示します。**全体の `completed=true` には両方の合格が必要**です。CPUが不合格でもEP自身の結果を区別して確認でき、CPU不合格を全体PASSへ置き換えません。

binary参照値との比較は64 KiBずつ読みます。巨大な参照出力を比較用vectorへ丸ごとコピーせず、要素数・最初の不一致位置・最大誤差・RMSを集計します。iOSではCPU session作成前と解放後にallocatorの未使用メモリの返却も要求します。

### default policy の数値差を調べる

`gemm-ref64-v3` の macOS 実行では `cpu_only` の全体比較と34 partition / 102回の実行確認が合格しました。`default` は raw `last_hidden_state` の3要素が不合格で、全FPN・位置出力は合格しています。両 policy とも直接経路とEPの全出力はビット単位で一致しました。特定の GPU / ANE への配置はこの結果だけでは判定できません。

比較用に `--softmax-lowering registered` を用意しています。既定の `primitive` は max・exp・sum・divide へ分解し、`registered` は SDK の登録済み Softmax と安定化した primitive fallback を native 保存します。登録済み版は macOS の両 policy で3入力・全9出力、直接34段×3回とEP34 partition×3回の数値比較に合格しました。許容誤差と FP64 基準は共通で、合格した既存アセットは保持します。Core AI 内部のデバイス配置・カーネル・丸め順は未特定です。

```sh
uv run python tools/sam3/prepare_sam3_vision.py --export build/sam3-vision-export --output build/sam3-vision-validation-softmax --softmax-lowering registered --reference-python reference/python/.venv/bin/python
uv run python tools/validate_model.py --fixtures build/sam3-vision-validation-softmax/fixtures --output build/sam3-mac-softmax-results --save-tensors
```

登録済み版の validation ID は `gemm-ref64-v3-registered-softmax-v1` で終わります。異なる lowering のアセットを `--reuse-prepared` で混在させることはできません。macOS の合格はこの固定モデル・3入力に対するものです。iOSの結果は下記のとおりで、他モデルの検証は別途必要です。登録済み版は引き続き明示的に選択します。

## 実画像のvision fixture

上記の登録済みSoftmaxでの準備が完了した後、写真3枚の別suiteを作成します。ONNX、外部重み、34個のnativeアセット、catalogはチェックサムを確認して同じ内容をコピーします。ONNX exportやnative保存のやり直しは不要です。従来の合成入力suiteも保持します。

```sh
uv run python tools/sam3/sam3_images.py --output build/sam3-real-images --download
uv run --project reference/sam3 python tools/sam3/prepare_sam3_images.py \
  --checkpoint path/to/sam3 \
  --prepared build/sam3-vision-validation-softmax \
  --images build/sam3-real-images \
  --output build/sam3-vision-real-images
uv run python tools/validate_model.py \
  --fixtures build/sam3-vision-real-images/fixtures \
  --output build/sam3-real-mac-results --low-memory
```

画像はscikit-image v0.25.2の `astronaut.png`（NASA、public domain）、`chelsea.png`（Stefan van der Walt、CC0）、`coffee.png`（Rachel Michetti、CC0）です。上流の[SHA-256一覧](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_registry.py)と[クレジット](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py)に基づいて固定しています。欠けている画像のみダウンロードし、既存ファイルの改変は拒否します。オフラインの場合は同一のPNGを `--images` ディレクトリに準備してください。`--download` を省くとネットワークを使わず検査できます。画像は管理対象外のbuild以下に置きます。

前処理は次の順序に固定します。

1. EXIFの向きを適用し、PillowでRGBへ変換します。alphaは破棄し、ICC変換は行いません。
2. RGBのbyte列をCHW uint8へ変換し、torchvisionのbilinear・antialias有効で1008×1008に直接resizeします。縦横比は変更され、crop・paddingは行いません。
3. resize後のbyte値をFP32にし、`(value - 127.5) / 127.5` を計算します。結果は連続した `[1,3,1008,1008]` NCHW FP32、値域[-1,1]です。

全入力要素がTransformers 5.9.0の `Sam3ImageProcessor` と完全一致することを必須とします。これは公式実装のrescale・正規化の融合とuint8 resize時の丸め順序に合わせたものです。両経路へ同じEXIF処理済みRGB画像を渡して比較します。

各写真のFP32入力をFP64へ昇格させ、SDPAとqueryを分割した明示的Attentionで計算します。同じ重み・vision実装を使い、Attentionの計算方法を変えた2経路です。9出力すべてが `atol=rtol=1e-8` で一致した後、SDPAの出力をFP32へ丸めて期待値として保存します。`prepare-report.json` には画像のハッシュ・出典・ライセンス、ライブラリ版、前処理、入出力ハッシュ、2経路の差、重み・設定のハッシュ、変更していないONNXのハッシュを記録します。画像・前処理・版のハッシュを含む別validation IDを付けます。全参照値とコピー先を検査して準備完了とし、`runtime_inference: not_run` の段階では推論合格とは扱いません。

準備ごとに新しい `--output` を指定してください。中断からの再開には対応していません。独立したfixtureコピーに約5 GiB必要です。`--threads` は既定4です。ONNX CPUと参照のみの比較は `validate_model.py` に `--reference-only`、Macビルドの明示指定は `--build path/to/mac-build` を追加します。レポートには実際のORT版が残るため、異なるORT版の結果を混同しないでください。画像準備はホスト側Pythonツールです。native保存とEP推論の実装は従来どおりです。3枚の写真でvision特徴量を検証するもので、最終マスクやSAM3全体の品質検証ではありません。

実機では下記 `deploy` と `smoke` 両方の `--fixtures` に `build/sam3-vision-real-images/fixtures` を指定します。既存のCPU参照不一致は未解決の別項目として保持し、このsuiteの追加で合格条件や許容誤差は変更しません。

## PyTorchとONNXの演算差を調べる

モデル全体の不一致だけでは、exportの意味的な違いとFP32での計算順序・丸めの違いを区別できません。[PyTorchの数値精度の説明](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html)も、同じ数学的計算で結果が一致しない場合を説明しています。次のツールで、変換前の誤差と各層で新たに発生する誤差を分けます。

```sh
cmake --build build/release --target coreai_onnx_probe --parallel 4
uv run --project reference/sam3 python tools/sam3/diagnose_sam3.py \
  --checkpoint path/to/sam3 \
  --export build/sam3-vision-export \
  --prepared build/sam3-vision-validation-softmax \
  --fixtures build/sam3-vision-real-images/fixtures \
  --build build/release --output build/sam3-operator-diagnosis --run-index 1
uv run --project reference/sam3 python tools/sam3/probe_sam3_fp64.py \
  --checkpoint path/to/sam3 \
  --prepared build/sam3-vision-validation-softmax \
  --diagnosis build/sam3-operator-diagnosis \
  --build build/release --output build/sam3-fp64-stage-probe --layers 0,7,31
```

`--build` は実際に使うMacビルドへ置き換えます。`diagnose_sam3.py` は指定入力でPyTorch FP32の通常SDPAと分割Attentionを実行し、既存のFP64由来fixtureと比較します。その後、stemと32層それぞれの同じPyTorch FP32入力を元ONNXとGemm変換後ONNXへ渡し、層単独の差を測定します。FPN neckはこの33段の比較に含みません。`--profiles-only` は層ごとのONNX実行を省きます。`--run-index` は既定1、`--threads` は既定4で、出力先は新規ディレクトリが必要です。参照環境、元ONNX、preparedモデル、C++の `coreai_onnx_probe` が必要で、Core AI推論は行いません。層入出力の保存には数GiB必要です。

`probe_sam3_fp64.py` は保存済みの同じ層入力をFP64へ昇格し、指定した層でPyTorchとONNXの数学的な意味を比較します。これは診断用のグラフです。[ONNX LayerNormalization](https://onnx.ai/onnx/operators/onnx__LayerNormalization.html)を明示的なFP64の平均・分散・affine計算へ展開し、DOUBLEのErfをC++の `std::erf` による診断専用custom opで補います。まず元のFP32定数をFP64へ昇格した場合、次にGELUの√2だけをFP64で計算し直した場合を比較し、定数丸めの影響を分けます。元の層入力はFP32であり、その値を昇格させた両経路へ渡す検査です。モデル全体のFP64入力経路やCore AIのFP64対応の検証ではありません。

`report.json` の各比較には最大絶対差、RMS、許容誤差比、不合格要素数を記録します。局所的な一致だけで32層の累積誤差を解決したとは扱いません。実験用の `tools/common/onnx_numerics.py` にはGELUの除算を逆数乗算へ置き換える関数もありますが、受入れ済みモデルには自動適用しません。モデル全体の比較の基準値・合格条件は元のsuiteのままです。

## iOS 実機

[iOS の依存・署名設定](ios.md)を準備して実行します。FP32 の実行用 fixtures は約5 GiBあります。全体 ONNX の external weights は約1.85 GiBで、同じ directory に配置する必要があります。初回コンパイルと CPU 比較には時間がかかるため、timeout を長めに指定します。

```sh
uv run python scripts/ios_device.py deploy --device DEVICE_ID --fixtures build/sam3-vision-validation-softmax/fixtures --timeout 1800
uv run python scripts/ios_device.py smoke --device DEVICE_ID --fixtures build/sam3-vision-validation-softmax/fixtures --timeout 3600
```

回収時に validation ID、重み checksum、全 case、34段 / 34 partition の実行回数を検査します。ViT や基本演算の古いレポートで SAM3 を合格にしません。アプリを別 suite に切り替えると、bundle 内の fixtures は置き換えられます。

iOS の SAM3 検証では低メモリ設定を自動使用します。ORT CPU の arena / memory pattern を無効にし、EP は `model_cache=per_run` で各 partition の Core AI モデルを実行時にロードして終了時に解放します。数値基準と同じ実機 ONNX CPU 比較は維持します。ロードを含むため、以前のモデル保持設定との Run 時間の単純比較はできません。Mac で同じ設定を調べる場合は `validate_model.py --low-memory` を指定します。

アプリは推論開始前にレポートを作り、各段階・完了した case・`physical_footprint_bytes`・iOS の `available_memory_bytes` を追記して保存します。`signal 9` 等で終了しても、`Documents/Validation/<run_id>/report.json` の途中結果を回収できます。途中レポートは `completed=false` で不合格です。CLI は起動・実行の失敗を元のログとともに示し、回収失敗で上書きしません。アプリ更新後は `deploy` から実行してください。

## 結果と制約

iOS27.2.1 / ORT1.25.1の登録済みSoftmax版では、各policy・各経路での直接実行／EP対PyTorch参照の27比較（3入力×9出力）と、各policyのEP34 partition×3回を確認しました。iOS CPU対参照にhidden2要素、defaultのEP対CPUにhidden1要素の不一致が残り、**全体CLIはFAILEDのまま**です。Core AI EP自身の参照一致と、全検査合格を分けて扱います。この固定モデル・合成3入力での結果です。

- `build/sam3-vision-export/export-report.json`: 全34段、重み識別、PyTorch SDPA と query 分割版の数値比較。`full_encoder: true` と `source_numerical: passed` を確認します。
- `build/sam3-vision-validation-ref64/prepare-report.json`: native 保存、importer、ODIX、ONNX 全体の被覆。`runtime_inference: not_run` は実推論合格ではありません。
- `full-capture/catalog-plan.json`: 3478ノード / 34領域の被覆と循環検査。計画専用モードでは実行しません。
- `fixtures/models/sam3_vision.onnx` と `sam3-vision-weights.bin`: 全 encoder の ONNX。片方だけでは動きません。
- `fixtures/assets` と `fixtures/catalogs`: native アセットと named-region catalog。
- `fixtures/data`: little-endian FP32 の参照入出力。JSON は相対パス・shape・checksum を持ちます。
- Mac の結果 directory と `build/ios-device/<run>`: 実際の数値合格を確認するレポート。

保存・コンパイル・アプリのビルド・CPU参照一致・Core AI実推論・実機数値合格は別のゲートです。GPU / ANE 使用、速度向上、メモリ使用量の端末間比較、FP16、動的入力、SAM3全体のセグメンテーションは今回の合格条件に含みません。直接経路の時間には段のロードも入り、ORT Run 時間との単純比較はできません。
