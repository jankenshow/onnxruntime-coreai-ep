# 対応するONNX演算子とFP32出力の実測誤差

[English](../../en/reference/operators.md) · [日本語の目次](../README.md)

2026-12-06時点で、Core AI EPは標準ONNX演算子31種類に対応しています。Macで37個の単一ノードモデルを実行し、全31種類でORT CPUとの出力差を測定しました。すべてのモデルがCore AIの1パーティションに割り当てられ、`cpu_only`、`default` のどちらでも許容値を超えた要素は0件でした。

## 表の読み方

- **基準出力**は、同じMacのONNX Runtime（ORT）で同じONNXモデルをCPU Execution Providerだけで実行したFP32出力です。**比較出力**は、同じFP32入力・重みを使い、同じORTからCore AI EPを介して実行したFP32出力です。`cpu_only` と `default` は後者のCore AI計算ポリシーです。PyTorchの出力はこの比較に使いません。
- 各セルは、該当する全入力・全出力テンソル・全要素での `max(abs(EP − ORT CPU))` です。数値は最大6桁の有効数字に丸めています。`0` は測った全要素の絶対差がゼロだったことを表します。符号付きゼロを含むビット一致の判定や、別の入力での誤差上限を表すものではありません。
- 単体の合格条件は各要素が有限で、`abs(EP − CPU) <= 1e-5 + 1e-4 × abs(CPU)` を満たすことです。たとえば同じ絶対差でも、基準値がゼロに近い要素ほど厳しい判定になります。[検証設計](../developer/validation-design.md)

## 対応条件と単一ノードでの測定値

共通条件は標準domain、**モデルopset 17**、FP32、rank 0〜16の静的shapeです。スカラーを許容し、各次元の大きさは正のint32に収まる必要があります。表のschemaはopset 17から選ばれる個々の演算の版です。INT64入力はshape・axes・indexなどの固定メタデータに限ります。FP16、実行時の整数入力、量子化、動的・空の次元、上書き可能なinitializerは対象外です。[演算子・属性の判定](../../../src/graph/operators.cc) · [グラフの制約](../../../src/graph/graph.cc) · [native保存](../../../src/compiler/native_serializer.cc)

測定環境はApple silicon、macOS 27.2.1（26B131）、ORT 1.32.0 / C API 27です。基本3モデルは各5入力、Transformer用22モデルとSAM3用12モデルは各3入力で実行しました。各policyでCore AI EPの実行は計117回です。`Split` は両出力を比較しています。

ORTのグラフ最適化は無効、intra/inter-opは各1スレッドです。基本3モデルには規則的に変化する符号付き入力を使いました。他の34モデルにはシードを固定した一様乱数 `x ∈ [0.1, 1.5)` を使い、`Softmax` は `(x − 0.5) × 1000`、`Erf` と `Tanh` は `(x − 0.5) × 4` に変換しました。

| ONNX演算子 | schema | 対応範囲 | 測定した条件の例 | 最大絶対差 `cpu_only` | 最大絶対差 `default` |
|---|---:|---|---|---:|---:|
| `Add` | 14 | FP32加算、双方向broadcast（スカラー可） | `[2,3] + [2,3]` | 0 | 0 |
| `Cast` | 13 | FP32入力、変換先はFLOATのみ | `[2,3]` FP32 → FP32 | 0 | 0 |
| `Concat` | 13 | 1〜1,024入力、指定axis以外の次元が一致 | `[2,3], [2,4]`, `axis=-1` | 0 | 0 |
| `Conv` | 11 | NCHW 2D、group=1、固定の非負pads、正のstride・dilation、bias任意、auto_pad=NOTSET | `2×2, stride=2, pad=0` / `3×3, pad=1` | 0 | 1.90735e-06 |
| `ConvTranspose` | 11 | NCHW 2D、group=1、pads・output_paddingは0、auto_pad=NOTSET、bias任意 | `2×2, stride=2` | 0 | 2.38419e-07 |
| `Div` | 14 | FP32除算、双方向broadcast | `[2,1,3], [4,3]` | 0 | 0 |
| `Erf` | 13 | FP32の要素ごとの誤差関数 | `[2,3]` | 2.83122e-07 | 1.19209e-07 |
| `Expand` | 13 | 固定INT64ベクトルと入力shapeをbroadcast | `[1,3] → [2,4,3]` | 0 | 0 |
| `Flatten` | 13 | 静的axis、負のaxis可、2次元出力 | `[2,3,4], axis=-1` | 0 | 0 |
| `Gather` | 13 | 固定INT64スカラーindex、範囲内の負のindex可 | `axis=-1, index=-1` | 0 | 0 |
| `Gemm` | 13 | rank 2、transA/B、有限のalpha/beta、任意のbroadcast可能なC | `transA=transB=1, alpha=0.5, beta=2` | 2.38419e-07 | 2.38419e-07 |
| `Identity` | 16 | FP32入力をそのまま出力 | `[2,3]` | 0 | 0 |
| `LayerNormalization` | 17 | axis以降を正規化。末尾shapeと一致するscale・biasが必須、非負有限epsilon、出力1つ、stash_type=1 | `[2,3,4], axis=1, epsilon=1e-5` | 4.76837e-07 | 2.98023e-07 |
| `MatMul` | 13 | 両入力rank 2以上、内積次元が一致、batch次元はbroadcast可 | `[2,3] × [3,2]` / `[2,1,3,4] × [5,4,6]` | 0 | 4.76837e-07 |
| `MaxPool` | 12 | NCHW 2D、padding 0、floor、storage_order=0、値出力のみ | `2×2, stride=2` | 0 | 0 |
| `Mul` | 14 | FP32乗算、双方向broadcast | `[2,1,3], [4,3]` | 0 | 0 |
| `Neg` | 13 | FP32の符号反転 | `[2,3]` | 0 | 0 |
| `Pad` | 13 | constant mode、固定の非負INT64 pads、任意のFP32スカラー値 | `Hの前後に各1、Wの前後に各2`（値 0 / 2.5） | 0 | 0 |
| `Pow` | 15 | FP32の底・指数、双方向broadcast | `[2,1,3], [4,3]` | 1.19209e-07 | 1.19209e-07 |
| `ReduceMean` | 13 | 静的axes、keepdims=0または1 | `axes=[0,-1], keepdims=0` / `axes=[-1], keepdims=1` | 1.19209e-07 | 1.19209e-07 |
| `Relu` | 14 | FP32の要素ごとのReLU、スカラー可 | `[2,3]` | 0 | 0 |
| `Reshape` | 14 | 固定INT64ベクトル、allowzero=0。0は次元コピー、-1は最大1つ | `[2,3,4] → [2,6,2]` (`[0,-1,2]`) | 0 | 0 |
| `Slice` | 13 | 固定INT64 starts・ends、任意の固定axes・steps、正のstep、空出力は対象外 | `axis=-1, start=-5, step=2` | 0 | 0 |
| `Softmax` | 13 | 静的axis（既定-1）、primitiveまたはregistered | `[2,3,4], axis=1, primitive` | 5.96046e-08 | 5.96046e-08 |
| `Split` | 13 | 静的axis、固定INT64分割サイズまたは等分、複数出力 | `axis=-1, sizes=[2,1]` / `axis=0` で2等分 | 0 | 0 |
| `Sqrt` | 13 | FP32の要素ごとの平方根 | `[2,3]` | 0 | 0 |
| `Squeeze` | 13 | サイズ1の次元を除去。固定INT64 axes、省略時は該当する全次元 | `[1,2,1,3], axes=[0,-2]` | 0 | 0 |
| `Sub` | 14 | FP32減算、双方向broadcast | `[2,1,3], [4,3]` | 0 | 0 |
| `Tanh` | 13 | FP32の要素ごとの双曲線正接 | `[2,3]` | 1.19209e-07 | 1.19209e-07 |
| `Transpose` | 13 | 固定perm、省略時は次元を逆順にする | `perm=[2,0,1]` / 省略（逆順） | 0 | 0 |
| `Unsqueeze` | 13 | 重複のない固定INT64 axesにサイズ1の次元を挿入 | `[2,3], axes=[0,-1]` | 0 | 0 |

## 入力スケールとSoftmax実装を変えた場合

同じ乱数で作ったFP32入力（元の分布は一様分布 `[-1, 1)`）と、全入力を1,000倍した場合の最大絶対差です。`MatMul` は両行列、`Gemm` は両行列とバイアスを拡大しました。`MatMul` は `[2,1,3,4] × [5,4,6]`、`Gemm` は `[3,2] × [4,3]`、バイアス `[4]`、両入力を転置、`alpha=0.5, beta=2` です。`Softmax` は `[2,3,4]` の `axis=1` です。`primitive` は最大値を引いてから基本演算で計算し、`registered` はSDK登録済みSoftmaxを使う形式でアセットを生成します。

| 演算・実装 | `cpu_only` 元入力 | `cpu_only` ×1,000 | `default` 元入力 | `default` ×1,000 |
|---|---:|---:|---:|---:|
| `MatMul` | 0 | 0 | 2.38419e-07 | 0.25 |
| `Gemm` | 1.49012e-08 | 0.03125 | 5.96046e-08 | 0.03125 |
| `Softmax` (primitive) | 2.98023e-08 | 9.09495e-13 | 5.96046e-08 | 1.81899e-12 |
| `Softmax` (registered) | 8.9407e-08 | 0 | 5.96046e-08 | 1.81899e-12 |

`MatMul` の `default` は入力を拡大すると最大絶対差が0.25まで増えました。全要素は上記の相対項を含む許容値内でした。別の検査として、4アセット × 2入力 × 2ポリシーの全条件で、同一アセットをCore AIから直接呼んだ出力とEP経由の出力は2反復ともビット一致しました。

## SAM3の実際の重み・中間入力で測ったFCとGELU

実画像 `astronaut` をSAM3 vision encoderの準備済みONNXに入力し、ORT CPUで各演算の**直前**のFP32テンソルを採取しました。これをORT CPUとCore AI EPの両方にそのまま渡し、同じ重みで演算の**直後**の出力を比較しました。切り出した演算のORT CPU出力は、元のONNXの同じ位置の出力とビット一致しています。

`fc1` と `fc2` はバイアス付きの単一の `Gemm` です。`fc1` は `[5184,1024] → [5184,4736]`、`fc2` はその逆です。GELUは `[1,72,72,4736]` に対する `Div → Erf → Add → Mul → Mul` の部分グラフです。上の31種類にONNXの単一演算子 `Gelu` は含まれません。

| ブロック | Core AIポリシー | fc1 最大絶対差 | GELU 最大絶対差 | fc2 最大絶対差 |
|---|---|---:|---:|---:|
| `block_16` | `cpu_only` | 1.33514e-05 | 4.76837e-07 | 0.000106812 |
| `block_16` | `default` | 2.47955e-05 | 4.76837e-07 | 0.000137329 |
| `block_20` | `cpu_only` | 5.24521e-06 | 4.76837e-07 | 1.10865e-05 |
| `block_20` | `default` | 8.58307e-06 | 4.76837e-07 | 2.38419e-05 |

**FCもGELUも、同じ入力を渡したときのORT CPUとCore AI EPの出力には差がありました。** 12件すべてでビット差があり、上記の単体許容値を超えた要素は0件でした。同じ入力でのCore AI直接実行とEP経由の出力は12件すべてでビット一致しました。前段で生じた差が後段でどう変わるかは、各段に同じ入力を渡すこの測定とは別に評価しています。[SAM3 visionの検証](../user/sam3-vision.md)

## SAM3 AttentionのMatMulで測定した積和順序の影響

同じFP32のAttention確率とValueを元のONNXのORT CPUと、単一MatMulのCore AIアセットに渡して比較しました。表は全出力要素の最大絶対差です。`block_00` と `block_07` の各区間に同一のstem由来テンソルを与え、各MatMulの入力をORT CPUから採取しました。後者はglobal attentionの演算形状を検査するための入力です。

| 内積長／出力要素数 | 元のMatMul cpu_only | 元のMatMul default | 256項分割 cpu_only | 256項分割 default |
| --- | ---: | ---: | ---: | ---: |
| 576／2,359,296 | 5.72e-6 | 5.72e-6 | 0 | 0 |
| 5,184／262,144 | 2.72e-5 | 5.20e-5 | 0 | 0 |

この2例では分割後の出力がORT CPUと全要素でビット一致しました。[モデル全体の再現手順](../user/sam3-vision.md)

## モデル全体・iOSで確認した範囲

Macのモデル全体の判定では、各出力要素に `abs(EP − CPU) <= 1e-3 + 1e-3 × abs(CPU)` を適用します。[数値判定プロファイル](../../../tools/validation/validation_contract.py)

- **MacのViT**は3入力、各1,000 logitsを2反復で比較し、両ポリシーとも合格しました。EP対ORT CPUの最大絶対差は `cpu_only` が `1.31130e-5`、`default` が `1.02520e-5` です。[ViTの検証手順](../user/vit.md)
- **MacのSAM3 vision encoder**は積和分割・Welford正規化の事前生成アセットで両ポリシーに合格しました。実画像3枚×全9出力×2反復で、ORT CPUとの許容値超過は0要素、Core AI直接実行とEPは全バイトが一致しました。以前のアセットでは1反復あたり `cpu_only` が8要素、`default` が35要素で超過しました。[SAM3 visionの結果](../user/sam3-vision.md)
- **iOS 27.2.1 / arm64 / ORT 1.25.1**では基本3演算、MLP、CPU混在、ViTの実機推論を確認しています。本ページの31演算子すべてについて同じ条件で測った実機誤差は未集計です。[iOSの検証手順](../user/ios.md)
- `Sin` はCPUフォールバックをMac・iOSで、実行時の `If` はCPUでの両分岐をMacで確認しています。準備時に定数化される `Shape`、`Equal`、`Where` 等は、実行時にEPが受理する31種類の集計外です。

## Macで単一ノードと入力スケールの表を再測定する

macOS用のEP・native serializer・検証ツールをビルドし、`b` にそのディレクトリを指定します。各 `--output` には新規ディレクトリを指定してください。[ビルド手順](../developer/build.md)

```sh
b=build/mac-validation
uv run python tools/fixtures/prepare_ios_validation.py --build "$b" --output build/reference-basic-fixtures
uv run python tools/validate_model.py --build "$b" --fixtures build/reference-basic-fixtures/fixtures --output build/reference-basic-results
uv run python tools/fixtures/prepare_operator_validation.py --suite transformer --build "$b" --output build/reference-transformer --run
uv run python tools/fixtures/prepare_operator_validation.py --suite sam3 --build "$b" --output build/reference-sam3 --run
uv run python tools/fixtures/prepare_operator_validation.py --suite precision --build "$b" --output build/reference-precision --run
```

最初の表には基本suiteの `add`、`matmul`、`relu` と、Transformer・SAM3の単一ノード全ケースを使います。各policyのJSONで `stage=ort_ep` の `cpu_comparison_checks`（`reference=onnx_cpu`）から `max_abs_error` を集計し、`partitions` と `coreai_runs` で実行を確認できます。スケール比較のv2 JSONでは `checks` の `comparison_id=ep_numeric` にある `max_absolute_error` を使います。[基本fixture](../../../tools/fixtures/prepare_ios_validation.py) · [演算fixtureと入力の生成](../../../tools/fixtures/prepare_operator_validation.py) · [ORT CPUとの比較実装](../../../examples/ios/OrtValidation.cc)
