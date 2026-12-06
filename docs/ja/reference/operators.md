# 対応オペレータと制約

[日本語](operators.md) | [English](../../en/reference/operators.md)

[目次](../README.md)

検証済みという記述は、記載した環境・shape・属性・比較基準の範囲に限定します。[検証設計の改訂](../developer/validation-design.md)に従い、FP64診断だけの合格をONNX適合の証拠とはしません。既存結果は保持し、未移行の検査をv2合格として読み替えません。

## 変換・実推論を確認した演算

| ONNX 演算 | 対応範囲 | 検証内容 |
| --- | --- | --- |
| `Add` | multidirectional broadcast、スカラーを含む | 同形状、rank 差、次元1の展開、スカラー加算 |
| `MatMul` | rank 2、内側次元が一致（ViT の rank 3 / 4 は下記） | runtime 入力、固定重み、定数のみの関数 |
| `Relu` | 対応範囲内のテンソルとスカラー | 単独、MLP 内、他演算との融合 |

これらは Mac の native 生成・実推論まで確認済みです。iOS 実機では基本3演算・MLP・CPU 混在を検証しました。Mac 側のスカラーや broadcast 等の全 fixture を iOS で実行したわけではありません。

共通条件は **モデル opset 17、標準 domain、FP32、静的な正の shape、rank 16 以下、上書き不可の initializer** です。scalar は rank 0 として許容します。native 保存では各 dimension を正の int32 に制限します。対応する演算 schema は Add 14 / MatMul 13 / Relu 14 ですが、モデル opset を14や13に変えて使う意味ではありません。

## ViT 向けの拡張と検証状況

追加した22個の小規模ケースは C++ graph reader・native 保存・Apple importer・ODIX コンパイルまで確認済みです。2026-11-22 に、学習済み ViT 全616ノードについて Mac / iOS 実機の CPU only / default、直接呼出し / ORT EP の全8 case・24回の Core AI 実行で数値合格を確認しました。各 EP は1 partition・3回実行です。

ViT 内で実推論を確認した演算は `Add`, `MatMul`, `Conv`, `Reshape`, `Transpose`, `Concat`, `ReduceMean`, `Sub`, `Pow`, `Sqrt`, `Div`, `Mul`, `Softmax`, `Erf`, `Gather`, `Gemm` です。`Expand`, `Flatten`, `Identity`, `LayerNormalization`, `Tanh` の追加小規模ケースはコンパイル確認までで、数値合格は未確認です。ViT の正規化は `LayerNormalization` node ではなく基本演算への分解を通しています。全 shape / 属性組合せの保証ではありません。[検証手順と範囲](../user/vit.md)を参照してください。

| 演算（schema） | 実装範囲 |
| --- | --- |
| `MatMul` (13) 拡張 | rank 2 以上、batch 次元の broadcast。rank 1 は未対応 |
| `Sub`, `Mul`, `Div` (14), `Pow` (15) | FP32 broadcast |
| `Erf`, `Sqrt`, `Tanh` (13), `Identity` (16) | FP32、Identity は入力をそのまま接続 |
| `Transpose` (13) | 静的な permutation、省略時の逆順 |
| `Reshape` (14) | 固定 INT64 shape、0 による次元コピー・1つの -1、allowzero=0 |
| `Expand` (13), `Flatten` (13) | 固定 INT64 target / 静的 axis |
| `Softmax` (13) | 静的 axis。max を引く安定化を含む |
| `ReduceMean` (13) | 静的 axes、keepdims 0 / 1 |
| `LayerNormalization` (17) | FP32、axis / epsilon、Scale と Bias 必須、出力1つ、stash_type=1 |
| `Concat` (13) | FP32、固定 axis |
| `Gather` (13) | immutable INT64 のスカラー index のみ。負の index も可 |
| `Conv` (11) | NCHW 2D、group=1、padding なし、正の stride / dilation、bias 任意 |
| `Gemm` (13) | rank 2、transA / transB、alpha / beta、bias の broadcast |

INT64 は shape / axes / index / padding 等の immutable metadata に限ります。実行時の整数テンソルの対応ではありません。許可した属性だけを読み取り、形状と schema を検査します。ORT が補完する省略時属性は catalog の fingerprint で正規化します。ViT 元モデルの Shape / Slice / Unsqueeze / Equal / Where 等の shape 計算はホスト準備ツールで定数化するため、これらの一般的な実行時変換を実装した意味ではありません。

## SAM3 vision 向けの追加（Core AI 実推論は確認待ち）

全32層・FPNの native 保存 / Apple importer / ODIX と、追加12個の小規模ケースのコンパイルを確認しています。PyTorch SDPA・query分割版・ONNX CPU・Core AI の数値ゲートは別判定です。最新の状態は実行レポートで確認してください。[SAM3 vision の手順](../user/sam3-vision.md)を参照してください。

| 演算（schema） | 実装範囲 |
| --- | --- |
| `Split` (13) | 静的 axis、固定INT64分割サイズまたは等分、複数出力 |
| `Squeeze`, `Unsqueeze` (13) | 固定INT64 axes、Squeeze の axes 省略 |
| `Slice` (13) | 固定INT64 starts / ends / axes / steps、正のstep、負indexとendのclamp、空出力は対象外 |
| `Neg` (13), `Cast` (13) | FP32 Neg、Cast は FLOAT→FLOAT のみ |
| `Pad` (13) | 固定の非負INT64 pads、constant mode、scalar FP32 padding value |
| `Conv` (11) 拡張 | group=1 の2D、固定の非負paddingも対応 |
| `ConvTranspose` (11) | 2D、group=1、padding / output_padding は0、bias任意 |
| `MaxPool` (12) | 2D、paddingなし、floor mode、indices出力なし |

`If` は native 実行対応ではありません。ホストの固定入力準備で条件が定数になった場合だけ、選択した分岐を展開して captured runtime values を保持します。実行時の条件分岐は CPU に残します。

## 未対応演算と検証済みの CPU 経路

| 対象 | 現在の扱い |
| --- | --- |
| `Sin` | Core AI 変換なし。単独・CPU 混在のフォールバックを Mac / iOS で検証 |
| `If` | CPU に残す。暗黙入力の依存と両分岐を Mac で検証。subgraph の取得はしない |
| その他の ONNX 演算 | 未実装。個別の Core AI 変換可否は未検証 |

FP16、実行時の整数・量子化、動的 shape、空の dimension、ベクトル MatMul、custom domain、未許可属性、overridable initializer は対象外です。NaN / Inf / signed zero の厳密な数値挙動は未保証です。

## 検証済み環境と評価の限界

| 環境 | 確認済みの範囲 |
| --- | --- |
| macOS 27 / Apple silicon、ORT 1.27.0 / API 27 | native 保存・自動変換・cache・部分分割・EPContext の数値推論、ViT 全体の直接 / precompiled EP 推論 |
| iOS 27.2.1 / arm64、ORT 1.25.1 / API 25 | 基本 suite は直接30回＋EP経由60回。ViT は CPU only / default 各2 case、直接6回＋EP経由6回の Core AI 実行 |

受入れ条件に有限 FP32 の数値一致と Core AI カウンタを使っています。全 shape / rank / 端末 / OS を網羅した保証ではなく、実モデルの高速化や GPU / ANE 使用率は別評価です。iOS API 25 では EPContext と端末上の native 変換を無効にしています。

判定の実装: [operators.cc](../../../src/graph/operators.cc)、[graph.cc](../../../src/graph/graph.cc)、[graph_reader.cc](../../../src/plugin/graph_reader.cc)、[native_serializer.cc](../../../src/compiler/native_serializer.cc)。
