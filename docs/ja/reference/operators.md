# 対応オペレータと制約

[日本語](operators.md) | [English](../../en/reference/operators.md)

[目次](../README.md)

## 変換・実推論を確認した演算

| ONNX 演算 | 対応範囲 | 検証内容 |
| --- | --- | --- |
| `Add` | multidirectional broadcast、スカラーを含む | 同形状、rank 差、次元1の展開、スカラー加算 |
| `MatMul` | 両入力が rank 2、内側次元が一致 | runtime 入力、固定重み、定数のみの関数 |
| `Relu` | 対応範囲内のテンソルとスカラー | 単独、MLP 内、他演算との融合 |

これらは Mac の native 生成・実推論まで確認済みです。iOS 実機では基本3演算・MLP・CPU 混在を検証しました。Mac 側のスカラーや broadcast 等の全 fixture を iOS で実行したわけではありません。

共通条件は **モデル opset 17、標準 domain、FP32、静的な正の shape、rank 16 以下、上書き不可の initializer** です。scalar は rank 0 として許容します。native 保存では各 dimension を正の int32 に制限します。対応する演算 schema は Add 14 / MatMul 13 / Relu 14 ですが、モデル opset を14や13に変えて使う意味ではありません。

## 未対応演算と検証済みの CPU 経路

| 対象 | 現在の扱い |
| --- | --- |
| `Sin` | Core AI 変換なし。単独・CPU 混在のフォールバックを Mac / iOS で検証 |
| `If` | CPU に残す。暗黙入力の依存と両分岐を Mac で検証。subgraph の取得はしない |
| `Identity` | 専用 lowering なし。ORT による除去を含む Mac の分割テストあり |
| その他の ONNX 演算 | 未実装。個別の Core AI 変換可否は未検証 |

FP16、整数・量子化、動的 shape、空の dimension、ベクトル / バッチ MatMul、custom domain、追加属性、overridable initializer は対象外です。NaN / Inf / signed zero の厳密な数値挙動は未保証です。

## 検証済み環境と評価の限界

| 環境 | 確認済みの範囲 |
| --- | --- |
| macOS 27 / Apple silicon、ORT 1.27.0 / API 27 | native 保存・自動変換・cache・部分分割・EPContext の数値推論 |
| iOS 27.2.1 / arm64、ORT 1.25.1 / API 25 | CPU only / default 各9 case、直接30回＋EP経由60回の Core AI 実行 |

受入れ条件に有限 FP32 の数値一致と Core AI カウンタを使っています。全 shape / rank / 端末 / OS を網羅した保証ではなく、実モデルの高速化や GPU / ANE 使用率は別評価です。iOS API 25 では EPContext と端末上の native 変換を無効にしています。

判定の実装: [graph.cc](../../../src/graph/graph.cc)、[graph_reader.cc](../../../src/plugin/graph_reader.cc)、[native_serializer.cc](../../../src/compiler/native_serializer.cc)。
