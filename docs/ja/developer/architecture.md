# 構成と実行経路

[日本語](architecture.md) | [English](../../en/developer/architecture.md)

[目次](../README.md)

## ディレクトリ

| 場所 | 役割 |
| --- | --- |
| `src/plugin` | ORT factory、対応判定、Graph reader、Compile / Compute、EPContext node |
| `src/graph` | GraphIR、shape 検証、fingerprint、DAG の安全な分割 |
| `src/compiler` | C++ native AICode / `.aimodel` serializer |
| `src/artifact` | catalog、native cache、EPContext bundle の検査・保存 |
| `src/runtime` | Swift bridge の同期ラッパーとモデル寿命 |
| `swift/CoreAIRuntimeBridge` | Core AI の async load / run、tensor 変換、C ABI |
| `include/coreai_ep` | GraphIR、runtime、bridge、統計等の宣言 |
| `tools` | C++ CLI と host 検証・準備ツール |
| `scripts` | ORT の取得・コピー・build、署名と実機操作 |
| `examples` | C++ ORT クライアントと iOS 検証アプリ |
| `tests` | 契約・分割・保存・実 ORT / Core AI 統合テスト |
| `reference/python` | 開発時のみ使う参照 writer / importer / checker |
| `docs/ja`, `docs/en` | 公開ドキュメント |
| `build`, `third_packages` | 管理対象外の生成物・依存ソース・バイナリ |
| `etc/plans`, `etc/reports` | 管理対象外のローカル計画・実行記録 |

## 通常の推論

```mermaid
flowchart LR
  O["ONNX"] --> R["ORT graph"]
  R --> G["C++ GraphIR"]
  G --> B["native compiler or catalog"]
  B --> A[".aimodel"]
  A --> S["Swift C ABI"]
  S --> I["Core AI"]
  I --> T["ORT output tensors"]
  R --> C["CPU EP: unsupported nodes"]
```

1. `GetCapability` は ORT が渡す graph から型・shape・定数を読み、対応条件を確認します。native cache はこの時点で更新しません。
2. native mode は、対応 region の融合後も縮約 graph が非循環になる条件で領域を拡張します。明示入力・暗黙入力・実 node ID を使い、ID の連番は仮定しません。
3. `Compile` は融合後の境界で再検証し、native 生成 / cache hit、または catalog 一致を解決します。precompiled は全体一致または単一ノードの取得です。
4. `Compute` が ORT 入力を C ABI へ渡し、Core AI の結果を ORT 出力へコピーします。未対応ノードは ORT の CPU EP に残ります。

意味変換に PyTorch を介しません。製品の変換・推論経路は Python や変換 CLI の subprocess を呼びません。

## GraphIR と serializer

GraphIR は接続、型・shape、定数バイト、入出力境界を持ちます。対応演算の属性・arity・schema と shape を検証してから出力します。snapshot fingerprint は元の境界順を保持し、catalog fingerprint は operand 順を保持しながら境界配列や独立ノード順を正規化します。

診断用 Core AI IR の出力と、runtime が読める `.aimodel` の保存は別経路です。native serializer は限定プロファイル `aicode-20260204-fp32-v1` のファイル構成と bytecode を生成します。MLIR の任意の bytecode を置くだけではアセットになりません。

## Runtime の寿命とメモリ

Swift のモデルは opaque handle を通して保持します。C++ STL や Swift Array を ABI 越しに渡しません。[bridge.h](../../../include/coreai_ep/bridge.h) は FP32、row-major host buffer、正の静的 shape を契約とします。

descriptor / 名前は呼出し時にコピーし、入力データを Swift 側へコピーします。出力 buffer は completion まで呼出し側が保持します。出力は stride を考慮してコピーします。zero-copy は未実装です。

Swift の async 完了を C++ が condition variable で待ちます。モデルの Run を直列化し、EP は concurrent Run 非対応を返します。製品 bridge に cancellation / timeout はなく、検証側が process timeout を設けます。EP device は host tensor の device で、常に ANE と報告する設計ではありません。

## EPContext

API 27 の export は ORT Model Editor API で `com.microsoft::EPContext` を作り、アセット directory を versioned bundle に保存します。relative sidecar または属性埋込みに対応し、checksum・binding・path を検査して一時領域へ展開します。context の所有者は ComputeInfo が共有し、モデル解放後に一時ファイルを削除します。

iOS API 25 ではこの経路を明示的に無効化し、catalog による事前アセット推論だけを使います。詳細は [設定リファレンス](../reference/options.md)を参照してください。

## 外部の API 資料

- [Apple Core AI](https://developer.apple.com/documentation/coreai)
- [ORT Plugin EP の開発](https://onnxruntime.ai/docs/execution-providers/plugin-ep-libraries/development.html)
- [ORT iOS ビルド](https://onnxruntime.ai/docs/build/ios.html)

上流の資料と、本 EP が現在対応・検証している機能は分けて確認してください。
