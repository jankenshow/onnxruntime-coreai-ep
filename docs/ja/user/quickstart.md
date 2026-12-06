# はじめに

[日本語](quickstart.md) | [English](../../en/user/quickstart.md)

[目次](../README.md)

## 実行方式を選ぶ

| 目的 | 環境・依存 | 手順 |
| --- | --- | --- |
| 通常 ONNX を直接実行 | macOS 27 / Apple silicon、ORT 1.27.0 / API 27、native compiler 付き EP | [macOS](macos.md) |
| 事前アセットをロード | compiler なし EP、対応 graph と一致する catalog / アセット | [macOS](macos.md) / [設定](../reference/options.md) |
| 変換済みモデルを復元 | macOS、API 27、EPContext と sidecar または埋込みアセット | [macOS](macos.md) |
| iOS 実機で実行 | iOS 27 以降 / arm64、ORT 1.25.1 / API 25、事前アセット | [iOS](ios.md) |

バイナリがない場合は [開発環境・ビルド](../developer/build.md)から始めます。現状は build tree と検証アプリを提供しており、pip パッケージ、汎用 XCFramework / Swift Package、完成した製品 SDK の配布はありません。

## 最初の検証

Mac の CMake build を作った後、参照 Python を使わない native 自動変換を確認できます。

```sh
uv sync
uv run python tools/validate_local.py --native-compile
```

iOS は Mac でアセットを準備し、ORT XCFramework を取り込んでから [実機 CLI](../reference/ios-cli.md) の `deploy` → `smoke` を実行します。Xcode の GUI は不要ですが、Xcode のツールチェーンと有効な署名環境は必要です。

## 成功の意味

`--prepare-only`、Session 作成、ビルド、インストールの成功だけでは Core AI 推論成功にはなりません。数値比較と Core AI partition / Run 数を確認します。`cpu_only` も Core AI runtime を実行する設定です。`default` の成功だけでは GPU / ANE の使用を証明できません。

未対応演算は ORT の CPU EP が担当します。ViT 向け拡張は [専用の検証手順](vit.md)を参照してください。[対応条件](../reference/operators.md)を確認してから実モデルを試してください。
