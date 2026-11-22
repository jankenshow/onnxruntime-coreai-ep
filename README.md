# ONNX Runtime Core AI EP

[English](README.en.md)

Apple Core AI を利用する ONNX Runtime Plugin Execution Provider です。C++ でグラフ変換・アセット保存を行い、Swift bridge から Core AI を実行します。製品ライブラリは Python / PyTorch を呼び出しません。

ONNX Runtime の SDK / XCFramework は同梱しません。各自で準備し、[ビルド手順](docs/ja/developer/build.md)に従って指定してください。

- 対応演算: `Add`、rank 2 の `MatMul`、`Relu`。opset 17 / FP32 / 静的 shape に限定。
- macOS: ORT 1.27.0 / C API 27 で自動変換・キャッシュ・EPContext を検証済み。
- iOS: iOS 27.2.1 / ORT 1.25.1 / C API 25 の実機で事前アセット推論を検証済み。

## ドキュメント

| 内容 | 日本語 | English |
| --- | --- | --- |
| 全体の目次・読み方 | [日本語版](docs/ja/README.md) | [English](docs/en/README.md) |
| 利用手順 | [はじめに](docs/ja/user/quickstart.md) | [Getting started](docs/en/user/quickstart.md) |
| 開発・ビルド | [開発環境](docs/ja/developer/build.md) | [Build](docs/en/developer/build.md) |
| iOS の署名・実機操作 | [CLI 手順](docs/ja/reference/ios-cli.md) | [Device CLI](docs/en/reference/ios-cli.md) |
| 設定・各種ツール | [設定](docs/ja/reference/options.md) / [ツール](docs/ja/reference/tools.md) | [Options](docs/en/reference/options.md) / [Tools](docs/en/reference/tools.md) |

対応条件と未対応範囲は [オペレータ一覧](docs/ja/reference/operators.md)を参照してください。実モデルの性能、GPU / ANE の使用率、汎用配布パッケージは未評価です。
