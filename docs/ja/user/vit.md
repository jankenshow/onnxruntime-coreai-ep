# 学習済み ViT-Tiny の検証

[日本語](vit.md) | [English](../../en/user/vit.md) · [目次](../README.md)

SAM3（3.1 は対象外）への足掛かりとして、12層・hidden size 192 の ViT-Tiny を使います。対象は [onnx-community/vit-tiny-patch16-224-ONNX](https://huggingface.co/onnx-community/vit-tiny-patch16-224-ONNX) の FP32 `onnx/model.onnx`（元モデル: [WinKawaks/vit-tiny-patch16-224](https://huggingface.co/WinKawaks/vit-tiny-patch16-224)）です。重みは配布元の利用条件を確認して取得してください。リポジトリには含めません。

固定する SHA-256 は `32f1cf3b4868cc44757814cbf6237ae5a3658a45980bf0fe93914dca77b815e3` です。取得スクリプトは revision `ebffd7b` と checksum を確認します。別の ViT や SAM3 の重みをこのプロファイルで扱えるという意味ではありません。

## 数値検証済みの範囲

2026-11-22 に、入力 `[1,3,224,224]`・FP32・全616ノードのモデルについて、Mac（ORT 1.27.0 / API 27）と iOS 27.2.1 実機（ORT 1.25.1 / API 25）で合格を確認しました。各環境で `cpu_only` と `default`、直接Core AIとORT EPの全8 case・合計24回の Core AI 実行が成功しています。各 EP case は1 partition・3回実行、最大絶対誤差は約 `1.4e-5` 以下でした。iOS アプリの署名・インストール・レポート回収も確認済みです。

これは3つの合成入力による固定プロファイルの数値検証です。GPU / ANE の使用や速度向上、SAM3 全体の互換性を確認した意味ではありません。追加22個の小規模ケースをすべて数値検証した結果でもありません。

## Mac で準備する

[macOS ビルド](../developer/build.md)を済ませ、root の `uv sync` を実行します。Apple importer / ODIX の追加検査には [reference 環境](../developer/testing.md)も準備します。

```sh
cmake --build build/release --parallel 4
uv run python tools/fixtures/prepare_operator_validation.py --reference-python reference/python/.venv/bin/python
uv run python tools/fixtures/prepare_vit_validation.py --download --reference-python reference/python/.venv/bin/python
```

`build/models/vit-tiny-original.onnx` が既にあれば再取得しません。`--model path/to/model.onnx` で同じ checksum のファイルも指定できます。出力ディレクトリが存在する場合は `--output build/vit-validation-next` のように新しい場所を指定します。`--reference-python` は任意ですが、省略すると importer / ODIX 検査を実行しません。

準備では入力を `[1,3,224,224]` に固定し、opset 14→17 と shape 計算の定数化を行います。3つの異なる合成入力で元の ONNX と固定版の出力を比較します。C++ の ORT graph reader が全616ノードを取得できたことを確認し、C++ serializer を Python の実行ファイルが見つからない環境で起動して `.aimodel` と catalog を生成します。画像パッチ化・12層の Attention / MLP・1000クラスの分類ヘッドを含みます。

このモデルの入力固定・定数化は開発用 Python ツールです。製品 EP の ONNX → Core AI lowering・重み保存・実行は native コードです。動的入力の ONNX を製品 EP がそのまま変換する機能は含みません。

## Mac で実推論する

```sh
uv run python tools/validate_model.py --fixtures build/operator-validation/fixtures --output build/operator-mac-results
uv run python tools/validate_model.py --fixtures build/vit-validation/fixtures --output build/vit-mac-results
```

`cpu_only` と `default` を実行します。準備時の `--run` でも同じ検証を行えます。Core AI 直接呼出しと ORT EP を両方実行し、ONNX reference および ORT CPU 出力と比較します。ViT は `atol=1e-3, rtol=1e-3`、小規模ケースは `atol=1e-5, rtol=1e-4` です。NaN / Inf は合格にしません。ViT で1 partition、各 policy で3回の Core AI EP 実行を要求します。CPU fallback のみでの成功は不合格です。

## iOS 実機で実行する

[iOS の外部依存と署名設定](ios.md)、[CLI](../reference/ios-cli.md)を準備してから、同じ fixtures を指定します。端末 ID・Team ID は引数、環境変数、管理対象外の設定ファイルで渡します。

```sh
uv run python scripts/ios_device.py deploy --device DEVICE_ID --fixtures build/vit-validation/fixtures
uv run python scripts/ios_device.py smoke --device DEVICE_ID --fixtures build/vit-validation/fixtures --timeout 600
```

`deploy` は指定 fixtures を同梱して署名・インストールします。`smoke` は CPU only / default を起動しレポートを回収します。`--fixtures` は両方に渡してください。回収時には validation ID・重み checksum・全 case・実行回数を照合し、古い基本演算テストの成功を ViT の成功として扱いません。

22個の小規模ケースを実機で調べる場合は、上の2コマンドの fixtures を `build/operator-validation/fixtures` に置き換えます。基本6モデルの従来テストに戻す場合は `deploy` と `smoke` の両方から `--fixtures` を省略します。

## 結果と範囲

- `prepare-report.json`: ONNX 固定版の比較、native 保存、検査の結果。`runtime_inference: not_run` は実推論合格ではありません。
- `fixtures/suite.json`: 入出力・期待値・許容誤差・必要 partition 数・モデル識別情報。
- Mac の出力先: policy ごとのレポートと `summary.json`。
- `build/ios-device/<run>/`: 実機のコマンドログ・回収レポート。`completed` と各 case、partition / Run 数を確認します。

各 case は数値誤差と Run 時間を記録します。3回の合成画像による検証であり、ImageNet 精度・実画像の前処理・ウォームアップを揃えた性能比較・GPU / ANE 使用率を評価するものではありません。準備・import・コンパイル成功、アプリのビルド成功、実機数値合格は別の判定です。SAM3 全重み、FP16、可変解像度、mask decoder / text encoder は今後の対象です。
