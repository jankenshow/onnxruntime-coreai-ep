# ツール構成 / Tool layout

| 検証コマンド / Command | 用途 | Purpose |
| --- | --- | --- |
| [validate_local.py](validate_local.py) | ビルド、CTest、選択したMac統合テストを実行する | Build the project, run CTest and run the selected Mac integration suite |
| [validate_model.py](validate_model.py) | 準備済みのfixtureを読み、指定したpolicyでモデルを検証する | Validate a prepared model fixture with the requested policies |

| ディレクトリ / Directory | 内容 | Purpose |
| --- | --- | --- |
| [cpp/](cpp/) | CMakeでビルドするコンパイラ、モデル検証、診断CLIのソース | C++ sources for the compiler, model validation and diagnostic CLIs |
| [fixtures/](fixtures/) | iOS、演算子、ViTの検証用にONNXモデル・入力・Core AIアセットを準備するスクリプト | Prepare ONNX models, inputs and Core AI assets for iOS, operator and ViT suites |
| [sam3/](sam3/) | SAM3 vision encoderのエクスポート、画像入力の準備、段ごとの数値診断 | Export the SAM3 vision encoder, prepare image inputs and diagnose numerical differences by stage |
| [validation/](validation/) | v2検証の実行・結果判定、保存済みレポートの再判定、環境情報の記録 | Run and judge v2 validation, recheck saved reports and record the environment |
| [common/](common/) | 複数のツールが使うONNXグラフ変換とORT実行環境の設定 | ONNX graph transformations and ORT environment setup shared by the tools |
| [schemas/](schemas/) | v2のfixtureと検証レポートのJSON Schema | JSON Schemas for v2 fixtures and validation reports |

[コマンドと引数](../docs/ja/reference/tools.md) · [Commands and arguments](../docs/en/reference/tools.md) · [テスト構成 / Test layout](../tests/README.md)
