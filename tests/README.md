# テスト構成 / Test layout

| ディレクトリ / Directory | 内容 | Purpose |
| --- | --- | --- |
| [cpp/](cpp/) | CMakeでビルドし、CTestで実行するC++テスト | C++ tests built by CMake and run by CTest |
| [python/](python/) | `unittest` が収集するホスト側のテスト | Host tests collected by Python's `unittest` |
| [integration/](integration/) | `tools/validate_local.py` から起動するMac統合テスト | Mac integration suites launched by `tools/validate_local.py` |
| [fixtures/](fixtures/) | テストと準備ツールで共有するONNXモデル・入力の生成コード | ONNX model and input generators shared with the preparation tools |
| [data/](data/) | C++とPythonで共用する固定の比較ベクトル | Fixed comparison vectors shared by C++ and Python |

[テストの実行手順](../docs/ja/developer/testing.md) · [Running the tests](../docs/en/developer/testing.md)
