# 開発環境とビルド

[日本語](build.md) | [English](../../en/developer/build.md)

[目次](../README.md)

コマンドはリポジトリのルートで実行します。build と生成物は Git 管理対象外です。

## 検証した依存構成

| 用途 | 構成 |
| --- | --- |
| Mac | Apple silicon、macOS 27、Xcode 27.2 / macOS SDK 27.2、Swift 6.4.2 |
| 共通 C++ | CMake 3.26 以降、C++20、nlohmann-json 3.11 以降 |
| Mac ORT | 既存 ORT 1.27.0 SDK / C API 27、header と dylib |
| native compiler | LLVM / MLIR 22（検証版22.1.8） |
| iOS | iOS SDK 27.2、実機 arm64、ORT 1.25.1 / C API 25 |
| fixture Python | Python 3.12、ONNX 1.16.1、NumPy 1.26.2 |
| 参照 Python | Python 3.12、coreai-core 1.0.0b3、NumPy 2.4.6 |

これは本リポジトリの検証構成です。Mac の ORT 1.27.0 は手元の互換 SDK を指定し、公開 tag の取得が可能とは仮定しません。iOS 用1.25.1バイナリを Mac 用ライブラリとしてリンクできません。

## Python 環境

```sh
uv sync
# 参照 writer / importer / IR checker を使う場合だけ
uv sync --project reference/python
```

root と `reference/python` は異なる NumPy 固定版を使うため独立した venv です。両方の lock file を管理します。ONNX は wheel のある1.16.1に固定し、ソースビルドを禁止しています。

## Mac の compiler 付きビルド

```sh
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/homebrew \
  -DORT_ROOT=path/to/onnxruntime-1.27.0
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
```

`ORT_ROOT` は `include/onnxruntime/*.h` と `lib/libonnxruntime*.dylib` を含む SDK ルートです。別の配置は `ORT_INCLUDE_DIR` と `ORT_LIBRARY` で指定します。Ninja が PATH にない場合は `-DCMAKE_MAKE_PROGRAM=path/to/ninja` を追加します。

MLIR を自動検出できなければ `-DMLIR_DIR=path/to/llvm/lib/cmake/mlir` を追加してください。MLIR が見つからない場合は serializer / compiler ターゲットが作られないため、configure のメッセージと生成ターゲットを確認します。ON の指定だけで native compiler の存在を保証するものではありません。

主要生成物は `libonnxruntime_providers_coreai.dylib`、`libcoreai_bridge.dylib`、`coreai_ep_smoke`、`coreai_ep_tool`、compiler 有効時の `coreai_ep_compile` です。

## compiler を持たない Mac ビルド

```sh
cmake -S . -B build/runtime -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/homebrew \
  -DORT_ROOT=path/to/onnxruntime-1.27.0 \
  -DCOREAI_ENABLE_NATIVE_COMPILATION=OFF \
  -DCOREAI_BUILD_NATIVE_SERIALIZER=OFF \
  -DCOREAI_BUILD_NATIVE_PROBE=OFF
cmake --build build/runtime --parallel 4
```

事前アセット / API 27 の EPContext 復元に使用します。`compile_mode=native` は拒否されます。ORT SDK と Core AI runtime は依然として必要です。

## iOS ビルド

[ユーザー手順](../user/ios.md)で Mac の fixture を準備し、各自が入手・ビルドした XCFramework を使います。`third_packages/onnxruntime-ios` は利用者のローカル依存配置先で、リポジトリには同梱しません。別プロジェクトの配置を既定値や相対参照にしていません。

```sh
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework path/to/onnxruntime.xcframework \
  --with-validation-app
```

スクリプトは runtime と同梱ヘッダーを揃えて `build/ios-app` を作ります。C API 25 の iOS build は事前アセット方式で EPContext を無効にします。C API 27 のヘッダーを API 25 runtime と混ぜると configure が失敗します。

ソースから ORT 1.25.1 をビルドする場合は `--xcframework` を省略します。この経路はネットワークが必要で、本リポジトリでの実機合格には既存 XCFramework を使用しました。[スクリプト詳細](../reference/ios-cli.md)を参照してください。

## CMake オプション

| オプション | Mac 既定 | iOS 既定 | 役割 |
| --- | --- | --- | --- |
| `COREAI_BUILD_TOOLS` | ON | OFF | tool / smoke CLI |
| `COREAI_BUILD_NATIVE_SERIALIZER` | ON | OFF | native serializer と compile CLI。MLIR 22 が必要 |
| `COREAI_ENABLE_NATIVE_COMPILATION` | ON | OFF | EP に native compiler をリンク |
| `COREAI_BUILD_NATIVE_PROBE` | ON | OFF | 実験用 MLIR writer probe |
| `COREAI_BUILD_IOS_VALIDATION` | OFF | OFF | Xcode generator の iOS 検証アプリ |
| `BUILD_TESTING` | ON | 明示 OFF 推奨 | CTest。iOS では host テストを作らない |

iOS では tools / serializer / probe / native compilation を ON にすると拒否されます。`COREAI_IOS_FIXTURES` は準備済み `fixtures` ディレクトリ、`COREAI_IOS_ORT_FRAMEWORK` は実機 slice の framework、`COREAI_IOS_BUNDLE_ID` はアプリ識別子です。

次に [テスト](testing.md)と [構成](architecture.md)を確認してください。

## iOS の fixture を手動で切り替える

自動 build / deploy は `build/ios-fixtures/fixtures` を指定し直します。別の `--output` を使う場合は、最初に通常の iOS build を構成した後で次を実行し、deploy ではなく install で配置します。

```sh
cmake -S . -B build/ios-app \
  -DCOREAI_IOS_FIXTURES=build/ios-fixtures-next/fixtures
xcodebuild -project build/ios-app/onnx_coreai_ep.xcodeproj \
  -scheme coreai_ios_validation -configuration Release \
  -destination 'generic/platform=iOS' \
  -derivedDataPath build/ios-app/DerivedData \
  DEVELOPMENT_TEAM=YOUR_TEAM_ID CODE_SIGN_STYLE=Automatic \
  -allowProvisioningUpdates build
uv run python scripts/ios_device.py install --device DEVICE_ID
```

static ORT framework を使う場合も CMake を直接構成します。自動 import helper は dynamic package のみ受け付けます。static 構成は実機合格の範囲には含みません。
