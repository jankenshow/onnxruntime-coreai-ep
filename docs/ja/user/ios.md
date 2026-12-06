# iOS で利用する

[日本語](ios.md) | [English](../../en/user/ios.md)

[目次](../README.md)

実機で検証した構成は iOS 27.2.1 / arm64、ORT 1.25.1 / C API 25、事前生成 `.aimodel` です。Core AI アプリの deployment target は27.0です。ORT の minimum OS が18.0でも、Core AI アプリを iOS 18 で実行できる意味ではありません。

**iOS 用 ONNX Runtime は各利用者が準備する外部依存です。** `third_packages/onnxruntime-ios` はこのリポジトリ内のローカル配置先で、Git 管理・配布には含まれません。他のローカルプロジェクトの場所を自動参照する設定はありません。各自で用意した ORT 1.25.1 / C API 25 の dynamic XCFramework（実機 arm64 とヘッダーを含む full build）を指定してください。

## 1. Mac でアセットを準備

[Mac の compiler 付き build](../developer/build.md)を `build/release` に作ってから、リポジトリのルートで実行します。

```sh
uv sync
uv run python tools/fixtures/prepare_ios_validation.py
```

`build/ios-fixtures/fixtures` に6モデル、6アセット、相対 catalog、入力と独立期待値を保存します。Python は Mac の fixture / 期待値生成だけで、C++ serializer は Python を見つけられない環境で実行します。準備だけでは iOS 推論は合格になりません。既存出力がある場合は再利用するか `--output build/ios-fixtures-next` など新しい場所を指定します。

## 2. ORT を用意してアプリをビルド

`path/to/onnxruntime.xcframework` は、各自が入手またはビルドしたパッケージの場所に置き換えます。特定の別プロジェクトの配置を前提としたパスではありません。

```sh
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework path/to/onnxruntime.xcframework \
  --with-validation-app
```

指定した XCFramework を `third_packages/onnxruntime-ios` にコピーします。実機 slice と対応ヘッダーを選択し、署名なしアプリを `build/ios-app` に作ります。初回の準備が完了した後は、コピー済みの `third_packages/onnxruntime-ios/onnxruntime.xcframework` を再利用できます。このパスが clone 直後から存在するわけではありません。代替の source build は [スクリプトリファレンス](../reference/ios-cli.md)を参照してください。

自動 build / deploy は既定の fixture パスを明示指定します。別の `--output` を使う場合は [手動での fixture 切替え](../developer/build.md)に従い、CMake と xcodebuild を直接使ってから `install` してください。既定のアプリは [ValidationApp.swift](../../../examples/ios/ValidationApp.swift)です。

## 3. CLI で署名・インストール・検証

```sh
uv run python scripts/ios_device.py devices
uv run python scripts/ios_device.py deploy --team YOUR_TEAM_ID --device DEVICE_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID
```

Xcode GUI を開く必要はありません。開発アカウント・証明書・provisioning と、実機の Developer Mode / Mac の信頼設定は必要です。Team は `COREAI_TEAM`、端末は `COREAI_DEVICE`、個別設定は管理対象外の `build/ios-device.json` でも指定できます。[CLI の全オプション](../reference/ios-cli.md)を参照してください。

`smoke` は CPU only / default を別々に起動し、直接3＋ORT6の各9 case を検証して JSON を回収します。全18 case に成功した実機検証では直接30回、EP経由60回の Core AI 実行を確認しました。default の成功から GPU / ANE 使用は断定しません。

## アプリへ組み込む場合

検証アプリは完成した配布 SDK ではありません。組込みの出発点は [OrtValidation.cc](../../../examples/ios/OrtValidation.cc)と [iOS CMake](../../../examples/ios/CMakeLists.txt)です。

1. iOS の EP / bridge と実機用 ORT framework をアプリへリンク・同梱します。dynamic framework は埋込み時に署名し、static ORT はリンクのみです。
2. 対応 `.aimodel` と catalog を resources に保持します。アセットは directory なので、全ファイルと相対配置を維持します。
3. ORT と同じ API 25 ヘッダーで EP とクライアントをビルドします。アプリの framework 内 plugin パスを `RegisterExecutionProviderLibrary` に渡し、device を選んで V2 追加します。
4. bundle 内 catalog のパスを `artifact_manifest` に設定し、`precompiled_only` で Session を作ります。実アプリの入力・出力は自分の tensor に置き換えます。
5. Session を破棄してから EP を登録解除します。Core AI の cache / 一時展開には書込み可能なアプリ領域が必要です。

この構成では Python / LLVM / MLIR を端末へ含めません。端末上の native ONNX 自動変換と API 25 の EPContext は無効です。シミュレータは検証対象外です。
