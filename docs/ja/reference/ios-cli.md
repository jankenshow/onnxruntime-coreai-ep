# iOS スクリプトと署名・実機操作

[日本語](ios-cli.md) | [English](../../en/reference/ios-cli.md)

[目次](../README.md)

コマンドはリポジトリのルートで実行します。Xcode GUI は不要ですが Xcode のツールチェーン、署名環境、実機接続は必要です。全体の準備は [iOS 利用手順](../user/ios.md)を参照してください。

## ORT の準備: build_onnxruntime_ios.py

`third_packages/onnxruntime-ios` は各利用者が準備する依存物の配置先で、Git clone やリポジトリ配布には含まれません。外部のパッケージは `--xcframework` で明示指定し、初回取り込み後にこのリポジトリ内のコピーを再利用します。他プロジェクトの配置を探索・自動参照する処理はありません。

```sh
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework path/to/onnxruntime.xcframework --with-validation-app
# コピー済みパッケージを再利用
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework third_packages/onnxruntime-ios/onnxruntime.xcframework \
  --with-validation-app --team YOUR_TEAM_ID
```

| 引数 | 意味 |
| --- | --- |
| `--xcframework path` | 既存の dynamic ORT1.25.1を検査・コピー。省略時は公式 source の `v1.25.1` を clone / build |
| `--with-validation-app` | fixture がなければ準備し、検証アプリもビルド |
| `--team ID` | アプリを自動署名。省略時は署名なし。with-validation-app が必要 |
| `--bundle-id ID` | アプリ識別子の上書き。with-validation-app が必要 |
| `--jobs N` | 正の並列数。既定4 |
| `--increased-memory-limit` | with-validation-appで必要時だけメモリ上限拡張を要求。既定無効 |
| `--dry-run` | コマンド表示だけ。clone / build / copy をしない |

| 配置 | 内容 |
| --- | --- |
| `third_packages/onnxruntime` | source checkout（source build 時だけ） |
| `third_packages/onnxruntime-ios/build` | upstream build |
| `third_packages/onnxruntime-ios/onnxruntime.xcframework` | コピーまたは生成した package |
| `third_packages/onnxruntime-ios/build-report.json` | mode、版、hash、結果。推論とは別の状態 |
| `build/ios-app` | CMake Xcode project とアプリ |

既存 package の minimum OS は27.0以下を受け付けます。source build は Release / iphoneos / arm64 / minimum27.0 / full build / dynamic framework で、minimal build・演算削減・CoreML EP・Python binding を追加しません。既存 checkout のローカル変更や異なる tag は自動 reset せず停止します。package は staging の検査成功後に置き換えます。

source build のコマンドは `--dry-run` で確認できます。実機合格には既存 XCFramework を使用しており、source build 成功の証拠とは区別します。

自動 import は dynamic package 専用です。static ORT framework は [CMake を直接構成](../developer/build.md)して使う必要があり、実機合格の対象ではありません。

## 実機 CLI: ios_device.py

```sh
uv run python scripts/ios_device.py devices
uv run python scripts/ios_device.py deploy --team YOUR_TEAM_ID --device DEVICE_ID
uv run python scripts/ios_device.py launch --device DEVICE_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID
```

| stage | 動作 |
| --- | --- |
| `devices` | devicectl の端末一覧。端末指定は不要 |
| `build` | 自動署名付きアプリのビルド・signature 検査。Team が必要 |
| `install` | 署名検査済みアプリを指定端末へインストール |
| `deploy` | build → install。Team と端末が必要 |
| `launch` | 通常 UI を起動。自動検証なし |
| `run` | 1 policy の自動検証と JSON 回収 |
| `smoke` | CPU only → default の順に自動検証・回収。片方が失敗しても両方を調べ、最後に失敗を返す |
| `collect` | 保存済み report の再回収・検査。run-id が必要 |

| 引数 | 既定・用途 |
| --- | --- |
| `--settings path` | ローカル JSON。既定 `build/ios-device.json` |
| `--team ID` | 10文字の Apple Team ID。build / deploy |
| `--device ID` | devicectl の識別子または名前。devices / build 以外で必要 |
| `--bundle-id ID` | 既定 `org.onnxruntime.coreai.validation` |
| `--app path` | install 用の署名済み `.app`。既定は下記生成物。build / deploy の独自 app は拒否 |
| `--xcframework path` | build / deploy に使うパッケージ。既定は各自が準備した `third_packages/onnxruntime-ios/onnxruntime.xcframework` |
| `--jobs N` | build の並列数。既定4 |
| `--increased-memory-limit` | build / deployで必要時だけIncreased Memory Limitを要求。既定無効。署名・installの必須条件にはしない |
| `--timeout seconds` | 端末コマンドの上限。既定180。build 上限は1800秒 |
| `--run-id ID` | run の明示 ID または collect の必須 ID。smoke と併用不可 |
| `--policy cpu_only\|default` | run の policy。既定cpu_only。smoke は常に両方 |
| `--dry-run` | 実行せずコマンドだけ表示 |

生成 app は `build/ios-app/examples/ios/Release-iphoneos/coreai_ios_validation.app` です。

メモリ上限拡張が必要な場合だけ、`deploy` に `--increased-memory-limit` を追加します。CMakeでは `COREAI_IOS_INCREASED_MEMORY_LIMIT=ON` に対応します。通常のCLIビルドはOFFを明示し、以前のON設定を引き継ぎません。このentitlementは対応端末で上限拡張を要求するもので、無制限のメモリを保証しません。[Apple仕様](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit)を参照してください。

## 個人設定を管理対象外へ置く

CLI 引数 → 環境変数 → ローカル JSON の順に優先します。Team の環境変数は `COREAI_TEAM` → `SAM3_TEAM`、端末は `COREAI_DEVICE`、Bundle ID は `COREAI_BUNDLE_ID` です。

`build/ios-device.json` の例（値は置き換えます）:

```json
{
  "team": "TEAMID0000",
  "device": "DEVICE_ID",
  "bundle_id": "org.onnxruntime.coreai.validation"
}
```

署名は `DEVELOPMENT_TEAM` / `CODE_SIGN_STYLE=Automatic` / `-allowProvisioningUpdates` で既存の Apple 開発アカウント・証明書を使います。アプリは署名を有効にし、dynamic framework は埋込み時に署名します。static library は署名しません。deploy / install は Bundle ID、Team、nested signature、embedded provisioning を確認します。

初回のアカウント設定や、実機の Developer Mode / Mac の信頼が未設定なら先に整えてください。ソースに Team / device ID / 個人パスを固定しません。

## 自動実行と結果

```sh
uv run python scripts/ios_device.py run --device DEVICE_ID --policy cpu_only
uv run python scripts/ios_device.py collect --device DEVICE_ID --run-id RUN_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID --timeout 600
```

自動実行時だけ `COREAI_VALIDATION_RUN_ID` と `COREAI_VALIDATION_POLICY` をアプリへ渡します。アプリは `Documents/Validation/<run-id>/report.json` を保存して終了し、通常起動は手動 UI のままです。run ID は英数字・`_`・`-` の1～100文字です。

ログ・回収 JSON・`summary.json` は `build/ios-device/<timestamp>-<id>` に保存します。deploy 成功はインストールまでの合格です。smoke / run の推論合格には期待 run ID / policy、Core AI 直接と ORT の両方、全9 case が必要です。異常終了時も report の回収を試みます。ハングや保存前のクラッシュには report がない場合があるため、console log を確認します。

`--fixtures path/to/fixtures` で準備済みの追加モデルを同梱・検証できます。省略時は従来の9 case を要求します。[ViT の全手順](../user/vit.md)を参照してください。

新しい `smoke` は最初に元のJournalへ `smoke-request.json` を書き、両policyの起動IDを固定します。`collect` はその起動IDから元の要求を特定し、起動ログのアプリ終了理由と照合して元のJournalの `smoke-result.json` を更新します。未回収のpolicy、別要求のreport、signal終了は全体終了2、両方回収済みで通常の検証FAILがあれば1、両方合格で0です。iOSアプリの数値検査は現在v1です。
