# トラブルシューティング

[日本語](troubleshooting.md) | [English](../../en/user/troubleshooting.md)

[目次](../README.md)

まずコマンドが表示した `Evidence:` の `summary.json` と失敗 stage の log を確認します。iOS は [CLI](../reference/ios-cli.md)、Mac は [テストガイド](../developer/testing.md)で出力先を確認できます。

| 症状 | 確認・対応 |
| --- | --- |
| Ninja が見つからない | PATH を設定するか `CMAKE_MAKE_PROGRAM` を指定して configure |
| MLIR が見つからない / compile CLI がない | LLVM/MLIR 22 と `MLIR_DIR`、serializer option、configure メッセージを確認 |
| `this build does not include native compilation` | compiler 付き build を使うか、事前アセット方式に切替える |
| `native compile_mode requires cache_dir` | 書込み可能な `ep.CoreAIExecutionProvider.cache_dir` を設定 |
| API 25 framework と API 27 header の不一致 | iOS framework の `Headers` を `ORT_INCLUDE_DIR` に指定し直す。版だけを書き換えない |
| `assigned graph has no matching Core AI artifact` | 接続・定数・境界・schema と catalog を確認。`capture_dir/compile` と候補 snapshot を比較し、schema 2 catalog を再生成 |
| checksum / 破損エラー | 正しいアセットを再生成。異なる `.aimodel` を既存 catalog に置き換えただけでは一致しない |
| `--output` / `.aimodel` が既に存在 | 新しい出力先を指定。既存データを上書きするツールではない |
| ONNX のソースビルドに進む | `uv sync` と root lock を使い、Python3.12 / ONNX1.16.1 の環境を確認 |
| `Library not loaded` / protobuf 等の依存不一致 | Mac の ORT SDK と依存 dylib を確認。validate_local は Homebrew receipt の版を使うため `ORT_ROOT` を正しく指定 |

## Core AI の cache と実行環境

Core AI の特殊化 cache に対する `Operation not permitted` や sandbox 内の停止は、数値推論の合格に数えません。通常ターミナルで同じ検証を実行し、Core AI の cache とアプリの書込み領域が利用できるか確認します。EP の `cache_dir` と Core AI 標準 cache は別物です。

CLI の timeout を延ばしても製品 bridge の cancellation が追加されるわけではありません。初回特殊化に時間がかかる場合は、Mac の `--timeout` または iOS の `--timeout 600` を使います。ハング後は log と保存済み report の有無を確認してください。

## iOS の署名・接続

| 症状 | 確認・対応 |
| --- | --- |
| `No Accounts` / signing certificate / profile 不在 | 通常の署名環境から実行し、Team と Apple アカウント・秘密鍵付き証明書を確認。`--team` / `COREAI_TEAM` / ローカル JSON を見直す |
| Bundle ID の登録競合 | `--bundle-id` または `COREAI_BUNDLE_ID` を一意の値に変更 |
| ad-hoc / unsigned app を install が拒否 | `build` / `deploy` を Team 指定で実行。署名なしビルドの成功とは区別 |
| CoreDevice 初期化 timeout / 端末が見えない | 接続・ロック解除・信頼・Developer Mode と通常ターミナルからの `devices` を確認 |
| `run` は終了したが `collect` が失敗 | console log を確認。run ID と bundle、保存前のクラッシュを確認し `collect --run-id` を再実行 |
| `coreai_direct: passed`, `ort_ep: not_included` | 単体版アプリ。ORT を取り込み `--with-validation-app` または deploy で再ビルド |

## 期待より CPU が使われる

[対応条件](../reference/operators.md)と [Session 設定](../reference/options.md)を確認します。対応演算でも dtype / shape / domain / schema / 属性が条件外なら取得しません。native の分割診断は `capture_dir/partitioning/plan.json`、実融合境界は `capture_dir/compile` を確認します。

`default` は Core AI の選択に任せる設定で、GPU / ANE 固定ではありません。速度や使用率の問題は数値正しさと分けて測定してください。
