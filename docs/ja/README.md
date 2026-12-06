# ドキュメント目次

[日本語](README.md) | [English](../en/README.md)

コマンドは特記しない限りリポジトリのルートで実行します。`path/to/...`、`YOUR_TEAM_ID`、`DEVICE_ID` は手元の値に置き換えてください。製品ライブラリの実行に Python は不要ですが、fixture 生成・検証・操作スクリプトには uv の Python 環境を使います。

## 利用者向け

1. [はじめに・実行方式の選択](user/quickstart.md)
2. [macOS での利用・C++ 組込み・EPContext](user/macos.md)
3. [iOS での準備・実機利用・アプリ組込み](user/ios.md)
4. [トラブルシューティング](user/troubleshooting.md)
5. [学習済み ViT-Tiny の変換・数値検証・iOS 実行](user/vit.md)

6. [SAM3 vision encoder の全層書き出し・検証](user/sam3-vision.md)

## 開発者向け

1. [環境構築・ビルド・CMake オプション](developer/build.md)
2. [アーキテクチャ・ディレクトリ構成・データの流れ](developer/architecture.md)
3. [実装変更・演算追加・ドキュメント更新の手順](developer/workflow.md)
4. [テスト・合格条件・結果の読み方](developer/testing.md)
5. [検証・テスト設計：責任範囲・比較基準・移行計画](developer/validation-design.md)

## リファレンス

- [対応するONNX演算子・型・shapeと、演算子別の実測誤差](reference/operators.md)
- [Session 設定・catalog・キャッシュ・統計 ABI](reference/options.md)
- [C++ CLI・Python 検証ツール・スクリプト一覧](reference/tools.md)
- [iOS CLI の全 stage・引数・署名設定・結果回収](reference/ios-cli.md)

初めて使う場合は「はじめに」から進み、バイナリがなければビルド手順へ進んでください。実装を変更する場合はアーキテクチャと開発手順を先に確認します。

公開手順は `docs/`、ソースは [リポジトリ](../../README.md)で管理します。ローカル計画・実行記録は管理対象外の `etc/plans` / `etc/reports`、生成物は `build` / `third_packages` に保存します。公開手順はこれらのローカル記録がなくても読める構成です。
