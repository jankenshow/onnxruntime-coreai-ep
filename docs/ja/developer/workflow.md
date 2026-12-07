# 開発・変更手順

[日本語](workflow.md) | [English](../../en/developer/workflow.md)

[目次](../README.md)

## 作業の流れ

1. [ビルド構成](build.md)を揃え、変更対象の再現モデルと期待動作を決めます。
2. [構成](architecture.md)で対応判定・変換・保存・実行のどこを変更するか確認します。
3. 小さい fixture と独立した CPU 参照で変更を確認し、関連する契約・統合テストを実行します。
4. 数値比較だけでなく partition / Run 数を確認します。準備だけの成功は推論合格にしません。
5. 日英ドキュメントの対応ページ、利用できる option / 対応条件 / 手順を更新します。

実行手順は [テストガイド](testing.md)、各ツールは [リファレンス](../reference/tools.md)を参照してください。

## コードの整形と静的解析

リポジトリ直下で、Git管理中のソースを次のコマンドで整形できます。C/C++はLLVM 22の `clang-format`、PythonはBlack、SwiftはXcode付属の `swift-format` を使います。

```sh
git ls-files -z '*.cc' '*.h' | xargs -0 clang-format -i
git ls-files -z '*.py' | xargs -0 uvx --python 3.12 black@23.12.1
git ls-files -z '*.swift' | xargs -0 xcrun swift-format format --in-place
```

Pythonの静的解析にはRuffを使います。C++では、設定済みのMac用Ninjaビルドからコンパイルデータベースを生成すると、`clang-tidy` が各ターゲットと同じヘッダー・マクロを使って解析します。

```sh
git ls-files -z '*.py' | xargs -0 uvx ruff@0.15.15 check
cmake -S . -B build/release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
SDKROOT="$(xcrun --sdk macosx --show-sdk-path)" \
  "$(brew --prefix llvm)/bin/run-clang-tidy" -p build/release -j 4 '.*\.cc$'
```

## 演算を追加する場合

| 段階 | 主な変更箇所・確認事項 |
| --- | --- |
| 契約 | `src/graph/operators.cc` / `src/graph/graph.cc`: domain / schema / arity / 属性 / 型 / shape を定義 |
| ORT 読取り | `src/plugin/graph_reader.cc`: 必要な属性・定数・optional 入力を取得。許可する属性型と immutable INT64 metadata を取得し、未許可属性は validator で拒否 |
| IR 出力 | GraphIR の診断 IR と `src/compiler/native_serializer.cc` の両経路を実装 |
| 対応判定 | 全体 / 部分 graph の検査、融合後境界、CPU 依存、暗黙入力を確認 |
| Fixture | 単独、連鎖、broadcast、定数、複数出力、未対応隣接、拒否すべき条件を含める |
| 検証 | Core AI importer / inspect、実保存、実推論、CPU 一致、cache 変更検出 |
| 公開範囲 | 日英の operator 表と型 / shape の限定を更新。未検証条件を明示 |

演算名を対応一覧に足すだけで capability を広げません。既存 ReLU lowering の数値的性質を別の演算へそのまま一般化せず、特に dtype、broadcast、特殊値、opset の意味を確認します。公式 / 第三者 Python converter は参考実装で、製品の中間表現として PyTorch を必須にしません。

## 保存形式・キャッシュ・ABI の変更

GraphIR fingerprint、catalog schema、serializer profile、compiler identity、context compatibility は相互に影響します。形式や出力意味を変更した場合は関連する識別子を見直し、古いデータを誤って再利用しないようにします。新しいバージョンと互換性の扱いを文書化してください。

C ABI は [bridge.h](../../../include/coreai_ep/bridge.h) / [stats.h](../../../include/coreai_ep/stats.h) の寿命・サイズ契約を守ります。元の公開構造体のサイズを黙って変更せず、必要なら新しい ABI 関数を追加します。ORT の header / API table / runtime の版も揃えます。

## iOS の変更

host-only compiler と device runtime を分け、framework の architecture / platform と署名を維持します。API 25 へ API 27 の table やヘッダーを渡しません。通常起動は手動 UI、明示的な CLI 環境変数がある場合だけ自動検証・終了する契約を維持します。

## 生成物とドキュメント

- `docs/ja` と `docs/en` は同じファイル構成で更新します。コマンド・既定値・制限を両方で揃えます。
- トップ README は概要と入口に留め、詳細は canonical な `docs/` のページへリンクします。
- `build`、`third_packages`、ローカル Team / device 設定、検証ログは管理対象外です。
- 計画は `etc/plans`、実装・実行・検証レポートは `etc/reports` に保存し、公開手順から参照必須にしません。
- パスはリポジトリ相対とし、個人の絶対パス、Team / 端末 ID、資格情報を公開例へ固定しません。
