# テストと合格条件

[日本語](testing.md) | [English](../../en/developer/testing.md)

[目次](../README.md)

## Host の契約テスト

```sh
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
uv run python -m unittest discover -s tests -p 'test_*ios*.py' -v
```

serializer がある場合は CTest 7件です。graph / catalog、DAG 分割、context、bridge の異常系、ORT 登録、serializer / cache を扱います。Python の14件は checkout・package の保護、実機 CLI の署名チェックと report 受入れを検証し、実機推論を代替しません。

## Mac の統合 suite

先に [CMake configure](build.md)を行います。suite flag は相互排他です。

| コマンド suffix | 主な目的 | 参照 venv | full / prepare の統合件数 |
| --- | --- | --- | --- |
| なし | Python 参照アセットと実 EP / bridge | 必要 | 39 / 26 |
| `--native` | C++ 保存、versioned import、ODIX、実推論 | 必要 | 86 / 68 |
| `--native-compile` | EP 内生成、cold / warm、変更・破損・同時生成 | 不要 | 112 / 77 |
| `--partitions` | 接続領域の安全な融合、CPU 混在、境界・依存 | 不要 | 84 / 58 |
| `--context` | 保存・移動・メモリロード・compiler なし復元 | 不要 | 141 / 91 |

件数は現在の fixture 構成で、CTest の件数は含みません。オペレータ数ではありません。

```sh
uv run python tools/validate_local.py --native-compile --prepare-only
uv run python tools/validate_local.py --native-compile
uv run python tools/validate_local.py --partitions
uv run python tools/validate_local.py --context
# 参照環境を用意してから実行
uv sync --project reference/python
uv run python tools/validate_local.py --native
uv run python tools/validate_local.py
```

`--context` は `build/release/context-runtime` に compiler なし plugin も作ります。ランナーは既存 CMake build を更新しますが、依存パッケージはインストールしません。

## iOS の受入れ

```sh
uv run python scripts/ios_device.py deploy --team YOUR_TEAM_ID --device DEVICE_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID
```

各 policy で直接3＋ORT6の9 case、各モデル5回を実行します。mixed の期待 partition は2、基本演算と MLP は1、Sin のみは0です。全18 case の合格は runtime 生成0 / 変換 cache hit 0 の事前アセット方式です。

## 結果の読み方

| 出力 | 読み方 |
| --- | --- |
| CTest / build 成功 | 契約・ビルドの成功。実推論の証明ではない |
| `--prepare-only` | 形式・構造等の成功。`runtime_inference: not_run` を維持 |
| Mac `summary.json` | `completed: true` と `runtime_inference: passed`、選択した suite の状態を確認 |
| iOS report | `coreai_direct: passed`, `ort_ep: passed`, `completed: true`、期待 run ID / policy / 全9 case |
| Core AI 統計 | 対応領域の partition / Run 数が期待値と一致。CPU のみの成功を除外 |

数値比較は有限 FP32、許容誤差 `1e-5 + 1e-4 * abs(expected)` です。iOS EP は実機 ORT CPU と fixture 期待値の両方に比較します。

Mac の evidence は `build/release/local-validation-*`、iOS は `build/ios-device/<timestamp>-<id>` に保存します。実行記録を残す場合は入力条件、結果、元ファイルの hash を `etc/reports` に記録し、端末 ID や個人パスを公開 docs へ転記しません。

## テストを選ぶ

graph / lowering の変更は該当する契約・native 数値 suite、分割は `--partitions`、context は `--context`、iOS CLI / アプリは host テストと実機 `smoke` を実行します。ドキュメントだけの変更はリンク・コマンド・翻訳の整合性を確認し、不要な実推論や署名を繰り返しません。

## 統合 suite を直接呼ぶ場合

通常は `validate_local.py` を使います。個別 suite を直接実行する場合の共通引数は、必須 `--build`、任意 `--output-dir` / `--prepare-only` / `--timeout` です。新しい出力 directory を指定してください。

| エントリポイント | 追加条件 |
| --- | --- |
| `tests/integration.py` | `--reference-python` を使用 |
| `tests/native_integration.py` | native compile CLI と `--reference-python` を使用 |
| `tests/auto_compile_integration.py` | native compiler 付き EP |
| `tests/partition_integration.py` | native compiler 付き EP |
| `tests/context_integration.py` | 必須 `--runtime-plugin` に別途作った compiler なし plugin を指定 |

wrapper は ORT の依存 dylib 選択、build / CTest、context runtime の準備、summary 保存も行います。直接呼ぶ場合はそれらを自分で準備する必要があります。
