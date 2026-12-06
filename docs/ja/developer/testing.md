# テストと合格条件

[日本語](testing.md) | [English](../../en/developer/testing.md)

[目次](../README.md) · [テストディレクトリの構成](../../../tests/README.md)

[検証設計](validation-design.md)のP1判定器はMacで実行できます。以下の例は、上書き可能なinitializerを持つ小さなONNXで意図的に全CPUへfallbackし、実際のEP登録・割当・CPU基準・再集約を試します。

```sh
cmake --build build/release --parallel 4
uv run python tests/fixtures/validation_v2_fixtures.py --output build/validation-v2/fixtures
uv run python tools/validate_model.py --fixtures build/validation-v2/fixtures --output build/validation-v2/results
uv run python tools/validation/validate_v2.py --fixtures build/validation-v2/fixtures --request build/validation-v2/results/request.json build/validation-v2/results/default.json build/validation-v2/results/cpu_only.json
uv run python -m unittest discover -s tests -p 'test_validation_v2.py' -v
```

加算アセットも試すには、別の新規出力先でfixture生成時に `--prepared build/ios-fixtures/fixtures` を指定します。デフォルト以外のビルドはrunnerの `--build` とテストの `COREAI_TEST_BUILD_DIR` に指定します。v2では常に生の出力を保存し、ORTのCPU arenaとmemory patternを無効にします。`--baseline-cache` で同じ環境・入力の検証済みCPU基準を別実行でも再利用できます。再回収は元のrequestと指定した全policyを検査します。終了0は必須検査合格、1は完走した比較の不合格、2は欠測・実行・契約エラーです。以下に記載する既存ViT/SAM3 fixtureの数値記録はlegacy v1です。

Macのv2は準備済みfixtureからONNX本体と外部重みを直接読みます。モデルや重みの更新は実行の合間に行ってください。次の実行では両方の内容ハッシュをCPU基準の識別に使うため、同じパスの重みを更新しても、その内容に対応する基準で比較します。公開入力と同名の疎なinitializerは、省略すればONNXの既定値、指定すれば供給値を使います。インライン入力はlittle-endian FP32へ変換し、各ワーカーが使用したバッファのSHA-256を照合します。

EPの各コンパイル区間は、境界出力名、使用アセットのSHA-256と関数、元のONNXノード集合を一組としてfixtureの区間宣言と照合します。数値FAILの再判定では、最初の失敗要素のFP32ビット列から許容範囲外の差を再計算します。証跡が矛盾すれば終了2です。`--low-memory` では要求とEPの実行記録の `model_cache` が `per_run` になります。既定は `retain` です。必要な区間情報のない旧v2レポートを現行の条件で判定するには、同じfixtureを新しい出力先で再実行してください。

v2の `--reference-only` はCPU基準の生成・再検証だけを実行します。catalog・Core AIアセットの準備前にも使用でき、終了0はCPU基準の成功を表します。[SAM3の実行例](../user/sam3-vision.md)

## Host の契約テスト

```sh
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
uv run python -m unittest discover -s tests -p 'test_*ios*.py' -v
```

CTestの対象はoperator、graph/catalog、partition、context、bridge、ORT登録、検証用の比較器です。serializer付きビルドではserializerとcacheのテストも実行します。Pythonの全ホストテストは `uv run python -m unittest discover -s tests -v` で実行できます。上のファイル名パターンはiOS関連のホストテストを選びます。

## Mac の統合 suite

先に [CMake configure](build.md)を行います。suite flag は相互排他です。

| コマンド suffix | 主な目的 | 参照 venv |
| --- | --- | --- |
| なし | Python 参照アセットと実 EP / bridge | 必要 |
| `--native` | C++ 保存、versioned import、ODIX、実推論 | 必要 |
| `--native-compile` | EP 内生成、cold / warm、変更・破損・同時生成 | 不要 |
| `--partitions` | 接続領域の安全な融合、CPU 混在、境界・依存 | 不要 |
| `--context` | 保存・移動・メモリロード・compiler なし復元 | 不要 |

実行したケースの一覧と件数は、各実行ディレクトリの `integration/report.json` の `cases` で確認できます。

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
| `tests/integration/reference_integration.py` | `--reference-python` を使用 |
| `tests/integration/native_integration.py` | native compile CLI と `--reference-python` を使用 |
| `tests/integration/auto_compile_integration.py` | native compiler 付き EP |
| `tests/integration/partition_integration.py` | native compiler 付き EP |
| `tests/integration/context_integration.py` | 必須 `--runtime-plugin` に別途作った compiler なし plugin を指定 |

wrapper は ORT の依存 dylib 選択、build / CTest、context runtime の準備、summary 保存も行います。直接呼ぶ場合はそれらを自分で準備する必要があります。

ViT 向けの22ケース・学習済みモデル・実機の追加手順は [ViT 検証](../user/vit.md)を参照してください。`operator_contracts` は形状・属性・metadata・catalog の省略時属性の同一性を検査します。`uv run python -m unittest discover -s tests -p 'test_*.py'` は ONNX 入力固定前後の一致も検査します。

`fixture_contracts` はinline/binary入出力、サイズ・パス検査を扱います。named-regionの重複・融合後循環、定数Ifのcaptured values、Linear→Gemmの固定shape変換も契約テストに含みます。[SAM3 vision の各ゲート](../user/sam3-vision.md)は個別のレポートで確認します。

SAM3の実画像前処理テストはホストの参照環境で実行します。重みやCore AI推論は不要です。

```sh
uv run --project reference/sam3 python -m unittest discover -s tests -p test_sam3_images.py -v
```

既知RGB値の正規化・channel順序、縦長/横長・縮小画像での公式プロセッサとの一致、gray/alpha/EXIFの扱い、画像ダウンロードの整合性、nativeアセットのハッシュ改変、fixtureのパス制限を検査します。ルートの環境でも整合性テストは実行し、PyTorchがない場合は画像演算をskipします。実画像の準備時には別途、各写真の全画素と全9参照出力を照合します。

演算probeのテストではGELU patternの検出、元グラフの保持、FP64定数の昇格と再計算、比較shape、実際のDOUBLE LayerNorm/ErfとNumPy/libmの一致を確認します。先にprobeをビルドし、対応するMacビルドを指定します。

```sh
cmake --build build/release --target coreai_onnx_probe --parallel 4
COREAI_TEST_BUILD_DIR=build/release uv run python -m unittest discover -s tests -p test_onnx_numerics.py -v
```

実行ファイルがない場合はnative probeのテストをskipします。計算結果に加えバイナリ入力サイズも確認します。この診断用テストはCore AI推論の合格判定ではありません。

CPU参照統合テストは `build/release/coreai_model_validate` が必要です。先頭出力だけを不一致にした3入力・2出力モデルで、全6比較と全出力の保存、不合格の保持を検証します。未ビルド環境ではこの1件をskipします。
