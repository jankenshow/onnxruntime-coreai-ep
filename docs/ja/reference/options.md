# 設定・アセット・統計

[日本語](options.md) | [English](../../en/reference/options.md)

[目次](../README.md)

## Session config

EP 固有のキーには `ep.CoreAIExecutionProvider.` を付けます。

| suffix | 値・既定 | 条件 |
| --- | --- | --- |
| `compile_mode` | `precompiled_only`（既定）/ `native` | native compiler なし build では `native` を拒否 |
| `artifact_manifest` | catalog JSON のパス | precompiled 用。未指定なら通常 graph の事前アセットを取得しない。native と併用不可 |
| `cache_dir` | 書込み可能なディレクトリ | native で必須。precompiled と併用不可 |
| `compute_policy` | `default`（既定）/ `cpu_only` | Core AI 内部の実行 policy。CPU EP へ切り替える設定ではない |
| `model_cache` | `retain`（既定）/ `per_run` | retainはロード済みCore AIモデルを保持。per_runはpartition実行時にロードし、実行終了時に解放 |
| `capture_dir` | 開発用 snapshot 保存先 | graph の定数・重みを含む JSON / MLIR を保存 |
| `boundary_dir` | 混在モデル検証用の新規ディレクトリ | 各融合区間の実入力・実出力をORTの名前・位置・反復別にFP32で保存。既定は無効 |
| `assignment_dir` | v2検証で用意する実行ごとの空ディレクトリ | ORTがEPに渡した区間ごとに境界出力名、使用アセットのSHA-256と関数、各ノードのドメイン・演算子・出力値名をJSONに記録 |
| `capture_scope` | `all`（既定）/ `full` / `regions` | fullは全graphのsnapshot、regionsはnamed catalogの被覆・DAG検査のみで実行しない |

未知の mode / policy、native の cache 不足、manifest と native の併用はエラーになります。未対応 graph の CPU フォールバックと、Compile / Run の失敗は区別します。Compile / Run 失敗を CPU で再実行する保証はありません。

## EPContext（macOS / API 27）

以下は ORT 標準キーで、EP prefix を付けません。

| キー | 意味 |
| --- | --- |
| `ep.context_enable` | `1` で Session 生成時の context 保存を有効化 |
| `ep.context_file_path` | 出力 ONNX、またはメモリから読む外部 context の基準モデルパス |
| `ep.context_embed_mode` | `0` は相対 sidecar、`1` はノード属性へ埋込み |
| `ep.context_node_name_prefix` | 本 EP では `partition_name` に適用。最終 node name の prefix は未対応 |

bundle は初期形式で最大256 MiB。external context をメモリから読む場合は基準パスが必要です。元 ONNX・重み・変換 cache なしで復元できますが、EP / bridge / ORT / Core AI runtime は必要です。iOS API 25 は保存・復元を拒否します。

## Catalog とキャッシュ

catalog schema 2 は graph の接続・operand 順・型・重みとアセット全ファイルの SHA-256 を照合します。`graph_inputs` / `graph_outputs` とアセット I/O 名から、融合後の境界順へ binding を並べ直します。schema 1 は元の順序まで一致する場合だけ読みます。旧 catalog は再生成してください。catalog の同時更新は未対応です。

`register` は呼出し側が graph とアセットの意味的同値性を確認した組を登録するツールです。hash の一致だけで任意のモデル間の意味的同値性を証明するものではありません。

native cache は compiler identity と graph fingerprint をキーにし、lock / staging / 検査 / publish を行います。破損の再生成と同時生成を扱います。Core AI 自体の特殊化 cache とは別物です。実行中の外部 purge・移動・電源断への永続性は保証しません。

## 統計 C ABI

[stats.h](../../../include/coreai_ep/stats.h) の関数を plugin の `dlsym` 等で取得します。

| 関数 | フィールド |
| --- | --- |
| `coreai_ep_get_stats` | `compiled_partitions`, `successful_runs`, `input_bytes`, `output_bytes` |
| `coreai_ep_get_compile_stats_v1` | `generated_assets`, `cache_hits`, `repaired_entries` |

カウンタは plugin 内の累積値です。独立した検証には実行前後の差分を使います。ABI ごとに定義された構造体を使い、元の stats 構造体へフィールドを追加して置き換えないでください。

named-region catalog は schema2 の任意 `regions` 配列を使い、各領域の key と全node出力名を宣言します。全領域の fingerprint・checksum と同時融合後のDAGを検査してから割り当て、重複や循環を拒否します。最適化は ORT_DISABLE_ALL が前提です。named-region catalog の EPContext export は無効です。
