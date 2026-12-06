# 検証・テスト設計

[日本語](validation-design.md) | [English](../../en/developer/validation-design.md) · [目次](../README.md)

**Mac v2ではViTとSAM3 visionが両policyで合格しました。** SAM3は新しいFP32積和・正規化と登録済みSoftmaxの同一34アセットを使用し、実画像3枚・9出力・2反復を検証しました。ORT CPUに対する超過は0要素、直接実行対EPはビット一致しました。次はiOSアプリのv2移行と実機CPU基準での評価です。[SAM3の条件と再現手順](../user/sam3-vision.md)

## 1. 製品が保証する境界

本EPは**受け取ったONNXの計算をCore AI上で再現する**ものです。外部のPyTorch→ONNX exportの品質をEPの合否へ混ぜません。元PyTorchモデルがないONNXも検証できることを必須とします。

現在の製品経路は `ONNX → ORT Graph reader → C++ GraphIR → native serializer → .aimodel → Core AI` です。ONNX→PyTorch→Core AIではありません。PyTorchはホストでのexport・補助診断に使っています。内部IRは演算・属性・接続・定数を保持する表現であり、PyTorchモデルではありません。

参照する値を次の名前で固定します。名前だけでなく実体のhashを記録します。

| 記号 | 実体 |
| --- | --- |
| P | 任意の元PyTorch FP32モデルの出力。実装・Attention設定・重みを固定 |
| O_export | 外部export直後のONNXをORT CPUで実行した出力 |
| O | **EPに実際に渡すONNX**を、対象環境のORT CPUだけで実行した出力。製品の主基準 |
| G | OのONNXから読み取ったGraphIR。出力値ではなく検証対象の内部表現 |
| O_G | GraphIRから独立に再構成したONNXのORT CPU出力。単一ノードのMatMul・Gemm・Softmaxで構造と実行出力を照合 |
| D | Gからnative保存したアセットを、ORTを介さずCore AIで直接実行した出力 |
| E | 同じONNXをORT＋Core AI EPで実行した出力 |
| R | 任意のONNX→PyTorch参照変換で得たFP32モデルの出力。現在の製品経路には存在しない |
| C_sdk | Rを公式PyTorch→Core AI converterで変換した別アセットの出力。任意の参照経路。未実装 |

O_exportとOは同じとは限りません。リポジトリの準備ツールが固定shape化、Gemm融合、段の結合等を行った場合、その結果がOです。この準備変換の正しさは準備ツール自身の検査で保証し、EPは渡されたOを基準に検証します。SAM3の現在のOは `fixtures/models/sam3_vision.onnx` とその外部重みです。checkpointのhashだけではOの同一性を表せません。

```mermaid
flowchart LR
  P["P: original PyTorch / optional"] --> X["External export"] --> OX["O_export"]
  OX --> H["Optional preparation"] --> O["ONNX supplied to EP / CPU output O"]
  O --> G["C++ GraphIR G"] --> A["Native .aimodel"] --> D["Core AI direct D"]
  O --> EP["ORT + Core AI EP"]
  A --> EP --> E["EP output E"]
  O -. "Optional reference conversion" .-> R["PyTorch reference R"] -.-> S["SDK converter / C_sdk"]
```

## 2. 責任範囲と比較表

| 比較ID | 比較 | 目的・責任 | 判定への使用 |
| --- | --- | --- | --- |
| export_quality（①） | P ↔ O_export | 外部export誤差の把握 | 参考。EP合否に含めない |
| preparation | O_export ↔ O | このリポジトリの準備変換の品質 | 準備ツールの必須検査。適用時だけ必要 |
| reference_onnx_torch（②） | O ↔ R | ONNX→PyTorch参照経路の品質 | その参照経路を使うときに検証。製品経路とは別 |
| reference_torch_coreai（③） | R ↔ C_sdk | 参照converterによるCore AI化の品質 | SDK参照経路を使うときに検証。Dと同じアセットとは扱わない |
| frontend | O ↔ O_G、およびGの構造 | ONNX読取り・内部表現の正しさ | frontend変更の必須検査 |
| native_conversion | **O ↔ D** | 実際のnative lowering・保存・Core AI実行 | **製品の主要な数値ゲート** |
| ep_numeric | **O ↔ E** | EP全体でのONNX再現 | **必須。局所比較だけで代替しない** |
| application_target（④） | P ↔ D | 元モデルに対する到達誤差・利用上の目標 | 参考。別途アプリ品質目標を設定可能 |
| ep_identity（⑤） | **D ↔ E** | EPのbinding・境界接続・コピー・実行管理 | **同条件でbit完全一致を必須** |
| numeric_diagnostic | 任意のFP64、演算別比較 | 丸め・conditioning等の原因調査 | 補助。主要ゲートに使用しない |

①②③④⑤は利用者が挙げた比較に対応します。ただし②③という製品の変換段階は現状にはありません。現在の②③相当の製品内切り分けはfrontendとnative_conversionです。RやC_sdkを新設するために製品をPyTorch依存へ変更しません。

RはOと照合できるまでoracleにしません。C_sdkも独立した比較対象であり、常に正しいと仮定しません。参照経路がない場合は `not_run` を明示し、実行したようなPASSを作りません。PyTorchやSDK converterがなくてもO/D/Eの必須検査は実行可能にします。

要素ごとの差は、`D - P = (O - P) + (D - O)` と分けて記録できます。製品固有の差はD−Oです。最大絶対差やRMSを引き算して「①を除いた誤差」を求めてはいけません。誤差は相殺することもあり、P↔Dの改善だけでは製品変換の改善を証明できません。

## 3. 比較する条件

各検査は同じ入力byte、重み、shape、dtype、出力名・順序・意味を使います。入力の前処理は一度だけ行い、保存済みtensorを全経路へ渡します。前処理自身のテストは別に行います。DとEには同じアセットhash、function、境界名、policy、公開APIで制御可能な実行設定を使います。

- CPU基準はCPU EPだけを指定し、Core AI/CoreML等のEPを付けません。ORT版・library hash・最適化・intra/inter-op thread数・arena/memory patternを記録します。基準プロファイルは最適化OFF、各1 threadです。
- `cpu_only` と `default` は別の検証条件です。異なるpolicy同士のbit一致は要求しません。同じpolicyでも異なるOS/SDK/runtime/アセットの出力は別条件です。
- MacとiOSは各環境のOを使います。Macの期待値を無条件にiOSのCPU正解とみなしません。Mac CPU↔iOS CPUは環境差の参考比較です。
- Core AI内部のGPU/ANE配置等、公開APIで確定できない項目は `unknown` と記録します。policy名から配置を推定しません。
- G→ONNX再構成器はnative loweringを呼ばず、GraphIRの演算・属性・定数を独立してONNXに戻します。対応範囲外のGを勝手に近似しません。構造比較と実行比較の両方を行い、同じ実装の出力を自身の正解にしません。

受領ONNXの出力型や名前、外部重み、入力byteが照合できない場合は `error` です。違うモデルを誤差閾値だけで合格にしません。

元ONNXの出力宣言から全出力の名前・順序・型・shapeを確定します。入力は必須と上書き可能なinitializerを識別し、各Runでの供給有無とbyte hashを基準に結び付けます。Core AIを使う各入力・policyは同じbyteで最低2回実行し、各回のD↔EおよびDとEそれぞれの自己反復をbit比較します。意図した全CPU fallbackではO↔E、割当0、Core AI Run数0を検査します。

## 4. 数値判定とbit判定

### O↔D、O↔Eと局所比較

主比較の基準値はOです。全出力・全要素で次を満たすことを要求します。

`abs(actual - O) <= atol + rtol * abs(O)`

FP32入力を正確にbinary64へ拡張し、十進の許容値をbinary64で読み、乗算と加算を個別に最近接偶数丸めします。失敗件数と許容誤差比は同じ差・同じ許容値から求めます。

出力の集合・順序・shape・dtype・要素数の完全一致と、現在の有限値FP32プロファイルでのNaN/Inf不在を先に検査します。ゼロ付近もatolで判定し、max absolute / RMS / 相対差 / 許容誤差比 / ULPは原因調査用に併記します。平均誤差の小ささで一部の不合格要素を消しません。

| 初期移行プロファイル | 数値閾値 | 使用条件 |
| --- | --- | --- |
| 小演算FP32 | atol=1e-5、rtol=1e-4 | 既存の小規模・入力範囲固定ケースを移行する出発点。大きなreductionへ無検証で拡張しない |
| 現行ViT/SAM3 FP32 | atol=rtol=1e-3 | 閾値の値は保持し、基準を明示的にOへ切り替えて再評価する。新基準ならPASSするとは仮定しない |
| frontendで接続・定数・名前だけを保持する往復 | bit完全一致 | 同じORT・最適化OFF・演算構成を保持する場合。Gemm等の演算再構成はこの分類に含めない |

閾値はdtype、演算属性、shape/reduction長、入力範囲、出力、policyを持つ版管理されたプロファイルに固定します。現行モデル用閾値を演算単体の一般的な許容誤差とみなしません。変更は別プロファイルとして理由と対象範囲を記録し、旧不合格を保持します。開発用・校正用入力で決めた後、調整に使用していない固定の評価入力で検査します。FAIL値から必要なだけ閾値を引き上げる処理は実装しません。

### D↔E

**数値許容ではなく、dtype・shape・名前順序確認後のcanonical tensor byteの完全一致**を要求します。stridedな実bufferは論理的なrow-major順に読み出し、型変換せず比較します。`+0` と `-0` もbitが違えば不一致です。同じNaN payloadでも有限値プロファイルでは不合格です。全出力を比べ、数値判定への自動降格は行いません。

同一条件のD→DとE→Eの反復も確認します。自己反復が不一致ならbackendの再現性問題として報告し、D↔Eの差をEPだけの原因とは断定しません。それでも⑤をPASSにはしません。異なるアセットを使った結果は比較条件不成立として `error` にします。

## 5. 全体と部分グラフ

全体O↔D/Eは、入力から最終出力まで連続実行した値で検査します。途中でOの正しいtensorへ差し替えてはいけません。これが累積誤差を検出する必須検査です。

層単独の検査では同じ入力をOの当該部分グラフとDの当該アセットに渡します。これはloweringの局所差を調べる検査で、全体合格の代替にはしません。累積実行中の実際の境界tensorも取得できるようにし、局所差と上流から伝播した差を分けます。

全対応モデルではDの全体DAGとEPの最終出力に⑤を適用します。SAM3では同じ34アセットを接続します。expected partition数だけでなく、ONNX node/valueの対応、全node被覆、quotient DAG、各アセットの同一性も検査します。

frontendのGがモデル全体ではなく担当regionの場合、O↔O_Gは同じ境界tensor・定数を使ったOのregion↔再構成regionの比較を意味します。未対応のCPU部分までGにあると仮定せず、regionの境界と元node IDを記録します。

CPU fallbackを含むmixedモデルでは、全体はO↔Eで判定します。⑤は**EPから採取した同じ実境界入力**を各Core AIアセットへdirect replayし、そのpartition出力とEP内出力をbit比較します。独立したCPU処理を挟んだdirect全体DAGとのbit比較を、同入力のpartition比較の代わりにしません。未対応ノードをCPUへ残した結果を全モデルCore AI対応と報告しません。

意図的な全CPU fallback caseはexpected partition=0を宣言し、native比較を事前に適用外とします。これはfallback動作の合格であり、Core AI推論の合格ではありません。Core AI割当を要求するcaseで全CPUへ逃げた場合は不合格です。

mixedの局所O↔Dも担当区間ごとの必須数値検査です。EP実行後に採取した境界入力で元ONNXの対応区間をCPU実行し、再利用時は元区間・重み・環境と入力名/型/shape/byte hashを照合します。元区間は境界出力から依存をたどり、ORT最適化で消えた演算も必要なら含めます。EPContextではexport前のOと復元contextの宣言を別々に記録し、出力名で照合します。同形状・異なる値の出力を交換する故障注入を行います。

## 6. テスト階層と責務

| 階層 | 対象・必要なテスト | 正解・合格条件 |
| --- | --- | --- |
| L0 判定器 | 数値式、bit比較、名前/shape/dtype、全要素走査、集約、欠測 | 手計算できる小tensorと固定truth table。1 ULP、符号付きゼロ、NaN、途中失敗を注入 |
| L1 frontend/契約 | opset、属性の既定値/負axis、定数byte、mutable initializer、I/O、capability拒否 | ONNX仕様の契約＋独立G往復。実行できる不正graphを正解扱いしない |
| L2 演算lowering | 単一演算と境界条件 | ONNX CPU O↔native D、同アセットD↔EP E。Python writer/importer成功だけでは数値合格にしない |
| L3 部分graph | Linear＋bias、norm、MLP、Attention、fan-out、diamond、multi-output、mixed | 同入力局所検査、全体連続検査、partition対応・被覆・⑤ |
| L4 runtime/保存 | C ABI、stride、寿命、複数Run/session、cache、EPContext、compiler非搭載復元 | 同じOに対する数値、⑤、asset/weight identity、実行数、異常系 |
| L5 実モデル | ViT、SAM3、実画像、後続のtext/decoder/tracker | 同環境O↔D/E、全出力、⑤、明示した被覆。P比較は参考欄 |
| L6 platform/配置 | Mac/iOS、ORT版、SDK、配布、低メモリ | 対象環境で必須検査。別環境の結果で代用しない |

演算追加時はL1・L2を先に追加し、必要なL3とL5へ広げます。serializerのIR golden、import/ODIX、shapeテストと実推論テストを区別します。portableな契約テストはApple実機がなくても実行し、実Core AIが必要な検査は機材がなければ未実行とします。

### 演算ケースの最小行列

| 群 | 必須の変化・境界 |
| --- | --- |
| elementwise / Cast | broadcastする各axis、scalar、正負・ゼロ、境界dtype。非対応castは明示拒否 |
| MatMul / Gemm / Linear | rank2/batched、対応するtransposeとalpha/beta、bias形状、K長、相殺・大きさの異なる項。重みを1要素変更 |
| LayerNorm / reduction | axis/既定値/負axis、epsilon、reduction長、平均が大きく分散が小さい入力、定数入力、出力arity |
| Softmax / Attention | 正負の大logit、同値logit、softmax axis、chunk境界255/256/257、window/global、mask/dropoutの非対応条件 |
| GELU / Erf | 正負・ゼロ近傍・tail、exact/tanh指定、定数丸め・再結合候補を別caseとして記録 |
| shape/index / layout | Reshape、Transpose、Slice、Split/Concat、Pad、INT64 metadata、I/O順序。動的/空shape等は対応契約に従って拒否または専用case |
| Conv / ConvTranspose / Pool | layout、kernel、stride、pad、dilation、group、bias、端の画素。対応条件外をCPU fallbackまたは拒否 |

値は固定seedのランダムだけにせず、手計算例、属性組合せ、相殺・境界入力、過去の不具合を固定した回帰入力を含めます。zero/identityだけで行列転置や出力の取違えを見逃さない入力を使います。

## 7. テスト基盤自身の合格条件

次の意図的な不具合を入れたとき、指定した検査が必ず検出することを先に確認します。

| 注入する状態 | 期待結果 |
| --- | --- |
| P↔Oだけが大きく異なる、O/D/Eは一致 | export_qualityは参考不一致。製品ゲートはPASS可能 |
| O/D/Eが一致、FP64補助だけ不一致 | 製品PASS可能。FP64を必須referenceへ選べないこともschemaで検査 |
| DとEが同じ誤った値、Oとは不一致 | native_conversion / ep_numericはFAIL、⑤だけはPASS。全体FAIL |
| D/Eが1 ULP違うが数値閾値内 | ⑤はFAIL。数値allcloseで代用しない |
| node欠落、またはCore AI割当を要求するcaseで全CPU fallbackし数値だけ一致 | 被覆/実行数FAIL。Core AI合格にしない |
| output名/順序を交換、同形状の値を交換 | 契約または数値FAIL。shape一致だけで通さない |
| 異なる重み/アセット、同じcheckpoint名 | identity検査がerror。stale cacheを許可しない |
| NaN同士、+0と-0、部分出力欠落 | 有限性FAIL、bit FAIL、欠測errorをそれぞれ区別 |
| 最初の出力だけFAIL、後続入力とpolicyは正常 | 全件を記録後に製品FAIL。後続を未実行のまま成功にしない |
| baselineが他OS/ORT版、入力hash不一致 | `reference_environment_mismatch` / `input_identity_mismatch` error |
| baseline欠落、process crash、timeout、SIG9、collect失敗 | error/not_run、製品未合格。数値不一致と分ける |
| reportから必須checkを削除、重複case、旧schema | collector拒否。reportの自己申告リストだけで合否を決めない |

C++の実行・比較、Python CLI、iOS collectorへ同じ小さなreport契約caseを与え、判定の一致を検査します。実装を写しただけのassertやmockしたPASSだけでは代替しません。

baseline生成器も、手計算できる小さなONNXを実際にORT CPUで実行し、保存値・入力/モデルhash・producer・環境が対応することをテストします。schemaの `producer` 文字列だけを付ければ、別の期待値を流用できる構成にはしません。

## 8. 入力・期待値・provenance

fixture v2では、`onnx_cpu`、`pytorch_fp32`、`fp64_diagnostic`、`coreai_direct` を別roleにします。単に `expected` と呼んで区別を消しません。主要な数値referenceのproducerは `ort_cpu` のみです。⑤のbit比較では同じアセットのDをreferenceにします。旧FP64ファイルのrole名を付け替えて移行してはいけません。

必須情報は、OのONNX byte hash・全外部重みhash、GraphIR fingerprint、serializer identity/options、アセットhash・function・partition mapping、入力と各出力の名前/shape/dtype/byte数/hash、前処理recipe、ORT runtime/API/library、OS/SDK/arch、実行設定、比較profile版です。checkpoint hashは追加情報です。個人の絶対パス・端末ID・認証情報は含めません。

開発用・閾値校正用・固定評価用を明示して分けます。現在の3写真は既に調査へ使用した開発回帰セットであり、未使用の評価セットとは呼びません。演算の固定回帰と実画像の未使用評価を両方用意し、preprocessing tensorを共通化します。

CPU基準をmodel/input/環境/settingsの組ごとに一度生成し、保存後CPU sessionを解放してD/Eを実行します。同じCPU baselineをpolicyごとに計算し直しません。比較はchunk読み込みし、全出力を同時常駐させません。過去のbaselineは当時のモデル・入力・環境とのhash連結を確認できるものだけ再利用し、validation IDだけでは信用しません。

iOSの同環境baselineがメモリ等で作れない場合、D/Eと⑤は個別に検証できますが、その端末の全製品検査完了とはしません。Macのbaselineを黙って代入しません。メモリ上限拡張entitlementは既定OFFの任意設定で、この設計を理由に必須化しません。

## 9. report v2とCLIの契約

Macのv2集約例です。各policyのreportは `cases[].checks[]` に全検査を保存します。

```json
{
  "schema_version": 2,
  "validation_id": "small-fp32-contract-v2",
  "request_id": "example-request",
  "requested_policies": [
    "cpu_only",
    "default"
  ],
  "execution_completed": true,
  "checks_completed": true,
  "product_passed": false,
  "exit_code": 1
}
```

[fixture schema](../../../tools/schemas/validation-fixture-v2.schema.json) · [policy report schema](../../../tools/schemas/validation-report-v2.schema.json)

- `execution_completed`: 予定した推論が全て有効なtensorを返したか。数値FAILでもtrueになり得る。
- `checks_completed`: 全必須検査のpass/fail判定を完了したか。error/not_run/欠測があればfalse。
- `product_passed`: 宣言した環境・policy・scopeの全必須checkがpassしたか。補助比較の状態は集約に含めない。
- coverage、artifact identity、expected run数も独立した必須checkとして記録する。
- 同じ比較器に対する局所結果と全体結果を別IDで保存する。

CLIは `comparison_id / model / input / output / policy / reference_role / failure_kind` とevidence相対パスを出します。単なる `cpu_only, default failed` にしません。数値FAILはexit1、実行不能・契約不備はexit2、全必須合格だけexit0を新方式の契約とします。prepare-onlyは準備成功を報告しても `product_passed` はnullであり、推論合格として集約しません。

参考比較やFP64診断は別processで実施し、その失敗で主要比較を中断させません。古い `completed` と新しい `product_passed` を名前だけ読み替えず、MacとiOS collectorを同時に移行します。未実行policyの合格を主張しません。

## 10. 移行順序と完了条件

1. **判定器とschema v2**: L0の故障注入truth tableを先に実装。FP64 roleを主要基準へ指定したfixtureを拒否する。現行reportはlegacyとして保持。
2. **基準生成とrunner**: Oの同環境CPU baselineを一度だけ取得し、D/E実測・数値/bit比較・被覆を分離。Mac/iOS共通の契約caseを実装。
3. **frontend・演算・部分graph**: 独立G往復、L1〜L4、実境界replay、cache/contextを接続。既存の有用な契約テストを保持して主比較を追加する。
4. **ViT/SAM3移行**: 新validation IDでO由来fixtureを作成し、Mac/iOSの全出力と⑤を再評価。旧CPU↔FP64 FAILと新たなO↔D/E FAILを分ける。基準変更で自動PASSにしない。
5. **評価セットと拡張**: 未使用評価・演算属性行列の完了を確認してFP16や追加サブモデルへ進む。FP16は別dtype・数値profileで設計する。

移行完了は、ONNXだけを入力に主要検査を実行でき、意図的な不具合を確実に検出し、全件・全policyの結果と責任範囲をCLI/reportで説明でき、実機の必要検査に証拠があることです。テスト件数やbuild成功だけで完了としません。実機・実モデルへの移行状況は冒頭に示します。
