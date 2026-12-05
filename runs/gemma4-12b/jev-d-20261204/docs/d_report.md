# Phase D 学習レポート（PLAN_JEV v4 §D / PLAN_V5 §1–§1d）

状態: **run 7 学習中**（2026-12-04 11:12 JST 時点 1,647 / 3,754 step、健全）。d3 の評価出力は未読（事前登録どおり）。
D 判定・E・F は run 7 完走後に追記する。

## 1. 起動履歴

| run | 構成 | 結果 | 崩壊/停止 step | ログ |
|---|---|---|---|---|
| 1 | distill3.py 1×L40S（g6e.2xlarge） | 予算ゲートで停止（~6 s/step） | 59 | aborted/distill3.log |
| 2 | distill3_ddp.py 4×L40S、no-recompute ≤1,536 tok | OOM | 42 | aborted/ddp_run2.log* |
| 3 | 同、≤1,024 tok | 継承ガード（primary mass<0.5×5）の誤検知で停止 | 133 | （PLAN_V5 §0） |
| 4 | 新ガード、凍結 loss（KL のみ）、lr 1e-4 | **崩壊**（mass→0） | 388 | aborted/run4.log* |
| 5 | D-amend: lr 5e-5 + 0.1·(−log primary mass) | **崩壊** | 949–958 | aborted/run5.log* |
| 6 | + サンプル単位 grad clip（C=1.0） | **崩壊**（run 5 より早い） | 557–629 | aborted/run6/ |
| 7 | + LoRA 対象から 4 行列除外（L11 k_proj/o_proj、L0/L2 o_proj） | **学習中・健全**（1,647 step: KL 0.32, mass 0.999, acc 0.90） | — | lora-d3.log.jsonl（インスタンス） |

崩壊の定義: readout 位置の primary-option 確率質量（mass）が 0.99 → <0.01 に落ち、acc が 0.85 → 0.25–0.6 に低下。

### run 7 の推移（200 step 平均）

| step | KL | mass（平均 / 最小） | acc | サンプル単位 grad norm 最大 |
|---|---|---|---|---|
| 1–200 | 0.78 | 0.963 / 0.245 | 0.78 | 68,740 |
| 201–400 | 0.55 | 0.998 / 0.891 | 0.84 | 86,390 |
| 401–600 | 0.54 | 0.999 / 0.993 | 0.84 | 36,560 |
| 601–800 | 0.48 | 0.999 / 0.996 | 0.86 | 340,300 |
| 801–1000 | 0.46 | 0.999 / 0.998 | 0.87 | 38,627 |
| 1001–1200 | 0.41 | 0.999 / 0.901 | 0.88 | 20,476 |
| 1201–1400 | 0.37 | 0.999 / 0.981 | 0.88 | 21,143 |
| 1401–1600 | 0.36 | 0.9995 / 0.997 | 0.89 | 14,912 |

run 5/6 の崩壊帯（557–629, 949–958）を通過。勾配スパイクは残存（除外した 4 行列以外からも出る）。

## 2. 確定した事実（再現性あり）

| # | 事実 | 根拠 |
|---|---|---|
| F1 | 崩壊は 3 回とも同じ形（mass 0.99→0.002、KL/acc は直前まで健全） | run 4/5/6 ログ |
| F2 | **崩壊は長い入力（>1,024 tok）で先に起き、後で短い入力に波及** | run 5: step 901–958 で long mass 0.24 / short 0.996。run 6: step 501–600 で long 0.83 / short 0.99 |
| F3 | 勾配スパイクは健全区間でも常時（サンプル単位で最大 38 万） | run 5–7 |
| F4 | スパイクは LoRA dropout のマスク依存（同一サンプル・同一状態で 72 / 812 / 37,267 / 823） | gd/gm.jsonl（GPU, resume-500） |
| F5 | gradient checkpointing の on/off/toggle は無関係、eager attention は悪化 | gd/gd_*.jsonl |
| F6 | サンプル単位 clip（step grad norm ≤1）でも崩壊は止まらない | run 6 |
| F7 | データ順序は seed 0 で完全再現可能（order_dump.jsonl） | 再構成 |
| F8 | Gemma-4-12B の global attention 層は 5,11,17,23,29,35,41,47（sliding window 1,024）。global 層は k_eq_v（k_proj が K と V を兼ねる） | config.json |

## 3. Mac（MLX）での因果検証

条件: mlx-community/gemma-4-12B-it-bf16（**学習時の QAT 版とは重みが異なる＝交絡要因**）、run 6 resume-500 LoRA、短 6 / 長 6（≤2,100 tok）、dropout seed 2 種。
データ: mac/mac_exp.json, mac/mac_exp.log。

| 検証 | 結果 | 判定 |
|---|---|---|
| T1 モジュール別勾配 | grad² の約 85% が sliding 層（o_proj 23–32%、down_proj 16–21%、v_proj 12–14%）。global k_proj は約 4%。上位は L10 o_proj、L19 down_proj | 「global 層（L11）が主因」**不支持** |
| T1 長さ | grad norm 中央値: 短 29.7 / 長 4.9 | 「長い入力ほど勾配が大」**不支持**（1 サンプル単位） |
| T1 seed | 同一サンプルで 35↔181、349↔152 | dropout 依存の確率的スパイク **再現** |
| T2 活性値 | L0 入力ノルム 1,100–1,700、L29/L35 は一部トークンのみ ~1,000（中央値 35–95）。長短で同じ | massive activation **存在**、長さとは無関係 |
| T3 ランダム摂動 | LoRA-B に ±0.005（≒AdamW 100 step 分の最大移動）を global / sliding 各 24 モジュールへ。mass 0.999 のまま | 「不安定層がノイズで崩れる」**棄却** |
| T4 方向性ドリフト | 6 件の学習勾配の符号方向へ一定に移動（要素あたり 5e-5×k）。held-out 短/長 各 6 件で mass・acc を測定。下表 | 一貫した方向へ k≈50（要素 2.5e-3）動くと **β の有無に関係なく mass 崩壊**。**勾配源に含まれない長さの入力が先に壊れる** |

T4 詳細（mass / acc、held-out。base は短 0.999/1.0、長 0.999/1.0）:

| 勾配源 | β | k=20 短 | k=20 長 | k=50 短 | k=50 長 | k=200 短 | k=200 長 |
|---|---|---|---|---|---|---|---|
| short | 0 | 0.977/1.0 | 0.968/**0.5** | 0.092/0.83 | 0.364/0.17 | 0.006/1.0 | 0.164/0.33 |
| short | 0.1 | 0.977/1.0 | 0.968/**0.5** | 0.084/0.83 | 0.275/0.17 | 0.137/0.83 | 0.069/0.33 |
| long | 0 | **0.833/0.83** | 0.998/1.0 | 0.229/0.33 | 0.701/0.17 | 0.060/0.5 | 0.055/0.17 |
| long | 0.1 | **0.837/0.83** | 0.998/1.0 | 0.675/0.67 | 0.730/0.17 | 0.128/0.5 | 0.002/0.5 |
| mix | 0 | 0.965/1.0 | 0.969/**0.5** | 0.576/0.83 | 0.504/0.33 | 0.118/0.83 | 0.658/0.33 |
| mix | 0.1 | 0.965/1.0 | 0.968/**0.5** | 0.584/0.83 | 0.482/0.33 | 0.259/0.83 | 0.654/0.33 |

注意: T3（ランダム符号）と T4（勾配符号）は要素あたりの大きさは同程度だが、勾配符号は層をまたいで効果が揃うため関数空間での移動量は T4 の方がはるかに大きい。T4 は「ノイズでは崩れず、一貫した方向への移動で崩れる」ことを示すが、移動量を揃えた比較ではない。評価は各 6 件（粗い）。

## 4. 現時点の因果モデル

1. **目的関数の穴（確度: 高）**: T4 で β=0.1 でも一貫ドリフトで崩壊することを確認。KL は選択肢間の相対確率のみを拘束し、選択肢外トークンへの質量移動を止めない。β 項は遅らせるが防げない（run 4→5 で 388→958。ただし lr も同時変更のため分離不可）。T3 によりノイズでは崩れないことが示され、崩壊は**一貫した方向へのドリフト**と整合。T4 で直接確認（全 20 条件完了、mac/mac_dir.json）。
2. **長い入力での先行崩壊（確度: 高、機序は未解明）**: F2 は確実だが、Mac では長い入力の勾配は大きくない。長い入力の readout が先に弱る理由は未特定。
3. **dropout 依存の勾配スパイク（確度: 高、崩壊への寄与: 低〜中）**: 存在は確実（F4）だが、clip で抑えても崩壊（F6）、ランダム摂動では崩れない（T3）。
4. **4 行列除外の効果（未確定）**: run 7 は健全だが、除外が効いたのか偶然かは区別できない（同一設定の反復なし）。

### T4 から導かれる新しい仮説（未検証、次の修正候補）
- AdamW は勾配の符号が連続して揃うと、要素あたり ~lr のステップを同じ向きに積み上げる。k≈50 step 分の一貫したドリフトで崩壊する（T4）。
- 学習の sampler は distill3 由来の**長さバケット**（512 件の chunk を長さ順に並べる）で、同じ長さ帯のステップが連続する（例: run 5 の 943–958 は全て長い入力）。**同種のバッチが続くと勾配方向が揃い、ドリフトが積み上がる**。これは F2（片方の長さが先に壊れる）とも整合。
- DDP 版は batch-1 forward でパディングが無いため、長さバケットは効率上も不要。**長さバケットを外して完全シャッフル**にするのが、ハイパーパラメータを変えずに打てる最も安い修正候補（要監査・要 PM 判断）。

## 5. 未検証・限界

- run 7 の健全性が除外の効果か偶然か（反復なし）。
- d2（distill2、1 GPU）がなぜ安定だったか（データ・系列長・教師の違い）は未比較。
- Mac 検証は非 QAT 重み・少数サンプル・長さ ≤2,100 tok・崩壊 60 step 前の状態。

## 6. 成果物

- コード: distill3_ddp.py（run 4/5）、distill3_ddp6.py（run 6, sha aee2bf05…）、distill3_ddp7.py（run 7, sha b9dba098…）、launch6.sh、launch7.sh、monitor.py
- 計画: PLAN_D.md、PLAN_V5_OVERNIGHT.md（§1b–§1d に各修正と開示）
- 診断: order_dump.jsonl、gd/（GPU 診断）、mac/（Mac 検証）
- base thinking 記録（d3 非依存、run 7 と並行して取得）: think_od_even.jsonl、think_dev3_even.jsonl（両方 THINK_DONE、作業用インスタンスは停止済み）
- 監査: run 6・run 7 とも SubAgent 敵対的監査 PASS

## 7. d4 result (2026-12-04 19:25 JST) — STOP; worse than d3
- Training completed (2,369 steps, final mass 0.9997, no collapse; LPT + chunked aux CE fixes). T_d4 = 1.521.
- 1-token: OD EVEN d4 78.13 % (d2 79.15, d3 80.68); dev3 EVEN d4 69.21 % (d2 73.84, d3 78.97).
  d4 − d2: OD −1.02 [−3.06, +1.11]; dev3 −4.64 [−8.28, −0.99] → D verdict STOP (decision_d4.json).
- Zero-shot (P3 held-out families, 600, never trained): base 88.33, d2 88.33, d3 92.83, d4 88.00.
  d4 − base [−3.0, +2.17] → ZS FAIL; d3 − base [+2.33, +6.67] (d3 transfers; reported, not pre-registered as d3's gate).
- Interpretation (hypothesis): the distill2 recipe (0.7·onehot + 0.3·t0 target, full-vocab CE, aux rationale) on the larger pool
  degraded transfer vs d3's think-gated soft targets (t_think, budget 1536). The t0/onehot target discards the thinking signal.
- Decision LoRA for PLAN_CODE C1 = d3.
