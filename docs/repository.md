# リポジトリ管理ガイド

外部向けの研究紹介は[ルートREADME](../README.md)、モデル系列の説明は[models/](../models/README.md)、実験原本への参照と採否は[runs/](../runs/README.md)で管理する。

```text
Atra-llmLab/
  README.md             研究所の公開入口
  models/
    README.md           モデル系列の案内
    kinet/README.md     Kinetの研究目的・根拠・公開状況
  runs/
    README.md           実験の案内
    index.csv           1実験=1行の検索索引
    d1-3b/              既存実験記録
  docs/
    measurement.md      評価・測定規約
    adoption.md         公開と採用の境界
    repository.md       本ガイド
    organization-card.md Hugging Face組織カードの公開原稿
  assets/               公開用画像
  AGENTS.md             Agentへの作業規約
  LICENSE
```

## 責務

- Atra-workunitOS：製品方向、UX、Decision Contract、Evidence、Validator、WorkStore、本番実装。
- Atra-llmLab：モデル学習、品質評価、推論計測、研究記録。本番への自動反映はしない。
- llm-gpu-tuning：汎用GPU・カーネル・ランタイムの改善。重複管理しない。

初期の製品参照は[0c8aedc](https://github.com/haya10hikawa-hub/Atra-workunitOS/commit/0c8aedc49b2ff8249ec127783229424156c81b14)（2026-10-17確認）。実験ごとに使用SHAを固定する。

## 記録と証拠

初期s85 / ja / v3記録は2026-10-17のAgent Handoffから始まった。[実験索引](../runs/index.csv)では、その後のローカル成果物との照合を反映してVERIFIED_LOCALと記録している。公開リポジトリにモデル・ログ・評価データの原本は含まれていない。公開記録に記された検証状態と、第三者による独立再現を区別する。

仮説を記録 → 対照を含む再現可能な実験 → 品質・コスト測定 → 棄却または採用候補化 → PM判断 → Atra側の独立PR。合格しない研究結果を本番に流さない。

## 構造の追加条件

新しい共通Harness、モデルRegistry、Web UI、CI GPUジョブ、サービスAPI、Submoduleは必要になるまで作らない。既存ローカル実験のadapters/、evaluators/、experiments/、reports/は実物を確認し、公開審査を通した上で相対パスを壊さず取り込む。空ディレクトリは作らない。

## 公開ページの管理

GitHubのモデル系列ページを研究説明の正本とする。Hugging FaceのOrganization Cardは[公開原稿](organization-card.md)を参照し、必要な変更のみ手動で同期する。画像はassets/を正本とし、外部からは確認済みのコミットに固定したURLを使用する。個別モデルのModel Cardは、実際の公開時にメタデータ・評価条件・ライセンス・利用制限を記載する。

[測定規約](measurement.md) | [公開・採用方針](adoption.md) | [Agent作業規約](../AGENTS.md)
