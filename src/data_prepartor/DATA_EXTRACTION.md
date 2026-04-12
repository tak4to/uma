# データ抽出ガイド

netkeiba.com からスクレイピングで取得する競馬データの概要・実行方法をまとめたドキュメント。

---

## ファイル構成

```
src/data_prepartor/
├── netkeiba_scraper.py       # レース一覧・レース結果の取得ロジック
├── fetch_data.py             # レース結果取得スクリプト（実行エントリポイント）
├── additional_scraper.py     # 馬の過去成績・血統・騎手/調教師成績の取得ロジック
├── fetch_additional_data.py  # 追加データ取得スクリプト（実行エントリポイント）
├── shutuba_scraper.py        # 出馬表取得ロジック
└── fetch_shutuba.py          # 出馬表取得スクリプト（実行エントリポイント）
```

---

## 取得データ一覧

| データ | 出力ファイル | 取得元URL | スクリプト |
|---|---|---|---|
| レース情報 | `data/races.parquet` | `db.netkeiba.com/race/{race_id}/` | `fetch_data.py` |
| レース結果 | `data/race_results.parquet` | `db.netkeiba.com/race/{race_id}/` | `fetch_data.py` |
| 馬の過去成績 | `data/horse_history.parquet` | `db.netkeiba.com/horse/{horse_id}/` | `fetch_additional_data.py` |
| 血統情報 | `data/horse_pedigree.parquet` | `db.netkeiba.com/horse/ped/{horse_id}/` | `fetch_additional_data.py` |
| 騎手成績 | `data/jockey_stats.parquet` | `db.netkeiba.com/jockey/result/recent/{jockey_id}/` | `fetch_additional_data.py` |
| 調教師成績 | `data/trainer_stats.parquet` | `db.netkeiba.com/trainer/result/recent/{jockey_id}/` | `fetch_additional_data.py` |
| 出馬表 | `data/shutuba.parquet` | `race.netkeiba.com/race/shutuba.html?race_id={race_id}` | `fetch_shutuba.py` |
| 出馬表レース情報 | `data/shutuba_race_info.parquet` | `race.netkeiba.com/race/shutuba.html?race_id={race_id}` | `fetch_shutuba.py` |

---

## 実行方法

### 1. レース結果（races.parquet / race_results.parquet）

対象: 2021〜2025年 G1〜G3

```bash
uv run python -m src.data_prepartor.fetch_data
```

### 2. 追加データ（馬・血統・騎手・調教師）

`race_results.parquet` に含まれる horse_id / jockey_id / trainer_id をもとに取得する。
**途中再開対応**: 取得済みIDはスキップするため、中断しても再実行で続きから取得できる。

```bash
# 全データを取得
uv run python -m src.data_prepartor.fetch_additional_data

# 種類を絞って取得
uv run python -m src.data_prepartor.fetch_additional_data --target horse_history
uv run python -m src.data_prepartor.fetch_additional_data --target pedigree
uv run python -m src.data_prepartor.fetch_additional_data --target jockey_stats
uv run python -m src.data_prepartor.fetch_additional_data --target trainer_stats

# 複数指定
uv run python -m src.data_prepartor.fetch_additional_data --target horse_history pedigree
```

### 3. 出馬表（shutuba.parquet / shutuba_race_info.parquet）

同一 race_id を再取得した場合は上書きマージされる。

```bash
# 当日の出馬表（G1〜G3）
uv run python -m src.data_prepartor.fetch_shutuba --mode today

# 特定日を指定
uv run python -m src.data_prepartor.fetch_shutuba --mode date --date 2026-04-06

# 過去レース（races.parquet）を一括取得（途中再開対応）
uv run python -m src.data_prepartor.fetch_shutuba --mode past

# race_id を直接指定
uv run python -m src.data_prepartor.fetch_shutuba --mode race_id --race_id 202506050811
```

---

## 推奨実行順序

初回セットアップ時は以下の順で実行する。

```bash
# Step 1: レース結果を取得（horse_id / jockey_id / trainer_id が必要なため最初に実行）
uv run python -m src.data_prepartor.fetch_data

# Step 2: 追加データを取得
uv run python -m src.data_prepartor.fetch_additional_data

# Step 3: 過去出馬表を一括取得
uv run python -m src.data_prepartor.fetch_shutuba --mode past
```

当日予想を行う場合は `fetch_shutuba --mode today` を実行する。

---

## 注意事項

- リクエスト間隔は **1.5秒** に設定している（`netkeiba_scraper.py` の `REQUEST_INTERVAL`）。短縮するとBAN対象になる可能性があるため変更しないこと。
- 馬の過去成績取得は頭数が多い場合（数百頭）に時間がかかる。途中再開機能を活用すること。
- `race_results.parquet` が存在しない状態で追加データ取得を実行するとエラーになる。必ず Step 1 から実行すること。
