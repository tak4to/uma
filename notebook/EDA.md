# EDA まとめ (競馬データ 2021-2025 G1-G3)

## データ概要

| ファイル | レコード数 | 説明 |
|---|---|---|
| `data/races.parquet` | 377件 | レース基本情報 |
| `data/race_results.parquet` | 5,294件 | 出走・着順情報 |

---

## データ取得元・収集方法

### スクレイピング対象サイト

**[netkeiba.com](https://db.netkeiba.com/)** のデータベースページ。

### 収集対象

- 期間：2021〜2025年
- グレード：G1 / G2 / G3

### 収集スクリプト構成

| ファイル | 役割 |
|---|---|
| [src/data_prepartor/fetch_data.py](../src/data_prepartor/fetch_data.py) | エントリポイント。年・グレードを指定して収集を実行し parquet に保存 |
| [src/data_prepartor/netkeiba_scraper.py](../src/data_prepartor/netkeiba_scraper.py) | netkeiba へのHTTPリクエスト・HTML解析・データ整形のコア |
| [src/data_prepartor/patch_dates.py](../src/data_prepartor/patch_dates.py) | 初回取得で欠損した日付・天気・馬場状態を再フェッチして補完 |

### スクレイピングの流れ

#### Step 1 — レースID一覧の取得（`fetch_race_list`）

```
GET https://db.netkeiba.com/?pid=race_list&start_year={year}&end_year={year}&grade[]={grade_code}&sort=date&list=100&page={page}
```

- `race_table_01` テーブルをパースし、`/race/{race_id}` のリンクから `race_id` を抽出
- 「次ページ」リンクがなくなるまでページネーションを繰り返す
- リクエスト間隔：**1.5秒** のスリープでサーバー負荷を抑制

#### Step 2 — レース詳細・出走結果の取得（`fetch_race_result`）

```
GET https://db.netkeiba.com/race/{race_id}/
```

取得先 HTML の各要素と取得内容：

| HTML要素 | 取得内容 |
|---|---|
| `div.data_intro > span` | 距離・馬場種別（芝/ダ/障）・天気・馬場状態・日付 |
| `a[href*="jyo="]` | 開催場所 |
| `table.race_table_01` のヘッダー行 | カラム名（着順・馬名・騎手・タイム 等） |
| `table.race_table_01` のデータ行 | 全出走馬の結果 |
| `a[href*="/horse/"]` | horse_id（馬の個体ID） |
| `a[href*="/jockey/"]` | jockey_id |
| `a[href*="/trainer/"]` | trainer_id |

#### Step 3 — 単勝オッズの取得（`fetch_odds`）

```
GET https://db.netkeiba.com/race/{race_id}/odds/
```

- `table#odds_tan_block` から **馬番 → 単勝オッズ** の対応を取得
- 失敗時は空辞書を返してスキップ（エラーで収集が止まらない設計）

#### Step 4 — 日付・天気・馬場の補完（`patch_dates.py`）

- `races.parquet` を読み込み、`date` が欠損しているレースのみ再フェッチ
- `data_intro` 内の `<p>` / `<dd>` / `<li>` タグから日付・開催情報を正規表現で再抽出
- リクエスト間隔：**1.2秒**

### 保存先

```
data/
├── races.parquet        # レース基本情報（377件）
└── race_results.parquet # 出走・着順情報（5,294件）
```

実行コマンド：

```bash
# 初回収集
python -m src.data_prepartor.fetch_data

# 日付・天気・馬場の補完
python -m src.data_prepartor.patch_dates
```

---

## データ構造

### races（377行 × 12列）

| カラム | 内容 |
|---|---|
| race_id | レースID |
| race_name | レース名 |
| raw_info | 元テキスト情報 |
| surface | 馬場（芝/ダート/障） |
| distance | 距離（m） |
| place | 開催場所 |
| grade | グレード（G1/G2/G3） |
| date | 開催日 |
| weather | 天気 |
| going | 馬場状態 |
| year / month | 年・月 |

**グレード内訳**：G1=95件、G2=109件、G3=173件

### race_results（5,294行 × 26列）

| カテゴリ | カラム |
|---|---|
| 基本 | race_id、着順、枠番、馬番、馬名、horse_id |
| 馬情報 | 性齢、斤量、馬体重 |
| 騎手・調教師 | 騎手、調教師、trainer_id |
| パフォーマンス | タイム、着差、通過、上り |
| オッズ | 単勝、人気 |
| その他 | 調教ﾀｲﾑ、厩舎ｺﾒﾝﾄ、馬主、賞金(万円) |

---

## データ抽出・前処理方法

### データ読み込み・結合

```python
import pandas as pd

races = pd.read_parquet("data/races.parquet")
results = pd.read_parquet("data/race_results.parquet")

# race_id をキーに結合
df = results.merge(races, on="race_id", how="left")
```

### 数値変換（テキストフィールドから数値抽出）

```python
# 人気（例: "1番人気" → 1）
df["人気_num"] = df["人気"].str.extract(r"(\d+)").astype(float)

# 単勝オッズ（例: "2.5" → 2.5）
df["単勝_num"] = pd.to_numeric(df["単勝"], errors="coerce")

# 着順（中止・失格を NaN 扱い）
df["着順_num"] = pd.to_numeric(df["着順"], errors="coerce")

# 斤量
df["斤量_num"] = pd.to_numeric(df["斤量"], errors="coerce")

# 馬体重（例: "480(+2)" → 480）と体重変化（→ +2）
df["馬体重_kg"] = df["馬体重"].str.extract(r"(\d+)").astype(float)
df["馬体重_変化"] = df["馬体重"].str.extract(r"\(([+-]?\d+)\)").astype(float)
```

### 性別・年齢の分離（性齢フィールド）

```python
# 性齢 例: "牡4" → 性別="牡", 年齢=4
df["性別"] = df["性齢"].str[0]          # 先頭1文字（牡/牝/騸）
df["年齢"] = df["性齢"].str[1:].astype(float)
```

### タイム変換（分:秒 → 秒）

```python
def time_to_seconds(t):
    if pd.isna(t):
        return None
    parts = str(t).split(":")
    if len(parts) == 2:
        return float(parts[0]) * 60 + float(parts[1])
    return float(t)

df["タイム_sec"] = df["タイム"].apply(time_to_seconds)
```

### 人気ごとの勝率・連対率集計

```python
win_rate = (
    df.groupby("人気_num")
    .apply(lambda x: (x["着順_num"] == 1).sum() / len(x))
    .reset_index(name="win_rate")
)

place_rate = (
    df.groupby("人気_num")
    .apply(lambda x: (x["着順_num"] <= 3).sum() / len(x))
    .reset_index(name="place_rate")
)
```

### 騎手・調教師の成績集計

```python
# 30鞍以上の騎手に絞る
jockey_stats = (
    df.groupby("騎手")
    .agg(
        rides=("着順_num", "count"),
        wins=("着順_num", lambda x: (x == 1).sum()),
    )
    .query("rides >= 30")
)
jockey_stats["win_rate"] = jockey_stats["wins"] / jockey_stats["rides"]
```

### 相関係数の算出

```python
features = ["人気_num", "単勝_num", "馬体重_kg", "年齢", "斤量_num"]
target = "着順_num"

corr = df[features + [target]].corr()[target].drop(target)
```

---

## EDA で判明した主要知見

### 1. 人気とオッズが最強の予測因子

| 特徴量 | 着順との相関 (r) |
|---|---|
| 人気 | **+0.5615**（最強） |
| 単勝オッズ | +0.3333（中程度） |
| 馬体重 | -0.0616（ほぼ無相関） |
| 年齢 | +0.0888（微弱） |
| 斤量 | -0.0529（微弱） |

### 2. 人気別・勝率と回収率

| 人気 | 勝率 | 複勝率（3着内） | 単勝回収率 |
|---|---|---|---|
| 1番 | 32.9% | 60.5% | 81.6% |
| 2番 | ~16% | ~51% | - |
| 5番 | 8.0% | 26.8% | - |
| 10番 | 3.1% | 12.8% | **119.3%**（黒字） |
| 13番以上 | 0% | - | 0% |

- 単勝回収率が最も高いのは10番人気（過去実績でのアノマリー）
- 1番人気は勝率が高いものの回収率は81.6%（購入損）

### 3. 馬の属性

- **性別**：牡馬 > 牝馬（着順平均で差あり）
- **年齢**：4〜5歳がピーク
- **馬体重**：352〜596 kg、中央値 ~482 kg。着順との直接相関は弱い
- **体重変化**：平均+0.9 kg、範囲 -30〜+27 kg

### 4. 騎手の実力差（30鞍以上、上位例）

| 騎手 | 勝率 | 鞍数 |
|---|---|---|
| ルメール | 23.3% | 150 |
| 川田将雅 | 21.6% | 162 |
| 坂井瑠星 | 17.4% | 132 |

騎手特徴量はモデルに組み込む価値が高い。

### 5. 馬場・距離の影響

- 馬場状態（良・稍重・重・不良）で1番人気の勝率が変動
- 距離が長いほど勝ち馬のオッズが高い傾向
- 芝・ダート・障害で競争パターンが異なる

### 6. 欠損値

| カラム | 欠損率 |
|---|---|
| 着順_num | 1.0% |
| 人気_num | 0.5% |
| 単勝_num | 0.5% |
| その他主要カラム | 0% |

欠損は少量でありドロップまたは補完で対処可能。

---

## モデリングへの示唆

1. **人気・オッズ**は必須特徴量（相関最大）
2. **騎手・調教師**はカテゴリ特徴量として有効
3. **馬体重・斤量・年齢**は単独では弱いが交互作用特徴量として検討の余地あり
4. **距離・馬場・天気**は交互作用を持つ可能性があり、組み合わせ特徴量を試す
5. 着順の直接予測より**着内確率（1着/3着内）**を目的変数とする方が扱いやすい
