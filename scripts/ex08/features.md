# ex08 モデル 特徴量カタログ

本モデル (LightGBM Binary, 5-fold CV) で使用している全 89 特徴量を、初見の読者でも理解できるように整理したドキュメント。

## 目次
1. [前提・全体方針](#1-前提全体方針)
2. [基本情報 (8)](#2-基本情報-8)
3. [騎手 (6)](#3-騎手-6)
4. [調教師 (4)](#4-調教師-4)
5. [馬の過去成績 (12)](#5-馬の過去成績-12)
6. [馬の適性 (4)](#6-馬の適性-4)
7. [クラス・レース間隔 (7)](#7-クラスレース間隔-7)
8. [馬の勢い・直近指標 (3)](#8-馬の勢い直近指標-3)
9. [騎手×調教師 / 騎手×馬 の相性 (4)](#9-騎手調教師--騎手馬-の相性-4)
10. [PCI・着差・脚質 (8)](#10-pci着差脚質-8)
11. [モメンタムデルタ (3)](#11-モメンタムデルタ-3)
12. [相互作用特徴量 (3)](#12-相互作用特徴量-3)
13. [レース内相対 (2) + レース内 z-score (5)](#13-レース内相対-2--レース内-z-score-5)
14. [ターゲットエンコーディング (7)](#14-ターゲットエンコーディング-7)
15. [フィールド強度 (4)](#15-フィールド強度-4)
16. [タイム指数代替 (5)](#16-タイム指数代替-5)
17. [ペース適応 (2)](#17-ペース適応-2)
18. [カテゴリ変数 (5)](#18-カテゴリ変数-5)

---

## 1. 前提・全体方針

### 予測ターゲット
- **`top3`**: 着順 ≤ 3 (複勝圏) を 1、それ以外を 0 とする二値分類

### 厳密な時系列リーク防止
**馬・騎手・調教師の過去成績は「そのレース時点までの情報」のみ**を使う。
内部実装は `groupby` + `shift(1)` + `expanding()` または `rolling()` で「自分の行を含まない過去のみ」で集計。

### オッズ・人気・馬名・騎手名は使わない
- `単勝`, `人気` および派生特徴量は除外 (市場非依存予測)
- `馬名`, `騎手` は文字列としては使わず、ID 集計の数値特徴量のみ使用

---

## 2. 基本情報 (8)

| 特徴量 | 内容 | 計算方法 |
|---|---|---|
| `馬番` | レース当日の馬番 | 出走表から取得 |
| `斤量` | 騎手込みの負担重量 (kg) | 出走表 |
| `weight_kg` | 馬体重 (kg) | `馬体重` 列 ("468(-2)") から数値を抽出 |
| `weight_diff` | 馬体重増減 (前走比, kg) | 同上 ("(-2)" を抽出) |
| `age` | 馬齢 | `性齢` 列 ("牡5") の数字部 |
| `distance` | レース距離 (m) | レース情報 |
| `log_distance` | log(distance) | 距離の歪み補正 |
| `n_runners` | 出走頭数 | レースごとの行数を count |

---

## 3. 騎手 (6)

過去全期間の騎手成績(`jockey_stats.parquet`)から計算。

| 特徴量 | 内容 |
|---|---|
| `jockey_win_rate` | 騎手の通算勝率 |
| `jockey_top3_rate` | 騎手の通算複勝率 |
| `jockey_avg_rank` | 騎手の通算平均着順 (小さいほど良) |
| `jockey_rides` | 通算騎乗数 (経験値) |
| `jockey_surface_win_rate` | コース種別 (芝/ダ) ごとの勝率 |
| `jockey_surface_top3_rate` | コース種別ごとの複勝率 |

---

## 4. 調教師 (4)

過去全期間の調教師成績(`trainer_stats.parquet`)から計算。

| 特徴量 | 内容 |
|---|---|
| `trainer_win_rate` | 調教師の通算勝率 |
| `trainer_top3_rate` | 調教師の通算複勝率 |
| `trainer_avg_rank` | 通算平均着順 |
| `trainer_total_prize` | 通算獲得賞金 (万円) |

---

## 5. 馬の過去成績 (12)

すべて**そのレース以前**のデータのみで集計 (リークなし)。

| 特徴量 | 内容 |
|---|---|
| `horse_race_count` | その馬の累計出走数 |
| `horse_win_rate` | 過去の勝率 |
| `horse_top3_rate` | 過去の複勝率 |
| `horse_avg_rank` | 過去の平均着順 |
| `horse_last3_avg_rank` | 直近3走の平均着順 |
| `horse_last5_avg_rank` | 直近5走の平均着順 |
| `horse_last1_rank` | 前走の着順 |
| `horse_last3_best_rank` | 直近3走の最高着順 (1着があるか等) |
| `horse_rank_trend` | 着順変化トレンド `前走 - 前々走` (負=改善傾向) |
| `horse_avg_agari` | 過去の平均上り3F (秒) |
| `horse_cum_prize` | 累積獲得賞金 (万円) |
| `log_horse_cum_prize` | log(1 + 累積賞金), 歪み補正 |

---

## 6. 馬の適性 (4)

| 特徴量 | 内容 |
|---|---|
| `horse_dist_apt` | 当該距離カテゴリ (短距離/マイル/中距離/長距離) での過去平均着順 |
| `horse_surface_apt` | 当該コース種別 (芝/ダ) での過去平均着順 |
| `horse_place_apt` | 当該競馬場での過去平均着順 |
| `apt_combined` | `horse_dist_apt + horse_surface_apt + horse_place_apt` (総合適性) |

距離カテゴリ: `sprint` (≤1400m), `mile` (≤1800m), `middle` (≤2200m), `long` (>2200m)

---

## 7. クラス・レース間隔 (7)

| 特徴量 | 内容 |
|---|---|
| `grade_level` | 当該レースのグレード数値化 (OP=1, L=2, G3=3, G2=4, G1=5) |
| `race_interval` | 前走からの日数 |
| `class_jump` | 前走比のクラス変化 (`grade_level - 前走 grade_level`) |
| `class_vs_avg` | `当該レース grade_level - 馬の過去平均 grade_level` (大=格上挑戦) |
| `is_fresh` | 休養明けフラグ (60日超で 1) |
| `is_quick_back` | 連闘フラグ (10日以内で 1) |
| `interval_penalty` | `|race_interval - 28|` (理想28日からの乖離) |

---

## 8. 馬の勢い・直近指標 (3)

| 特徴量 | 内容 |
|---|---|
| `horse_ewm_rank` | 着順の指数加重平均 (halflife=2走、直近重視) |
| `horse_last1_agari` | 前走の上り3F (秒) |
| `weight_carry_diff` | 前走との斤量差 (kg) |

---

## 9. 騎手×調教師 / 騎手×馬 の相性 (4)

過去同コンビでの累積成績 (リークなし)。

| 特徴量 | 内容 |
|---|---|
| `jt_combo_count` | 同 騎手×調教師 ペアでの過去出走数 |
| `jt_combo_top3_rate` | 同 騎手×調教師 ペアでの過去複勝率 |
| `jh_combo_count` | 同 騎手×馬 ペアでの過去出走数 |
| `jh_combo_top3_rate` | 同 騎手×馬 ペアでの過去複勝率 |

---

## 10. PCI・着差・脚質 (8)

ex06 で追加した時系列指標。

### PCI (Pace Change Index)
**PCI = (上り3F / (タイム × 600 / 距離)) × 100**
- < 100: 差し/追込型 (後半が相対的に速い)
- > 100: 先行/逃げ型 (後半失速)

| 特徴量 | 内容 |
|---|---|
| `horse_avg_pci` | 馬の過去 PCI 平均 |
| `horse_last1_pci` | 前走の PCI |

### 着差 (勝ち馬からの距離)
`着差` 列を秒換算 (1馬身≒0.2秒、ハナ=0.05秒、クビ=0.20秒、大差=3.0秒)

| 特徴量 | 内容 |
|---|---|
| `horse_avg_margin` | 過去の平均着差 (秒) |
| `horse_last1_margin` | 前走の着差 (秒) |

### 脚質 (通過順位)
`pass_1` (1コーナー通過順位) / `pass_last` (最終コーナー) を頭数で正規化。

| 特徴量 | 内容 |
|---|---|
| `horse_pass1_avg_ratio` | 過去平均 `pass_1 / 頭数` (0=逃げ, 1=後方) |
| `horse_pass_last_avg_ratio` | 過去平均 `pass_last / 頭数` |

---

## 11. モメンタムデルタ (3)

直近 vs 過去平均の差で「上り調子」を捉える。

| 特徴量 | 計算 | 解釈 |
|---|---|---|
| `horse_rank_delta_3` | `last3_avg_rank - last5_avg_rank` | 負=改善、正=悪化 |
| `horse_margin_trend` | `last1_margin - avg_margin` | 負=直近の着差が縮まっている |
| `horse_pci_delta` | `last1_pci - avg_pci` | 直近の脚質変化 |

---

## 12. 相互作用特徴量 (3)

EDA で上位だった特徴量同士の積で表現できないパターンを学習させる。

| 特徴量 | 計算 | 意味 |
|---|---|---|
| `horse_skill_x_jockey` | `(-horse_ewm_rank) × jockey_top3_rate` | 馬力×腕の総合指標 |
| `class_ability_gap` | `class_vs_avg × horse_top3_rate` | 高能力馬の格上挑戦 |
| `fit_distance` | `horse_dist_apt × log(distance)` | 距離適性の重み付き |

---

## 13. レース内相対 (2) + レース内 z-score (5)

レース横断のバイアスを除去するため、各レース内で正規化した特徴量。

### 標準化前のレース内相対
| 特徴量 | 内容 |
|---|---|
| `weight_load_diff` | `斤量 - レース内平均斤量` |
| `n_runners` | 頭数 (再掲、相対化のキーパラメータ) |

### レース内 z-score (★ ex07 で導入。SHAP で最大寄与)
```python
mean = レース内 col の平均
std  = レース内 col の標準偏差
{col}_rz = (col - mean) / std
```

| 特徴量 | 元 |
|---|---|
| `horse_ewm_rank_rz` | `horse_ewm_rank` のレース内 z-score (★ SHAP 1位) |
| `horse_top3_rate_rz` | `horse_top3_rate` のレース内 z-score |
| `horse_avg_rank_rz` | `horse_avg_rank` のレース内 z-score |
| `horse_cum_prize_rz` | `horse_cum_prize` のレース内 z-score |
| `jockey_top3_rate_rz` | `jockey_top3_rate` のレース内 z-score |

---

## 14. ターゲットエンコーディング (7)

カテゴリ変数を `top3` 平均で数値化。リーク防止のため expanding mean + smoothing (`alpha=10`) で時系列に計算。

```python
TE(x) = (Σ過去の top3 + α × 全体平均) / (過去出走数 + α)
```

| 特徴量 | カテゴリ |
|---|---|
| `sire_te` | 父 (種牡馬) |
| `dam_sire_te` | 母父 (BMS) |
| `place_te` | 競馬場 |
| `jockey_te` | 騎手 ID |
| `sex_age_te` | `性別 × 年齢` (例: "牡5") |
| `surface_grade_te` | `コース × グレード` (例: "芝_G1") |
| `owner_te` | 馬主 (キャロットF・サンデーR等の効果) |

> 注: `horse_te` は ex06 まで使用していたが、過去成績特徴量と重複し過学習リスクがあるため ex07 以降で除外。

---

## 15. フィールド強度 (4)

レース内の強敵レベルとの相対差。

| 特徴量 | 計算 |
|---|---|
| `jockey_wr_vs_field` | `jockey_win_rate - レース内平均 jockey_win_rate` |
| `trainer_wr_vs_field` | `trainer_win_rate - レース内平均` |
| `weight_vs_field` | `weight_kg - レース内平均` |
| `horse_rank_vs_field` | `horse_avg_rank - レース内平均` |

---

## 16. タイム指数代替 (5) ★ ex08 新

netkeiba 有料会員でしか取得できない「タイム指数」の代わりに、距離×馬場×馬場状態別のタイム z-score で**馬場差を補正した絶対能力**を表現。

```python
グループ = (distance, surface, going)
time_speed_index = -(time_sec - グループ平均) / グループ標準偏差
# 速いほど良いので符号反転 → 正の値=速い
```

| 特徴量 | 内容 |
|---|---|
| `horse_avg_speed_index` | 馬の過去 time_speed_index 平均 |
| `horse_last1_speed_index` | 前走の time_speed_index |
| `horse_max_speed_index` | 過去最高の time_speed_index |
| `race_avg_speed_index` | 当該レース内の `horse_avg_speed_index` 平均 (フィールド強度) |
| `speed_index_vs_field` | `horse_avg_speed_index - race_avg_speed_index` (★ SHAP 13位) |

---

## 17. ペース適応 (2) ★ ex08 新

レース内での上り3F相対偏差で、馬の脚質安定性を測る。

```python
agari_z_in_race = (上り - レース内平均上り) / レース内上りstd
horse_pace_adapt = 過去 agari_z_in_race 平均 (リークなし)
```

| 特徴量 | 内容 |
|---|---|
| `horse_pace_adapt` | 過去の上り相対偏差の平均 (負=後半速い差し脚) |
| `horse_pace_adapt_std` | 過去の上り相対偏差の標準偏差 (脚質の安定性) |

---

## 18. カテゴリ変数 (5)

LightGBM の `categorical_feature` として直接渡す。

| 特徴量 | 内容 |
|---|---|
| `sex` | 馬の性別 (牡/牝/セ) |
| `surface` | コース種別 (芝/ダ/障) |
| `going` | 馬場状態 (良/稍/重/不良) |
| `weather` | 天候 (晴/曇/雨/小雨/雪) |
| `grade` | レースグレード (G1/G2/G3/L/OP) |

---

## 付録: SHAP 重要度 上位 20 (実測値)

| 順位 | 特徴量 | mean\|SHAP\| | 区分 |
|---:|---|---:|---|
| 1 | horse_ewm_rank_rz | 0.2927 | レース内 z-score |
| 2 | class_vs_avg | 0.1312 | クラス |
| 3 | horse_top3_rate_rz | 0.1294 | レース内 z-score |
| 4 | horse_avg_rank | 0.1282 | 馬の過去成績 |
| 5 | n_runners | 0.1245 | 基本 |
| 6 | age | 0.1163 | 基本 |
| 7 | horse_avg_rank_rz | 0.0778 | レース内 z-score |
| 8 | apt_combined | 0.0734 | 適性 |
| 9 | horse_pass1_avg_ratio | 0.0715 | 脚質 |
| 10 | horse_cum_prize_rz | 0.0708 | レース内 z-score |
| 11 | jockey_avg_rank | 0.0680 | 騎手 |
| 12 | horse_top3_rate | 0.0646 | 馬の過去成績 |
| 13 | speed_index_vs_field | 0.0623 | タイム指数代替 (★新) |
| 14 | jockey_top3_rate_rz | 0.0607 | レース内 z-score |
| 15 | class_ability_gap | 0.0547 | 相互作用 |
| 16 | horse_rank_vs_field | 0.0542 | フィールド強度 |
| 17 | jockey_wr_vs_field | 0.0530 | フィールド強度 |
| 18 | jockey_surface_win_rate | 0.0508 | 騎手 |
| 19 | horse_cum_prize | 0.0461 | 馬の過去成績 |
| 20 | 馬番 | 0.0414 | 基本 |

### グループ別 SHAP 寄与合計

| 順位 | グループ | sum mean\|SHAP\| | 特徴数 |
|---:|---|---:|---:|
| 1 | レース内相対 | 0.7922 | 8 |
| 2 | 馬の過去成績 | 0.3998 | 15 |
| 3 | 騎手 | 0.2905 | 8 |
| 4 | クラス・間隔 | 0.2568 | 8 |
| 5 | 基本情報 | 0.2257 | 13 |
| 6 | PCI/着差/脚質 | 0.1844 | 8 |
| 7 | タイム指数代替 (★新) | 0.1481 | 5 |
| 8 | 馬の適性 | 0.1419 | 5 |
| 9 | 調教師 | 0.0951 | 5 |
| 10 | 騎手×馬・調教師 | 0.0873 | 5 |
| 11 | TE (血統・場・馬主) | 0.0857 | 7 |
| 12 | ペース適応 | 0.0313 | 2 |

---

## 性能サマリ

| 指標 | ex06 | ex07 | **ex08** |
|---|---|---|---|
| AUC | 0.7457 | 0.7540 | **0.7588** |
| Accuracy | 0.8052 | 0.8052 | 0.8052 |
| 単勝回収率 (本命) | 107.6% | 97.4% | **108.9%** |
| 馬連 top2 回収率 | - | 176.6% | 165.4% |
| 馬連ボックス top3 | - | 126.4% | **132.6%** |
| 特徴量数 | 69 | 81 | **89** |

---

## 出力ファイル
- [model_bundle.pkl](model_bundle.pkl) — 5-fold LightGBM モデル一式
- [feature_importance.png](feature_importance.png) — gain 重要度 Top40
- [shap_importance.csv](shap_importance.csv) — SHAP 重要度 全89特徴量
- [shap_beeswarm.png](shap_beeswarm.png) — SHAP beeswarm Top40
- [recovery_curve.png](recovery_curve.png) — 閾値別回収率カーブ
