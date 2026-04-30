# ex07: EDA 改良版 LightGBM モデル

## 概要

EDA の相関分析と SHAP 重要度に基づき、ex06 の特徴量セットを改良した版。

### 方針
- **馬名・騎手名は使わない** (数値集計特徴量のみ)
- オッズ非依存 (ex06 の方針を継承)
- EDA で高相関が確認された特徴量を優先
- 低寄与特徴量を除去し過学習を軽減

---

## ex06 からの変更点

| 項目 | ex06 | ex07 |
|---|---|---|
| 除去特徴量 | - | `枠番`, `post_position_ratio`, `month`, `horse_te` |
| log変換 | - | `log_horse_cum_prize`, `log_distance` |
| 相互作用 | - | `horse_skill_x_jockey`, `apt_combined`, `class_ability_gap`, `fit_distance` |
| モメンタムデルタ | - | `horse_rank_delta_3`, `horse_margin_trend`, `horse_pci_delta` |
| レース内 z-score | - | `horse_ewm_rank_rz`, `horse_top3_rate_rz`, etc. (5特徴量) |
| 追加 TE | `sex_age_te` | + `surface_grade_te` |
| 間隔ペナルティ | - | `interval_penalty = |race_interval - 28|` |
| 総特徴量数 | 69 | ~85 |

---

## EDA 根拠

### Point-Biserial 相関 (top3 との相関 Top10)

| 特徴量 | 相関 | 方向 |
|---|---|---|
| horse_ewm_rank | -0.202 | 小さいほど好 |
| horse_surface_apt | -0.199 | 小さいほど好 |
| horse_last5_avg_rank | -0.195 | 小さいほど好 |
| horse_dist_apt | -0.192 | 小さいほど好 |
| horse_last3_avg_rank | -0.184 | 小さいほど好 |
| horse_place_apt | -0.179 | 小さいほど好 |
| horse_last1_rank | -0.174 | 小さいほど好 |
| jockey_wr_vs_field | +0.141 | 大きいほど好 |
| jockey_top3_rate | +0.138 | 大きいほど好 |
| jockey_avg_rank | -0.136 | 小さいほど好 |

### 除去根拠

| 特徴量 | 除去理由 |
|---|---|
| `枠番` | EDA で非単調・相関≈0 |
| `post_position_ratio` | 枠番の変換版、同様に低相関 |
| `month` | 相関≈0 |
| `horse_te` | horse_id ベース TE は過去成績系と重複、過学習リスク |

---

## 新特徴量の定義

### レース内 z-score
```python
for col in ["horse_ewm_rank", "horse_top3_rate", "jockey_top3_rate", "horse_cum_prize", "horse_avg_rank"]:
    mean = race_groups[col].transform("mean")
    std  = race_groups[col].transform("std").replace(0, 1)
    df[f"{col}_rz"] = (df[col] - mean) / std
```

### 相互作用特徴量
```python
horse_skill_x_jockey = (-horse_ewm_rank) * jockey_top3_rate
apt_combined         = horse_surface_apt + horse_dist_apt + horse_place_apt
class_ability_gap    = class_vs_avg * horse_top3_rate
fit_distance         = horse_dist_apt * log(distance)
interval_penalty     = |race_interval - 28|
```

### モメンタムデルタ
```python
horse_rank_delta_3  = horse_last3_avg_rank - horse_last5_avg_rank
horse_margin_trend  = horse_last1_margin   - horse_avg_margin
horse_pci_delta     = horse_last1_pci      - horse_avg_pci
```

---

## 結果

### モデル指標

| 指標 | ex05 | ex06 | ex07 |
|---|---|---|---|
| テスト | 140 | 140 | 140 |
| AUC | 0.8023 | 0.7457 | **0.7540** |
| Accuracy | 0.8180 | 0.8052 | **0.8052** |
| 2頭以上的中 | 52.9% | 34.3% | **38.6%** |
| 単勝回収率(本命) | 94.4% | 107.6% | 97.4% |
| 複勝回収率(本命) | - | - | **105.1%** |
| 馬連 top2 回収率 | - | - | **176.6%** |
| 馬連ボックス top3 | - | - | **126.4%** |

### 特徴量重要度 Top10 (ex07)

| 順位 | 特徴量 | 重要度 |
|---|---|---|
| 1 | horse_ewm_rank_rz (★新) | 16,490 |
| 2 | horse_avg_rank | 9,541 |
| 3 | horse_top3_rate_rz (★新) | 8,929 |
| 4 | n_runners | 8,494 |
| 5 | horse_avg_rank_rz (★新) | 7,648 |
| 6 | class_ability_gap (★新) | 7,467 |
| 7 | class_vs_avg | 6,638 |
| 8 | horse_cum_prize_rz (★新) | 6,544 |
| 9 | apt_combined (★新) | 6,392 |
| 10 | jockey_top3_rate_rz (★新) | 6,233 |

→ **ex07 新特徴量が Top10 のうち 7 つを占める**

### 考察

- **AUC 0.7540**: ex06 (0.7457) より改善 (+0.008)。レース内相対化が効果的
- **馬連 top2 回収率 176.6%**: 2頭以上的中率 38.6% (ex06 34.3%) の改善が直接貢献
- **単勝回収率 97.4%**: ex06 (107.6%) より低下。本命の1頭当て精度は若干落ちたが複勝では 105.1% を確保
- **レース内 z-score が最も有効**: `horse_ewm_rank_rz` が重要度 1位。絶対値ではなく「このレースの中で相対的にどの位置か」が本質的な情報

---

## 実行方法

```bash
# 1. 学習
uv run python scripts/ex07/train.py

# 2. 回収率評価 (払戻データ要: data/race_payouts.parquet)
uv run python scripts/ex07/evaluate.py

# 3. 推論
uv run python scripts/ex07/inference.py --date 20260419 --race-num 11
```
