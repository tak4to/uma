"""ex08 モデルの SHAP 値を計算する

- TreeExplainer で 5-fold モデルすべての SHAP を平均
- mean(|SHAP|) で重要度ランキング
- beeswarm プロット (top40)
- グループ別 SHAP 集計
"""

import pickle
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.process.preprocessing import (
    CAT_COLS_V7,
    FEATURE_COLS_V7,
    build_features,
)

EXP_DIR = Path(__file__).parent


def main():
    print("=" * 60)
    print("ex08 SHAP 分析")
    print("=" * 60)

    print("\n[1/4] モデルとデータ読み込み...")
    with open(EXP_DIR / "model_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    feature_cols = bundle["feature_cols"]
    cat_cols = bundle["cat_cols"]
    models = bundle["models"]

    df = build_features("data")
    test_mask = (df["year"] >= 2025) & df["grade"].isin(["G1", "G2", "G3"])

    for col in cat_cols:
        df[col] = df[col].astype("category")

    X_test = df.loc[test_mask, feature_cols + cat_cols].copy()
    print(f"  テスト件数: {len(X_test)}")
    print(f"  特徴量数: {len(feature_cols) + len(cat_cols)}")

    print("\n[2/4] 5-fold モデルの SHAP 計算 (平均)...")
    shap_values = np.zeros((len(X_test), X_test.shape[1]))
    for i, m in enumerate(models):
        explainer = shap.TreeExplainer(m)
        sv = explainer.shap_values(X_test)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        shap_values += sv / len(models)
        print(f"  Fold {i+1}: 完了")

    feature_names = list(X_test.columns)
    mean_abs = np.abs(shap_values).mean(axis=0)

    imp_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    print("\n[3/4] SHAP 重要度 Top20")
    print(f"  {'順位':>4} {'特徴量':35s} {'mean|SHAP|':>10s}")
    for i, row in imp_df.head(20).iterrows():
        print(f"  {i+1:>4} {row['feature']:35s} {row['mean_abs_shap']:>10.4f}")

    imp_df.to_csv(EXP_DIR / "shap_importance.csv", index=False)
    print(f"\n→ SHAP 重要度保存: {EXP_DIR / 'shap_importance.csv'}")

    print("\n[4/4] beeswarm プロット...")
    try:
        import japanize_matplotlib  # noqa: F401
    except ImportError:
        pass

    fig = plt.figure(figsize=(12, 14))
    shap.summary_plot(
        shap_values, X_test, feature_names=feature_names,
        max_display=40, show=False, plot_type="dot",
    )
    plt.title("ex08 SHAP beeswarm (Top 40)")
    plt.tight_layout()
    plt.savefig(EXP_DIR / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"→ beeswarm: {EXP_DIR / 'shap_beeswarm.png'}")

    fig, ax = plt.subplots(figsize=(10, 14))
    top = imp_df.head(40).sort_values("mean_abs_shap")
    ax.barh(top["feature"], top["mean_abs_shap"], color="steelblue")
    ax.set_xlabel("mean(|SHAP|)")
    ax.set_title("ex08 SHAP 重要度 Top40")
    fig.tight_layout()
    fig.savefig(EXP_DIR / "shap_importance.png", dpi=150)
    plt.close()
    print(f"→ 重要度バー: {EXP_DIR / 'shap_importance.png'}")

    print("\n--- グループ別 SHAP 寄与 ---")
    groups = {
        "馬の過去成績": [
            "horse_avg_rank", "horse_top3_rate", "horse_win_rate", "horse_ewm_rank",
            "horse_last1_rank", "horse_last3_avg_rank", "horse_last5_avg_rank",
            "horse_last3_best_rank", "horse_rank_trend", "horse_avg_agari",
            "horse_cum_prize", "log_horse_cum_prize", "horse_race_count",
            "horse_last1_agari", "horse_rank_delta_3",
        ],
        "馬の適性": [
            "horse_dist_apt", "horse_surface_apt", "horse_place_apt", "apt_combined",
            "fit_distance",
        ],
        "ex08 タイム指数代替": [
            "horse_avg_speed_index", "horse_last1_speed_index", "horse_max_speed_index",
            "race_avg_speed_index", "speed_index_vs_field",
        ],
        "ex08 ペース適応": [
            "horse_pace_adapt", "horse_pace_adapt_std",
        ],
        "ex06 PCI/着差/脚質": [
            "horse_avg_pci", "horse_last1_pci", "horse_avg_margin", "horse_last1_margin",
            "horse_pass1_avg_ratio", "horse_pass_last_avg_ratio",
            "horse_pci_delta", "horse_margin_trend",
        ],
        "騎手": [
            "jockey_win_rate", "jockey_top3_rate", "jockey_avg_rank", "jockey_rides",
            "jockey_surface_win_rate", "jockey_surface_top3_rate",
            "jockey_wr_vs_field", "jockey_top3_rate_rz",
        ],
        "調教師": [
            "trainer_win_rate", "trainer_top3_rate", "trainer_avg_rank",
            "trainer_total_prize", "trainer_wr_vs_field",
        ],
        "騎手×馬・調教師": [
            "jt_combo_count", "jt_combo_top3_rate",
            "jh_combo_count", "jh_combo_top3_rate",
            "horse_skill_x_jockey",
        ],
        "TE (血統・場・性年齢・馬主)": [
            "sire_te", "dam_sire_te", "place_te", "jockey_te", "sex_age_te",
            "surface_grade_te", "owner_te",
        ],
        "クラス・間隔": [
            "grade_level", "race_interval", "class_jump", "class_vs_avg",
            "is_fresh", "is_quick_back", "interval_penalty", "class_ability_gap",
        ],
        "レース内相対": [
            "n_runners", "weight_load_diff", "weight_vs_field",
            "horse_rank_vs_field", "horse_ewm_rank_rz", "horse_top3_rate_rz",
            "horse_cum_prize_rz", "horse_avg_rank_rz",
        ],
        "基本情報": [
            "馬番", "斤量", "weight_kg", "weight_diff", "age", "distance", "log_distance",
            "weight_carry_diff", "sex", "surface", "going", "weather", "grade",
        ],
    }

    feat_to_idx = {f: i for i, f in enumerate(feature_names)}
    group_totals = []
    for gname, feats in groups.items():
        idxs = [feat_to_idx[f] for f in feats if f in feat_to_idx]
        total = float(np.abs(shap_values[:, idxs]).mean(axis=0).sum())
        group_totals.append((gname, total, len(idxs)))

    group_totals.sort(key=lambda x: -x[1])
    print(f"  {'グループ':30s} {'sum mean|SHAP|':>15s} {'特徴数':>6s}")
    for g, t, n in group_totals:
        print(f"  {g:30s} {t:>15.4f} {n:>6}")

    print("\n完了!")


if __name__ == "__main__":
    main()
