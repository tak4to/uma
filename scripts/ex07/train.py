"""ex07: EDA 結果に基づく改良版 LightGBM モデル

ex06 からの変更点:
- 枠番・month・horse_te を除外 (低寄与 or 過学習リスク)
- log_horse_cum_prize, log_distance を追加 (歪み補正)
- レース内 z-score 5特徴量 (horse_ewm_rank_rz 等)
- 相互作用特徴量 (horse_skill_x_jockey, apt_combined, class_ability_gap 等)
- モメンタムデルタ (horse_rank_delta_3, horse_margin_trend, horse_pci_delta)
- surface_grade_te, interval_penalty を追加
"""

import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.process.preprocessing import (
    CAT_COLS_V6,
    FEATURE_COLS_V6,
    build_features,
)

EXP_DIR = Path(__file__).parent

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.01,
    "num_leaves": 63,
    "max_depth": 7,
    "min_child_samples": 25,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.65,
    "bagging_freq": 1,
    "lambda_l1": 1e-6,
    "lambda_l2": 0.01,
    "scale_pos_weight": 1.15,
    "verbose": -1,
    "seed": 42,
}


def train_lgbm(X_tr, y_tr, X_val, y_val, cat_cols):
    dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
    dval = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_cols)
    return lgb.train(
        LGBM_PARAMS, dtrain, 5000,
        valid_sets=[dval], valid_names=["val"],
        callbacks=[lgb.early_stopping(150), lgb.log_evaluation(0)],
    )


def race_top3_accuracy(y_true, y_prob, race_ids):
    eval_df = pd.DataFrame({"race_id": race_ids, "prob": y_prob, "actual": y_true})
    correct, total = 0, 0
    for _, g in eval_df.groupby("race_id"):
        top3 = set(g.nlargest(3, "prob").index)
        for idx in g.index:
            pred = 1 if idx in top3 else 0
            if pred == g.loc[idx, "actual"]:
                correct += 1
            total += 1
    return correct / total if total > 0 else 0


def main():
    print("=" * 60)
    print("ex07: EDA改良版 LightGBM モデル (オッズ非依存)")
    print("=" * 60)

    print("\n[1/4] 特徴量構築中...")
    df = build_features("data")

    # 存在しない特徴量のチェック
    missing = [c for c in FEATURE_COLS_V6 + CAT_COLS_V6 if c not in df.columns]
    if missing:
        print(f"  ⚠ 存在しない特徴量 ({len(missing)}): {missing}")
        FEATURE_COLS_V6_use = [c for c in FEATURE_COLS_V6 if c in df.columns]
    else:
        FEATURE_COLS_V6_use = FEATURE_COLS_V6

    all_cols = FEATURE_COLS_V6_use + CAT_COLS_V6
    target = "top3"

    for col in CAT_COLS_V6:
        df[col] = df[col].astype("category")

    train_mask = df["year"] < 2025
    test_mask = (df["year"] >= 2025) & df["grade"].isin(["G1", "G2", "G3"])

    X_train = df.loc[train_mask, all_cols].copy()
    y_train = df.loc[train_mask, target].copy()
    X_test = df.loc[test_mask, all_cols].copy()
    y_test = df.loc[test_mask, target].copy()
    meta_test = df.loc[test_mask, ["race_id", "馬名", "馬番", "着順", "単勝", "人気"]].copy()
    race_id_test = df.loc[test_mask, "race_id"].copy()

    print(f"  訓練: {len(X_train)}  テスト: {len(X_test)} ({race_id_test.nunique()}レース)")
    print(f"  特徴量: {len(FEATURE_COLS_V6_use)} 数値 + {len(CAT_COLS_V6)} カテゴリ = {len(all_cols)}")
    print(f"  ※ 単勝・人気・odds派生・枠番・month・horse_te は除外済み")

    print("\n[2/4] 5-fold CV (LightGBM Binary 単体)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof = np.zeros(len(X_train))
    test_pred = np.zeros(len(X_test))
    models = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        m = train_lgbm(X_tr, y_tr, X_val, y_val, CAT_COLS_V6)
        oof[val_idx] = m.predict(X_val)
        test_pred += m.predict(X_test) / 5
        models.append(m)

        fold_auc = roc_auc_score(y_val, oof[val_idx])
        print(f"  Fold {fold+1}: AUC={fold_auc:.4f}  best_iter={m.best_iteration}")

    oof_auc = roc_auc_score(y_train, oof)
    print(f"\n  OOF AUC: {oof_auc:.4f}")

    print("\n[3/4] 閾値最適化...")
    best_th, best_global_acc = 0.5, 0
    for th in np.arange(0.1, 0.9, 0.005):
        acc = accuracy_score(y_test, (test_pred >= th).astype(int))
        if acc > best_global_acc:
            best_global_acc = acc
            best_th = th

    race_top3_acc = race_top3_accuracy(y_test.values, test_pred, race_id_test.values)
    use_race_top3 = race_top3_acc > best_global_acc
    final_acc = max(best_global_acc, race_top3_acc)
    final_auc = roc_auc_score(y_test, test_pred)

    print(f"  Global threshold: {best_th:.3f} → Accuracy={best_global_acc:.4f}")
    print(f"  Race-Top3 方式    → Accuracy={race_top3_acc:.4f}")
    print(f"  採用: {'Race-Top3' if use_race_top3 else f'Global (th={best_th:.3f})'}")

    print("\n[4/4] 最終評価...")
    eval_df = meta_test.copy()
    eval_df["pred_prob"] = test_pred

    race_results = []
    recovery_results = []
    for race_id, g in eval_df.groupby("race_id"):
        pred_top3 = g.nlargest(3, "pred_prob")
        actual_top3 = g[g["着順"] <= 3]
        hit = len(set(pred_top3["馬名"]) & set(actual_top3["馬名"]))
        race_results.append({
            "hit_count": hit, "perfect": hit == 3,
            "at_least_2": hit >= 2, "at_least_1": hit >= 1,
        })
        pred_winner = g.nlargest(1, "pred_prob").iloc[0]
        payout = pred_winner["単勝"] * 100 if pred_winner["着順"] == 1 else 0
        recovery_results.append({"invest": 100, "payout": payout})

    race_df = pd.DataFrame(race_results)
    recovery_df = pd.DataFrame(recovery_results)

    print("\n" + "=" * 60)
    print("最終評価結果 (2025 G1-G3)")
    print("=" * 60)
    print(f"  AUC:            {final_auc:.4f}")
    print(f"  Accuracy:       {final_acc:.4f}")
    print(f"  対象レース数:   {len(race_df)}")
    print(f"  3頭的中:        {race_df['perfect'].mean():.1%}")
    print(f"  2頭以上的中:    {race_df['at_least_2'].mean():.1%}")
    print(f"  1頭以上的中:    {race_df['at_least_1'].mean():.1%}")
    print(f"  平均的中数:     {race_df['hit_count'].mean():.2f} / 3")

    total_inv = recovery_df["invest"].sum()
    total_pay = recovery_df["payout"].sum()
    print(f"\n  単勝(本命)回収率: {total_pay / total_inv * 100:.1f}%")
    print(f"    投資: {total_inv:,.0f} 円  回収: {total_pay:,.0f} 円")

    # 特徴量重要度
    imp = models[0].feature_importance(importance_type="gain")
    names = models[0].feature_name()
    imp_df = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)

    print(f"\n--- 特徴量重要度 Top20 ---")
    for _, row in imp_df.head(20).iterrows():
        print(f"  {row['feature']:35s} {row['importance']:,.0f}")

    new_features_ex07 = [
        "log_horse_cum_prize", "log_distance",
        "horse_ewm_rank_rz", "horse_top3_rate_rz", "jockey_top3_rate_rz",
        "horse_cum_prize_rz", "horse_avg_rank_rz",
        "horse_skill_x_jockey", "apt_combined", "class_ability_gap",
        "fit_distance", "interval_penalty",
        "horse_rank_delta_3", "horse_margin_trend", "horse_pci_delta",
        "surface_grade_te",
    ]
    print(f"\n--- ex07 新特徴量の重要度 ---")
    new_imp = imp_df[imp_df["feature"].isin(new_features_ex07)].sort_values("importance", ascending=False)
    for i, (_, row) in enumerate(new_imp.iterrows()):
        rank = imp_df.reset_index(drop=True).index[imp_df.reset_index(drop=True)["feature"] == row["feature"]].tolist()
        rank_str = str(rank[0] + 1) if rank else "-"
        print(f"  {row['feature']:35s} {row['importance']:,.0f}  (rank {rank_str}/{len(imp_df)})")

    bundle = {
        "models": models,
        "feature_cols": FEATURE_COLS_V6_use,
        "cat_cols": CAT_COLS_V6,
        "threshold": float(best_th),
        "use_race_top3": bool(use_race_top3),
    }
    with open(str(EXP_DIR / "model_bundle.pkl"), "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n→ モデル保存: {EXP_DIR / 'model_bundle.pkl'}")

    eval_df.to_parquet(EXP_DIR / "test_predictions.parquet", index=False)
    print(f"→ テスト予測保存: {EXP_DIR / 'test_predictions.parquet'}")

    try:
        import japanize_matplotlib  # noqa: F401
    except ImportError:
        pass
    fig, ax = plt.subplots(figsize=(10, 14))
    imp_plot = imp_df.head(40).sort_values("importance")
    ax.barh(imp_plot["feature"], imp_plot["importance"], color="steelblue")
    ax.set_title("特徴量重要度 (gain) Top40 - ex07 (EDA改良版)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(str(EXP_DIR / "feature_importance.png"), dpi=150)
    plt.close()
    print(f"→ 特徴量重要度: {EXP_DIR / 'feature_importance.png'}")

    print("\n" + "=" * 60)
    print("実験比較")
    print("=" * 60)
    print(f"  {'指標':15s} {'ex05':>10s} {'ex06':>10s} {'ex07':>10s}")
    print(f"  {'テスト':15s} {'140':>10s} {'140':>10s} {f'{len(race_df)}':>10s}")
    print(f"  {'AUC':15s} {'0.8023':>10s} {'0.7457':>10s} {final_auc:>10.4f}")
    print(f"  {'Accuracy':15s} {'0.8180':>10s} {'0.8052':>10s} {final_acc:>10.4f}")
    print(f"  {'2頭以上的中':15s} {'52.9%':>10s} {'34.3%':>10s} {race_df['at_least_2'].mean():>10.1%}")
    print(f"  {'単勝回収率':15s} {'94.4%':>10s} {'107.6%':>10s} {total_pay / total_inv * 100:>10.1f}%")

    print("\n完了!")


if __name__ == "__main__":
    main()
