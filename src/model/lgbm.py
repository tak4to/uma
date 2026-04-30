"""LightGBM による競馬予想モデル"""

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    log_loss,
    roc_auc_score,
)


DEFAULT_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "seed": 42,
}

TUNED_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.02,
    "num_leaves": 63,
    "max_depth": 8,
    "min_child_samples": 10,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 3,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "scale_pos_weight": 3.5,
    "verbose": -1,
    "seed": 42,
}


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    cat_cols: list[str] | None = None,
    params: dict | None = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
) -> lgb.Booster:
    """LightGBM モデルを学習して返す"""
    if params is None:
        params = DEFAULT_PARAMS.copy()

    dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_cols or "auto")

    valid_sets = [dtrain]
    valid_names = ["train"]
    callbacks = [lgb.log_evaluation(100)]

    if X_val is not None and y_val is not None:
        dval = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_cols or "auto")
        valid_sets.append(dval)
        valid_names.append("valid")
        callbacks.append(lgb.early_stopping(early_stopping_rounds))

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    return model


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """F1スコアを最大化する閾値を探索する"""
    from sklearn.metrics import f1_score

    best_th, best_f1 = 0.5, 0.0
    for th in np.arange(0.10, 0.70, 0.01):
        f1 = f1_score(y_true, (y_prob >= th).astype(int))
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    return best_th


def evaluate_model(
    model: lgb.Booster,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
    threshold: float | None = None,
) -> dict:
    """テストデータで評価し、結果を辞書で返す"""
    y_prob = model.predict(X_test)

    if threshold is None:
        threshold = find_optimal_threshold(y_test.values, y_prob)

    y_pred = (y_prob >= threshold).astype(int)

    results = {
        "logloss": log_loss(y_test, y_prob),
        "auc": roc_auc_score(y_test, y_prob),
        "accuracy": accuracy_score(y_test, y_pred),
        "threshold": threshold,
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    # レース単位の的中率
    eval_df = meta_test.copy()
    eval_df["pred_prob"] = y_prob
    eval_df["pred_top3"] = y_pred
    eval_df["actual_top3"] = y_test.values

    race_results = []
    for race_id, group in eval_df.groupby("race_id"):
        # 予測確率上位3頭
        pred_top3_horses = group.nlargest(3, "pred_prob")
        actual_top3_horses = group[group["actual_top3"] == 1]
        actual_top3_names = set(actual_top3_horses["馬名"])
        pred_top3_names = set(pred_top3_horses["馬名"])

        hit = len(pred_top3_names & actual_top3_names)
        race_results.append(
            {
                "race_id": race_id,
                "hit_count": hit,
                "perfect": hit == 3,
                "at_least_2": hit >= 2,
                "at_least_1": hit >= 1,
            }
        )

    race_df = pd.DataFrame(race_results)
    results["race_level"] = {
        "total_races": len(race_df),
        "perfect_rate": race_df["perfect"].mean(),
        "at_least_2_rate": race_df["at_least_2"].mean(),
        "at_least_1_rate": race_df["at_least_1"].mean(),
        "avg_hit": race_df["hit_count"].mean(),
    }

    # 単勝回収率 (予測1位の馬を買った場合)
    recovery_results = []
    for race_id, group in eval_df.groupby("race_id"):
        pred_winner = group.nlargest(1, "pred_prob").iloc[0]
        actual_rank = pred_winner["着順"]
        odds = pred_winner["単勝"]
        payout = odds * 100 if actual_rank == 1 else 0
        recovery_results.append({"race_id": race_id, "invest": 100, "payout": payout})

    recovery_df = pd.DataFrame(recovery_results)
    total_invest = recovery_df["invest"].sum()
    total_payout = recovery_df["payout"].sum()
    results["recovery"] = {
        "total_invest": total_invest,
        "total_payout": total_payout,
        "recovery_rate": total_payout / total_invest * 100 if total_invest > 0 else 0,
    }

    return results


def save_model(model: lgb.Booster, path: str):
    """モデルを保存"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: str) -> lgb.Booster:
    """モデルを読み込み"""
    with open(path, "rb") as f:
        return pickle.load(f)
