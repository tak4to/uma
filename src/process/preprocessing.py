"""競馬予想モデル用の前処理モジュール"""

import re

import numpy as np
import pandas as pd


def load_data(data_dir: str = "data") -> dict[str, pd.DataFrame]:
    """全データを読み込んで辞書で返す"""
    dfs = {}
    for name in [
        "races",
        "race_results",
        "horse_pedigree",
        "jockey_stats",
        "trainer_stats",
    ]:
        dfs[name] = pd.read_parquet(f"{data_dir}/{name}.parquet")
    return dfs


def _parse_weight(s: str) -> tuple[float, float]:
    """'458(-4)' -> (458.0, -4.0)"""
    m = re.match(r"(\d+)\(([+-]?\d+)\)", str(s))
    if m:
        return float(m.group(1)), float(m.group(2))
    return np.nan, np.nan


def _time_to_sec(t: str) -> float:
    """'2:04.1' -> 124.1"""
    try:
        parts = str(t).split(":")
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
    except (ValueError, TypeError):
        pass
    return np.nan


def _extract_sire_name(raw: str) -> str:
    """血統の生テキストから種牡馬名だけを抽出する"""
    if pd.isna(raw):
        return "unknown"
    m = re.match(r"^([^\d\[]+)", str(raw))
    return m.group(1).strip() if m else "unknown"


def build_jockey_features(jockey_stats: pd.DataFrame) -> pd.DataFrame:
    """騎手の過去成績から特徴量を作成する"""
    df = jockey_stats.copy()
    df["着順"] = pd.to_numeric(df["着順"], errors="coerce")
    df["賞金(万円)"] = pd.to_numeric(df["賞金(万円)"], errors="coerce")

    stats = df.groupby("jockey_id").agg(
        jockey_rides=("着順", "count"),
        jockey_wins=("着順", lambda x: (x == 1).sum()),
        jockey_top3=("着順", lambda x: (x <= 3).sum()),
        jockey_avg_rank=("着順", "mean"),
        jockey_total_prize=("賞金(万円)", "sum"),
    )
    stats["jockey_win_rate"] = stats["jockey_wins"] / stats["jockey_rides"]
    stats["jockey_top3_rate"] = stats["jockey_top3"] / stats["jockey_rides"]
    return stats.reset_index()


def build_trainer_features(trainer_stats: pd.DataFrame) -> pd.DataFrame:
    """調教師の過去成績から特徴量を作成する"""
    df = trainer_stats.copy()
    df["着順"] = pd.to_numeric(df["着順"], errors="coerce")
    df["賞金(万円)"] = pd.to_numeric(df["賞金(万円)"], errors="coerce")

    stats = df.groupby("trainer_id").agg(
        trainer_entries=("着順", "count"),
        trainer_wins=("着順", lambda x: (x == 1).sum()),
        trainer_top3=("着順", lambda x: (x <= 3).sum()),
        trainer_avg_rank=("着順", "mean"),
        trainer_total_prize=("賞金(万円)", "sum"),
    )
    stats["trainer_win_rate"] = stats["trainer_wins"] / stats["trainer_entries"]
    stats["trainer_top3_rate"] = stats["trainer_top3"] / stats["trainer_entries"]
    return stats.reset_index()


def build_horse_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """馬ごとの過去成績を時系列リーク無しで構築する。

    各行について、その馬のそのレース以前の成績のみを使って特徴量を計算する。
    """
    df = df.sort_values("date").reset_index(drop=True)

    # expanding で累積統計を計算
    horse_groups = df.groupby("horse_id")

    # 累積出走数 (自分を含まないので shift)
    df["horse_race_count"] = horse_groups.cumcount()

    # 累積勝利数
    df["_win"] = (df["着順"] == 1).astype(float)
    df["_top3"] = (df["着順"] <= 3).astype(float)
    df["horse_cum_wins"] = horse_groups["_win"].cumsum().shift(1).fillna(0)
    df["horse_cum_top3"] = horse_groups["_top3"].cumsum().shift(1).fillna(0)

    # 累積平均着順
    df["horse_cum_rank_sum"] = horse_groups["着順"].cumsum().shift(1)
    df["horse_avg_rank"] = df["horse_cum_rank_sum"] / df["horse_race_count"].replace(0, np.nan)

    # 勝率・複勝率
    df["horse_win_rate"] = df["horse_cum_wins"] / df["horse_race_count"].replace(0, np.nan)
    df["horse_top3_rate"] = df["horse_cum_top3"] / df["horse_race_count"].replace(0, np.nan)

    # 直近3走の平均着順
    df["horse_last3_avg_rank"] = horse_groups["着順"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )

    # 累積平均上り
    df["horse_avg_agari"] = horse_groups["上り"].transform(
        lambda x: x.shift(1).expanding().mean()
    )

    # 累積賞金
    df["horse_cum_prize"] = horse_groups["賞金_num"].cumsum().shift(1).fillna(0)

    # 直近1走の着順
    df["horse_last1_rank"] = horse_groups["着順"].shift(1)

    # 直近5走の平均着順
    df["horse_last5_avg_rank"] = horse_groups["着順"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )

    # 前走からの着順変化トレンド (改善してるか)
    df["horse_rank_trend"] = horse_groups["着順"].transform(
        lambda x: x.shift(1) - x.shift(2)
    )

    # 直近3走の最高着順
    df["horse_last3_best_rank"] = horse_groups["着順"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).min()
    )

    # クリーンアップ
    df.drop(columns=["_win", "_top3", "horse_cum_rank_sum"], inplace=True)

    return df


def build_race_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """レース内での相対的な特徴量を追加する"""
    race_groups = df.groupby("race_id")

    # 出走頭数
    df["n_runners"] = race_groups["馬番"].transform("count")

    # レース内のオッズ順位比率 (0~1)
    df["odds_rank_ratio"] = df["人気"] / df["n_runners"]

    # レース内でのオッズの偏差値的な指標
    df["odds_log"] = np.log1p(df["単勝"])
    df["odds_log_mean"] = race_groups["odds_log"].transform("mean")
    df["odds_log_std"] = race_groups["odds_log"].transform("std").replace(0, 1)
    df["odds_zscore"] = (df["odds_log"] - df["odds_log_mean"]) / df["odds_log_std"]

    # 馬番の相対位置 (内枠/外枠)
    df["post_position_ratio"] = df["馬番"] / df["n_runners"]

    # 斤量のレース内偏差
    df["weight_load_mean"] = race_groups["斤量"].transform("mean")
    df["weight_load_diff"] = df["斤量"] - df["weight_load_mean"]

    df.drop(columns=["odds_log", "odds_log_mean", "odds_log_std", "weight_load_mean"], inplace=True)

    return df


def build_horse_aptitude_features(df: pd.DataFrame) -> pd.DataFrame:
    """馬の距離・コース・競馬場の適性をリークなしで構築する"""
    df = df.sort_values("date").reset_index(drop=True)

    # 距離カテゴリ (短距離/マイル/中距離/長距離)
    df["dist_cat"] = pd.cut(
        df["distance"],
        bins=[0, 1400, 1800, 2200, 9999],
        labels=["sprint", "mile", "middle", "long"],
    )

    # 馬×距離カテゴリごとの過去平均着順
    for cat in ["sprint", "mile", "middle", "long"]:
        mask = df["dist_cat"] == cat
        col_name = f"horse_dist_{cat}_avg"
        df[col_name] = np.nan
        if mask.any():
            sub = df.loc[mask].copy()
            sub[col_name] = sub.groupby("horse_id")["着順"].transform(
                lambda x: x.shift(1).expanding().mean()
            )
            df.loc[mask, col_name] = sub[col_name]

    # 馬×コース種別 (芝/ダ) ごとの過去平均着順
    for surf in df["surface"].dropna().unique():
        mask = df["surface"] == surf
        col_name = f"horse_surface_{surf}_avg"
        df[col_name] = np.nan
        if mask.any():
            sub = df.loc[mask].copy()
            sub[col_name] = sub.groupby("horse_id")["着順"].transform(
                lambda x: x.shift(1).expanding().mean()
            )
            df.loc[mask, col_name] = sub[col_name]

    # 現在の距離カテゴリでの適性 (1列にまとめる)
    df["horse_dist_apt"] = np.nan
    for cat in ["sprint", "mile", "middle", "long"]:
        mask = df["dist_cat"] == cat
        df.loc[mask, "horse_dist_apt"] = df.loc[mask, f"horse_dist_{cat}_avg"]

    # 現在のコース種別での適性 (1列にまとめる)
    df["horse_surface_apt"] = np.nan
    for surf in df["surface"].dropna().unique():
        mask = df["surface"] == surf
        df.loc[mask, "horse_surface_apt"] = df.loc[mask, f"horse_surface_{surf}_avg"]

    # 距離・コース別の中間列を削除 (apt は残す)
    drop_cols = [c for c in df.columns
                 if (c.startswith("horse_dist_") and c.endswith("_avg"))
                 or (c.startswith("horse_surface_") and c.endswith("_avg"))]
    df.drop(columns=drop_cols, errors="ignore", inplace=True)
    df.drop(columns=["dist_cat"], inplace=True)

    return df


def build_target_encoding(
    df: pd.DataFrame, col: str, target: str, alpha: float = 10.0
) -> pd.Series:
    """リークなしのターゲットエンコーディング (expanding + smoothing)"""
    df = df.sort_values("date").reset_index(drop=True)
    global_mean = df[target].mean()

    groups = df.groupby(col)
    cum_sum = groups[target].cumsum() - df[target]
    cum_count = groups.cumcount()

    smoothed = (cum_sum + alpha * global_mean) / (cum_count + alpha)
    smoothed[cum_count == 0] = global_mean

    return smoothed


_GRADE_LEVEL = {"OP": 1, "L": 2, "G3": 3, "G2": 4, "G1": 5}


def build_class_features(df: pd.DataFrame) -> pd.DataFrame:
    """クラス昇降・レース間隔などの特徴量を追加する"""
    df = df.sort_values("date").reset_index(drop=True)
    horse_groups = df.groupby("horse_id")

    # グレードの数値化
    df["grade_level"] = df["grade"].map(_GRADE_LEVEL).fillna(0).astype(int)

    # レース間隔 (日数)
    df["race_interval"] = horse_groups["date"].diff().dt.days

    # クラス昇降 (現在のグレード - 前走のグレード)
    df["prev_grade_level"] = horse_groups["grade_level"].shift(1)
    df["class_jump"] = df["grade_level"] - df["prev_grade_level"]

    # 馬の平均出走クラス
    df["horse_avg_class"] = horse_groups["grade_level"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    # 現レースとの差 (大きいほど格上挑戦)
    df["class_vs_avg"] = df["grade_level"] - df["horse_avg_class"]

    # 休養明けフラグ (60日以上)
    df["is_fresh"] = (df["race_interval"] > 60).astype(float)
    df["is_fresh"] = df["is_fresh"].fillna(1.0)  # 初出走は休養明け扱い

    # 連闘フラグ (中1週以内)
    df["is_quick_back"] = (df["race_interval"] <= 10).astype(float)

    df.drop(columns=["prev_grade_level"], inplace=True)

    return df


def build_horse_place_aptitude(df: pd.DataFrame) -> pd.DataFrame:
    """馬の競馬場別適性をリークなしで構築する"""
    df = df.sort_values("date").reset_index(drop=True)

    # 馬×競馬場ごとの過去平均着順
    place_apt_list = []
    for place in df["place"].dropna().unique():
        if place == "":
            continue
        mask = df["place"] == place
        sub = df.loc[mask].copy()
        sub["_apt"] = sub.groupby("horse_id")["着順"].transform(
            lambda x: x.shift(1).expanding().mean()
        )
        place_apt_list.append(sub[["_apt"]])

    if place_apt_list:
        combined = pd.concat(place_apt_list)
        df["horse_place_apt"] = combined["_apt"]
    else:
        df["horse_place_apt"] = np.nan

    return df


def build_horse_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """馬の勢い (直近走の指数加重平均) を構築する"""
    df = df.sort_values("date").reset_index(drop=True)
    horse_groups = df.groupby("horse_id")

    # 指数加重: 直近走ほど重視 (halflife=2走)
    df["horse_ewm_rank"] = horse_groups["着順"].transform(
        lambda x: x.shift(1).ewm(halflife=2, min_periods=1).mean()
    )

    # 前走の上りタイム
    df["horse_last1_agari"] = horse_groups["上り"].shift(1)

    # 前走との斤量差
    df["weight_carry_diff"] = df["斤量"] - horse_groups["斤量"].shift(1)

    return df


def build_jockey_trainer_combo(df: pd.DataFrame) -> pd.DataFrame:
    """騎手×調教師の組み合わせ成績"""
    df = df.sort_values("date").reset_index(drop=True)

    combo = df.groupby(["jockey_id", "trainer_id"])
    df["jt_combo_count"] = combo.cumcount()
    df["_jt_top3"] = (df["着順"] <= 3).astype(float)
    df["jt_combo_top3"] = combo["_jt_top3"].cumsum().shift(1).fillna(0)

    # 組み合わせ複勝率
    df["jt_combo_top3_rate"] = df["jt_combo_top3"] / df["jt_combo_count"].replace(0, np.nan)

    df.drop(columns=["_jt_top3", "jt_combo_top3"], inplace=True)

    return df


_MARGIN_MAP = {
    "同着": 0.0,
    "ハナ": 0.05,
    "アタマ": 0.10,
    "クビ": 0.20,
    "大差": 3.0,
}


def _parse_margin(s: str) -> float:
    """着差文字列を秒換算する (1馬身 ≒ 0.2秒)"""
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if not s:
        return np.nan
    if s in _MARGIN_MAP:
        return _MARGIN_MAP[s]
    # "1.3/4" = 1 + 3/4 = 1.75馬身 のような分数表記
    m = re.match(r"^(\d+)\.(\d)/(\d)$", s)
    if m:
        whole = int(m.group(1))
        num = int(m.group(2))
        den = int(m.group(3))
        return (whole + num / den) * 0.2
    # "3/4", "1/2" のような分数のみ
    m = re.match(r"^(\d)/(\d)$", s)
    if m:
        return int(m.group(1)) / int(m.group(2)) * 0.2
    # 純粋な数値 (馬身)
    try:
        return float(s) * 0.2
    except ValueError:
        return np.nan


def build_horse_pci(df: pd.DataFrame) -> pd.DataFrame:
    """PCI (Pace Change Index) — 馬の脚質指標

    PCI = (上り3F / (time_sec × 600 / distance)) × 100
    < 100 = 差し/追込型 (後半速い)
    > 100 = 先行/逃げ型 (後半失速)
    """
    df = df.sort_values("date").reset_index(drop=True)

    avg_3f = df["time_sec"] * 600.0 / df["distance"]
    df["pci"] = df["上り"] / avg_3f.replace(0, np.nan) * 100.0

    horse_groups = df.groupby("horse_id")
    df["horse_avg_pci"] = horse_groups["pci"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df["horse_last1_pci"] = horse_groups["pci"].shift(1)

    return df


def build_horse_margin(df: pd.DataFrame) -> pd.DataFrame:
    """着差 (勝ち馬からのタイム差) の馬別過去平均"""
    df = df.sort_values("date").reset_index(drop=True)

    df["margin_sec"] = df["着差"].apply(_parse_margin)

    horse_groups = df.groupby("horse_id")
    df["horse_avg_margin"] = horse_groups["margin_sec"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df["horse_last1_margin"] = horse_groups["margin_sec"].shift(1)

    return df


def build_running_style(df: pd.DataFrame) -> pd.DataFrame:
    """脚質 (通過順位ベース) — 馬別の平均ポジション"""
    df = df.sort_values("date").reset_index(drop=True)

    df["pass1_ratio"] = df["pass_1"] / df["n_runners"].replace(0, np.nan)
    df["pass_last_ratio"] = df["pass_last"] / df["n_runners"].replace(0, np.nan)

    horse_groups = df.groupby("horse_id")
    df["horse_pass1_avg_ratio"] = horse_groups["pass1_ratio"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df["horse_pass_last_avg_ratio"] = horse_groups["pass_last_ratio"].transform(
        lambda x: x.shift(1).expanding().mean()
    )

    return df


def build_jockey_horse_combo(df: pd.DataFrame) -> pd.DataFrame:
    """騎手×馬の相性"""
    df = df.sort_values("date").reset_index(drop=True)

    combo = df.groupby(["jockey_id", "horse_id"])
    df["jh_combo_count"] = combo.cumcount()
    df["_jh_top3"] = (df["着順"] <= 3).astype(float)
    df["jh_combo_top3"] = combo["_jh_top3"].cumsum().shift(1).fillna(0)
    df["jh_combo_top3_rate"] = df["jh_combo_top3"] / df["jh_combo_count"].replace(0, np.nan)

    df.drop(columns=["_jh_top3", "jh_combo_top3"], inplace=True)
    return df


def build_speed_index(df: pd.DataFrame) -> pd.DataFrame:
    """タイム指数の代替: 距離×馬場×コース別の time_sec z-score の過去平均

    馬場差・距離差を補正した「絶対的な走破能力」を表す。
    リーク防止: 自分の行を含まない expanding mean/std で時系列に計算
    """
    df = df.sort_values("date").reset_index(drop=True)

    df["_dist_grp"] = (
        df["distance"].astype(str) + "_" +
        df["surface"].astype(str) + "_" +
        df["going"].astype(str)
    )

    # 同条件内の累積 (自分を除く) mean/std をリークなしで計算
    dist_grp = df.groupby("_dist_grp")["time_sec"]
    df["_time_cum_sum"] = dist_grp.cumsum() - df["time_sec"]
    df["_time_cum_ssq"] = dist_grp.transform(lambda x: x.pow(2).cumsum()) - df["time_sec"].pow(2)
    df["_time_cum_cnt"] = dist_grp.cumcount()  # 0,1,2,... 自分を含まないカウント

    df["_time_mean"] = df["_time_cum_sum"] / df["_time_cum_cnt"].replace(0, np.nan)
    # Var = E[X^2] - E[X]^2 (累積 ssq ベース)
    df["_time_var"] = (
        df["_time_cum_ssq"] / df["_time_cum_cnt"].replace(0, np.nan)
        - df["_time_mean"] ** 2
    ).clip(lower=0)
    df["_time_std"] = df["_time_var"].pow(0.5).replace(0, 1)

    # 速いほど良い → 符号反転
    # 参照レース数が 5 未満のグループは NaN (std 不安定による発散防止)
    df["time_speed_index"] = -(df["time_sec"] - df["_time_mean"]) / df["_time_std"]
    df["time_speed_index"] = df["time_speed_index"].where(df["_time_cum_cnt"] >= 5)

    horse_groups = df.groupby("horse_id")
    df["horse_avg_speed_index"] = horse_groups["time_speed_index"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df["horse_last1_speed_index"] = horse_groups["time_speed_index"].shift(1)
    df["horse_max_speed_index"] = horse_groups["time_speed_index"].transform(
        lambda x: x.shift(1).expanding().max()
    )

    df.drop(
        columns=["_dist_grp", "_time_cum_sum", "_time_cum_ssq", "_time_cum_cnt",
                 "_time_mean", "_time_var", "_time_std", "time_speed_index"],
        inplace=True,
    )
    return df


def build_pace_features(df: pd.DataFrame) -> pd.DataFrame:
    """ペース指標: レース内での上り相対偏差から脚質適応を測る"""
    df = df.sort_values("date").reset_index(drop=True)

    # 当該レースの上り平均・std
    race_grp = df.groupby("race_id")["上り"]
    df["_race_agari_mean"] = race_grp.transform("mean")
    df["_race_agari_std"] = race_grp.transform("std").replace(0, 1)

    # 個々の馬の上り相対偏差 (小さいほど後半速い=差し脚あり)
    df["agari_z_in_race"] = (df["上り"] - df["_race_agari_mean"]) / df["_race_agari_std"]

    # 馬の過去ペース適応 (差し脚の安定性)
    horse_groups = df.groupby("horse_id")
    df["horse_pace_adapt"] = horse_groups["agari_z_in_race"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    df["horse_pace_adapt_std"] = horse_groups["agari_z_in_race"].transform(
        lambda x: x.shift(1).expanding().std()
    )

    df.drop(columns=["_race_agari_mean", "_race_agari_std", "agari_z_in_race"], inplace=True)
    return df


def build_race_inner_zscore(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """レース内での各特徴量を z-score 正規化する (レース横断バイアス除去)"""
    race_groups = df.groupby("race_id")
    for col in cols:
        if col not in df.columns:
            continue
        mean = race_groups[col].transform("mean")
        std = race_groups[col].transform("std").replace(0, 1)
        df[f"{col}_rz"] = (df[col] - mean) / std
    return df


def build_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """EDA で上位だった特徴量の相互作用を構築する"""
    # 騎手能力 × 馬能力 (EDA 上位同士の積)
    df["horse_skill_x_jockey"] = (
        (-df["horse_ewm_rank"].fillna(10)) * df["jockey_top3_rate"].fillna(0)
    )

    # 総合適性スコア (距離・コース・競馬場)
    df["apt_combined"] = (
        df["horse_surface_apt"].fillna(df["horse_surface_apt"].median()) +
        df["horse_dist_apt"].fillna(df["horse_dist_apt"].median()) +
        df["horse_place_apt"].fillna(df["horse_place_apt"].median())
    )

    # 格上挑戦×能力 (高能力馬が格上に挑む場合に上昇)
    df["class_ability_gap"] = (
        df["class_vs_avg"].fillna(0) * df["horse_top3_rate"].fillna(0)
    )

    # 距離×距離適性の適合度
    df["fit_distance"] = (
        df["horse_dist_apt"].fillna(df["horse_dist_apt"].median()) *
        np.log(df["distance"].replace(0, np.nan))
    )

    # 理想間隔 (28日) からの乖離 (連闘・長期休養ペナルティ)
    df["interval_penalty"] = (df["race_interval"].fillna(28) - 28).abs()

    return df


def build_momentum_delta(df: pd.DataFrame) -> pd.DataFrame:
    """直近 vs 過去平均の差分 (トレンド系) を構築する"""
    df = df.sort_values("date").reset_index(drop=True)

    # 着順モメンタム: 直近3走 vs 直近5走
    df["horse_rank_delta_3"] = (
        df["horse_last3_avg_rank"].fillna(0) - df["horse_last5_avg_rank"].fillna(0)
    )

    # 着差トレンド: 前走 vs 過去平均
    df["horse_margin_trend"] = (
        df["horse_last1_margin"].fillna(0) - df["horse_avg_margin"].fillna(0)
    )

    # PCI トレンド: 前走 vs 過去平均
    df["horse_pci_delta"] = (
        df["horse_last1_pci"].fillna(100) - df["horse_avg_pci"].fillna(100)
    )

    return df


def build_race_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """レースの品質指標を追加する"""
    race_groups = df.groupby("race_id")

    # レース内の平均騎手勝率 (フィールド強度)
    df["race_avg_jockey_wr"] = race_groups["jockey_win_rate"].transform("mean")
    df["jockey_wr_vs_field"] = df["jockey_win_rate"] - df["race_avg_jockey_wr"]

    # レース内の平均調教師勝率
    df["race_avg_trainer_wr"] = race_groups["trainer_win_rate"].transform("mean")
    df["trainer_wr_vs_field"] = df["trainer_win_rate"] - df["race_avg_trainer_wr"]

    # レース内の平均馬体重
    df["race_avg_weight"] = race_groups["weight_kg"].transform("mean")
    df["weight_vs_field"] = df["weight_kg"] - df["race_avg_weight"]

    # レース内の馬の過去平均着順の平均 (フィールド強度)
    df["race_avg_horse_rank"] = race_groups["horse_avg_rank"].transform("mean")
    df["horse_rank_vs_field"] = df["horse_avg_rank"] - df["race_avg_horse_rank"]

    df.drop(
        columns=["race_avg_jockey_wr", "race_avg_trainer_wr", "race_avg_weight", "race_avg_horse_rank"],
        inplace=True,
    )

    return df


def build_jockey_surface_features(jockey_stats: pd.DataFrame) -> pd.DataFrame:
    """騎手のコース種別ごとの成績"""
    df = jockey_stats.copy()
    df["着順"] = pd.to_numeric(df["着順"], errors="coerce")

    # 距離からコース種別を判定
    df["_surface"] = df["距離"].str[0]  # "芝1800" -> "芝", "ダ1800" -> "ダ"

    stats = df.groupby(["jockey_id", "_surface"]).agg(
        jockey_surface_rides=("着順", "count"),
        jockey_surface_wins=("着順", lambda x: (x == 1).sum()),
        jockey_surface_top3=("着順", lambda x: (x <= 3).sum()),
    )
    stats["jockey_surface_win_rate"] = stats["jockey_surface_wins"] / stats["jockey_surface_rides"]
    stats["jockey_surface_top3_rate"] = stats["jockey_surface_top3"] / stats["jockey_surface_rides"]
    return stats.reset_index().rename(columns={"_surface": "surface"})


def build_horse_extra_history(
    jockey_stats: pd.DataFrame,
    trainer_stats: pd.DataFrame,
) -> pd.DataFrame:
    """騎手/調教師の成績データから馬名ベースの過去成績を構築する"""
    all_races = pd.concat([
        jockey_stats[["馬名", "日付", "着順", "距離", "馬場", "上り", "賞金(万円)"]],
        trainer_stats[["馬名", "日付", "着順", "距離", "馬場", "上り", "賞金(万円)"]],
    ]).drop_duplicates(subset=["馬名", "日付", "着順"])

    all_races["着順"] = pd.to_numeric(all_races["着順"], errors="coerce")
    all_races["上り"] = pd.to_numeric(all_races["上り"], errors="coerce")
    all_races["賞金(万円)"] = pd.to_numeric(all_races["賞金(万円)"], errors="coerce").fillna(0)
    all_races["日付"] = pd.to_datetime(all_races["日付"], errors="coerce")

    # コース種別
    all_races["_surface"] = all_races["距離"].str[0]

    stats = all_races.groupby("馬名").agg(
        extra_race_count=("着順", "count"),
        extra_wins=("着順", lambda x: (x == 1).sum()),
        extra_top3=("着順", lambda x: (x <= 3).sum()),
        extra_avg_rank=("着順", "mean"),
        extra_avg_agari=("上り", "mean"),
        extra_total_prize=("賞金(万円)", "sum"),
    )
    stats["extra_win_rate"] = stats["extra_wins"] / stats["extra_race_count"]
    stats["extra_top3_rate"] = stats["extra_top3"] / stats["extra_race_count"]

    # 直近3走
    recent = all_races.sort_values("日付").groupby("馬名").tail(3)
    recent_stats = recent.groupby("馬名").agg(
        extra_last3_avg_rank=("着順", "mean"),
        extra_last3_best_rank=("着順", "min"),
    )
    stats = stats.join(recent_stats)

    return stats.reset_index()


def build_features(data_dir: str = "data") -> pd.DataFrame:
    """全データを結合し特徴量を生成したDataFrameを返す"""
    dfs = load_data(data_dir)

    races = dfs["races"].copy()
    results = dfs["race_results"].copy()
    pedigree = dfs["horse_pedigree"].copy()

    # --- races 前処理 ---
    # date列の補完
    if "date" in races.columns:
        races["date"] = pd.to_datetime(races["date"], errors="coerce")
    else:
        races["date"] = pd.NaT

    # date が NaT のレースは race_id から近似日付を生成
    # race_id format: YYYYJJDDRRNN → JJ=場, DD=回, RR=日目
    missing_date = races["date"].isna()
    if missing_date.any():
        rid = races.loc[missing_date, "race_id"].astype(str)
        year = rid.str[:4].astype(int)
        # race_id の数値ソートで近似的な時系列順を保持
        # 開催回(DD)*10 + 日目(RR) で月内の相対位置を推定
        kai = rid.str[6:8].astype(int)
        nichi = rid.str[8:10].astype(int)
        approx_month = np.clip(kai * 2, 1, 12)
        approx_day = np.clip(nichi * 2, 1, 28)
        races.loc[missing_date, "date"] = pd.to_datetime(
            year.astype(str) + "-" + approx_month.astype(str).str.zfill(2)
            + "-" + approx_day.astype(str).str.zfill(2),
            errors="coerce",
        )

    races["year"] = races["date"].dt.year.fillna(
        races["race_id"].astype(str).str[:4].astype(int)
    ).astype(int)
    races["month"] = races["date"].dt.month

    # weather/going が列にない場合 raw_info から抽出
    if "weather" not in races.columns and "raw_info" in races.columns:
        races["weather"] = races["raw_info"].str.extract(r"天候\s*[:：]\s*(\S+)")[0]
    if "going" not in races.columns and "raw_info" in races.columns:
        races["going"] = races["raw_info"].str.extract(r"(?:芝|ダート|ダ)\s*[:：]\s*(\S+)")[0]

    # place の補完: race_id の5-6桁目が競馬場コード
    _JYO_MAP = {
        "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
        "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
    }
    if "place" not in races.columns:
        races["place"] = ""
    empty_place = (races["place"].isna()) | (races["place"] == "")
    if empty_place.any():
        jyo_code = races.loc[empty_place, "race_id"].astype(str).str[4:6]
        races.loc[empty_place, "place"] = jyo_code.map(_JYO_MAP).fillna("")

    # --- results と races を結合 ---
    merge_cols = ["race_id", "date", "year", "month", "grade", "surface", "distance", "place"]
    for col in ["weather", "going"]:
        if col in races.columns:
            merge_cols.append(col)

    df = results.drop(columns=["grade"], errors="ignore").merge(
        races[merge_cols],
        on="race_id",
        how="left",
    )

    # --- 数値変換 ---
    for col in ["着順", "枠番", "馬番", "斤量", "単勝", "人気", "上り"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["賞金_num"] = pd.to_numeric(df["賞金(万円)"], errors="coerce").fillna(0)

    # 馬体重パース
    weight_parsed = df["馬体重"].apply(_parse_weight)
    df["weight_kg"] = weight_parsed.apply(lambda x: x[0])
    df["weight_diff"] = weight_parsed.apply(lambda x: x[1])

    # タイム
    df["time_sec"] = df["タイム"].apply(_time_to_sec)

    # 性別・年齢
    df["sex"] = df["性齢"].str[0]
    df["age"] = pd.to_numeric(df["性齢"].str[1:], errors="coerce")

    # 通過順位 (1角, 最終角)
    pass_cols = df["通過"].str.split("-", expand=True)
    df["pass_1"] = pd.to_numeric(pass_cols[0], errors="coerce") if 0 in pass_cols.columns else np.nan
    if pass_cols.shape[1] >= 2:
        df["pass_last"] = pd.to_numeric(pass_cols[pass_cols.columns[-1]], errors="coerce")
    else:
        df["pass_last"] = df["pass_1"]

    # --- 血統特徴量 ---
    pedigree["sire_name"] = pedigree["sire"].apply(_extract_sire_name)
    pedigree["dam_sire_name"] = pedigree["dam_sire"].apply(_extract_sire_name)
    df = df.merge(
        pedigree[["horse_id", "sire_name", "dam_sire_name"]],
        on="horse_id",
        how="left",
    )

    # --- 騎手特徴量 ---
    jockey_feat = build_jockey_features(dfs["jockey_stats"])
    df = df.merge(jockey_feat, on="jockey_id", how="left")

    # --- 騎手×コース種別特徴量 ---
    jockey_surface_feat = build_jockey_surface_features(dfs["jockey_stats"])
    df = df.merge(jockey_surface_feat, on=["jockey_id", "surface"], how="left")

    # --- 調教師特徴量 ---
    trainer_feat = build_trainer_features(dfs["trainer_stats"])
    df = df.merge(trainer_feat, on="trainer_id", how="left")

    # --- 馬の過去成績特徴量 (リークなし) ---
    df = build_horse_history_features(df)

    # --- 馬の距離・コース適性 (リークなし) ---
    df = build_horse_aptitude_features(df)

    # --- レース内相対特徴量 ---
    df = build_race_relative_features(df)

    # --- クラス昇降・レース間隔 ---
    df = build_class_features(df)

    # --- 馬の競馬場別適性 ---
    df = build_horse_place_aptitude(df)

    # --- 馬の勢い・斤量差 ---
    df = build_horse_momentum(df)

    # --- 騎手×調教師の組み合わせ ---
    df = build_jockey_trainer_combo(df)

    # --- ex06 用: PCI・着差・脚質・騎手×馬 ---
    df = build_horse_pci(df)
    df = build_horse_margin(df)
    df = build_running_style(df)
    df = build_jockey_horse_combo(df)

    # --- ex08 用: タイム指数代替・ペース適応 ---
    df = build_speed_index(df)
    df = build_pace_features(df)

    # --- 性別×年齢 (馬性別による成長差) ---
    df["sex_age"] = df["sex"].astype(str) + "_" + df["age"].fillna(-1).astype(int).astype(str)

    # extra_history は削除: 時系列リークが発生するため。
    # 初出走馬の NaN は LightGBM に委ねる。

    # --- ターゲット ---
    df["top3"] = (df["着順"] <= 3).astype(int)
    df["win"] = (df["着順"] == 1).astype(int)

    # --- ターゲットエンコーディング (リークなし) ---
    df["sire_te"] = build_target_encoding(df, "sire_name", "top3")
    df["dam_sire_te"] = build_target_encoding(df, "dam_sire_name", "top3")
    df["place_te"] = build_target_encoding(df, "place", "top3")
    df["jockey_te"] = build_target_encoding(df, "jockey_id", "top3")
    df["horse_te"] = build_target_encoding(df, "horse_id", "top3")
    df["sex_age_te"] = build_target_encoding(df, "sex_age", "top3")

    # ex08: 馬主 TE (大手生産者・クラブの効果)
    if "馬主" in df.columns:
        df["馬主"] = df["馬主"].fillna("").astype(str)
        df["owner_te"] = build_target_encoding(df, "馬主", "top3")
    else:
        df["owner_te"] = 0.215  # 全体平均

    # --- レース品質指標 ---
    df = build_race_quality_features(df)

    # ex08: フィールド強度 (speed_index ベース)
    race_grp = df.groupby("race_id")
    df["race_avg_speed_index"] = race_grp["horse_avg_speed_index"].transform("mean")
    df["speed_index_vs_field"] = df["horse_avg_speed_index"] - df["race_avg_speed_index"]

    # --- ex07 用: 対数変換 ---
    df["log_horse_cum_prize"] = np.log1p(df["horse_cum_prize"])
    df["log_distance"] = np.log(df["distance"].replace(0, np.nan))

    # --- ex07 用: 相互作用・間隔ペナルティ ---
    df = build_interaction_features(df)

    # --- ex07 用: モメンタムデルタ ---
    df = build_momentum_delta(df)

    # --- ex07 用: レース内 z-score ---
    _rz_targets = [
        "horse_ewm_rank", "horse_top3_rate", "jockey_top3_rate",
        "horse_cum_prize", "horse_avg_rank",
    ]
    df = build_race_inner_zscore(df, _rz_targets)

    # --- ex07 用: surface×grade TE ---
    df["surface_grade"] = df["surface"].astype(str) + "_" + df["grade"].astype(str)
    df["surface_grade_te"] = build_target_encoding(df, "surface_grade", "top3")

    return df


# === ex01 互換 (ベースライン) ===
FEATURE_COLS = [
    "枠番",
    "馬番",
    "斤量",
    "単勝",
    "人気",
    "weight_kg",
    "weight_diff",
    "age",
    "distance",
    "jockey_win_rate",
    "jockey_top3_rate",
    "jockey_avg_rank",
    "trainer_win_rate",
    "trainer_top3_rate",
    "trainer_avg_rank",
]

CAT_COLS = [
    "sex",
    "surface",
    "going",
    "weather",
    "grade",
    "place",
    "sire_name",
    "dam_sire_name",
]

# === ex02 改良版 ===
FEATURE_COLS_V2 = [
    # 基本
    "枠番",
    "馬番",
    "斤量",
    "単勝",
    "人気",
    "weight_kg",
    "weight_diff",
    "age",
    "distance",
    "month",
    # 騎手
    "jockey_win_rate",
    "jockey_top3_rate",
    "jockey_avg_rank",
    "jockey_rides",
    "jockey_surface_win_rate",
    "jockey_surface_top3_rate",
    # 調教師
    "trainer_win_rate",
    "trainer_top3_rate",
    "trainer_avg_rank",
    "trainer_total_prize",
    # 馬の過去成績
    "horse_race_count",
    "horse_win_rate",
    "horse_top3_rate",
    "horse_avg_rank",
    "horse_last3_avg_rank",
    "horse_avg_agari",
    "horse_cum_prize",
    # レース内相対
    "n_runners",
    "odds_rank_ratio",
    "odds_zscore",
    "post_position_ratio",
    "weight_load_diff",
]

CAT_COLS_V2 = [
    "sex",
    "surface",
    "going",
    "weather",
    "grade",
    "place",
    "sire_name",
    "dam_sire_name",
]

# === ex04 フル特徴量 ===
FEATURE_COLS_V3 = [
    # 基本
    "枠番",
    "馬番",
    "斤量",
    "単勝",
    "人気",
    "weight_kg",
    "weight_diff",
    "age",
    "distance",
    "month",
    # 騎手
    "jockey_win_rate",
    "jockey_top3_rate",
    "jockey_avg_rank",
    "jockey_rides",
    "jockey_surface_win_rate",
    "jockey_surface_top3_rate",
    # 調教師
    "trainer_win_rate",
    "trainer_top3_rate",
    "trainer_avg_rank",
    "trainer_total_prize",
    # 馬の過去成績
    "horse_race_count",
    "horse_win_rate",
    "horse_top3_rate",
    "horse_avg_rank",
    "horse_last3_avg_rank",
    "horse_last5_avg_rank",
    "horse_last1_rank",
    "horse_last3_best_rank",
    "horse_rank_trend",
    "horse_avg_agari",
    "horse_cum_prize",
    # 馬の適性
    "horse_dist_apt",
    "horse_surface_apt",
    # レース内相対
    "n_runners",
    "odds_rank_ratio",
    "odds_zscore",
    "post_position_ratio",
    "weight_load_diff",
    # ターゲットエンコーディング
    "sire_te",
    "dam_sire_te",
    "place_te",
    # レース品質・フィールド対比
    "jockey_wr_vs_field",
    "trainer_wr_vs_field",
    "weight_vs_field",
    "horse_rank_vs_field",
]

CAT_COLS_V3 = [
    "sex",
    "surface",
    "going",
    "weather",
    "grade",
]

# === ex05 拡張特徴量 ===
FEATURE_COLS_V4 = [
    # 基本
    "枠番",
    "馬番",
    "斤量",
    "単勝",
    "人気",
    "weight_kg",
    "weight_diff",
    "age",
    "distance",
    "month",
    # 騎手
    "jockey_win_rate",
    "jockey_top3_rate",
    "jockey_avg_rank",
    "jockey_rides",
    "jockey_surface_win_rate",
    "jockey_surface_top3_rate",
    # 調教師
    "trainer_win_rate",
    "trainer_top3_rate",
    "trainer_avg_rank",
    "trainer_total_prize",
    # 馬の過去成績
    "horse_race_count",
    "horse_win_rate",
    "horse_top3_rate",
    "horse_avg_rank",
    "horse_last3_avg_rank",
    "horse_last5_avg_rank",
    "horse_last1_rank",
    "horse_last3_best_rank",
    "horse_rank_trend",
    "horse_avg_agari",
    "horse_cum_prize",
    # 馬の適性
    "horse_dist_apt",
    "horse_surface_apt",
    "horse_place_apt",
    # クラス昇降・レース間隔
    "grade_level",
    "race_interval",
    "class_jump",
    "class_vs_avg",
    "is_fresh",
    "is_quick_back",
    # 馬の勢い
    "horse_ewm_rank",
    "horse_last1_agari",
    "weight_carry_diff",
    # 騎手×調教師
    "jt_combo_count",
    "jt_combo_top3_rate",
    # レース内相対
    "n_runners",
    "odds_rank_ratio",
    "odds_zscore",
    "post_position_ratio",
    "weight_load_diff",
    # ターゲットエンコーディング
    "sire_te",
    "dam_sire_te",
    "place_te",
    "jockey_te",
    "horse_te",
    # レース品質・フィールド対比
    "jockey_wr_vs_field",
    "trainer_wr_vs_field",
    "weight_vs_field",
    "horse_rank_vs_field",
]

CAT_COLS_V4 = [
    "sex",
    "surface",
    "going",
    "weather",
    "grade",
]

# === ex06 オッズ非依存 特徴量セット ===
# FEATURE_COLS_V4 から オッズ・人気・オッズ派生 を除外し、
# PCI / 着差 / 脚質 / 騎手×馬 / 性年齢TE を追加
FEATURE_COLS_V5 = [
    # 基本 (単勝・人気を除外)
    "枠番",
    "馬番",
    "斤量",
    "weight_kg",
    "weight_diff",
    "age",
    "distance",
    "month",
    # 騎手
    "jockey_win_rate",
    "jockey_top3_rate",
    "jockey_avg_rank",
    "jockey_rides",
    "jockey_surface_win_rate",
    "jockey_surface_top3_rate",
    # 調教師
    "trainer_win_rate",
    "trainer_top3_rate",
    "trainer_avg_rank",
    "trainer_total_prize",
    # 馬の過去成績
    "horse_race_count",
    "horse_win_rate",
    "horse_top3_rate",
    "horse_avg_rank",
    "horse_last3_avg_rank",
    "horse_last5_avg_rank",
    "horse_last1_rank",
    "horse_last3_best_rank",
    "horse_rank_trend",
    "horse_avg_agari",
    "horse_cum_prize",
    # 馬の適性
    "horse_dist_apt",
    "horse_surface_apt",
    "horse_place_apt",
    # クラス昇降・レース間隔
    "grade_level",
    "race_interval",
    "class_jump",
    "class_vs_avg",
    "is_fresh",
    "is_quick_back",
    # 馬の勢い
    "horse_ewm_rank",
    "horse_last1_agari",
    "weight_carry_diff",
    # 騎手×調教師
    "jt_combo_count",
    "jt_combo_top3_rate",
    # ex06 新特徴量
    "horse_avg_pci",
    "horse_last1_pci",
    "horse_avg_margin",
    "horse_last1_margin",
    "horse_pass1_avg_ratio",
    "horse_pass_last_avg_ratio",
    "jh_combo_count",
    "jh_combo_top3_rate",
    # レース内相対 (odds_* を除外)
    "n_runners",
    "post_position_ratio",
    "weight_load_diff",
    # ターゲットエンコーディング
    "sire_te",
    "dam_sire_te",
    "place_te",
    "jockey_te",
    "horse_te",
    "sex_age_te",
    # レース品質・フィールド対比
    "jockey_wr_vs_field",
    "trainer_wr_vs_field",
    "weight_vs_field",
    "horse_rank_vs_field",
]

CAT_COLS_V5 = [
    "sex",
    "surface",
    "going",
    "weather",
    "grade",
]

# === ex07: EDA 結果に基づく改良版特徴量セット ===
# 変更点:
#   除去: 枠番, post_position_ratio, month, horse_te (低寄与・過学習リスク)
#   追加: log変換, 相互作用, モメンタムデルタ, レース内z-score, surface_grade_te
FEATURE_COLS_V6 = [
    # 基本 (枠番・month を除外)
    "馬番",
    "斤量",
    "weight_kg",
    "weight_diff",
    "age",
    "distance",
    "log_distance",
    # 騎手
    "jockey_win_rate",
    "jockey_top3_rate",
    "jockey_avg_rank",
    "jockey_rides",
    "jockey_surface_win_rate",
    "jockey_surface_top3_rate",
    # 調教師
    "trainer_win_rate",
    "trainer_top3_rate",
    "trainer_avg_rank",
    "trainer_total_prize",
    # 馬の過去成績
    "horse_race_count",
    "horse_win_rate",
    "horse_top3_rate",
    "horse_avg_rank",
    "horse_last3_avg_rank",
    "horse_last5_avg_rank",
    "horse_last1_rank",
    "horse_last3_best_rank",
    "horse_rank_trend",
    "horse_avg_agari",
    "horse_cum_prize",
    "log_horse_cum_prize",
    # 馬の適性
    "horse_dist_apt",
    "horse_surface_apt",
    "horse_place_apt",
    "apt_combined",
    # クラス昇降・レース間隔
    "grade_level",
    "race_interval",
    "class_jump",
    "class_vs_avg",
    "is_fresh",
    "is_quick_back",
    "interval_penalty",
    # 馬の勢い
    "horse_ewm_rank",
    "horse_last1_agari",
    "weight_carry_diff",
    # 騎手×調教師
    "jt_combo_count",
    "jt_combo_top3_rate",
    # ex06 時系列特徴量
    "horse_avg_pci",
    "horse_last1_pci",
    "horse_avg_margin",
    "horse_last1_margin",
    "horse_pass1_avg_ratio",
    "horse_pass_last_avg_ratio",
    "jh_combo_count",
    "jh_combo_top3_rate",
    # ex07 モメンタムデルタ
    "horse_rank_delta_3",
    "horse_margin_trend",
    "horse_pci_delta",
    # ex07 相互作用
    "horse_skill_x_jockey",
    "class_ability_gap",
    "fit_distance",
    # レース内相対
    "n_runners",
    "weight_load_diff",
    # レース内 z-score (EDA上位特徴量のレース間正規化)
    "horse_ewm_rank_rz",
    "horse_top3_rate_rz",
    "jockey_top3_rate_rz",
    "horse_cum_prize_rz",
    "horse_avg_rank_rz",
    # ターゲットエンコーディング (horse_te を除外)
    "sire_te",
    "dam_sire_te",
    "place_te",
    "jockey_te",
    "sex_age_te",
    "surface_grade_te",
    # レース品質・フィールド対比
    "jockey_wr_vs_field",
    "trainer_wr_vs_field",
    "weight_vs_field",
    "horse_rank_vs_field",
]

CAT_COLS_V6 = [
    "sex",
    "surface",
    "going",
    "weather",
    "grade",
]

# === ex08: タイム指数代替 + ペース + 馬主 + 血統補完 ===
# FEATURE_COLS_V6 から拡張:
#   追加: horse_avg_speed_index (タイム指数代替), horse_pace_adapt (ペース適応),
#         owner_te (馬主TE), speed_index_vs_field (フィールド強度差)
FEATURE_COLS_V7 = FEATURE_COLS_V6 + [
    # タイム指数代替 (距離・馬場別タイムz-score)
    "horse_avg_speed_index",
    "horse_last1_speed_index",
    "horse_max_speed_index",
    # ペース適応 (上り相対偏差の馬別平均)
    "horse_pace_adapt",
    "horse_pace_adapt_std",
    # フィールド強度 (speed_index ベース)
    "race_avg_speed_index",
    "speed_index_vs_field",
    # 馬主 TE
    "owner_te",
]

CAT_COLS_V7 = CAT_COLS_V6


def prepare_train_test(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    test_year: int = 2025,
):
    """訓練/テスト分割 + カテゴリカル変数のエンコーディング"""
    if feature_cols is None:
        feature_cols = FEATURE_COLS
    if cat_cols is None:
        cat_cols = CAT_COLS

    all_cols = feature_cols + cat_cols
    target = "top3"

    # カテゴリ変数をcategory型に変換
    for col in cat_cols:
        df[col] = df[col].astype("category")

    train_mask = df["year"] < test_year
    test_mask = df["year"] >= test_year

    X_train = df.loc[train_mask, all_cols].copy()
    y_train = df.loc[train_mask, target].copy()
    X_test = df.loc[test_mask, all_cols].copy()
    y_test = df.loc[test_mask, target].copy()

    # テストデータのメタ情報
    meta_test = df.loc[test_mask, ["race_id", "馬名", "着順", "単勝", "人気"]].copy()

    return X_train, y_train, X_test, y_test, meta_test
