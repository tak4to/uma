"""ex08: オッズ非依存 LightGBM モデルによる推論

Usage:
    uv run python scripts/ex08/inference.py --date 20251228 --race-num 11
"""

import argparse
import pickle
import shutil
import sys
import tempfile
from datetime import datetime, date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_prepartor.shutuba_scraper import (
    fetch_race_ids_by_date,
    fetch_shutuba_upcoming,
    fetch_shutuba_past,
)
from src.data_prepartor.patch_dates import fetch_race_meta
from src.process.preprocessing import build_features

EXP_DIR = Path(__file__).parent
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_JYO_MAP = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}

SHUTUBA_COL_MAP = {
    "枠": "枠番", "枠番": "枠番", "馬番": "馬番", "馬名": "馬名",
    "性齢": "性齢", "斤量": "斤量", "騎手": "騎手",
    "厩舎": "調教師", "調教師": "調教師",
    "馬体重(増減)": "馬体重", "馬体重": "馬体重",
    "オッズ": "単勝", "単勝": "単勝", "人気": "人気",
}


def normalize_entry(entry: dict) -> dict:
    return {SHUTUBA_COL_MAP.get(k, k): v for k, v in entry.items()}


_TRAINER_CACHE: dict | None = None


def fill_trainer_from_history(entries: list[dict]) -> list[dict]:
    global _TRAINER_CACHE
    if _TRAINER_CACHE is None:
        results = pd.read_parquet(DATA_DIR / "race_results.parquet")
        results = results.dropna(subset=["horse_id", "trainer_id"]).copy()
        results["_rid"] = results["race_id"].astype(str)
        results = results.sort_values("_rid", ascending=False).drop_duplicates("horse_id")
        _TRAINER_CACHE = {
            str(r["horse_id"]): (r.get("調教師"), r.get("trainer_id"))
            for _, r in results.iterrows()
        }

    for e in entries:
        if e.get("trainer_id") and e.get("調教師"):
            continue
        hid = str(e.get("horse_id", ""))
        if hid in _TRAINER_CACHE:
            tname, tid = _TRAINER_CACHE[hid]
            e.setdefault("調教師", tname)
            e.setdefault("trainer_id", tid)
    return entries


def pick_race_id(date_obj: date, race_num: int) -> tuple[str, str | None]:
    races = fetch_race_ids_by_date(date_obj)

    if not races:
        try:
            races_df = pd.read_parquet(DATA_DIR / "races.parquet")
            day_str = date_obj.strftime("%Y-%m-%d")
            races_df["date_str"] = pd.to_datetime(races_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            hist = races_df[races_df["date_str"] == day_str]
            races = [
                {"race_id": r["race_id"], "grade": r.get("grade")}
                for _, r in hist.iterrows()
            ]
        except Exception:
            races = []

    if not races:
        raise SystemExit(f"レースが見つかりません: {date_obj}")

    nn = f"{race_num:02d}"
    matches = [r for r in races if r["race_id"][-2:] == nn]
    if not matches:
        avail = sorted({int(r["race_id"][-2:]) for r in races})
        raise SystemExit(f"{date_obj} の第{race_num}Rが見つかりません。利用可能: {avail}")

    for r in matches:
        if r.get("grade") == "G1":
            return r["race_id"], r["grade"]

    if len(matches) > 1:
        print(f"⚠ 第{race_num}Rは {len(matches)} 開催あり。最初の1件を採用:")
        for r in matches:
            place = _JYO_MAP.get(r["race_id"][4:6], "?")
            print(f"   - {r['race_id']} ({place}, {r.get('grade') or '一般'})")
    return matches[0]["race_id"], matches[0].get("grade")


def predict(bundle, X: pd.DataFrame) -> np.ndarray:
    """ex08: 5-fold LightGBM Binary の単純平均 (アンサンブルなし)"""
    feature_cols = bundle["feature_cols"]
    cat_cols = bundle["cat_cols"]
    X = X[feature_cols + cat_cols].copy()
    models = bundle["models"]
    pred = np.zeros(len(X))
    for m in models:
        pred += m.predict(X) / len(models)
    return pred


def print_shutuba(target_df: pd.DataFrame, race_info: dict, race_id: str, date_obj: date, race_num: int):
    place = _JYO_MAP.get(race_id[4:6], race_info.get("place", "?"))
    race_name = race_info.get("race_name", "(不明)")
    surface = race_info.get("surface", "?")
    dist = race_info.get("distance", "?")
    weather = race_info.get("weather", "-")
    going = race_info.get("going", "-")

    print("\n" + "=" * 82)
    print(f"【{date_obj} 第{race_num}R {race_name}】  (ex08: オッズ非依存)")
    print(f" race_id={race_id}  {place}  {surface}{dist}m  天候:{weather}  馬場:{going}")
    print("=" * 82)

    print("\n--- 出走表 ---")
    header = f"{'枠':>2} {'馬番':>3} {'馬名':<14} {'性齢':>4} {'斤量':>4} {'騎手':<10} {'調教師':<12} {'馬体重':>9} {'単勝':>6} {'人気':>4}"
    print(header)
    print("-" * len(header))
    for _, row in target_df.sort_values("馬番").iterrows():
        def s(v, w):
            return "-" if pd.isna(v) else str(v)[:w]
        print(
            f"{s(row.get('枠番'), 2):>2} "
            f"{s(row.get('馬番'), 3):>3} "
            f"{s(row.get('馬名'), 14):<14} "
            f"{s(row.get('性齢'), 4):>4} "
            f"{s(row.get('斤量'), 4):>4} "
            f"{s(row.get('騎手'), 10):<10} "
            f"{s(row.get('調教師'), 12):<12} "
            f"{s(row.get('馬体重'), 9):>9} "
            f"{s(row.get('単勝'), 6):>6} "
            f"{s(row.get('人気'), 4):>4}"
        )


def print_top4(target_df: pd.DataFrame):
    print("\n--- ex08予想 (1〜4位, オッズ情報非使用) ---")
    header = f"{'順位':>4} {'馬番':>3} {'馬名':<14} {'人気':>4} {'単勝':>6} {'予測確率':>8}"
    print(header)
    print("-" * len(header))
    for i, (_, row) in enumerate(target_df.head(4).iterrows()):
        def s(v, w):
            return "-" if pd.isna(v) else str(v)[:w]
        print(
            f"{i+1:>3}位 "
            f"{s(row.get('馬番'), 3):>3} "
            f"{s(row.get('馬名'), 14):<14} "
            f"{s(row.get('人気'), 4):>4} "
            f"{s(row.get('単勝'), 6):>6} "
            f"{row['pred_prob']:>8.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description="ex08: 指定日・第Nレースを予測する (オッズ非依存)")
    parser.add_argument("--date", required=True, help="レース日 YYYYMMDD")
    parser.add_argument("--race-num", type=int, required=True, help="何レース目 (1-12)")
    parser.add_argument("--model", default=str(EXP_DIR / "model_bundle.pkl"))
    args = parser.parse_args()

    try:
        date_obj = datetime.strptime(args.date, "%Y%m%d").date()
    except ValueError:
        raise SystemExit("--date は YYYYMMDD 形式で指定してください")

    today = datetime.now().date()
    print(f"対象日: {date_obj}  今日: {today}")
    print(f"第{args.race_num}レースを予測します (ex08: オッズ非依存モデル)")

    race_id, grade = pick_race_id(date_obj, args.race_num)
    print(f"→ race_id={race_id}  grade={grade or '?'}")

    race_info, entries = {"race_id": race_id}, []
    if date_obj < today:
        try:
            race_info, entries = fetch_shutuba_past(race_id)
        except Exception as e:
            print(f"⚠ fetch_shutuba_past 失敗: {e}")

        try:
            meta = fetch_race_meta(race_id)
            if meta.get("date"):
                date_obj = datetime.strptime(meta["date"], "%Y-%m-%d").date()
            for k in ["weather", "going", "place"]:
                if not race_info.get(k) and meta.get(k):
                    race_info[k] = meta[k]
        except Exception:
            pass

    if not entries:
        race_info, entries = fetch_shutuba_upcoming(race_id)

    if not entries:
        raise SystemExit(f"出馬表取得失敗: race_id={race_id}")

    entries = fill_trainer_from_history(entries)

    if grade is None:
        grade = race_info.get("grade") or "OP"
    race_info["place"] = _JYO_MAP.get(race_id[4:6], race_info.get("place", ""))

    print(f"→ {race_info.get('race_name', '')}  出走頭数={len(entries)}")

    races_df = pd.read_parquet(DATA_DIR / "races.parquet")
    results_df = pd.read_parquet(DATA_DIR / "race_results.parquet")

    if race_id not in set(races_df["race_id"]):
        new_race = {
            "race_id": race_id,
            "race_name": race_info.get("race_name", ""),
            "raw_info": race_info.get("raw_info", ""),
            "surface": race_info.get("surface"),
            "distance": race_info.get("distance"),
            "place": race_info["place"],
            "grade": grade,
            "date": date_obj.strftime("%Y-%m-%d"),
            "weather": race_info.get("weather"),
            "going": race_info.get("going"),
        }
        for col in races_df.columns:
            new_race.setdefault(col, None)
        races_df = pd.concat([races_df, pd.DataFrame([new_race])], ignore_index=True)

        new_rows = []
        for e in entries:
            n = normalize_entry(e)
            n["race_id"] = race_id
            n["grade"] = grade
            for col in results_df.columns:
                n.setdefault(col, None)
            new_rows.append({col: n.get(col) for col in results_df.columns})
        results_df = pd.concat([results_df, pd.DataFrame(new_rows)], ignore_index=True)
        print(f"→ 新レース追加: races={len(races_df)} results={len(results_df)}")
    else:
        print(f"→ 既存データに含まれているレースです")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        races_df.to_parquet(tmp / "races.parquet", index=False)
        results_df.to_parquet(tmp / "race_results.parquet", index=False)
        for name in ["horse_pedigree", "jockey_stats", "trainer_stats"]:
            shutil.copy(DATA_DIR / f"{name}.parquet", tmp / f"{name}.parquet")
        df = build_features(str(tmp))

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)

    for c in bundle["cat_cols"]:
        df[c] = df[c].astype("category")

    target_df = df[df["race_id"] == race_id].copy()
    if target_df.empty:
        raise SystemExit("特徴量構築後に対象レースが見つかりません")

    horse_miss = target_df["horse_avg_rank"].isna().mean()
    print(f"→ horse_avg_rank 欠損率: {horse_miss:.1%}")

    X = target_df[bundle["feature_cols"] + bundle["cat_cols"]].copy()
    target_df["pred_prob"] = predict(bundle, X)
    target_df = target_df.sort_values("pred_prob", ascending=False).reset_index(drop=True)

    print_shutuba(target_df, race_info, race_id, date_obj, args.race_num)
    print_top4(target_df)

    if target_df["着順"].notna().any():
        actual = target_df[target_df["着順"].notna()].sort_values("着順")
        if len(actual) > 0:
            print("\n--- 実際の結果 ---")
            for _, row in actual.head(4).iterrows():
                print(f"  {int(row['着順'])}着  {row.get('馬名', '?')}  (単勝={row.get('単勝', '-')}  人気={row.get('人気', '-')})")
            actual_top3 = set(actual.head(3)["馬名"])
            pred_top3 = set(target_df.head(3)["馬名"])
            hit = len(actual_top3 & pred_top3)
            print(f"\n  予測top3との的中数: {hit}/3")


if __name__ == "__main__":
    main()
