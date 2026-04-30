"""未取得の血統データを補完するスクレイパー。

race_results に出てくるが horse_pedigree に存在しない馬を取得し、
data/horse_pedigree.parquet に追記する。
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_prepartor.additional_scraper import fetch_horse_pedigree

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PED_PATH = DATA_DIR / "horse_pedigree.parquet"
RESULTS_PATH = DATA_DIR / "race_results.parquet"
SAVE_EVERY = 50  # 50頭ごとに保存


def main():
    ped = pd.read_parquet(PED_PATH)
    res = pd.read_parquet(RESULTS_PATH)

    existing = set(ped["horse_id"].astype(str))
    target = sorted(set(res["horse_id"].dropna().astype(str)) - existing)
    print(f"既存: {len(existing)}, 対象: {len(target)}")
    if not target:
        print("すべて取得済み")
        return

    new_records = []
    saved = 0
    for i, hid in enumerate(target):
        try:
            rec = fetch_horse_pedigree(hid)
            new_records.append(rec)
        except Exception as e:
            print(f"  ⚠ {hid}: {e}")
            continue

        if (i + 1) % SAVE_EVERY == 0 or (i + 1) == len(target):
            new_df = pd.DataFrame(new_records)
            for col in ped.columns:
                if col not in new_df.columns:
                    new_df[col] = None
            new_df = new_df[ped.columns]
            combined = pd.concat([ped, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["horse_id"], keep="last")
            combined.to_parquet(PED_PATH, index=False)
            saved = len(combined) - len(existing)
            print(f"  [{i+1}/{len(target)}] 保存: 累計新規={saved}")

    print(f"完了: {saved}件追加 / 合計 {len(combined)} 件")


if __name__ == "__main__":
    main()
