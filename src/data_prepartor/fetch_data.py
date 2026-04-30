"""
競馬データ取得スクリプト
対象: 2021〜2025年 G1〜G3 + Listed + オープン特別
出力: data/races.parquet, data/race_results.parquet
"""

import logging
from pathlib import Path

import pandas as pd

from src.data_prepartor.netkeiba_scraper import collect

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"
YEARS = list(range(2021, 2026))
# G1→G2→G3→Listed→OP の順で取得 (重複除去時に上位グレードが優先される)
GRADE_CODES = ["1", "2", "3", "11", "4"]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Collecting data for years={YEARS}, grades=G1/G2/G3/L/OP")
    df_races, df_results = collect(YEARS, GRADE_CODES, jra_only=True)

    races_path = DATA_DIR / "races.parquet"
    results_path = DATA_DIR / "race_results.parquet"

    df_races.to_parquet(races_path, index=False)
    df_results.to_parquet(results_path, index=False)

    logger.info(f"Saved {len(df_races)} races  → {races_path}")
    logger.info(f"Saved {len(df_results)} results → {results_path}")

    # サマリー表示
    if not df_races.empty and "grade" in df_races.columns:
        print("\n=== レース数 (グレード別) ===")
        print(df_races["grade"].value_counts().to_string())

    if not df_races.empty and "date" in df_races.columns:
        print("\n=== 年別レース数 ===")
        df_races["year"] = pd.to_datetime(df_races["date"], errors="coerce").dt.year
        print(df_races["year"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
