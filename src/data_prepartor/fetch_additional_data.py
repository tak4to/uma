"""
馬の過去成績・血統・騎手成績・調教師成績を取得するスクリプト
race_results.parquet から horse_id / jockey_id / trainer_id を読み込んで取得する

出力:
  data/horse_history.parquet   - 馬の過去全レース成績
  data/horse_pedigree.parquet  - 血統情報（父・母・母父など）
  data/jockey_stats.parquet    - 騎手の年別通算成績
  data/trainer_stats.parquet   - 調教師の年別通算成績

使い方:
  uv run python -m src.data_prepartor.fetch_additional_data
  # 特定のデータのみ取得する場合:
  uv run python -m src.data_prepartor.fetch_additional_data --target horse_history
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data_prepartor.additional_scraper import (
    fetch_horse_history,
    fetch_horse_pedigree,
    fetch_jockey_stats,
    fetch_trainer_stats,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"

ALL_TARGETS = ["horse_history", "pedigree", "jockey_stats", "trainer_stats"]


# ---------------------------------------------------------------------------
# ID 収集
# ---------------------------------------------------------------------------

def load_ids(df_results: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    horse_ids   = df_results["horse_id"].dropna().unique().tolist()
    jockey_ids  = df_results["jockey_id"].dropna().unique().tolist()
    trainer_ids = df_results["trainer_id"].dropna().unique().tolist()
    return horse_ids, jockey_ids, trainer_ids


def _already_fetched_ids(path: Path, id_col: str) -> set[str]:
    """既存 parquet があれば取得済み ID を返す（途中再開に使用）"""
    if not path.exists():
        return set()
    try:
        df = pd.read_parquet(path, columns=[id_col])
        return set(df[id_col].dropna().unique().tolist())
    except Exception:
        return set()


# ---------------------------------------------------------------------------
# 各データ収集
# ---------------------------------------------------------------------------

def collect_horse_history(horse_ids: list[str]) -> pd.DataFrame:
    out_path = DATA_DIR / "horse_history.parquet"
    done_ids = _already_fetched_ids(out_path, "horse_id")
    targets = [hid for hid in horse_ids if hid not in done_ids]
    logger.info(f"馬の過去成績: {len(targets)}頭 取得（{len(done_ids)}頭はスキップ）")

    all_records: list[dict] = []
    for i, horse_id in enumerate(targets, 1):
        logger.info(f"  [{i}/{len(targets)}] horse_id={horse_id}")
        all_records.extend(fetch_horse_history(horse_id))

    if not all_records:
        return pd.DataFrame()

    df_new = pd.DataFrame(all_records)
    if done_ids and out_path.exists():
        df_existing = pd.read_parquet(out_path)
        df_new = pd.concat([df_existing, df_new], ignore_index=True)
    return df_new


def collect_pedigrees(horse_ids: list[str]) -> pd.DataFrame:
    out_path = DATA_DIR / "horse_pedigree.parquet"
    done_ids = _already_fetched_ids(out_path, "horse_id")
    targets = [hid for hid in horse_ids if hid not in done_ids]
    logger.info(f"血統情報: {len(targets)}頭 取得（{len(done_ids)}頭はスキップ）")

    records: list[dict] = []
    for i, horse_id in enumerate(targets, 1):
        logger.info(f"  [{i}/{len(targets)}] horse_id={horse_id}")
        records.append(fetch_horse_pedigree(horse_id))

    if not records:
        return pd.DataFrame()

    df_new = pd.DataFrame(records)
    if done_ids and out_path.exists():
        df_existing = pd.read_parquet(out_path)
        df_new = pd.concat([df_existing, df_new], ignore_index=True)
    return df_new


def collect_jockey_stats(jockey_ids: list[str]) -> pd.DataFrame:
    out_path = DATA_DIR / "jockey_stats.parquet"
    done_ids = _already_fetched_ids(out_path, "jockey_id")
    targets = [jid for jid in jockey_ids if jid not in done_ids]
    logger.info(f"騎手成績: {len(targets)}名 取得（{len(done_ids)}名はスキップ）")

    all_records: list[dict] = []
    for i, jockey_id in enumerate(targets, 1):
        logger.info(f"  [{i}/{len(targets)}] jockey_id={jockey_id}")
        all_records.extend(fetch_jockey_stats(jockey_id))

    if not all_records:
        return pd.DataFrame()

    df_new = pd.DataFrame(all_records)
    if done_ids and out_path.exists():
        df_existing = pd.read_parquet(out_path)
        df_new = pd.concat([df_existing, df_new], ignore_index=True)
    return df_new


def collect_trainer_stats(trainer_ids: list[str]) -> pd.DataFrame:
    out_path = DATA_DIR / "trainer_stats.parquet"
    done_ids = _already_fetched_ids(out_path, "trainer_id")
    targets = [tid for tid in trainer_ids if tid not in done_ids]
    logger.info(f"調教師成績: {len(targets)}名 取得（{len(done_ids)}名はスキップ）")

    all_records: list[dict] = []
    for i, trainer_id in enumerate(targets, 1):
        logger.info(f"  [{i}/{len(targets)}] trainer_id={trainer_id}")
        all_records.extend(fetch_trainer_stats(trainer_id))

    if not all_records:
        return pd.DataFrame()

    df_new = pd.DataFrame(all_records)
    if done_ids and out_path.exists():
        df_existing = pd.read_parquet(out_path)
        df_new = pd.concat([df_existing, df_new], ignore_index=True)
    return df_new


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------

def main(targets: list[str]) -> None:
    results_path = DATA_DIR / "race_results.parquet"
    if not results_path.exists():
        logger.error(f"race_results.parquet が見つかりません: {results_path}")
        return

    df_results = pd.read_parquet(results_path)
    horse_ids, jockey_ids, trainer_ids = load_ids(df_results)
    logger.info(
        f"ユニーク数: 馬={len(horse_ids)}頭 / 騎手={len(jockey_ids)}名 / 調教師={len(trainer_ids)}名"
    )

    save_map = {
        "horse_history": ("horse_history.parquet", lambda: collect_horse_history(horse_ids)),
        "pedigree":      ("horse_pedigree.parquet", lambda: collect_pedigrees(horse_ids)),
        "jockey_stats":  ("jockey_stats.parquet",  lambda: collect_jockey_stats(jockey_ids)),
        "trainer_stats": ("trainer_stats.parquet",  lambda: collect_trainer_stats(trainer_ids)),
    }

    for target in targets:
        filename, collector = save_map[target]
        logger.info(f"=== {target} を取得開始 ===")
        df = collector()
        if df.empty:
            logger.warning(f"{target}: 取得データなし")
            continue
        out_path = DATA_DIR / filename
        df.to_parquet(out_path, index=False)
        logger.info(f"Saved {len(df)} records → {out_path}")

    logger.info("完了！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="追加データ取得スクリプト")
    parser.add_argument(
        "--target",
        choices=ALL_TARGETS,
        nargs="+",
        default=ALL_TARGETS,
        help="取得するデータの種類（デフォルト: 全て）",
    )
    args = parser.parse_args()
    main(args.target)
