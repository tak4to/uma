"""
出馬表取得スクリプト

【使い方】
# 当日の出馬表を取得（G1〜G3のみ）
uv run python -m src.data_prepartor.fetch_shutuba --mode today

# 特定日の出馬表を取得
uv run python -m src.data_prepartor.fetch_shutuba --mode date --date 2026-04-06

# 過去レース（races.parquet）の出馬表を一括取得
uv run python -m src.data_prepartor.fetch_shutuba --mode past

# 特定の race_id を指定して取得
uv run python -m src.data_prepartor.fetch_shutuba --mode race_id --race_id 202506050811

【出力】
data/shutuba.parquet          - 出馬表（馬ごとの行）
data/shutuba_race_info.parquet - レース情報
"""

import argparse
import logging
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.data_prepartor.shutuba_scraper import (
    fetch_race_ids_by_date,
    fetch_shutuba_upcoming,
    fetch_shutuba_past,
    TARGET_GRADES,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"


# ---------------------------------------------------------------------------
# 保存ヘルパー
# ---------------------------------------------------------------------------

def _save(df_new: pd.DataFrame, path: Path, id_col: str = "race_id") -> None:
    """既存 parquet に追記して保存（同一 race_id は上書き）"""
    if path.exists():
        df_existing = pd.read_parquet(path)
        existing_ids = set(df_existing[id_col].dropna().unique())
        new_ids = set(df_new[id_col].dropna().unique())
        # 既存から今回取得分を除いて結合
        df_existing = df_existing[~df_existing[id_col].isin(new_ids)]
        df_out = pd.concat([df_existing, df_new], ignore_index=True)
        logger.info(f"Merged: existing={len(existing_ids)} ids, new={len(new_ids)} ids → total={df_out[id_col].nunique()} ids")
    else:
        df_out = df_new
    df_out.to_parquet(path, index=False)
    logger.info(f"Saved → {path} ({len(df_out)} rows)")


def _collect_and_save(race_ids: list[dict], use_upcoming: bool) -> None:
    """race_id リストから出馬表を取得して保存する"""
    all_entries: list[dict] = []
    all_race_info: list[dict] = []

    for i, r in enumerate(race_ids, 1):
        race_id = r["race_id"]
        grade = r.get("grade")
        logger.info(f"[{i}/{len(race_ids)}] race_id={race_id} grade={grade}")
        try:
            if use_upcoming:
                info, entries = fetch_shutuba_upcoming(race_id)
            else:
                info, entries = fetch_shutuba_past(race_id)
        except Exception as e:
            logger.error(f"Failed to fetch {race_id}: {e}")
            continue

        if grade:
            info["grade"] = grade
            for e in entries:
                e["grade"] = grade

        all_race_info.append(info)
        all_entries.extend(entries)

    if all_entries:
        _save(pd.DataFrame(all_entries), DATA_DIR / "shutuba.parquet")
    if all_race_info:
        _save(pd.DataFrame(all_race_info), DATA_DIR / "shutuba_race_info.parquet")


# ---------------------------------------------------------------------------
# モード別メイン処理
# ---------------------------------------------------------------------------

def run_today() -> None:
    """当日の G1〜G3 出馬表を取得"""
    today = date.today()
    logger.info(f"=== 当日出馬表取得: {today} ===")
    all_races = fetch_race_ids_by_date(today)
    # グレードフィルタ（grade が None のものも一旦含めて後でフィルタ）
    target = [r for r in all_races if r.get("grade") in TARGET_GRADES or r.get("grade") is None]
    if not target:
        logger.warning("当日の対象レースが見つかりませんでした")
        return
    _collect_and_save(target, use_upcoming=True)


def run_date(target_date: date) -> None:
    """指定日の G1〜G3 出馬表を取得"""
    logger.info(f"=== 出馬表取得: {target_date} ===")
    today = date.today()
    all_races = fetch_race_ids_by_date(target_date)
    target = [r for r in all_races if r.get("grade") in TARGET_GRADES or r.get("grade") is None]
    if not target:
        logger.warning(f"{target_date} の対象レースが見つかりませんでした")
        return
    use_upcoming = target_date >= today
    _collect_and_save(target, use_upcoming=use_upcoming)


def run_past() -> None:
    """races.parquet の全過去レースの出馬表を取得"""
    races_path = DATA_DIR / "races.parquet"
    if not races_path.exists():
        logger.error(f"races.parquet が見つかりません: {races_path}")
        return

    df_races = pd.read_parquet(races_path)

    # 取得済みの race_id をスキップ
    shutuba_path = DATA_DIR / "shutuba.parquet"
    done_ids: set[str] = set()
    if shutuba_path.exists():
        done_ids = set(pd.read_parquet(shutuba_path, columns=["race_id"])["race_id"].dropna())

    target = [
        {"race_id": row["race_id"], "grade": row.get("grade")}
        for _, row in df_races.iterrows()
        if row["race_id"] not in done_ids
    ]
    logger.info(f"=== 過去レース出馬表取得: {len(target)} レース（{len(done_ids)} はスキップ）===")
    if not target:
        logger.info("取得対象なし")
        return
    _collect_and_save(target, use_upcoming=False)


def run_race_id(race_id: str) -> None:
    """指定 race_id の出馬表を取得"""
    today = date.today()
    # race_id の先頭4桁が年
    race_year = int(race_id[:4])
    use_upcoming = race_year >= today.year
    logger.info(f"=== race_id={race_id} 出馬表取得（{'upcoming' if use_upcoming else 'past'}）===")
    _collect_and_save([{"race_id": race_id, "grade": None}], use_upcoming=use_upcoming)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="出馬表取得スクリプト")
    parser.add_argument(
        "--mode",
        choices=["today", "date", "past", "race_id"],
        required=True,
        help=(
            "取得モード: "
            "today=当日, "
            "date=指定日(--date YYYY-MM-DD), "
            "past=過去レース一括, "
            "race_id=個別指定(--race_id XXXX)"
        ),
    )
    parser.add_argument("--date", type=str, help="取得日 (YYYY-MM-DD形式, --mode date のとき必須)")
    parser.add_argument("--race_id", type=str, help="レースID (--mode race_id のとき必須)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "today":
        run_today()
    elif args.mode == "date":
        if not args.date:
            parser.error("--mode date には --date YYYY-MM-DD が必要です")
        run_date(datetime.strptime(args.date, "%Y-%m-%d").date())
    elif args.mode == "past":
        run_past()
    elif args.mode == "race_id":
        if not args.race_id:
            parser.error("--mode race_id には --race_id が必要です")
        run_race_id(args.race_id)


if __name__ == "__main__":
    main()
