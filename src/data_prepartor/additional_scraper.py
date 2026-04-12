"""
馬の過去成績・血統・騎手成績・調教師成績を取得するスクレイパー
netkeiba_scraper.py の get() を再利用する
"""

import re
import logging
from typing import Optional

from src.data_prepartor.netkeiba_scraper import get

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 馬の過去成績
# ---------------------------------------------------------------------------

def fetch_horse_history(horse_id: str) -> list[dict]:
    """
    馬の全過去レース成績を取得する。
    URL: https://db.netkeiba.com/horse/{horse_id}/
    """
    url = f"https://db.netkeiba.com/horse/{horse_id}/"
    logger.info(f"Fetching horse history: {horse_id}")
    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Horse history fetch failed [{horse_id}]: {e}")
        return []

    table = soup.find("table", class_="db_h_race_results")
    if table is None:
        logger.warning(f"No race history table found for horse_id={horse_id}")
        return []

    headers = [th.get_text(strip=True) for th in table.find_all("th")]
    records = []
    for row in table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if not cols:
            continue
        record: dict = {"horse_id": horse_id}
        for i, col in enumerate(cols):
            if i < len(headers):
                record[headers[i]] = col.get_text(strip=True)
            # race_id を href から抽出
            race_link = col.find("a", href=re.compile(r"/race/\d+"))
            if race_link:
                m = re.search(r"/race/(\d+)", race_link["href"])
                if m:
                    record["race_id"] = m.group(1)
        records.append(record)

    return records


# ---------------------------------------------------------------------------
# 血統情報
# ---------------------------------------------------------------------------

def fetch_horse_pedigree(horse_id: str) -> dict:
    """
    馬の血統情報を取得する（父・母・父父・父母・母父・母母）。
    URL: https://db.netkeiba.com/horse/ped/{horse_id}/
    """
    url = f"https://db.netkeiba.com/horse/ped/{horse_id}/"
    logger.info(f"Fetching pedigree: {horse_id}")
    result: dict = {"horse_id": horse_id}
    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Pedigree fetch failed [{horse_id}]: {e}")
        return result

    table = soup.find("table", class_="blood_table")
    if table is None:
        logger.warning(f"No pedigree table found for horse_id={horse_id}")
        return result

    # netkeibaの血統テーブルは5世代構造。rowspanで世代を識別する:
    # rowspan=16 → 父(sire) / 母(dam)
    # rowspan=8  → 父父 / 父母 / 母父 / 母母
    cells = table.find_all("td")
    spans_16 = [td for td in cells if td.get("rowspan") == "16"]
    spans_8  = [td for td in cells if td.get("rowspan") == "8"]

    def _name(tds: list, idx: int) -> Optional[str]:
        if idx < len(tds):
            return tds[idx].get_text(strip=True) or None
        return None

    result["sire"]      = _name(spans_16, 0)  # 父
    result["dam"]       = _name(spans_16, 1)  # 母
    result["sire_sire"] = _name(spans_8, 0)   # 父父
    result["sire_dam"]  = _name(spans_8, 1)   # 父母
    result["dam_sire"]  = _name(spans_8, 2)   # 母父
    result["dam_dam"]   = _name(spans_8, 3)   # 母母

    return result


# ---------------------------------------------------------------------------
# 騎手成績
# ---------------------------------------------------------------------------

def fetch_jockey_stats(jockey_id: str) -> list[dict]:
    """
    騎手の年別通算成績を取得する。
    URL: https://db.netkeiba.com/jockey/result/recent/{jockey_id}/
    """
    url = f"https://db.netkeiba.com/jockey/result/recent/{jockey_id}/"
    logger.info(f"Fetching jockey stats: {jockey_id}")
    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Jockey stats fetch failed [{jockey_id}]: {e}")
        return []

    table = soup.find("table", class_="nk_tb_common")
    if table is None:
        logger.warning(f"No stats table found for jockey_id={jockey_id}")
        return []

    headers = [th.get_text(strip=True) for th in table.find_all("th")]
    records = []
    for row in table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if not cols:
            continue
        record: dict = {"jockey_id": jockey_id}
        for i, col in enumerate(cols):
            if i < len(headers):
                record[headers[i]] = col.get_text(strip=True)
        records.append(record)

    return records


# ---------------------------------------------------------------------------
# 調教師成績
# ---------------------------------------------------------------------------

def fetch_trainer_stats(trainer_id: str) -> list[dict]:
    """
    調教師の年別通算成績を取得する。
    URL: https://db.netkeiba.com/trainer/result/recent/{trainer_id}/
    """
    url = f"https://db.netkeiba.com/trainer/result/recent/{trainer_id}/"
    logger.info(f"Fetching trainer stats: {trainer_id}")
    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Trainer stats fetch failed [{trainer_id}]: {e}")
        return []

    table = soup.find("table", class_="nk_tb_common")
    if table is None:
        logger.warning(f"No stats table found for trainer_id={trainer_id}")
        return []

    headers = [th.get_text(strip=True) for th in table.find_all("th")]
    records = []
    for row in table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if not cols:
            continue
        record: dict = {"trainer_id": trainer_id}
        for i, col in enumerate(cols):
            if i < len(headers):
                record[headers[i]] = col.get_text(strip=True)
        records.append(record)

    return records
