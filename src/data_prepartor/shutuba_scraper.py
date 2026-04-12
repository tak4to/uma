"""
出馬表スクレイパー
- 過去レース: db.netkeiba.com/race/{race_id}/ の出走馬テーブルを使用
- 当日・未来レース: race.netkeiba.com/race/shutuba.html?race_id={race_id}

当日の開催レース一覧取得:
  race.netkeiba.com/top/race_list.html?kaisai_date=YYYYMMDD
"""

import re
import logging
from datetime import date

from src.data_prepartor.netkeiba_scraper import get

logger = logging.getLogger(__name__)

# 対象グレード
TARGET_GRADES = {"G1", "G2", "G3"}


# ---------------------------------------------------------------------------
# 開催日からレースID一覧を取得
# ---------------------------------------------------------------------------

def fetch_race_ids_by_date(target_date: date) -> list[dict]:
    """
    指定日の全開催レースの race_id とグレードを返す。
    URL: https://race.netkeiba.com/top/race_list.html?kaisai_date=YYYYMMDD

    Returns:
        [{"race_id": "...", "grade": "G1"|"G2"|"G3"|None}, ...]
    """
    date_str = target_date.strftime("%Y%m%d")
    url = f"https://race.netkeiba.com/top/race_list.html?kaisai_date={date_str}"
    logger.info(f"Fetching race list for {date_str}: {url}")

    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Race list fetch failed [{date_str}]: {e}")
        return []

    races = []
    # レースリンクは /race/shutuba.html?race_id=XXXX の形式
    for a in soup.find_all("a", href=re.compile(r"race_id=\d{12}")):
        m = re.search(r"race_id=(\d{12})", a["href"])
        if not m:
            continue
        race_id = m.group(1)

        # グレード判定: 親要素のテキストや class から取得
        grade = None
        parent_text = a.get_text(strip=True)
        for g in ("G1", "G2", "G3"):
            if g in parent_text:
                grade = g
                break
        # class="Icon_GradeType1" など
        if grade is None:
            grade_icon = a.find("span", class_=re.compile(r"Icon_GradeType[123]"))
            if grade_icon:
                cls = " ".join(grade_icon.get("class", []))
                m2 = re.search(r"GradeType([123])", cls)
                if m2:
                    grade = f"G{m2.group(1)}"

        if {"race_id": race_id, "grade": grade} not in races:
            races.append({"race_id": race_id, "grade": grade})

    # 重複除去
    seen: set[str] = set()
    unique = []
    for r in races:
        if r["race_id"] not in seen:
            seen.add(r["race_id"])
            unique.append(r)

    logger.info(f"Found {len(unique)} races on {date_str}")
    return unique


# ---------------------------------------------------------------------------
# 出馬表取得（当日・未来レース）
# ---------------------------------------------------------------------------

def fetch_shutuba_upcoming(race_id: str) -> tuple[dict, list[dict]]:
    """
    未来・当日レースの出馬表を取得する。
    URL: https://race.netkeiba.com/race/shutuba.html?race_id={race_id}

    Returns:
        (race_info, [entry_row, ...])
    """
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
    logger.info(f"Fetching shutuba (upcoming): {race_id}")
    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Shutuba fetch failed [{race_id}]: {e}")
        return {"race_id": race_id}, []

    race_info: dict = {"race_id": race_id}

    # レース名
    name_tag = soup.select_one("div.RaceList_Item02 h1, h1.RaceName, h1")
    if name_tag:
        race_info["race_name"] = name_tag.get_text(strip=True)

    # コース・距離・天気・馬場
    data_intro = soup.select_one("div.RaceData01, div.data_intro")
    if data_intro:
        raw = data_intro.get_text(" ", strip=True)
        race_info["raw_info"] = raw
        m = re.search(r"(芝|ダ|障).*?(\d{3,4})m", raw)
        if m:
            race_info["surface"] = m.group(1)
            race_info["distance"] = int(m.group(2))
        m = re.search(r"天候[:：]\s*(\S+)", raw)
        if m:
            race_info["weather"] = m.group(1)
        m = re.search(r"(芝|ダート)[:：]\s*(\S+)", raw)
        if m:
            race_info["going"] = m.group(1)

    # 開催場所
    place_tag = soup.select_one("div.RaceData02 span")
    if place_tag:
        race_info["place"] = place_tag.get_text(strip=True)

    # 出馬表テーブル
    table = soup.select_one("table.Shutuba_Table, table#shutuba_table")
    if table is None:
        logger.warning(f"No shutuba table found: race_id={race_id}")
        return race_info, []

    headers = [th.get_text(strip=True) for th in table.find_all("th")]
    entries = []
    for row in table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if not cols:
            continue
        entry: dict = {"race_id": race_id}
        for i, col in enumerate(cols):
            if i < len(headers):
                entry[headers[i]] = col.get_text(strip=True)
            # horse_id
            horse_link = col.find("a", href=re.compile(r"/horse/\d+"))
            if horse_link:
                m2 = re.search(r"/horse/(\d+)", horse_link["href"])
                if m2:
                    entry["horse_id"] = m2.group(1)
            # jockey_id
            jockey_link = col.find("a", href=re.compile(r"/jockey/"))
            if jockey_link:
                m2 = re.search(r"/jockey/(?:result/recent/)?(\w+)", jockey_link["href"])
                if m2:
                    entry["jockey_id"] = m2.group(1)
            # trainer_id
            trainer_link = col.find("a", href=re.compile(r"/trainer/"))
            if trainer_link:
                m2 = re.search(r"/trainer/(?:result/recent/)?(\w+)", trainer_link["href"])
                if m2:
                    entry["trainer_id"] = m2.group(1)
        entries.append(entry)

    return race_info, entries


# ---------------------------------------------------------------------------
# 出馬表取得（過去レース）
# ---------------------------------------------------------------------------

def fetch_shutuba_past(race_id: str) -> tuple[dict, list[dict]]:
    """
    過去レースの出馬表（確定前の枠番・馬番・騎手・斤量情報）を取得する。
    db.netkeiba.com/race/{race_id}/ のテーブルを使用。
    ※ 既存の fetch_race_result と重複するが、出馬表として独立管理したい場合に使用。

    Returns:
        (race_info, [entry_row, ...])
    """
    from src.data_prepartor.netkeiba_scraper import fetch_race_result
    race_info, results = fetch_race_result(race_id)
    # 出馬表として必要な列のみ抽出
    entry_cols = {"race_id", "枠番", "馬番", "馬名", "horse_id", "性齢", "斤量", "騎手", "jockey_id", "調教師", "trainer_id", "馬体重", "単勝", "人気"}
    entries = [{k: v for k, v in r.items() if k in entry_cols} for r in results]
    return race_info, entries
