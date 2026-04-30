"""
netkeiba.com から G1~G3・Listed・オープン特別 レース結果を取得するスクレイパー
対象: 2021年〜2025年
"""

import time
import re
import logging
from dataclasses import dataclass, field
from typing import Optional

import requests
from bs4 import BeautifulSoup
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
REQUEST_INTERVAL = 1.5  # 秒


def get(url: str, params: dict | None = None) -> BeautifulSoup:
    time.sleep(REQUEST_INTERVAL)
    resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding
    return BeautifulSoup(resp.text, "lxml")


# ---------------------------------------------------------------------------
# Step 1: グレードレース一覧を取得
# ---------------------------------------------------------------------------

GRADE_CODES = {"1": "G1", "2": "G2", "3": "G3", "11": "L", "4": "OP"}

# JRA 競馬場コード (01=札幌 〜 10=小倉)
JRA_JYO_CODES = [f"{i:02d}" for i in range(1, 11)]


def _detect_grade_from_text(race_name: str) -> str | None:
    """レース名テキストからグレードを判定する (例: 'ホープフルS(GI)' → 'G1')"""
    if re.search(r"\(GI\)|（GI）|G1|GⅠ|\(JGI\)", race_name):
        return "G1"
    if re.search(r"\(GII\)|（GII）|G2|GⅡ|\(JGII\)", race_name):
        return "G2"
    if re.search(r"\(GIII\)|（GIII）|G3|GⅢ|\(JGIII\)", race_name):
        return "G3"
    if re.search(r"\(L\)|（L）", race_name):
        return "L"
    if re.search(r"\(OP\)|（OP）", race_name):
        return "OP"
    return None


def fetch_race_list(year: int, grade_code: str, jra_only: bool = False) -> list[dict]:
    """
    netkeiba DB の検索ページから対象グレード・年のレース ID 一覧を取得する。
    jra_only=True の場合、JRA競馬場 (jyo=01〜10) に限定する。
    """
    base_url = "https://db.netkeiba.com/"

    races = []
    page = 1
    while True:
        query = (
            f"pid=race_list&word=&start_year={year}&start_mon=1"
            f"&end_year={year}&end_mon=12&grade[]={grade_code}"
            f"&sort=date&list=100&page={page}"
        )
        if jra_only:
            query += "&" + "&".join(f"jyo[]={c}" for c in JRA_JYO_CODES)
        url = f"{base_url}?{query}"
        logger.info(f"Fetching race list: year={year} grade={GRADE_CODES[grade_code]} page={page}")
        soup = get(url)

        table = soup.find("table", class_="race_table_01")
        if table is None:
            break

        rows = table.find_all("tr")[1:]  # ヘッダーをスキップ
        if not rows:
            break

        for row in rows:
            cols = row.find_all("td")
            if len(cols) < 5:
                continue
            link_tag = cols[4].find("a") if len(cols) > 4 else None
            if link_tag is None:
                # race_id は href から取得
                for col in cols:
                    a = col.find("a", href=re.compile(r"/race/\d+"))
                    if a:
                        link_tag = a
                        break

            if link_tag is None:
                continue

            href = link_tag.get("href", "")
            m = re.search(r"/race/(\d+)", href)
            if not m:
                continue

            race_id = m.group(1)
            # grade[]=4 (OP) はG1〜Lも含むため、レース名からグレードを判定
            race_name = link_tag.get_text(strip=True)
            detected = _detect_grade_from_text(race_name)
            grade = detected if detected else GRADE_CODES[grade_code]
            races.append({"race_id": race_id, "grade": grade})

        # 次ページ確認
        next_link = soup.find("a", string=re.compile(r"次"))
        if next_link is None:
            break
        page += 1

    return races


# ---------------------------------------------------------------------------
# Step 2: レース結果を取得
# ---------------------------------------------------------------------------

def fetch_race_result(race_id: str) -> tuple[Optional[dict], list[dict]]:
    """
    レース詳細ページからレース情報と馬ごとの結果を返す。
    Returns: (race_info_dict, [result_row_dict, ...])
    """
    url = f"https://db.netkeiba.com/race/{race_id}/"
    logger.info(f"Fetching race result: {race_id}")
    soup = get(url)

    # ---- レース基本情報 ----
    race_info: dict = {"race_id": race_id}

    # レース名
    name_tag = soup.find("h1", class_=re.compile(r"race_name|RaceName"))
    if name_tag is None:
        name_tag = soup.select_one("div.RaceList_Item02 h1, h1")
    race_info["race_name"] = name_tag.get_text(strip=True) if name_tag else ""

    # 開催日・コース・距離・天気・馬場状態
    data_intro = soup.find("div", class_="data_intro")
    if data_intro:
        spans = data_intro.find_all("span")
        raw = " ".join(s.get_text(strip=True) for s in spans)
        race_info["raw_info"] = raw

        # 日付
        date_m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", raw)
        if date_m:
            race_info["date"] = f"{date_m.group(1)}-{int(date_m.group(2)):02d}-{int(date_m.group(3)):02d}"

        # 距離・方向
        dist_m = re.search(r"(芝|ダ|障).*?(\d{3,4})m", raw)
        if dist_m:
            race_info["surface"] = dist_m.group(1)
            race_info["distance"] = int(dist_m.group(2))

        # 天気
        weather_m = re.search(r"天候:(\S+)", raw)
        if weather_m:
            race_info["weather"] = weather_m.group(1)

        # 馬場状態
        going_m = re.search(r"馬場:(\S+)", raw)
        if going_m:
            race_info["going"] = going_m.group(1)

    # 開催場所
    place_tag = soup.find("a", href=re.compile(r"jyo=\d+"))
    race_info["place"] = place_tag.get_text(strip=True) if place_tag else ""

    # ---- 出走・結果テーブル ----
    result_table = soup.find("table", class_="race_table_01")
    if result_table is None:
        return race_info, []

    headers = [th.get_text(strip=True) for th in result_table.find_all("th")]
    results = []
    for row in result_table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if not cols:
            continue
        row_data: dict = {"race_id": race_id}
        for i, col in enumerate(cols):
            if i < len(headers):
                row_data[headers[i]] = col.get_text(strip=True)
            # 馬 ID を href から取得
            horse_link = col.find("a", href=re.compile(r"/horse/\d+"))
            if horse_link:
                m = re.search(r"/horse/(\d+)", horse_link["href"])
                if m:
                    row_data["horse_id"] = m.group(1)
            # 騎手 ID
            jockey_link = col.find("a", href=re.compile(r"/jockey/"))
            if jockey_link:
                m = re.search(r"/jockey/(?:result/recent/)?(\w+)", jockey_link["href"])
                if m:
                    row_data["jockey_id"] = m.group(1)
            # 調教師 ID
            trainer_link = col.find("a", href=re.compile(r"/trainer/"))
            if trainer_link:
                m = re.search(r"/trainer/(?:result/recent/)?(\w+)", trainer_link["href"])
                if m:
                    row_data["trainer_id"] = m.group(1)
        results.append(row_data)

    return race_info, results


# ---------------------------------------------------------------------------
# Step 3: オッズ情報を取得（単勝オッズ）
# ---------------------------------------------------------------------------

def fetch_odds(race_id: str) -> dict[str, str]:
    """馬番 → 単勝オッズの辞書を返す"""
    url = f"https://db.netkeiba.com/race/{race_id}/odds/"
    try:
        soup = get(url)
    except Exception as e:
        logger.warning(f"Odds fetch failed for {race_id}: {e}")
        return {}

    odds_map: dict[str, str] = {}
    table = soup.find("table", id="odds_tan_block")
    if table is None:
        return odds_map

    for row in table.find_all("tr")[1:]:
        cols = row.find_all("td")
        if len(cols) >= 3:
            num = cols[0].get_text(strip=True)
            odds = cols[2].get_text(strip=True)
            odds_map[num] = odds

    return odds_map


# ---------------------------------------------------------------------------
# メイン収集ロジック
# ---------------------------------------------------------------------------

def collect(
    years: list[int], grades: list[str], jra_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    指定年・グレードのレース情報と結果を収集して DataFrame で返す。
    jra_only=True の場合、JRA競馬場のみに限定する。
    """
    all_race_ids: list[dict] = []

    # グレード別レース ID 収集
    for year in years:
        for grade_code in grades:
            rows = fetch_race_list(year, grade_code, jra_only=jra_only)
            all_race_ids.extend(rows)

    # 重複除去
    seen: set[str] = set()
    unique_races: list[dict] = []
    for r in all_race_ids:
        if r["race_id"] not in seen:
            seen.add(r["race_id"])
            unique_races.append(r)

    logger.info(f"Total unique races to fetch: {len(unique_races)}")

    race_info_list: list[dict] = []
    result_list: list[dict] = []

    for r in unique_races:
        race_id = r["race_id"]
        grade = r["grade"]
        try:
            info, results = fetch_race_result(race_id)
            info["grade"] = grade
            race_info_list.append(info)
            for res in results:
                res["grade"] = grade
                result_list.append(res)
        except Exception as e:
            logger.error(f"Error fetching {race_id}: {e}")
            continue

    df_races = pd.DataFrame(race_info_list)
    df_results = pd.DataFrame(result_list)
    return df_races, df_results
