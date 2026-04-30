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

def _extract_grade(element) -> str | None:
    """要素のテキストや class からレースグレードを判定する。"""
    text = element.get_text(strip=True) if element else ""
    for g in ("G1", "G2", "G3"):
        if g in text:
            return g
    grade_icon = element.find("span", class_=re.compile(r"Icon_GradeType[123]")) if element else None
    if grade_icon:
        cls = " ".join(grade_icon.get("class", []))
        m = re.search(r"GradeType([123])", cls)
        if m:
            return f"G{m.group(1)}"
    return None


def fetch_race_ids_by_date(target_date: date) -> list[dict]:
    """
    指定日の全開催レースの race_id とグレードを返す。

    SP版の ?kaisai_date=YYYYMMDD は同じ週末の土日両方の race_id を返すため、
    jyo タブの data-kaisaidate 属性で対象日のみフィルタリングする。

    Returns:
        [{"race_id": "...", "grade": "G1"|"G2"|"G3"|None}, ...]
    """
    date_str = target_date.strftime("%Y%m%d")
    urls = [
        f"https://race.netkeiba.com/top/race_list.html?kaisai_date={date_str}",
        f"https://race.sp.netkeiba.com/?kaisai_date={date_str}",
    ]

    soup = None
    used_sp = False
    for url in urls:
        logger.info(f"Fetching race list for {date_str}: {url}")
        try:
            soup = get(url)
            used_sp = "sp.netkeiba" in url
            break
        except Exception as e:
            logger.warning(f"Race list fetch failed [{date_str}]: {e}")
            continue
    if soup is None:
        return []

    races: list[dict] = []

    if used_sp:
        # SP版: jyo タブと SlideBoxItem の並び順が対応する。
        # <li id="cdNN" data-kaisaidate="YYYYMMDD">{track}</li> が jyo タブ、
        # 同順序の <div class="RaceList_SlideBoxItem"> が各タブの中身。
        tabs = soup.find_all(attrs={"data-kaisaidate": True})
        items = soup.find_all("div", class_="RaceList_SlideBoxItem")
        if tabs and items and len(tabs) == len(items):
            for tab, item in zip(tabs, items):
                if tab.get("data-kaisaidate") != date_str:
                    continue
                for a in item.find_all("a", href=re.compile(r"race_id=\d{12}")):
                    m = re.search(r"race_id=(\d{12})", a["href"])
                    if not m:
                        continue
                    race_id = m.group(1)
                    races.append({"race_id": race_id, "grade": _extract_grade(a)})
        else:
            logger.warning(
                f"SP tab/item count mismatch ({len(tabs)} tabs, {len(items)} items); "
                f"falling back to unfiltered extraction"
            )
            for a in soup.find_all("a", href=re.compile(r"race_id=\d{12}")):
                m = re.search(r"race_id=(\d{12})", a["href"])
                if m:
                    races.append({"race_id": m.group(1), "grade": _extract_grade(a)})
    else:
        for a in soup.find_all("a", href=re.compile(r"race_id=\d{12}")):
            m = re.search(r"race_id=(\d{12})", a["href"])
            if m:
                races.append({"race_id": m.group(1), "grade": _extract_grade(a)})

    # 重複除去 (最初にグレード判定できた出現を残す)
    seen: dict[str, dict] = {}
    for r in races:
        if r["race_id"] not in seen:
            seen[r["race_id"]] = r
        elif seen[r["race_id"]]["grade"] is None and r["grade"] is not None:
            seen[r["race_id"]] = r
    unique = list(seen.values())

    logger.info(f"Found {len(unique)} races on {date_str}")
    return unique


# ---------------------------------------------------------------------------
# 出馬表取得（当日・未来レース）
# ---------------------------------------------------------------------------

def _parse_sp_shutuba(soup, race_id: str) -> tuple[dict, list[dict]]:
    """race.sp.netkeiba.com の出馬表ページをパースする"""
    race_info: dict = {"race_id": race_id}

    # レース名 (title タグから抽出するのが確実)
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)
        m = re.match(r"^([^|]+?)\s+出馬表", title)
        if m:
            race_info["race_name"] = m.group(1).strip()
    if not race_info.get("race_name"):
        for sel in [".RaceList_NameBox", ".RaceName_main", "h1.RaceName", ".RaceName"]:
            tag = soup.select_one(sel)
            if tag:
                text = tag.get_text(" ", strip=True)
                if text and text != "netkeiba":
                    race_info["race_name"] = text
                    break

    # レース詳細 (距離・天気・馬場)
    data01 = soup.select_one(".RaceList_Item02, .RaceData01, .RaceData")
    if data01:
        raw = data01.get_text(" ", strip=True)
        race_info["raw_info"] = raw
        m = re.search(r"(芝|ダ|障).*?(\d{3,4})m", raw)
        if m:
            race_info["surface"] = m.group(1)
            race_info["distance"] = int(m.group(2))
        m = re.search(r"天候[:：]\s*(\S+)", raw)
        if m:
            race_info["weather"] = m.group(1)
        m = re.search(r"(芝|ダート|ダ)[:：]\s*(\S+)", raw)
        if m:
            race_info["going"] = m.group(2)

    table = soup.find("table", class_="Shutuba_Table")
    if table is None:
        return race_info, []

    entries: list[dict] = []
    for row in table.find_all("tr"):
        waku_td = row.find("td", class_=re.compile(r"^Waku\d"))
        if waku_td is None:
            continue
        waku_cls = waku_td.get("class", [""])[0]
        waku = waku_cls.replace("Waku", "")
        horse_num = waku_td.get_text(strip=True)

        entry: dict = {"race_id": race_id, "枠番": waku, "馬番": horse_num}

        horse_info = row.find("td", class_="Horse_Info")
        if horse_info:
            dt = horse_info.find("dt", class_=re.compile(r"Horse"))
            if dt:
                name_link = dt.find("a")
                if name_link:
                    entry["馬名"] = name_link.get_text(strip=True)
            for a in horse_info.find_all("a", href=re.compile(r"/horse/\d+")):
                m = re.search(r"/horse/(\d+)", a["href"])
                if m:
                    entry["horse_id"] = m.group(1)
                    break

            age_dd = horse_info.find("dd", class_="Age")
            if age_dd:
                age_text = "".join(c for c in age_dd.contents if isinstance(c, str)).strip()
                entry["性齢"] = age_text

            jockey_dd = horse_info.find("dd", class_="Jockey")
            if jockey_dd:
                em = jockey_dd.find("em")
                if em:
                    entry["騎手"] = em.get_text(strip=True)
                a_tag = jockey_dd.find("a")
                if a_tag:
                    full = a_tag.get_text(" ", strip=True)
                    if em:
                        full = full.replace(em.get_text(strip=True), "").strip()
                    m = re.search(r"([\d.]+)\s*$", full)
                    if m:
                        entry["斤量"] = m.group(1)
                for a in jockey_dd.find_all("a", href=re.compile(r"/jockey/")):
                    m = re.search(r"/jockey/(\w+)", a["href"])
                    if m:
                        entry["jockey_id"] = m.group(1)
                        break

        popular_td = row.find("td", class_="Popular")
        if popular_td:
            odds = popular_td.find("span", id=re.compile(r"^odds-"))
            if odds:
                val = odds.get_text(strip=True)
                entry["単勝"] = val if val and val != "---.-" else ""
            ninki = popular_td.find("span", id=re.compile(r"^ninki-"))
            if ninki:
                val = ninki.get_text(strip=True)
                entry["人気"] = val if val and val != "**" else ""

        weight_td = row.find("td", class_="Weight")
        if weight_td:
            weight_text = re.sub(r"\s+", "", weight_td.get_text("", strip=True))
            entry["馬体重"] = weight_text

        entries.append(entry)

    return race_info, entries


def fetch_shutuba_upcoming(race_id: str) -> tuple[dict, list[dict]]:
    """
    未来・当日レースの出馬表を取得する。
    URL: https://race.netkeiba.com/race/shutuba.html?race_id={race_id}

    Returns:
        (race_info, [entry_row, ...])
    """
    urls = [
        f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}",
        f"https://race.sp.netkeiba.com/race/shutuba.html?race_id={race_id}",
    ]
    soup = None
    used_sp = False
    for url in urls:
        logger.info(f"Fetching shutuba (upcoming): {url}")
        try:
            soup = get(url)
            used_sp = "sp.netkeiba" in url
            break
        except Exception as e:
            logger.warning(f"Shutuba fetch failed [{race_id}]: {e}")
            continue
    if soup is None:
        return {"race_id": race_id}, []

    if used_sp:
        return _parse_sp_shutuba(soup, race_id)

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
