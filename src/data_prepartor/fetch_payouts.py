"""払戻データスクレイパー
race.sp.netkeiba.com の race_result ページから各馬券の払戻情報を取得する。

出力: data/race_payouts.parquet
列: race_id, bet_type, combination, payout, ninki
  - bet_type: Tansho / Fukusho / Wakuren / Umaren / Wide / Umatan / Fuku3 / Tan3
  - combination: "4" や "4-10" の形式
  - payout: 円 (int)
  - ninki: 人気順位 (int, NaN可)
"""

import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    )
}
REQUEST_INTERVAL = 1.2

BET_CLASSES = {
    "Tansho": "単勝",
    "Fukusho": "複勝",
    "Wakuren": "枠連",
    "Umaren": "馬連",
    "Wide": "ワイド",
    "Umatan": "馬単",
    "Fuku3": "3連複",
    "Tan3": "3連単",
}


def _parse_numbers(td) -> list[list[str]]:
    """td.Result 内から組み合わせを抽出する。
    - Tansho/Fukusho: <span> ごとに 1 頭 → [[n], [n], ...]
    - 他 (Umaren 等): <ul><li><span> で行単位 → 1行内の番号をまとめる
    返り値は「1 購入単位 = 1 組み合わせ」のリスト。
    """
    uls = td.find_all("ul")
    if uls:
        # 1 ul = 1 組み合わせ
        combos = []
        for ul in uls:
            nums = []
            for li in ul.find_all("li"):
                txt = li.get_text(" ", strip=True)
                if txt:
                    nums.extend(re.findall(r"\d+", txt))
            if nums:
                combos.append(nums)
        if combos:
            return combos
        # fallback: all li at same level
        lis = td.find_all("li")
        nums = []
        for li in lis:
            nums.extend(re.findall(r"\d+", li.get_text(" ", strip=True)))
        return [nums] if nums else []
    # Tansho / Fukusho: Result 内の直接の数字を行ごとに分解
    raw_html = str(td)
    segments = re.split(r"<br\s*/?>", raw_html)
    combos = []
    for seg in segments:
        nums = re.findall(r">(\d+)<", seg)
        if nums:
            combos.append(nums)
    if not combos:
        # fallback plain text
        for txt in td.get_text("\n", strip=True).split("\n"):
            nums = re.findall(r"\d+", txt)
            if nums:
                combos.append(nums)
    return combos


def _parse_payouts(td) -> list[int]:
    """td.Payout から円金額を順に抽出する。"""
    raw = td.get_text("\n", strip=True)
    return [int(x.replace(",", "")) for x in re.findall(r"([\d,]+)円", raw)]


def _parse_ninki(td) -> list[int | None]:
    """td.Ninki から人気順位を順に抽出する。"""
    if td is None:
        return []
    raw = td.get_text("\n", strip=True)
    results = []
    for chunk in re.finditer(r"(\d+)人気", raw):
        results.append(int(chunk.group(1)))
    return results


def fetch_payouts(race_id: str) -> list[dict]:
    """1 レース分の払戻を取得する。"""
    url = f"https://race.sp.netkeiba.com/?pid=race_result&race_id={race_id}"
    time.sleep(REQUEST_INTERVAL)
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
    except Exception as e:
        logger.warning(f"payout fetch failed [{race_id}]: {e}")
        return []
    r.encoding = "euc_jp"
    soup = BeautifulSoup(r.text, "lxml")
    table = soup.select_one("table.Payout_Detail_Table")
    if table is None:
        return []

    rows: list[dict] = []
    for tr in table.find_all("tr"):
        classes = tr.get("class", [])
        bet_class = next((c for c in classes if c in BET_CLASSES), None)
        if bet_class is None:
            continue
        result_td = tr.find("td", class_="Result")
        payout_td = tr.find("td", class_="Payout")
        ninki_td = tr.find("td", class_="Ninki")
        if result_td is None or payout_td is None:
            continue
        combos = _parse_numbers(result_td)
        payouts = _parse_payouts(payout_td)
        ninkis = _parse_ninki(ninki_td)
        for i, combo in enumerate(combos):
            payout = payouts[i] if i < len(payouts) else None
            ninki = ninkis[i] if i < len(ninkis) else None
            rows.append({
                "race_id": race_id,
                "bet_type": bet_class,
                "combination": "-".join(combo),
                "payout": payout,
                "ninki": ninki,
            })
    return rows


def main():
    data_dir = Path("data")
    races = pd.read_parquet(data_dir / "races.parquet")
    out_path = data_dir / "race_payouts.parquet"

    done_ids: set[str] = set()
    if out_path.exists():
        existing = pd.read_parquet(out_path)
        done_ids = set(existing["race_id"].unique())
        logger.info(f"既取得: {len(done_ids)} レース")
    else:
        existing = pd.DataFrame()

    target_ids = [rid for rid in races["race_id"].tolist() if rid not in done_ids]
    logger.info(f"対象: {len(target_ids)} / 全 {len(races)} レース")

    buffer: list[dict] = []
    for i, rid in enumerate(target_ids, 1):
        rows = fetch_payouts(rid)
        if rows:
            buffer.extend(rows)
        if i % 50 == 0:
            logger.info(f"  [{i}/{len(target_ids)}] collected={len(buffer)}")
            if buffer:
                _save(buffer, existing, out_path)
                existing = pd.read_parquet(out_path)
                buffer = []

    if buffer:
        _save(buffer, existing, out_path)

    final = pd.read_parquet(out_path)
    logger.info(f"完了: {final['race_id'].nunique()} レース, {len(final)} 行")
    print(final["bet_type"].value_counts())


def _save(buffer: list[dict], existing: pd.DataFrame, out_path: Path):
    new_df = pd.DataFrame(buffer)
    merged = pd.concat([existing, new_df], ignore_index=True) if len(existing) else new_df
    merged = merged.drop_duplicates(subset=["race_id", "bet_type", "combination"])
    merged.to_parquet(out_path, index=False)


if __name__ == "__main__":
    main()
