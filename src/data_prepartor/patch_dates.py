"""
既存の races.parquet に開催日・天気・馬場・開催情報を追加するパッチスクリプト
"""

import re
import time
import logging
from pathlib import Path

import requests
from bs4 import BeautifulSoup
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
DATA_DIR = Path(__file__).parent.parent.parent / "data"


def fetch_race_meta(race_id: str) -> dict:
    url = f"https://db.netkeiba.com/race/{race_id}/"
    time.sleep(1.2)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.encoding = resp.apparent_encoding
        soup = BeautifulSoup(resp.text, "lxml")
    except Exception as e:
        logger.warning(f"Failed {race_id}: {e}")
        return {}

    meta: dict = {}
    data_intro = soup.find("div", class_="data_intro")
    if data_intro is None:
        return meta

    # 日付・開催情報は p タグに入っている
    for tag in data_intro.find_all(["p", "dd", "li"]):
        txt = tag.get_text(" ", strip=True)
        date_m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", txt)
        if date_m:
            meta["date"] = f"{date_m.group(1)}-{int(date_m.group(2)):02d}-{int(date_m.group(3)):02d}"

        # 開催場所（例: 5回中山9日目）
        place_m = re.search(r"\d+回(\S+)\d+日目", txt)
        if place_m:
            meta["place"] = place_m.group(1)

    # 天気・馬場はスパンから
    spans_text = " ".join(s.get_text(strip=True) for s in data_intro.find_all("span"))
    weather_m = re.search(r"天候\s*:\s*(\S+)", spans_text)
    if weather_m:
        meta["weather"] = weather_m.group(1)

    going_m = re.search(r"(?:芝|ダート)\s*:\s*(\S+)", spans_text)
    if going_m:
        meta["going"] = going_m.group(1)

    return meta


def main():
    races_path = DATA_DIR / "races.parquet"
    df = pd.read_parquet(races_path)

    patch_cols = ["date", "weather", "going"]
    for col in patch_cols:
        if col not in df.columns:
            df[col] = None

    # date が未取得のもののみ再フェッチ
    needs_patch = df["date"].isna() | (df["date"] == "")
    targets = df.loc[needs_patch, "race_id"].tolist()
    logger.info(f"Patching {len(targets)} races for date/weather/going...")

    for i, race_id in enumerate(targets):
        meta = fetch_race_meta(race_id)
        for col in patch_cols:
            if col in meta:
                df.loc[df["race_id"] == race_id, col] = meta[col]
        if (i + 1) % 20 == 0:
            logger.info(f"  {i+1}/{len(targets)} done")

    df.to_parquet(races_path, index=False)
    logger.info(f"Saved updated races.parquet ({len(df)} rows)")

    # サマリー
    df["year"] = df["race_id"].str[:4].astype(int)
    print("\n=== 年別レース数 ===")
    print(df["year"].value_counts().sort_index().to_string())
    print("\n=== グレード別レース数 ===")
    print(df["grade"].value_counts().to_string())
    print(f"\n日付取得率: {df['date'].notna().sum()}/{len(df)}")


if __name__ == "__main__":
    main()
