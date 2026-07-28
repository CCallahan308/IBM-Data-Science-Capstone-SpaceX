"""Stage 2 — scrape the Wikipedia Falcon 9 launch log with BeautifulSoup.

The API omits booster landing *narrative* outcomes and customer/orbit annotations that
Wikipedia carries. The revision is pinned so the table schema cannot drift under us.
"""
import re
import unicodedata

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import DATA

URL = (
    "https://en.wikipedia.org/w/index.php"
    "?title=List_of_Falcon_9_and_Falcon_Heavy_launches&oldid=1027686922"
)

FOOTNOTE = re.compile(r"\[\d+\]")
PAREN_NOTE = re.compile(r"\s*\([^)]*\)")


def clean(cell) -> str:
    """Strip citation markers, non-breaking spaces, and trailing footnote text."""
    text = cell.get_text(" ", strip=True) if hasattr(cell, "get_text") else str(cell)
    text = unicodedata.normalize("NFKD", text).replace("\xa0", " ")
    text = FOOTNOTE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_mass(value: str) -> float | None:
    """'15,600 kg' -> 15600.0; blank, '~', and 'Unknown' -> None."""
    value = PAREN_NOTE.sub("", value)
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*kg", value, flags=re.I)
    return float(m.group(1).replace(",", "")) if m else None


def main() -> None:
    print("Stage 2 — Wikipedia scrape")
    html = requests.get(URL, timeout=60, headers={"User-Agent": "ibm-ds-capstone/1.0"}).text
    soup = BeautifulSoup(html, "lxml")

    # Launch logs are the wikitables whose header row starts with the flight number column.
    tables = [
        t
        for t in soup.find_all("table", class_="wikitable")
        if t.find("th") and "flight no" in clean(t.find("th")).lower()
    ]
    print(f"  {len(tables)} launch tables matched")

    rows: list[dict] = []
    for table in tables:
        headers = [clean(th) for th in table.find_all("tr")[0].find_all("th")]
        for tr in table.find_all("tr")[1:]:
            cells = tr.find_all(["td", "th"])
            # Sub-rows carrying only mission commentary have far fewer cells.
            if len(cells) < len(headers) - 1:
                continue
            record = dict(zip(headers, [clean(c) for c in cells]))
            flight = record.get(headers[0], "").split()
            if not flight or not flight[0].isdigit():
                continue
            rows.append(
                {
                    "FlightNo": int(flight[0]),
                    "Date": record.get("Date and time ( UTC )", "").split(",")[0],
                    "BoosterVersion": record.get("Version, Booster", ""),
                    "LaunchSite": record.get("Launch site", ""),
                    "Payload": record.get("Payload", ""),
                    "PayloadMass": parse_mass(record.get("Payload mass", "")),
                    "Orbit": record.get("Orbit", ""),
                    "Customer": record.get("Customer", ""),
                    "LaunchOutcome": record.get("Launch outcome", ""),
                    "BoosterLanding": record.get("Booster landing", ""),
                }
            )

    df = pd.DataFrame(rows).drop_duplicates(subset="FlightNo").sort_values("FlightNo")
    df.to_csv(DATA / "spacex_web_scraped.csv", index=False)
    print(f"  wrote data/spacex_web_scraped.csv ({len(df)} rows)")


if __name__ == "__main__":
    main()
