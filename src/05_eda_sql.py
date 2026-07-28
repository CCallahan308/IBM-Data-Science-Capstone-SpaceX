"""Stage 5 — load the launch log into SQLite and run the capstone query set.

Results are rendered as table images so slides 13-14 carry real query output rather
than retyped numbers, and dumped to JSON so the deck build can assert on them.
"""
import json
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd

import fetch
from config import DATA, FIGURES, save

DB = DATA / "spacex.db"
# Lives under labs/module_2/data/, not datasets/ — the datasets/ path 404s.
CSV = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/labs/module_2/data/Spacex.csv"
)

QUERIES: dict[str, tuple[str, str]] = {
    "distinct_sites": (
        "Distinct launch sites",
        "SELECT DISTINCT Launch_Site FROM SPACEXTBL;",
    ),
    "cca_sites": (
        "Five records where the site begins with 'CCA'",
        "SELECT * FROM SPACEXTBL WHERE Launch_Site LIKE 'CCA%' LIMIT 5;",
    ),
    "nasa_payload": (
        "Total payload mass carried for NASA (CRS)",
        """SELECT SUM(PAYLOAD_MASS__KG_) AS total_payload_kg
           FROM SPACEXTBL WHERE Customer = 'NASA (CRS)';""",
    ),
    "avg_f9v11": (
        "Average payload mass, booster version F9 v1.1",
        """SELECT AVG(PAYLOAD_MASS__KG_) AS avg_payload_kg
           FROM SPACEXTBL WHERE Booster_Version = 'F9 v1.1';""",
    ),
    "first_ground_pad": (
        "Date of the first successful ground pad landing",
        """SELECT MIN(Date) AS first_success
           FROM SPACEXTBL WHERE Landing_Outcome = 'Success (ground pad)';""",
    ),
    "drone_ship_4to6k": (
        "Boosters with drone ship success and payload 4000-6000 kg",
        """SELECT Booster_Version, PAYLOAD_MASS__KG_
           FROM SPACEXTBL
           WHERE Landing_Outcome = 'Success (drone ship)'
             AND PAYLOAD_MASS__KG_ BETWEEN 4000 AND 6000
           ORDER BY PAYLOAD_MASS__KG_;""",
    ),
    "mission_outcomes": (
        "Total mission outcomes by category",
        """SELECT Mission_Outcome, COUNT(*) AS n
           FROM SPACEXTBL GROUP BY Mission_Outcome ORDER BY n DESC;""",
    ),
    "max_payload_boosters": (
        "Boosters that carried the maximum payload mass",
        """SELECT DISTINCT Booster_Version, PAYLOAD_MASS__KG_
           FROM SPACEXTBL
           WHERE PAYLOAD_MASS__KG_ = (SELECT MAX(PAYLOAD_MASS__KG_) FROM SPACEXTBL);""",
    ),
    "failures_2015": (
        "2015 drone ship failures by month and booster",
        """SELECT substr(Date, 6, 2) AS month, Booster_Version, Launch_Site
           FROM SPACEXTBL
           WHERE Landing_Outcome = 'Failure (drone ship)' AND substr(Date, 1, 4) = '2015';""",
    ),
    "ranked_outcomes_2010_2017": (
        "Landing outcomes ranked, 2010-06-04 to 2017-03-20",
        """SELECT Landing_Outcome, COUNT(*) AS n
           FROM SPACEXTBL
           WHERE Date BETWEEN '2010-06-04' AND '2017-03-20'
           GROUP BY Landing_Outcome ORDER BY n DESC;""",
    ),
    "success_by_site": (
        "Successful landings by launch site",
        """SELECT Launch_Site,
                  COUNT(*) AS launches,
                  SUM(CASE WHEN Landing_Outcome LIKE 'Success%' THEN 1 ELSE 0 END) AS successes
           FROM SPACEXTBL GROUP BY Launch_Site ORDER BY successes DESC;""",
    ),
}


def table_figure(df: pd.DataFrame, title: str, name: str) -> None:
    """Render a small result set as a clean table image for the slide deck."""
    view = df.head(12)
    height = 1.1 + 0.42 * (len(view) + 1)
    fig, ax = plt.subplots(figsize=(12, height))
    ax.axis("off")
    ax.set_title(title, pad=16, fontsize=15, loc="left")
    tbl = ax.table(
        cellText=view.astype(str).values,
        colLabels=view.columns,
        cellLoc="left",
        loc="upper left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.55)
    for (row, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d7dee3")
        if row == 0:
            cell.set_facecolor("#005f73")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f2f6f8")
    save(fig, name)


def main() -> None:
    print("Stage 5 — SQL analysis")
    df = fetch.cached_csv(CSV, "Spacex.csv")
    df.columns = [c.strip() for c in df.columns]

    if DB.exists():
        DB.unlink()
    with sqlite3.connect(DB) as con:
        df.to_sql("SPACEXTBL", con, index=False)
        print(f"  loaded SPACEXTBL ({len(df)} rows) into {DB.name}")

        results = {}
        for key, (title, sql) in QUERIES.items():
            out = pd.read_sql_query(sql, con)
            results[key] = {"title": title, "sql": " ".join(sql.split()),
                            "rows": out.to_dict(orient="records")}
            table_figure(out, title, f"sql_{key}.png")

    (DATA / "sql_results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"  wrote data/sql_results.json and {len(QUERIES)} table figures to {FIGURES.name}/")


if __name__ == "__main__":
    main()
