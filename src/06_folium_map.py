"""Stage 6 — Folium geospatial analysis for slides 15-16.

Writes interactive HTML maps to outputs/ and captures PNG screenshots to figures/
via headless Chrome. If no driver is present the HTML is still written and the
deck build falls back to the matplotlib proximity chart produced here.
"""
import math
import time

import folium
import matplotlib.pyplot as plt
import pandas as pd
from folium.plugins import MarkerCluster, MousePosition

import fetch
from config import DATA, FIGURES, OUTPUTS, save

# Lives under datasets/, not api/ — the api/ path 404s.
GEO_CSV = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_geo.csv"
)
NASA_JSC = (29.559684, -95.083097)

# Nearest infrastructure hand-digitised from the coordinates used in the course lab.
PROXIMITY = {
    "CCAFS SLC-40": {"Coastline": (28.56367, -80.57163), "Railway": (28.57209, -80.58527),
                     "Highway": (28.56335, -80.57085), "City (Titusville)": (28.61208, -80.80764)},
    "CCAFS LC-40": {"Coastline": (28.56367, -80.57163), "Railway": (28.57209, -80.58527),
                    "Highway": (28.56335, -80.57085), "City (Titusville)": (28.61208, -80.80764)},
    "KSC LC-39A": {"Coastline": (28.62306, -80.58079), "Railway": (28.57306, -80.65229),
                   "Highway": (28.57368, -80.65370), "City (Titusville)": (28.61208, -80.80764)},
    "VAFB SLC-4E": {"Coastline": (34.63667, -120.62500), "Railway": (34.63659, -120.62384),
                    "Highway": (34.63332, -120.62360), "City (Lompoc)": (34.63915, -120.45771)},
}


def haversine(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in km."""
    r = 6371.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dphi = p2 - p1
    dlam = math.radians(b[1] - a[1])
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def screenshot(html_path, png_name: str) -> bool:
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
    except ImportError:
        print("  selenium not installed — skipping map screenshots")
        return False
    opts = Options()
    for flag in ("--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                 "--window-size=1600,1000", "--hide-scrollbars"):
        opts.add_argument(flag)
    try:
        driver = webdriver.Chrome(options=opts)
    except Exception as exc:  # driver missing or incompatible
        print(f"  chromedriver unavailable ({type(exc).__name__}) — skipping screenshots")
        return False
    try:
        driver.get(html_path.resolve().as_uri())
        time.sleep(4)  # let tiles finish loading before capture
        driver.save_screenshot(str(FIGURES / png_name))
        print(f"  wrote figures/{png_name}")
        return True
    finally:
        driver.quit()


def main() -> None:
    print("Stage 6 — Folium geospatial")
    geo = fetch.cached_csv(GEO_CSV, "spacex_launch_geo.csv")
    sites = geo.groupby("Launch Site", as_index=False).agg(
        Lat=("Lat", "first"), Long=("Long", "first"),
        launches=("class", "size"), successes=("class", "sum"))
    sites["rate"] = sites["successes"] / sites["launches"]

    # --- Map 1: clustered outcome markers -------------------------------------
    m = folium.Map(location=NASA_JSC, zoom_start=5, tiles="cartodbpositron")
    MousePosition().add_to(m)
    cluster = MarkerCluster().add_to(m)
    for _, r in geo.iterrows():
        color = "green" if r["class"] == 1 else "red"
        folium.CircleMarker(
            [r["Lat"], r["Long"]], radius=6, color=color, fill=True, fill_opacity=0.85,
            popup=f"{r['Launch Site']} — {'Success' if r['class'] else 'Failure'}",
        ).add_to(cluster)
    for _, s in sites.iterrows():
        folium.Marker(
            [s["Lat"], s["Long"]],
            icon=folium.DivIcon(html=(
                f'<div style="font-size:12px;font-weight:700;color:#12355b;'
                f'background:rgba(255,255,255,.85);padding:2px 6px;border-radius:4px;">'
                f'{s["Launch Site"]} · {s["rate"]:.0%}</div>')),
        ).add_to(m)
    p1 = OUTPUTS / "launch_sites_outcomes.html"
    m.save(p1)
    screenshot(p1, "folium_site_clusters.png")

    # --- Map 2: proximity lines ----------------------------------------------
    rows = []
    m2 = folium.Map(location=[28.5623, -80.5774], zoom_start=13, tiles="cartodbpositron")
    for site, targets in PROXIMITY.items():
        match = sites[sites["Launch Site"] == site]
        if match.empty:
            continue
        origin = (float(match["Lat"].iloc[0]), float(match["Long"].iloc[0]))
        folium.Marker(origin, icon=folium.Icon(color="blue", icon="rocket", prefix="fa"),
                      popup=site).add_to(m2)
        for label, dest in targets.items():
            d = haversine(origin, dest)
            rows.append({"Launch Site": site, "Feature": label, "Distance (km)": round(d, 2)})
            folium.PolyLine([origin, dest], weight=2, color="#ee9b00", opacity=0.9).add_to(m2)
            folium.Marker(dest, icon=folium.DivIcon(html=(
                f'<div style="font-size:11px;font-weight:700;color:#bb3e03;">'
                f'{label} {d:.2f} km</div>'))).add_to(m2)
    p2 = OUTPUTS / "site_proximity.html"
    m2.save(p2)
    screenshot(p2, "folium_proximity.png")

    prox = pd.DataFrame(rows)
    prox.to_csv(DATA / "site_proximity.csv", index=False)

    # Static fallback so slide 16 always has a rendered visual.
    pivot = prox.pivot_table(index="Launch Site", columns="Feature", values="Distance (km)")
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax, width=0.78, colormap="viridis")
    ax.set(title="Launch Site Proximity to Surrounding Infrastructure",
           ylabel="Distance (km)", xlabel="")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="", fontsize=10, ncol=2)
    save(fig, "folium_proximity_chart.png")

    sites.to_csv(DATA / "site_success_rates.csv", index=False)
    print(f"  wrote {len(sites)} site summaries and 2 interactive maps to outputs/")


if __name__ == "__main__":
    main()
