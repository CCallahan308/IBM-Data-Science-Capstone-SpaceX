"""Stage 7 — Plotly Dash application for slides 17-18.

`python 07_dash_app.py` serves the interactive app on :8050.
`python 07_dash_app.py --export` writes the two slide figures without serving.
"""
import argparse

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html

from config import DATA, FIGURES

CSV = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_dash.csv"
)  # verified reachable
ALL = "ALL"


def load() -> pd.DataFrame:
    local = DATA / "spacex_launch_dash.csv"
    df = pd.read_csv(local) if local.exists() else pd.read_csv(CSV)
    df.to_csv(local, index=False)
    return df


def pie_figure(df: pd.DataFrame, site: str):
    if site == ALL:
        # Across all sites, show each site's share of total successful landings.
        data = df[df["class"] == 1].groupby("Launch Site", as_index=False)["class"].count()
        return px.pie(data, values="class", names="Launch Site",
                      title="Total Successful Launches by Site",
                      color_discrete_sequence=px.colors.sequential.Teal_r)
    sub = df[df["Launch Site"] == site]
    counts = sub["class"].value_counts().rename({1: "Success", 0: "Failure"}).reset_index()
    counts.columns = ["Outcome", "Count"]
    return px.pie(counts, values="Count", names="Outcome",
                  title=f"Landing Outcomes — {site}",
                  color="Outcome",
                  color_discrete_map={"Success": "#0a9396", "Failure": "#c1121f"})


def scatter_figure(df: pd.DataFrame, site: str, lo: float, hi: float):
    sub = df[df["Payload Mass (kg)"].between(lo, hi)]
    if site != ALL:
        sub = sub[sub["Launch Site"] == site]
    return px.scatter(
        sub, x="Payload Mass (kg)", y="class", color="Booster Version Category",
        title=f"Payload Mass vs. Landing Outcome — {site} ({lo:,.0f}-{hi:,.0f} kg)",
        labels={"class": "Landing Outcome (1 = success)"},
        size_max=14, opacity=0.85,
    )


def build_app(df: pd.DataFrame) -> Dash:
    lo, hi = float(df["Payload Mass (kg)"].min()), float(df["Payload Mass (kg)"].max())
    app = Dash(__name__)
    app.layout = html.Div(
        style={"fontFamily": "Inter, Arial, sans-serif", "maxWidth": "1100px",
               "margin": "0 auto", "padding": "24px"},
        children=[
            html.H1("SpaceX Launch Records Dashboard",
                    style={"textAlign": "center", "color": "#12355b"}),
            dcc.Dropdown(
                id="site-dropdown",
                options=[{"label": "All Sites", "value": ALL}]
                + [{"label": s, "value": s} for s in sorted(df["Launch Site"].unique())],
                value=ALL, placeholder="Select a launch site", searchable=True,
            ),
            dcc.Graph(id="success-pie-chart"),
            html.P("Payload range (kg)", style={"fontWeight": 600}),
            dcc.RangeSlider(
                id="payload-slider", min=0, max=10000, step=1000,
                marks={i: f"{i:,}" for i in range(0, 10001, 2500)}, value=[lo, hi],
            ),
            dcc.Graph(id="success-payload-scatter-chart"),
        ],
    )

    @app.callback(Output("success-pie-chart", "figure"), Input("site-dropdown", "value"))
    def _pie(site):
        return pie_figure(df, site)

    @app.callback(
        Output("success-payload-scatter-chart", "figure"),
        Input("site-dropdown", "value"), Input("payload-slider", "value"),
    )
    def _scatter(site, payload_range):
        return scatter_figure(df, site, *payload_range)

    return app


def export(df: pd.DataFrame) -> None:
    """Write static PNGs of the two dashboard panels for the deck."""
    pie_figure(df, ALL).write_image(FIGURES / "dash_success_pie.png",
                                    width=1400, height=800, scale=2)
    scatter_figure(df, ALL, 2000, 8000).write_image(
        FIGURES / "dash_payload_scatter.png", width=1400, height=800, scale=2)
    print("  wrote figures/dash_success_pie.png and figures/dash_payload_scatter.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true",
                        help="write slide figures instead of serving the app")
    args = parser.parse_args()

    frame = load()
    if args.export:
        print("Stage 7 — Dash figure export")
        export(frame)
    else:
        build_app(frame).run(debug=False, port=8050)
