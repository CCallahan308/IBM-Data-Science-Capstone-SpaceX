"""Stage 4 — exploratory figures for slides 10-12."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import DATA, save

PALETTE = {0: "#c1121f", 1: "#0a9396"}


def relabel_hue(ax) -> None:
    """Rename the hue legend entries in place.

    Calling ax.legend(labels=[...]) after sns.scatterplot discards seaborn's proxy
    handles and rebuilds from axes children, which yields an empty legend. Editing
    the existing legend's text objects keeps the handles intact.
    """
    legend = ax.get_legend()
    if legend is None:
        return
    legend.set_title("Landing")
    for text, label in zip(legend.texts, ["Failure", "Success"]):
        text.set_text(label)


def main() -> None:
    print("Stage 4 — EDA figures")
    df = pd.read_csv(DATA / "dataset_part_2.csv")
    df["Year"] = pd.to_datetime(df["Date"]).dt.year

    # --- Slide 10 -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.scatterplot(data=df, x="FlightNumber", y="LaunchSite", hue="Class",
                    palette=PALETTE, s=110, ax=ax)
    ax.set(title="Flight Number vs. Launch Site", xlabel="Flight Number", ylabel="")
    relabel_hue(ax)
    save(fig, "eda_flightnumber_launchsite.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.scatterplot(data=df, x="PayloadMass", y="LaunchSite", hue="Class",
                    palette=PALETTE, s=110, ax=ax)
    ax.set(title="Payload Mass vs. Launch Site", xlabel="Payload Mass (kg)", ylabel="")
    relabel_hue(ax)
    save(fig, "eda_payload_launchsite.png")

    # --- Slide 11 -------------------------------------------------------------
    orbit_rate = df.groupby("Orbit")["Class"].agg(["mean", "size"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#0a9396" if v >= 0.6 else "#ee9b00" if v > 0 else "#c1121f"
              for v in orbit_rate["mean"]]
    ax.barh(orbit_rate.index, orbit_rate["mean"], color=colors)
    for y, (rate, n) in enumerate(orbit_rate.itertuples(index=False)):
        ax.text(rate + 0.015, y, f"{rate:.0%}  (n={n})", va="center", fontsize=11)
    ax.set(title="Landing Success Rate by Orbit Type", xlabel="Success Rate", xlim=(0, 1.18))
    save(fig, "eda_success_by_orbit.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.scatterplot(data=df, x="FlightNumber", y="Orbit", hue="Class",
                    palette=PALETTE, s=110, ax=ax)
    ax.set(title="Flight Number vs. Orbit Type", xlabel="Flight Number", ylabel="")
    relabel_hue(ax)
    save(fig, "eda_flightnumber_orbit.png")

    # --- Slide 12 -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.scatterplot(data=df, x="PayloadMass", y="Orbit", hue="Class",
                    palette=PALETTE, s=110, ax=ax)
    ax.set(title="Payload Mass vs. Orbit Type", xlabel="Payload Mass (kg)", ylabel="")
    relabel_hue(ax)
    save(fig, "eda_payload_orbit.png")

    yearly = df.groupby("Year")["Class"].mean()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(yearly.index, yearly.values, marker="o", linewidth=2.5, color="#005f73")
    ax.fill_between(yearly.index, yearly.values, alpha=0.12, color="#005f73")
    for x, y in yearly.items():
        ax.annotate(f"{y:.0%}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=10)
    ax.set(title="Annual Landing Success Rate", xlabel="Year",
           ylabel="Success Rate", ylim=(0, 1.12))
    save(fig, "eda_yearly_success.png")

    # Correlation heatmap of the numeric drivers, used as a supporting visual.
    numeric = df[["FlightNumber", "PayloadMass", "Flights", "Block", "ReusedCount", "Class"]]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Numeric Feature Correlation with Landing Class")
    save(fig, "eda_correlation.png")


if __name__ == "__main__":
    main()
