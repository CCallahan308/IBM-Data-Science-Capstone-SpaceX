"""Stage 3 — wrangle: impute, encode the target, one-hot the categoricals.

Emits two artifacts:
  dataset_part_2.csv — human-readable, used by EDA/Folium/Dash
  dataset_part_3.csv — fully numeric feature matrix, used by the models
"""
import json

import pandas as pd

from config import DATA

# Landing outcomes that mean the booster was NOT recovered. "None None" is a launch
# with no recovery attempt; ASDS/Ocean/Nothing describe where the failure occurred.
BAD_OUTCOMES = {"False ASDS", "False Ocean", "False RTLS", "None ASDS", "None None"}

FEATURES = [
    "FlightNumber", "PayloadMass", "Flights", "Block", "ReusedCount",
    "Orbit", "LaunchSite", "GridFins", "Reused", "Legs", "LandingPad", "Serial",
]
CATEGORICAL = ["Orbit", "LaunchSite", "LandingPad", "Serial"]
BOOLEAN = ["GridFins", "Reused", "Legs"]


def main() -> None:
    print("Stage 3 — data wrangling")
    df = pd.read_csv(DATA / "dataset_part_1.csv")
    # Cast out of numpy scalars up front: json.dumps rejects int64 dict *keys*
    # outright, and default=str never applies to keys.
    audit = {
        "rows_in": int(len(df)),
        "nulls_before": {str(k): int(v) for k, v in df.isna().sum().items()},
    }

    # PayloadMass is missing where the customer never disclosed it. Mean imputation
    # keeps the row (each launch is scarce) without shifting the column centre.
    payload_mean = df["PayloadMass"].mean()
    df["PayloadMass"] = df["PayloadMass"].fillna(payload_mean)
    audit["payload_mass_mean_imputed"] = round(float(payload_mean), 2)

    # LandingPad legitimately has no value for RTLS/ocean attempts. Encode the absence
    # as its own level rather than dropping the row.
    df["LandingPad"] = df["LandingPad"].fillna("None")
    df = df.dropna(subset=["Orbit", "LaunchSite", "Block"])

    df["Class"] = (~df["Outcome"].isin(BAD_OUTCOMES)).astype(int)
    audit["class_balance"] = {
        int(k): int(v) for k, v in df["Class"].value_counts().sort_index().items()
    }
    audit["success_rate"] = round(float(df["Class"].mean()), 4)

    df.to_csv(DATA / "dataset_part_2.csv", index=False)

    X = df[FEATURES].copy()
    for col in BOOLEAN:
        X[col] = X[col].astype(int)
    X = pd.get_dummies(X, columns=CATEGORICAL, dtype=int)
    X["Class"] = df["Class"].values
    X.to_csv(DATA / "dataset_part_3.csv", index=False)

    audit["feature_columns"] = int(X.shape[1] - 1)
    (DATA / "wrangling_audit.json").write_text(json.dumps(audit, indent=2, default=str))

    print(f"  imputed PayloadMass mean = {payload_mean:,.0f} kg")
    print(f"  class balance {audit['class_balance']} (success rate {audit['success_rate']:.1%})")
    print(f"  wrote dataset_part_2.csv and dataset_part_3.csv ({X.shape[1] - 1} features)")


if __name__ == "__main__":
    main()
