"""Stage 1 — collect Falcon 9 launch records from the SpaceX REST API v4.

The /launches/past payload stores rocket, payload, launchpad and core as opaque IDs.
Each is resolved against its own endpoint, then flattened into one row per launch.
"""
import json

import pandas as pd

import fetch
from config import DATA

BASE = "https://api.spacexdata.com/v4"
LAUNCHES = f"{BASE}/launches/past"

# The community SpaceX API was archived read-only in June 2026 and now returns
# Cloudflare 5xx intermittently. IBM hosts a snapshot of this exact stage's output
# for the course, so fall back to it rather than failing four downstream stages.
MIRROR = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_1.csv"
)

session = fetch.session()

_cache: dict[str, dict] = {}


def lookup(endpoint: str, oid: str | None) -> dict:
    """Resolve one ID against an endpoint, memoised across the whole run."""
    if not oid:
        return {}
    key = f"{endpoint}/{oid}"
    if key not in _cache:
        try:
            _cache[key] = fetch.get(f"{BASE}/{key}", retries=2, timeout=30,
                                    sess=session).json()
        except (fetch.FetchError, ValueError):
            _cache[key] = {}
    return _cache[key]


def flatten(launch: dict) -> dict | None:
    # Multi-payload and multi-core flights (Falcon Heavy) are out of scope for a
    # single-booster landing model, so keep only single-core single-payload launches.
    cores, payloads = launch.get("cores", []), launch.get("payloads", [])
    if len(cores) != 1 or len(payloads) != 1:
        return None

    core_entry = cores[0]
    rocket = lookup("rockets", launch.get("rocket"))
    payload = lookup("payloads", payloads[0])
    pad = lookup("launchpads", launch.get("launchpad"))
    core = lookup("cores", core_entry.get("core"))

    return {
        "FlightNumber": launch.get("flight_number"),
        "Date": pd.to_datetime(launch.get("date_utc")).date(),
        "BoosterVersion": rocket.get("name"),
        "PayloadMass": payload.get("mass_kg"),
        "Orbit": payload.get("orbit"),
        "LaunchSite": pad.get("name"),
        # Outcome pairs landing success with the landing surface, e.g. "True ASDS".
        "Outcome": f"{core_entry.get('landing_success')} {core_entry.get('landing_type')}",
        "Flights": core_entry.get("flight"),
        "GridFins": core_entry.get("gridfins"),
        "Reused": core_entry.get("reused"),
        "Legs": core_entry.get("legs"),
        "LandingPad": core_entry.get("landpad"),
        "Block": core.get("block"),
        "ReusedCount": core.get("reuse_count"),
        "Serial": core.get("serial"),
        "Longitude": pad.get("longitude"),
        "Latitude": pad.get("latitude"),
    }


def from_api() -> pd.DataFrame:
    launches = fetch.get(LAUNCHES, retries=4, timeout=60, sess=session).json()
    print(f"  {len(launches)} past launches returned")
    rows = [r for r in (flatten(x) for x in launches) if r]
    return pd.DataFrame(rows)


def main() -> None:
    print("Stage 1 — SpaceX API v4")
    source = LAUNCHES
    try:
        df = from_api()
    except (fetch.FetchError, ValueError) as exc:
        print(f"  ! live API unavailable ({exc})")
        print("  ! falling back to the IBM course snapshot")
        df = fetch.cached_csv(MIRROR, "dataset_part_1_mirror.csv")
        source = MIRROR
        print(f"  {len(df)} launches from snapshot")

    # The capstone scope is Falcon 9 only; Falcon 1 flights predate recovery attempts.
    df = df[df["BoosterVersion"] == "Falcon 9"].reset_index(drop=True)
    df["FlightNumber"] = range(1, len(df) + 1)

    df.to_csv(DATA / "dataset_part_1.csv", index=False)
    (DATA / "api_summary.json").write_text(
        json.dumps(
            {
                "endpoint": source,
                "live_api": source == LAUNCHES,
                "falcon9_rows": int(len(df)),
                "date_range": [str(df["Date"].min()), str(df["Date"].max())],
                "null_payload_mass": int(df["PayloadMass"].isna().sum()),
                "launch_sites": sorted(df["LaunchSite"].dropna().unique().tolist()),
            },
            indent=2,
        )
    )
    print(f"  wrote data/dataset_part_1.csv ({len(df)} Falcon 9 rows)")


if __name__ == "__main__":
    main()
