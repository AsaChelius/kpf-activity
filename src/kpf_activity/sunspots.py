"""Fetch SILSO daily total sunspot number. Used as the activity regression target."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

SILSO_URL = "https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.csv"
CACHE = Path("data/sunspots_silso.csv")

COLS = ["year", "month", "day", "year_frac", "ssn", "ssn_std", "n_obs", "definitive"]


def fetch_sunspots(refresh: bool = False) -> pd.DataFrame:
    """Pull the full SILSO daily total sunspot CSV (1818 to present, ~75k rows).

    Cached locally; pass refresh=True to re-download.
    """
    if CACHE.exists() and not refresh:
        df = pd.read_csv(CACHE)
    else:
        print(f"Fetching {SILSO_URL} ...")
        r = requests.get(SILSO_URL, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(
            StringIO(r.text),
            sep=";",
            header=None,
            names=COLS,
            engine="python",
        )
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CACHE, index=False)
        print(f"Cached to {CACHE} ({len(df)} rows)")

    df["date"] = pd.to_datetime(
        dict(year=df["year"], month=df["month"], day=df["day"])
    )
    return df


def ssn_for_date(date_str: str, df: pd.DataFrame | None = None) -> int | None:
    """Daily SSN for one ISO date. Returns None if not in record."""
    df = df if df is not None else fetch_sunspots()
    target = pd.to_datetime(date_str)
    row = df.loc[df["date"] == target]
    if row.empty:
        return None
    val = int(row["ssn"].iloc[0])
    return val if val >= 0 else None  # SILSO uses -1 for missing


if __name__ == "__main__":
    df = fetch_sunspots()
    print(f"\nLoaded {len(df)} days of SILSO data")
    print(f"Range: {df['date'].min().date()} to {df['date'].max().date()}\n")

    for d in ["2024-05-15", "2024-09-20", "2025-01-10",
              "2025-06-05", "2025-12-15"]:
        ssn = ssn_for_date(d, df)
        print(f"  {d}  SSN = {ssn}")
