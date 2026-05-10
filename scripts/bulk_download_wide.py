"""Download SoCal frames across many dates for real generalization training."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from astropy.table import Table, vstack
from pykoa.koa import Koa

OUT_META = Path("data/metadata")
OUT_DATA = Path("data/socal_wide")
OUT_META.mkdir(parents=True, exist_ok=True)
OUT_DATA.mkdir(parents=True, exist_ok=True)

# 30 dates spanning ~16 months at uneven cadence to span varying activity
DATES = [
    "2024-04-15", "2024-05-15", "2024-06-15", "2024-07-15", "2024-08-15",
    "2024-09-15", "2024-10-15", "2024-11-15", "2024-12-15",
    "2025-01-15", "2025-02-15", "2025-03-15", "2025-04-15", "2025-05-15",
    "2025-06-15", "2025-07-15", "2025-08-15", "2025-09-15", "2025-10-15",
    "2025-11-15", "2025-12-15",
    "2024-04-22", "2024-08-22", "2024-12-22",
    "2025-04-22", "2025-08-22", "2025-12-22",
    "2025-02-22", "2025-06-22", "2025-10-22",
]
PER_DATE = 5


def main() -> None:
    all_socal: list[Table] = []
    for d in DATES:
        meta_path = OUT_META / f"kpf_{d}.tbl"
        if not meta_path.exists():
            print(f"Querying {d} ...")
            Koa.query_datetime(
                "kpf",
                f"{d} 00:00:00/{d} 23:59:59",
                str(meta_path),
                format="ipac",
            )
        rec = Table.read(str(meta_path), format="ipac")
        socal = rec[rec["object"] == "SoCal"][:PER_DATE]
        if len(socal) == 0:
            print(f"  {d}: no SoCal data, skipping")
            continue
        all_socal.append(socal)

    combined = vstack(all_socal)
    combined_path = OUT_META / "socal_wide.tbl"
    combined.write(str(combined_path), format="ipac", overwrite=True)
    print(f"\nTotal: {len(combined)} SoCal frames in {combined_path}")

    print(f"Downloading L0 frames to {OUT_DATA} ...")
    Koa.download(
        str(combined_path),
        "ipac",
        str(OUT_DATA),
        lev0file=1,
        start_row=0,
        end_row=len(combined) - 1,
    )
    print("Done.")


if __name__ == "__main__":
    main()
