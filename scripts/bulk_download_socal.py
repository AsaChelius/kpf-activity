"""Download a small SoCal L0 dataset spread across multiple dates.

Picks ~5 dates spanning a range of likely solar activity, and pulls a few
frames from each. Total: ~25-30 files, ~4 GB.
"""

from __future__ import annotations

from pathlib import Path

from astropy.table import Table, vstack
from pykoa.koa import Koa

OUT_META = Path("data/metadata")
OUT_DATA = Path("data/socal_bulk")
OUT_META.mkdir(parents=True, exist_ok=True)
OUT_DATA.mkdir(parents=True, exist_ok=True)

# Dates spanning recent SoCal data. Aim for variety in solar activity.
DATES = [
    "2024-05-15",  # active sun
    "2024-09-20",
    "2025-01-10",
    "2025-06-05",
    "2025-12-15",
]
PER_DATE = 6  # frames per date


def main() -> None:
    all_socal: list[Table] = []
    for d in DATES:
        meta_path = OUT_META / f"kpf_{d}.tbl"
        print(f"Querying {d} ...")
        if not meta_path.exists():
            Koa.query_datetime(
                "kpf",
                f"{d} 00:00:00/{d} 23:59:59",
                str(meta_path),
                format="ipac",
            )
        rec = Table.read(str(meta_path), format="ipac")
        socal = rec[rec["object"] == "SoCal"][:PER_DATE]
        print(f"  {len(socal)} SoCal rows kept")
        all_socal.append(socal)

    combined = vstack(all_socal)
    combined_path = OUT_META / "socal_bulk.tbl"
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
