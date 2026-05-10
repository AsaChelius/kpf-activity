"""Find SoCal observations in the KOA archive for a recent date.

Just queries metadata; downloads no spectra. Used to figure out what to filter
on (imtype, target, progid) and what file sizes we're dealing with.
"""

from __future__ import annotations

import sys
from pathlib import Path

from astropy.table import Table
from pykoa.koa import Koa

OUT_DIR = Path("data/metadata")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    table_path = OUT_DIR / "kpf_2025-12-15.tbl"

    print("Querying KOA for KPF observations on 2025-12-15...")
    Koa.query_datetime(
        "kpf",
        "2025-12-15 00:00:00/2025-12-15 23:59:59",
        str(table_path),
        format="ipac",
    )

    if not table_path.exists():
        sys.exit("query returned no metadata file")

    rec = Table.read(str(table_path), format="ipac")
    print(f"\nGot {len(rec)} rows")
    print(f"Columns: {rec.colnames}\n")

    # show distinct target / imtype to find SoCal
    interesting_cols = [c for c in
                        ("targname", "target", "imtype", "object", "progid", "ofname")
                        if c in rec.colnames]
    for col in interesting_cols:
        values = sorted({str(v) for v in rec[col]})
        print(f"distinct {col} ({len(values)}):")
        for v in values[:30]:
            print(f"  {v}")
        if len(values) > 30:
            print(f"  ... ({len(values) - 30} more)")
        print()

    # Look for SoCal-flavoured rows
    print("\nSearching for SoCal rows...")
    for col in ("targname", "object", "ofname"):
        if col in rec.colnames:
            mask = [bool(v) and ("socal" in str(v).lower() or "sun" in str(v).lower())
                    for v in rec[col]]
            n = sum(mask)
            print(f"  matches in {col}: {n}")
            if n > 0 and n < 20:
                for row in rec[mask][:5]:
                    print(f"    {col}={row[col]!r}  imtype={row.get('imtype', '?')!r}")
                break


if __name__ == "__main__":
    main()
