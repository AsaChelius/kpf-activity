"""Download 3 SoCal L1 spectra and inspect what's in them."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
from astropy.table import Table
from pykoa.koa import Koa

META = Path("data/metadata/kpf_2025-12-15.tbl")
SOCAL_META = Path("data/metadata/socal_2025-12-15.tbl")
DATA_DIR = Path("data/socal_sample")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rec = Table.read(str(META), format="ipac")
    socal = rec[rec["object"] == "SoCal"]
    print(f"{len(socal)} SoCal rows in {META.name}")

    # Save SoCal-only metadata so we can re-download from this file
    socal[:3].write(str(SOCAL_META), format="ipac", overwrite=True)
    print(f"Saved first 3 to {SOCAL_META}")

    print("\nDownloading L1 (reduced) spectra...")
    Koa.download(
        str(SOCAL_META),
        "ipac",
        str(DATA_DIR),
        lev1file=1,
        start_row=0,
        end_row=2,
    )

    fits_files = sorted(DATA_DIR.rglob("*.fits"))
    print(f"\nGot {len(fits_files)} files:")
    for f in fits_files:
        print(f"  {f.relative_to(DATA_DIR)}  ({f.stat().st_size / 1e6:.1f} MB)")

    if fits_files:
        first = fits_files[0]
        print(f"\nInspecting {first.name}:")
        with fits.open(first) as hdul:
            print(f"  {len(hdul)} HDUs")
            for i, hdu in enumerate(hdul):
                shape = getattr(hdu.data, "shape", None)
                print(
                    f"  [{i}] name={hdu.name!r}  type={type(hdu).__name__}  "
                    f"shape={shape}"
                )
            # Show key header keywords from primary
            primary = hdul[0].header
            for k in ("OBJECT", "TARGNAME", "DATE-OBS", "EXPTIME",
                      "RV", "SCIRV", "ACTIVITY", "AIRMASS", "EL"):
                if k in primary:
                    print(f"    primary[{k}] = {primary[k]}")


if __name__ == "__main__":
    main()
