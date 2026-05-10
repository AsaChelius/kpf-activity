"""Look inside one L0 SoCal frame: detector images, telemetry, pyrheliometer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

L0 = next(Path("data/socal_sample/lev0").glob("*.fits"))


def main() -> None:
    print(f"Inspecting {L0.name}\n")
    with fits.open(L0) as hdul:
        # Primary header — what does KPF tell us about this exposure?
        primary = hdul[0].header
        keys_of_interest = [
            "OBJECT", "TARGNAME", "DATE-OBS", "UT", "EXPTIME",
            "AIRMASS", "EL", "AZ", "RA", "DEC",
            "GREEN", "RED", "CA_HK",
            "OBSGREEN", "OBSRED",
            "SUNALT", "SUNAZ",
            "PYRHA", "PYRHB", "PYRHC", "PYRH",
        ]
        print("Primary header (selected):")
        for k in keys_of_interest:
            if k in primary:
                print(f"  {k:12s} = {primary[k]!r}")
        print(f"  ({len(primary)} total cards)\n")

        # Detector amplifier images
        print("Detector images:")
        for hdu in hdul[1:5]:  # GREEN_AMP1, GREEN_AMP2, RED_AMP1, RED_AMP2
            data = hdu.data
            print(
                f"  {hdu.name:14s}  shape={data.shape}  dtype={data.dtype}  "
                f"min={data.min():>8.0f}  max={data.max():>8.0f}  "
                f"mean={data.mean():>8.1f}  median={np.median(data):>8.1f}"
            )
        print()

        # TELEMETRY table — time series of sensors during exposure
        tel = hdul["TELEMETRY"]
        print(f"TELEMETRY table: {len(tel.data)} rows, columns:")
        for col in tel.data.columns:
            print(f"  {col.name:30s}  format={col.format}")
        if len(tel.data) > 0:
            print(f"  example row 0: {dict(zip(tel.data.columns.names, tel.data[0]))}")
        print()

        # PYRHELIOMETER — direct solar-flux measurements during exposure
        pyrh = hdul["SOCAL PYRHELIOMETER"]
        print(f"SOCAL PYRHELIOMETER: {len(pyrh.data)} rows, columns:")
        for col in pyrh.data.columns:
            print(f"  {col.name:30s}  format={col.format}")
        if len(pyrh.data) > 0:
            print()
            for i in range(min(3, len(pyrh.data))):
                row = dict(zip(pyrh.data.columns.names, pyrh.data[i]))
                print(f"  row {i}: {row}")


if __name__ == "__main__":
    main()
