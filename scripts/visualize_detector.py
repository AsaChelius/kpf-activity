"""Render the 4 KPF amplifier images so we can see what the CNN will train on."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

L0 = next(Path("data/socal_sample/lev0").glob("*.fits"))


def main() -> None:
    print(f"Reading {L0.name}")
    with fits.open(L0) as hdul:
        amps = {hdu.name: hdu.data for hdu in hdul[1:5]}

    fig, axes = plt.subplots(2, 2, figsize=(12, 14))
    for ax, (name, data) in zip(axes.ravel(), amps.items()):
        # Echelle frames have huge dynamic range. Use percentile-based stretch.
        vmin = np.percentile(data, 5)
        vmax = np.percentile(data, 99)
        im = ax.imshow(data, vmin=vmin, vmax=vmax, cmap="gray", origin="lower")
        ax.set_title(f"{name}  shape={data.shape}")
        plt.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle(f"KPF L0 detector — {L0.name}", fontsize=11)
    fig.tight_layout()
    out = "kpf_l0_detector.png"
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
