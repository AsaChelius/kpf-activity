"""Smoke test: find orders in one L0 frame, plot, save results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from kpf_activity.orders import extract_order_strips, find_order_centers

L0 = next(Path("data/socal_bulk/lev0").glob("*.fits"))


def main() -> None:
    print(f"Reading {L0.name}")
    with fits.open(L0) as hdul:
        green1 = hdul["GREEN_AMP1"].data.astype(np.float32)

    centers = find_order_centers(green1, min_separation=30)
    print(f"Found {len(centers)} order centers (rows): {centers[:10]} ...")

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(13, 8),
                             gridspec_kw={"width_ratios": [3, 1]})

    # Detector with order centers marked
    ax_img = axes[0]
    vmin, vmax = np.percentile(green1, [5, 99])
    ax_img.imshow(green1, cmap="gray", vmin=vmin, vmax=vmax,
                  origin="lower", aspect="auto")
    for c in centers:
        ax_img.axhline(c, color="red", alpha=0.4, lw=0.6)
    ax_img.set_title(f"GREEN_AMP1 with {len(centers)} detected orders")
    ax_img.set_xlabel("column"); ax_img.set_ylabel("row")

    # 1D collapsed profile
    profile = np.median(green1, axis=1)
    ax_prof = axes[1]
    ax_prof.plot(profile, np.arange(len(profile)), color="black", lw=0.5)
    ax_prof.scatter(profile[centers], centers, color="red", s=12, zorder=3)
    ax_prof.set_title("median profile")
    ax_prof.set_xlabel("counts"); ax_prof.invert_yaxis()
    ax_prof.set_ylim(len(profile), 0)

    fig.tight_layout()
    out = "kpf_orders_detected.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")

    # Verify strip extraction works
    strips = extract_order_strips(green1, centers, half_height=8)
    print(f"Strip array shape: {strips.shape}  "
          f"(n_orders={len(centers)}, height={strips.shape[1]}, width={strips.shape[2]})")


if __name__ == "__main__":
    main()
