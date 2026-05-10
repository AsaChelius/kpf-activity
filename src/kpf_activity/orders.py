"""Find echelle order positions automatically from the brightness profile."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def find_order_centers(
    amp_image: np.ndarray,
    *,
    min_separation: int = 30,
    n_orders: int | None = None,
) -> np.ndarray:
    """Return row indices of bright horizontal stripes (echelle orders).

    Parameters
    ----------
    amp_image : (H, W) float
        One amplifier image from a KPF L0 file.
    min_separation : int
        Minimum row gap between adjacent peaks.
    n_orders : int, optional
        If given, return only the n_orders brightest peaks.

    Returns
    -------
    row indices of detected order centers (sorted top-to-bottom)
    """
    profile = np.median(amp_image, axis=1)  # collapse columns -> 1D
    # use prominence (height above local baseline) instead of absolute height
    # so we don't depend on the detector's pedestal level
    prominence = (np.percentile(profile, 95) - np.percentile(profile, 50)) * 0.3
    peaks, props = find_peaks(profile, prominence=prominence, distance=min_separation)
    if n_orders is not None and len(peaks) > n_orders:
        order = np.argsort(props["prominences"])[::-1][:n_orders]
        peaks = np.sort(peaks[order])
    return peaks


def extract_order_strips(
    amp_image: np.ndarray,
    centers: np.ndarray,
    *,
    half_height: int = 8,
) -> np.ndarray:
    """Cut horizontal strips of (2*half_height+1) rows around each order center.

    Returns
    -------
    (n_orders, 2*half_height+1, W) array
    """
    h = amp_image.shape[0]
    strips = []
    for c in centers:
        lo = max(0, c - half_height)
        hi = min(h, c + half_height + 1)
        strip = amp_image[lo:hi]
        # pad to consistent height if at edges
        if strip.shape[0] != 2 * half_height + 1:
            pad = 2 * half_height + 1 - strip.shape[0]
            if c - half_height < 0:
                strip = np.pad(strip, ((pad, 0), (0, 0)), mode="edge")
            else:
                strip = np.pad(strip, ((0, pad), (0, 0)), mode="edge")
        strips.append(strip)
    return np.stack(strips)
