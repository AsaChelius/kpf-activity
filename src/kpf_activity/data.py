"""SoCal L0 frame -> tensor + SILSO sunspot target."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from torch.utils.data import Dataset
from torchvision.transforms.functional import resize

from kpf_activity.sunspots import fetch_sunspots, ssn_for_date


class SoCalDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Each item: (4-channel downsampled detector image, sunspot number)."""

    def __init__(
        self,
        frames_dir: str | Path,
        target_size: tuple[int, int] = (256, 128),
        min_file_size: int = 100_000_000,  # 100 MB; incomplete downloads are smaller
    ) -> None:
        all_fits = sorted(Path(frames_dir).rglob("*.fits"))
        self.frames = [p for p in all_fits if p.stat().st_size >= min_file_size]
        if not self.frames:
            raise RuntimeError(
                f"no complete FITS files under {frames_dir} "
                f"(found {len(all_fits)} files but all under {min_file_size} bytes)"
            )
        self.target_size = target_size
        self.ssn_df = fetch_sunspots()

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.frames[idx]
        with fits.open(path) as hdul:
            amps: list[torch.Tensor] = []
            for hdu in hdul[1:5]:
                arr = hdu.data.astype(np.float32)
                t = torch.from_numpy(arr)[None, None, ...]
                t = resize(t, list(self.target_size), antialias=True)
                amps.append(t[0, 0])
            stacked = torch.stack(amps)  # (4, H, W)
            # huge dynamic range, log compress + per-channel z-score
            stacked = torch.log10(stacked.clamp(min=1.0))
            mean = stacked.mean(dim=(1, 2), keepdim=True)
            std = stacked.std(dim=(1, 2), keepdim=True) + 1e-6
            stacked = (stacked - mean) / std

            date_obs = hdul[0].header["DATE-OBS"]

        ssn = ssn_for_date(date_obs, self.ssn_df)
        target = float(ssn) if ssn is not None else 0.0
        return stacked, torch.tensor(target, dtype=torch.float32)
