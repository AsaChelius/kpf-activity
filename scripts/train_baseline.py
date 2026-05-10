"""Train a small CNN to predict daily SSN from raw KPF L0 frames.

Quick baseline. Splits frames by date so train/val don't share days.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from kpf_activity.data import SoCalDataset
from kpf_activity.model import ActivityCNN

DATA_DIR = Path("data/socal_bulk")
EPOCHS = 30
BATCH = 4
LR = 1e-3
SEED = 0


def split_by_date(ds: SoCalDataset, val_frac: float = 0.3
                  ) -> tuple[list[int], list[int]]:
    """Group by DATE-OBS so we never train and validate on the same day."""
    from astropy.io import fits  # local import keeps top clean

    dates: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(ds.frames):
        with fits.open(p) as hdul:
            d = hdul[0].header["DATE-OBS"]
        dates[d].append(i)

    rng = random.Random(SEED)
    all_dates = sorted(dates)
    rng.shuffle(all_dates)
    n_val = max(1, int(round(len(all_dates) * val_frac)))
    val_dates = set(all_dates[:n_val])

    train_idx, val_idx = [], []
    for d, idxs in dates.items():
        (val_idx if d in val_dates else train_idx).extend(idxs)
    return train_idx, val_idx


def main() -> None:
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    print(f"Loading frames from {DATA_DIR} ...")
    ds = SoCalDataset(DATA_DIR)
    print(f"  {len(ds)} frames")

    train_idx, val_idx = split_by_date(ds)
    print(f"  train: {len(train_idx)} frames  val: {len(val_idx)} frames")

    train_dl = DataLoader(Subset(ds, train_idx), batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(Subset(ds, val_idx), batch_size=BATCH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device: {device}")

    model = ActivityCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()  # robust to outliers

    print("\nTraining ...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        t0 = time.time()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

        model.eval()
        val_preds, val_truths = [], []
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_preds.extend(pred.cpu().tolist())
                val_truths.extend(y.cpu().tolist())

        val_mae = float(np.mean(np.abs(np.array(val_preds) - np.array(val_truths))))
        ss_res = float(np.sum((np.array(val_preds) - np.array(val_truths)) ** 2))
        ss_tot = float(np.sum((np.array(val_truths) - np.mean(val_truths)) ** 2)) or 1.0
        r2 = 1.0 - ss_res / ss_tot
        print(
            f"  epoch {epoch:>3d}  train_loss={np.mean(train_losses):.2f}  "
            f"val_MAE={val_mae:>6.2f}  R2={r2:>+5.2f}  "
            f"({time.time() - t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
