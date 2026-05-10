"""Train + save predictions + scatter plot. The headline visual."""

from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from kpf_activity.data import SoCalDataset
from kpf_activity.model import ActivityCNN

DATA_DIR = Path("data/socal_wide")
EPOCHS = 60
BATCH = 4
LR = 1e-3
SEED = 0
OUT_PNG = "kpf_activity_predictions.png"
OUT_CKPT = "kpf_activity.pt"


def split_by_date(ds: SoCalDataset, val_frac: float = 0.3
                  ) -> tuple[list[int], list[int]]:
    from astropy.io import fits
    from collections import defaultdict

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
    return train_idx, val_idx, sorted(set(all_dates) - val_dates), sorted(val_dates)


def predict(model, dl, device):
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            preds.extend(model(x).cpu().tolist())
            truths.extend(y.tolist())
    return np.array(preds), np.array(truths)


def main() -> None:
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    ds = SoCalDataset(DATA_DIR)
    train_idx, val_idx, train_dates, val_dates = split_by_date(ds)
    print(f"{len(ds)} frames; {len(train_idx)} train / {len(val_idx)} val")
    print(f"  train dates: {train_dates}")
    print(f"  val dates:   {val_dates}")

    train_dl = DataLoader(Subset(ds, train_idx), batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(Subset(ds, val_idx), batch_size=BATCH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ActivityCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()

    print(f"\nTraining {EPOCHS} epochs ...")
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        if epoch % 10 == 0 or epoch == 1:
            vp, vt = predict(model, val_dl, device)
            print(
                f"  epoch {epoch:>3d}  "
                f"train_loss={np.mean(train_losses):.2f}  "
                f"val_MAE={np.mean(np.abs(vp - vt)):.2f}"
            )
    print(f"  total {time.time() - t0:.0f}s")

    torch.save(model.state_dict(), OUT_CKPT)
    print(f"\nSaved checkpoint to {OUT_CKPT}")

    # Predictions on both splits
    train_pred, train_true = predict(model, train_dl, device)
    val_pred, val_true = predict(model, val_dl, device)

    fig, ax = plt.subplots(figsize=(7, 7))
    lims = (
        min(train_true.min(), val_true.min(), train_pred.min(), val_pred.min()) - 10,
        max(train_true.max(), val_true.max(), train_pred.max(), val_pred.max()) + 10,
    )
    ax.plot(lims, lims, "k--", alpha=0.3, label="y = x")
    ax.scatter(train_true, train_pred, c="tab:blue", s=40, alpha=0.7,
               label=f"train ({len(train_idx)} frames, {len(train_dates)} dates)")
    ax.scatter(val_true, val_pred, c="tab:orange", s=60, alpha=0.85,
               edgecolor="k", label=f"val ({len(val_idx)} frames, {len(val_dates)} dates)")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("true SILSO daily SSN")
    ax.set_ylabel("CNN-predicted SSN")
    ax.set_title(
        "KPF L0 -> activity CNN (24 frames, 5 dates)\n"
        f"val MAE = {np.mean(np.abs(val_pred - val_true)):.1f} SSN; "
        "split is by date (no leakage)"
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)
    print(f"Saved scatter to {OUT_PNG}")


if __name__ == "__main__":
    main()
