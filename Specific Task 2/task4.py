"""
task4.py — FINER-style INR for per-event jet reconstruction.

Loads the raw image dataset (x.npy / y.npy) directly.
For each jet event, fits a JetFINER network:
    f : (η, φ) → (ECAL, HCAL, Tracks)

Training uses ALL 125×125 pixel positions (including zeros) so the INR
learns both where energy IS and where it is NOT — giving a complete
continuous reconstruction directly comparable to the original image.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(SUBMISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_ROOT))

from models import JetFINER

RESULTS_DIR = PROJECT_ROOT / "results" / "inr"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Data loading ──────────────────────────────────────────────────────────────
print("Loading data/x.npy ...")
X_raw = np.load(PROJECT_ROOT / "data" / "x.npy")   # (N, 125, 125, 3)
y_raw = np.load(PROJECT_ROOT / "data" / "y.npy")   # (N,)

# Log-normalize each channel to [0, 1] (same as task1)
X_norm = np.log1p(X_raw)
ch_max = X_norm.reshape(-1, 3).max(axis=0)
X_norm = X_norm / (ch_max + 1e-8)
print(f"Loaded {len(X_norm):,} events  |  shape: {X_norm.shape}  |  range: [{X_norm.min():.2f}, {X_norm.max():.2f}]")

# ── Pre-build the coordinate grid (shared across all events) ──────────────────
# Official FINER paper normalises coords to [-1, 1] not [0, 1]
rows = np.arange(125)
cols = np.arange(125)
grid_r, grid_c = np.meshgrid(rows, cols, indexing="ij")         # (125, 125)
raw = np.stack([grid_r.ravel(), grid_c.ravel()], axis=1)         # (15625, 2)
all_coords = (raw / 62.0) - 1.0                                  # → [-1, 1]
all_coords_t = torch.tensor(all_coords, dtype=torch.float32)

# ── Hyperparameters ───────────────────────────────────────────────────────────
NUM_EVENTS       = 10
INR_STEPS        = 10000
HIDDEN           = 256
NUM_LAYERS       = 4
LR               = 1e-4
OMEGA_0          = 30.0
FIRST_BIAS_SCALE = 10.0   # wide bias on first layer only (FINER paper default)
NONZERO_WEIGHT   = 10.0   # non-zero pixels weighted more heavily in loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

coords_gpu = all_coords_t.to(device)   # (15625, 2)

# ── Per-event fitting loop ────────────────────────────────────────────────────
for event_idx in range(NUM_EVENTS):
    label   = int(y_raw[event_idx])
    img     = X_norm[event_idx]              # (125, 125, 3)
    targets = torch.tensor(
        img.reshape(-1, 3), dtype=torch.float32, device=device   # (15625, 3)
    )

    # Per-pixel weight: non-zero pixels get NONZERO_WEIGHT, zeros get 1.0
    # Any channel non-zero → the pixel is a hit
    is_hit  = (targets.sum(dim=-1) > 0).float()               # (15625,)
    weights = 1.0 + (NONZERO_WEIGHT - 1.0) * is_hit           # (15625,)
    weights = weights.unsqueeze(1)                             # (15625, 1) for broadcast

    # Fit one INR per event
    model     = JetFINER(hidden=HIDDEN, num_layers=NUM_LAYERS,
                         omega_0=OMEGA_0, first_bias_scale=FIRST_BIAS_SCALE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.1 ** min(step / INR_STEPS, 1)
    )

    pbar = tqdm(range(INR_STEPS),
                desc=f"Event {event_idx:>3} ({'Quark' if label else 'Gluon'})",
                leave=True)
    for step in pbar:
        pred = model(coords_gpu)                       # (15625, 3)
        loss = (weights * ((pred - targets) ** 2)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0:
            pbar.set_postfix(mse=f"{loss.item():.6f}")

    # ── Save reconstruction ───────────────────────────────────────────────────
    with torch.no_grad():
        recon = model(coords_gpu).cpu().numpy()      # (15625, 3)
        recon = recon.reshape(125, 125, 3)            # (125, 125, 3)

    np.save(RESULTS_DIR / f"event_{event_idx:04d}_recon.npy", recon)
    np.save(RESULTS_DIR / f"event_{event_idx:04d}_orig.npy", img)
    np.save(RESULTS_DIR / f"event_{event_idx:04d}_label.npy", np.array([label]))

    print(f"  → saved event {event_idx}  final MSE: {loss.item():.8f}")

print(f"\nDone. Reconstructed {NUM_EVENTS} events -> {RESULTS_DIR}/")
