import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(SUBMISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_ROOT))

from models import AutoEncoder

CHECKPOINT_PATH = (
    SUBMISSION_ROOT / "checkpoints" / "Common Task 1" / "task1_autoencoder.pt"
)
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Data loading ────────────────────────────────────────────────────────────
print("Loading data...")
X = torch.tensor(np.load(PROJECT_ROOT / "data" / "x.npy"))
y = torch.tensor(np.load(PROJECT_ROOT / "data" / "y.npy"))

# PyTorch conv expects (N, C, H, W)
X = X.permute(0, 3, 1, 2)  # (N, 3, 125, 125)

# Log-normalize: raw jet images are very sparse (mostly 0s).
X = torch.log1p(X)
ch_max = X.flatten(2).max(dim=2).values.max(dim=0).values  # (3,)
X = X / (ch_max[None, :, None, None] + 1e-8)
print(f"Data loaded. X shape: {X.shape}, value range: [{X.min():.3f}, {X.max():.3f}]")

# ── Train / Val / Test split (70 / 15 / 15) ─────────────────────────────────
N = len(X)
idx = torch.randperm(N)
train_end = int(0.70 * N)
val_end   = int(0.85 * N)

train_idx, val_idx, test_idx = idx[:train_end], idx[train_end:val_end], idx[val_end:]

def make_loader(indices, batch_size, shuffle):
    ds = torch.utils.data.TensorDataset(X[indices], y[indices])
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

# ── Hyperparameters ──────────────────────────────────────────────────────────
num_epochs    = 100
batch_size    = 32
learning_rate = 0.001
patience      = 10   # early stopping patience (epochs)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Train: {len(train_idx):,}  Val: {len(val_idx):,}  Test: {len(test_idx):,}")

train_loader = make_loader(train_idx, batch_size, shuffle=True)
val_loader   = make_loader(val_idx,   batch_size, shuffle=False)
test_loader  = make_loader(test_idx,  batch_size, shuffle=False)

# ── Model ────────────────────────────────────────────────────────────────────
model     = AutoEncoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_fn   = torch.nn.MSELoss()
zero_weight = 1.0

# ── Training loop ────────────────────────────────────────────────────────────
best_val_loss  = float("inf")
patience_count = 0

for epoch in range(num_epochs):
    # — Train —
    model.train()
    train_loss, n_batches = 0.0, 0
    pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1:>3}/{num_epochs}] train", leave=False)
    for batch in pbar:
        x = batch[0].to(device)
        optimizer.zero_grad()
        output = model(x)

        non_zero_mask = (x > 0)
        zero_mask = (x == 0)

        loss   = loss_fn(output[non_zero_mask], x[non_zero_mask]) + zero_weight * loss_fn(output[zero_mask], x[zero_mask])
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        n_batches  += 1
        
        thresh = 1e-3
        pred_nz = (output > thresh).sum().item() / output.numel()
        true_nz = (x > 0).sum().item() / x.numel()
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            pred_nz=f"{pred_nz:.3%}",
            true_nz=f"{true_nz:.3%}",
        )
    avg_train = train_loss / n_batches

    # — Validate —
    model.eval()
    val_loss, n_val = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            x = batch[0].to(device)
            val_loss += loss_fn(model(x), x).item()
            n_val    += 1
    avg_val = val_loss / n_val

    print(f"Epoch [{epoch+1:>3}/{num_epochs}]  train: {avg_train:.8f}  val: {avg_val:.8f}", end="")

    # — Early stopping —
    if avg_val < best_val_loss:
        best_val_loss = avg_val
        patience_count = 0
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print("  ✓ saved")
    else:
        patience_count += 1
        print(f"  (no improvement {patience_count}/{patience})")
        if patience_count >= patience:
            print(f"Early stopping at epoch {epoch+1}.")
            break

# ── Test evaluation + save reconstructions ───────────────────────────────────
print("\nEvaluating on test set...")
model.load_state_dict(torch.load(CHECKPOINT_PATH))
model.eval()
test_loss, n_test = 0.0, 0
all_orig, all_recon, all_labels = [], [], []

with torch.no_grad():
    for batch in test_loader:
        x, lbl = batch[0].to(device), batch[1]
        recon  = model(x)
        test_loss += loss_fn(recon, x).item()
        n_test    += 1
        all_orig.append(x.cpu())
        all_recon.append(recon.cpu())
        all_labels.append(lbl)

print(f"Test loss: {test_loss / n_test:.8f}")

# Save as (N, C, H, W) tensors — permute back to (N, H, W, C) for easy plotting
orig_np  = torch.cat(all_orig).permute(0, 2, 3, 1).numpy()
recon_np = torch.cat(all_recon).permute(0, 2, 3, 1).numpy()
labels_np = torch.cat(all_labels).numpy()

np.save(RESULTS_DIR / "test_original.npy", orig_np)
np.save(RESULTS_DIR / "test_reconstructed.npy", recon_np)
np.save(RESULTS_DIR / "test_labels.npy", labels_np)
print(f"Saved test results to {RESULTS_DIR}/  (shape: {orig_np.shape})")
