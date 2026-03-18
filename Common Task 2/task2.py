import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(SUBMISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_ROOT))

from models import JetGAT

CHECKPOINT_PATH = SUBMISSION_ROOT / "checkpoints" / "Common Task 2" / "task2_gat.pt"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Data loading ─────────────────────────────────────────────────────────────
print("Loading graphs from data/jet_graphs.pt...")
data_list = torch.load(PROJECT_ROOT / "data" / "jet_graphs.pt", weights_only=False)
print(f"Loaded {len(data_list):,} graphs")

# ── Train / Val / Test split (70 / 15 / 15) ──────────────────────────────────
N = len(data_list)
idx = torch.randperm(N, generator=torch.Generator().manual_seed(SEED))
train_end = int(0.70 * N)
val_end   = int(0.85 * N)

train_data = [data_list[i] for i in idx[:train_end]]
val_data   = [data_list[i] for i in idx[train_end:val_end]]
test_data  = [data_list[i] for i in idx[val_end:]]

# ── Hyperparameters ───────────────────────────────────────────────────────────
num_epochs    = 100
batch_size    = 64
learning_rate = 1e-3
patience      = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Train: {len(train_data):,}  Val: {len(val_data):,}  Test: {len(test_data):,}")

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_data,   batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_data,  batch_size=batch_size, shuffle=False)

# ── Model ─────────────────────────────────────────────────────────────────────
model     = JetGAT(in_channels=3, hidden=64, heads=4, num_classes=2).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_fn   = torch.nn.CrossEntropyLoss()
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# ── Training loop ─────────────────────────────────────────────────────────────
best_val_acc   = 0.0
patience_count = 0

for epoch in range(num_epochs):
    # — Train —
    model.train()
    train_loss, correct, total, n_batches = 0.0, 0, 0, 0
    pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1:>3}/{num_epochs}] train", leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss   = loss_fn(logits, batch.y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct    += (logits.argmax(dim=1) == batch.y).sum().item()
        total      += batch.y.size(0)
        n_batches  += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.3f}")

    avg_train_loss = train_loss / n_batches
    train_acc      = correct / total

    # — Validate —
    model.eval()
    val_loss, correct, total, n_val = 0.0, 0, 0, 0
    with torch.no_grad():
        for batch in val_loader:
            batch  = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            val_loss += loss_fn(logits, batch.y).item()
            correct  += (logits.argmax(dim=1) == batch.y).sum().item()
            total    += batch.y.size(0)
            n_val    += 1
    avg_val_loss = val_loss / n_val
    val_acc      = correct / total

    print(
        f"Epoch [{epoch+1:>3}/{num_epochs}]"
        f"  train_loss: {avg_train_loss:.6f}  train_acc: {train_acc:.4f}"
        f"  val_loss: {avg_val_loss:.6f}  val_acc: {val_acc:.4f}",
        end=""
    )

    # — Early stopping on val accuracy —
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_count = 0
        torch.save(model.state_dict(), CHECKPOINT_PATH)
        print("  ✓ saved")
    else:
        patience_count += 1
        print(f"  (no improvement {patience_count}/{patience})")
        if patience_count >= patience:
            print(f"Early stopping at epoch {epoch+1}.")
            break

# ── Test evaluation ───────────────────────────────────────────────────────────
print("\nEvaluating on test set...")
model.load_state_dict(torch.load(CHECKPOINT_PATH))
model.eval()

test_loss, correct, total, n_test = 0.0, 0, 0, 0
all_preds, all_probs, all_labels = [], [], []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Testing"):
        batch  = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        test_loss += loss_fn(logits, batch.y).item()
        probs  = torch.softmax(logits, dim=1)[:, 1]   # P(quark)
        preds  = logits.argmax(dim=1)
        correct += (preds == batch.y).sum().item()
        total   += batch.y.size(0)
        n_test  += 1
        all_preds.append(preds.cpu())
        all_probs.append(probs.cpu())
        all_labels.append(batch.y.cpu())

test_acc = correct / total
print(f"Test loss: {test_loss / n_test:.6f}  Test acc: {test_acc:.4f}")

np.save(RESULTS_DIR / "gat_test_preds.npy", torch.cat(all_preds).numpy())
np.save(RESULTS_DIR / "gat_test_probs.npy", torch.cat(all_probs).numpy())
np.save(RESULTS_DIR / "gat_test_labels.npy", torch.cat(all_labels).numpy())
print(f"Saved predictions, probabilities, and labels -> {RESULTS_DIR}/")
