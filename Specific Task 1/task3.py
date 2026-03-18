"""
task3.py — Multi-method graph contrastive benchmark for quark/gluon jets.

This script runs a shared downstream evaluation pipeline over several
graph self-supervised pretraining methods:
  - GraphCL-style attribute masking
  - GraphCL-style edge dropout
  - GraphCL-style node dropout
  - Jet-aware geometric rotation / reflection
  - Physics-preserving SimGCL-style views (geometry + energy jitter)
  - InfoGraph-style local-global mutual-information maximization

Notes:
  - Node/edge dropout are included because they are standard graph
    contrastive baselines, even though they may perturb class-bearing
    graph statistics in this dataset.
  - All methods share the same encoder family and the same frozen
    downstream MLP probe for a fair comparison.
"""

import argparse
import copy
import csv
import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# Cap CPU-side parallelism per run before importing numpy/torch-backed runtimes.
MAX_THREADS = 8
OMP_NUM_THREADS = str(MAX_THREADS)
MKL_NUM_THREADS = str(MAX_THREADS)
OPENBLAS_NUM_THREADS = str(MAX_THREADS)
NUMEXPR_NUM_THREADS = str(MAX_THREADS)
VECLIB_MAXIMUM_THREADS = str(MAX_THREADS)

os.environ["OMP_NUM_THREADS"] = OMP_NUM_THREADS
os.environ["MKL_NUM_THREADS"] = MKL_NUM_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = OPENBLAS_NUM_THREADS
os.environ["NUMEXPR_NUM_THREADS"] = NUMEXPR_NUM_THREADS
os.environ["VECLIB_MAXIMUM_THREADS"] = VECLIB_MAXIMUM_THREADS

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from tqdm import tqdm

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(SUBMISSION_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_ROOT))

from loss import ContrastiveLoss
from models import NoisyGCN, ProjectionHead


CHECKPOINT_DIR = SUBMISSION_ROOT / "checkpoints" / "Specific Task 1"
RESULTS_DIR = PROJECT_ROOT / "results" / "task3"
DEFAULT_METHODS = [
    "attribute_masking",
    "edge_dropout",
    "node_dropout",
    "jet_rotation",
    "simgcl_physics",
    "infograph",
]

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

torch.set_num_threads(MAX_THREADS)
torch.set_num_interop_threads(MAX_THREADS)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark graph contrastive pretraining methods on jet graphs."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_METHODS,
        help=f"Methods to run. Available: {', '.join(DEFAULT_METHODS)}",
    )
    parser.add_argument("--pretrain-epochs", type=int, default=60)
    parser.add_argument("--probe-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--probe-lr", type=float, default=1e-2)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit-graphs",
        type=int,
        default=None,
        help="Optional cap for quick smoke tests.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device, e.g. cpu or cuda.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def normalize_pos(pos: torch.Tensor) -> torch.Tensor:
    """Map 0..124 detector grid coordinates to about -1..1."""
    return (pos.float() - 62.0) / 62.0


def make_encoder_input(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    return torch.cat([x.float(), normalize_pos(pos)], dim=1)


def attribute_mask_graph(graph: Data, p: float = 0.10) -> Data:
    graph = graph.clone()
    keep = (torch.rand_like(graph.x.float()) > p).float()
    graph.x = graph.x.float() * keep
    return graph


def edge_dropout_graph(graph: Data, p: float = 0.10) -> Data:
    graph = graph.clone()
    num_edges = graph.edge_index.size(1)
    keep = torch.rand(num_edges, device=graph.edge_index.device) > p
    if keep.any():
        graph.edge_index = graph.edge_index[:, keep]
    return graph


def node_dropout_graph(graph: Data, p: float = 0.10) -> Data:
    graph = graph.clone()
    num_nodes = graph.x.size(0)
    keep = torch.rand(num_nodes, device=graph.x.device) > p
    if keep.sum() < 2:
        return graph

    old_to_new = -torch.ones(num_nodes, dtype=torch.long, device=graph.x.device)
    old_to_new[keep] = torch.arange(keep.sum(), device=graph.x.device)

    edge_index = graph.edge_index
    edge_keep = keep[edge_index[0]] & keep[edge_index[1]]
    if not edge_keep.any():
        return graph

    graph.x = graph.x[keep]
    graph.pos = graph.pos[keep]
    graph.edge_index = old_to_new[edge_index[:, edge_keep]]
    return graph


def jet_rotation_graph(graph: Data, reflect_p: float = 0.5) -> Data:
    graph = graph.clone()
    pos = graph.pos.float()
    center = pos.mean(dim=0, keepdim=True)
    pos = pos - center

    theta = (2.0 * torch.pi * torch.rand(1, device=pos.device)).item()
    ct = np.cos(theta)
    st = np.sin(theta)
    x_new = ct * pos[:, 0] - st * pos[:, 1]
    y_new = st * pos[:, 0] + ct * pos[:, 1]
    pos_rot = torch.stack([x_new, y_new], dim=1)

    if torch.rand(1, device=pos.device).item() < reflect_p:
        pos_rot[:, 1] = -pos_rot[:, 1]

    graph.pos = pos_rot + center
    return graph


def energy_jitter_graph(graph: Data, sigma: float = 0.05) -> Data:
    """
    Local multiplicative jitter with per-graph per-channel sum preservation.
    """
    graph = graph.clone()
    x = graph.x.float()
    noise = torch.exp(sigma * torch.randn_like(x))
    x_jitter = x * noise

    orig_sum = x.sum(dim=0, keepdim=True)
    new_sum = x_jitter.sum(dim=0, keepdim=True).clamp_min(1e-8)
    graph.x = x_jitter * (orig_sum / new_sum)
    return graph


def compose_transforms(*transforms: Callable[[Data], Data]) -> Callable[[Data], Data]:
    def apply(graph: Data) -> Data:
        out = graph.clone()
        for transform in transforms:
            out = transform(out)
        return out

    return apply


def available_methods(temperature: float) -> Dict[str, Dict[str, object]]:
    return {
        "attribute_masking": {
            "objective": "pairwise",
            "description": "GraphCL-style attribute masking with InfoNCE.",
            "view_transform": lambda g: attribute_mask_graph(g, p=0.10),
            "eps": 0.0,
            "temperature": temperature,
        },
        "edge_dropout": {
            "objective": "pairwise",
            "description": "GraphCL-style random edge dropout with InfoNCE.",
            "view_transform": lambda g: edge_dropout_graph(g, p=0.10),
            "eps": 0.0,
            "temperature": temperature,
        },
        "node_dropout": {
            "objective": "pairwise",
            "description": "GraphCL-style random node dropout with InfoNCE.",
            "view_transform": lambda g: node_dropout_graph(g, p=0.10),
            "eps": 0.0,
            "temperature": temperature,
        },
        "jet_rotation": {
            "objective": "pairwise",
            "description": "Jet-aware geometric rotation / reflection with InfoNCE.",
            "view_transform": lambda g: jet_rotation_graph(g, reflect_p=0.5),
            "eps": 0.0,
            "temperature": temperature,
        },
        "simgcl_physics": {
            "objective": "pairwise",
            "description": (
                "Physics-preserving views with geometric transforms, energy jitter, "
                "and SimGCL-style representation noise."
            ),
            "view_transform": compose_transforms(
                lambda g: energy_jitter_graph(g, sigma=0.05),
                lambda g: jet_rotation_graph(g, reflect_p=0.5),
            ),
            "eps": 0.03,
            "temperature": temperature,
        },
        "infograph": {
            "objective": "infograph",
            "description": "InfoGraph-style local-global mutual-information objective.",
            "view_transform": None,
            "eps": 0.0,
        },
    }


def load_splits(seed: int, limit_graphs: Optional[int]):
    print("Loading graphs from data/jet_graphs.pt...")
    data_list = torch.load(PROJECT_ROOT / "data" / "jet_graphs.pt", weights_only=False)
    print(
        f"Loaded {len(data_list):,} graphs  |  node features: {data_list[0].x.shape[1]}"
    )

    generator = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(data_list), generator=generator).tolist()
    if limit_graphs is not None:
        idx = idx[:limit_graphs]
        print(f"Using limited subset: {len(idx):,} graphs")

    subset = [data_list[i] for i in idx]
    n_graphs = len(subset)
    if n_graphs < 20:
        raise ValueError("Need at least 20 graphs after subsetting to build splits.")

    train_end = int(0.70 * n_graphs)
    val_end = int(0.85 * n_graphs)
    train_data = subset[:train_end]
    val_data = subset[train_end:val_end]
    test_data = subset[val_end:]

    print(
        f"Train: {len(train_data):,}  Val: {len(val_data):,}  Test: {len(test_data):,}"
    )
    return train_data, val_data, test_data


def make_graph_loader(
    graphs: List[Data],
    batch_size: int,
    shuffle: bool,
    seed: Optional[int] = None,
) -> DataLoader:
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(graphs, batch_size=batch_size, shuffle=shuffle, generator=generator)


def build_view_batch(
    graphs: List[Data],
    transform: Callable[[Data], Data],
    device: torch.device,
) -> Batch:
    transformed = [transform(graph) for graph in graphs]
    return Batch.from_data_list(transformed).to(device)


def encode_node_embeddings(
    encoder: NoisyGCN,
    x: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    x = F.elu(encoder.bn1(encoder.conv1(x, edge_index)))
    x = F.elu(encoder.bn2(encoder.conv2(x, edge_index)))
    x = F.elu(encoder.bn3(encoder.conv3(x, edge_index)))
    return x


def make_corrupted_input(batch: Batch) -> torch.Tensor:
    perm = torch.randperm(batch.x.size(0), device=batch.x.device)
    x_corrupt = batch.x.float()[perm]
    return make_encoder_input(x_corrupt, batch.pos)


class LocalGlobalDiscriminator(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, 1, bias=False)

    def forward(self, node_emb: torch.Tensor, graph_emb: torch.Tensor) -> torch.Tensor:
        return self.bilinear(node_emb, graph_emb).squeeze(-1)


def infograph_loss(
    encoder: NoisyGCN,
    discriminator: LocalGlobalDiscriminator,
    batch: Batch,
) -> torch.Tensor:
    clean_input = make_encoder_input(batch.x, batch.pos)
    local_pos = encode_node_embeddings(encoder, clean_input, batch.edge_index)
    summary = torch.sigmoid(global_mean_pool(local_pos, batch.batch))

    corrupt_input = make_corrupted_input(batch)
    local_neg = encode_node_embeddings(encoder, corrupt_input, batch.edge_index)

    summary_per_node = summary[batch.batch]
    pos_scores = discriminator(local_pos, summary_per_node)
    neg_scores = discriminator(local_neg, summary_per_node)

    labels = torch.cat(
        [torch.ones_like(pos_scores), torch.zeros_like(neg_scores)], dim=0
    )
    logits = torch.cat([pos_scores, neg_scores], dim=0)
    return F.binary_cross_entropy_with_logits(logits, labels)


def pretrain_pairwise(
    encoder: NoisyGCN,
    head: ProjectionHead,
    loss_fn: ContrastiveLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    transform: Callable[[Data], Data],
    device: torch.device,
    desc: str,
) -> float:
    encoder.train()
    head.train()
    running_loss = 0.0
    num_batches = 0

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        graphs = batch.to_data_list()
        view_i = build_view_batch(graphs, transform, device)
        view_j = build_view_batch(graphs, transform, device)

        optimizer.zero_grad()

        x_i = make_encoder_input(view_i.x, view_i.pos)
        x_j = make_encoder_input(view_j.x, view_j.pos)
        emb_i = encoder.encode(x_i, view_i.edge_index, view_i.batch)
        emb_j = encoder.encode(x_j, view_j.edge_index, view_j.batch)

        z_i = head(emb_i)
        z_j = head(emb_j)
        loss = loss_fn(z_i, z_j, labels=None)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(1, num_batches)


@torch.no_grad()
def validate_pairwise(
    encoder: NoisyGCN,
    head: ProjectionHead,
    loss_fn: ContrastiveLoss,
    loader: DataLoader,
    transform: Callable[[Data], Data],
    device: torch.device,
) -> float:
    encoder.eval()
    head.eval()
    running_loss = 0.0
    num_batches = 0

    for batch in loader:
        graphs = batch.to_data_list()
        view_i = build_view_batch(graphs, transform, device)
        view_j = build_view_batch(graphs, transform, device)

        x_i = make_encoder_input(view_i.x, view_i.pos)
        x_j = make_encoder_input(view_j.x, view_j.pos)
        emb_i = encoder.encode(x_i, view_i.edge_index, view_i.batch)
        emb_j = encoder.encode(x_j, view_j.edge_index, view_j.batch)

        z_i = head(emb_i)
        z_j = head(emb_j)
        running_loss += loss_fn(z_i, z_j, labels=None).item()
        num_batches += 1

    return running_loss / max(1, num_batches)


def pretrain_infograph(
    encoder: NoisyGCN,
    discriminator: LocalGlobalDiscriminator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    desc: str,
) -> float:
    encoder.train()
    discriminator.train()
    running_loss = 0.0
    num_batches = 0

    pbar = tqdm(loader, desc=desc, leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = infograph_loss(encoder, discriminator, batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(1, num_batches)


@torch.no_grad()
def validate_infograph(
    encoder: NoisyGCN,
    discriminator: LocalGlobalDiscriminator,
    loader: DataLoader,
    device: torch.device,
) -> float:
    encoder.eval()
    discriminator.eval()
    running_loss = 0.0
    num_batches = 0

    for batch in loader:
        batch = batch.to(device)
        running_loss += infograph_loss(encoder, discriminator, batch).item()
        num_batches += 1

    return running_loss / max(1, num_batches)


@torch.no_grad()
def extract_embeddings(
    encoder: NoisyGCN,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    embeddings = []
    labels = []

    for batch in tqdm(loader, desc="Embedding extraction", leave=False):
        batch = batch.to(device)
        x_in = make_encoder_input(batch.x, batch.pos)
        embeddings.append(encoder.encode(x_in, batch.edge_index, batch.batch).cpu())
        labels.append(batch.y.cpu())

    return torch.cat(embeddings), torch.cat(labels)


def make_embedding_loader(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    shuffle: bool,
) -> torch.utils.data.DataLoader:
    dataset = torch.utils.data.TensorDataset(embeddings.float(), labels.long())
    batch_size = min(2048, len(dataset))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.zeros_like(sorted_scores, dtype=np.float64)

    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[start:end] = avg_rank
        start = end

    full_ranks = np.empty_like(ranks)
    full_ranks[order] = ranks
    pos_rank_sum = full_ranks[pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def train_probe(
    encoder: NoisyGCN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    hidden_dim: int,
    probe_epochs: int,
    probe_lr: float,
    device: torch.device,
    result_prefix: str,
) -> Dict[str, float]:
    print("Extracting frozen encoder embeddings...")
    train_emb, train_y = extract_embeddings(encoder, train_loader, device)
    val_emb, val_y = extract_embeddings(encoder, val_loader, device)
    test_emb, test_y = extract_embeddings(encoder, test_loader, device)

    probe = nn.Sequential(
        nn.Linear(2 * hidden_dim, 128),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 2),
    ).to(device)

    optimizer = torch.optim.Adam(probe.parameters(), lr=probe_lr)
    criterion = nn.CrossEntropyLoss()

    train_emb_loader = make_embedding_loader(train_emb, train_y, shuffle=True)
    val_emb_loader = make_embedding_loader(val_emb, val_y, shuffle=False)
    test_emb_loader = make_embedding_loader(test_emb, test_y, shuffle=False)

    best_val_acc = -float("inf")
    best_state = copy.deepcopy(probe.state_dict())

    for epoch in range(probe_epochs):
        probe.train()
        for emb_batch, y_batch in train_emb_loader:
            emb_batch = emb_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(probe(emb_batch), y_batch)
            loss.backward()
            optimizer.step()

        probe.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for emb_batch, y_batch in val_emb_loader:
                emb_batch = emb_batch.to(device)
                y_batch = y_batch.to(device)
                preds = probe(emb_batch).argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.numel()

        val_acc = correct / max(1, total)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(probe.state_dict())

    probe.load_state_dict(best_state)
    probe.eval()

    test_correct = 0
    test_total = 0
    test_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for emb_batch, y_batch in test_emb_loader:
            emb_batch = emb_batch.to(device)
            y_batch = y_batch.to(device)
            logits = probe(emb_batch)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)

            test_loss += criterion(logits, y_batch).item()
            test_correct += (preds == y_batch).sum().item()
            test_total += y_batch.numel()

            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(y_batch.cpu())

    probs_np = torch.cat(all_probs).numpy()
    preds_np = torch.cat(all_preds).numpy()
    labels_np = torch.cat(all_labels).numpy()

    np.save(f"{result_prefix}_test_probs.npy", probs_np)
    np.save(f"{result_prefix}_test_preds.npy", preds_np)
    np.save(f"{result_prefix}_test_labels.npy", labels_np)

    return {
        "probe_best_val_acc": best_val_acc,
        "probe_test_acc": test_correct / max(1, test_total),
        "probe_test_loss": test_loss / max(1, len(test_emb_loader)),
        "probe_test_auc": binary_roc_auc(labels_np, probs_np),
    }


def save_summary(summary_rows: List[Dict[str, object]], args):
    ranked = sorted(summary_rows, key=lambda row: row["probe_test_acc"], reverse=True)

    with open(os.path.join(RESULTS_DIR, "contrastive_summary.json"), "w") as f:
        json.dump({"args": vars(args), "results": ranked}, f, indent=2)

    csv_path = os.path.join(RESULTS_DIR, "contrastive_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "objective",
                "description",
                "pretrain_best_val_loss",
                "probe_best_val_acc",
                "probe_test_loss",
                "probe_test_acc",
                "probe_test_auc",
                "checkpoint_path",
            ],
        )
        writer.writeheader()
        for row in ranked:
            writer.writerow(row)

    print("\nDownstream ranking:")
    for row in ranked:
        print(
            f"  {row['method']:<18} "
            f"test_acc={row['probe_test_acc']:.4f}  "
            f"test_auc={row['probe_test_auc']:.4f}  "
            f"val_acc={row['probe_best_val_acc']:.4f}"
        )

    print(f"\nSaved summary -> {csv_path}")


def main():
    args = parse_args()
    set_seed(args.seed)

    method_configs = available_methods(args.temperature)
    invalid = [name for name in args.methods if name not in method_configs]
    if invalid:
        raise ValueError(
            f"Unknown methods: {invalid}. Available: {sorted(method_configs)}"
        )

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    train_data, val_data, test_data = load_splits(args.seed, args.limit_graphs)

    summary_rows = []

    for method_name in args.methods:
        set_seed(args.seed)
        config = method_configs[method_name]
        train_loader = make_graph_loader(
            train_data, args.batch_size, shuffle=True, seed=args.seed
        )
        val_loader = make_graph_loader(val_data, args.batch_size, shuffle=False)
        test_loader = make_graph_loader(test_data, args.batch_size, shuffle=False)
        print("\n" + "=" * 80)
        print(f"Method: {method_name}")
        print(f"Objective: {config['description']}")

        encoder = NoisyGCN(
            in_channels=5,
            hidden=args.hidden,
            num_classes=2,
            eps=config["eps"],
        ).to(device)

        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{method_name}.pt")
        best_val_loss = float("inf")
        best_encoder_state = copy.deepcopy(encoder.state_dict())
        best_head_state = None

        if config["objective"] == "pairwise":
            head = ProjectionHead(in_dim=2 * args.hidden, proj_dim=64).to(device)
            optimizer = torch.optim.Adam(
                list(encoder.parameters()) + list(head.parameters()), lr=args.lr
            )
            loss_fn = ContrastiveLoss(temperature=config["temperature"])

            for epoch in range(args.pretrain_epochs):
                train_loss = pretrain_pairwise(
                    encoder=encoder,
                    head=head,
                    loss_fn=loss_fn,
                    loader=train_loader,
                    optimizer=optimizer,
                    transform=config["view_transform"],
                    device=device,
                    desc=f"[{method_name}] pretrain {epoch + 1:>3}/{args.pretrain_epochs}",
                )
                val_loss = validate_pairwise(
                    encoder=encoder,
                    head=head,
                    loss_fn=loss_fn,
                    loader=val_loader,
                    transform=config["view_transform"],
                    device=device,
                )
                print(
                    f"Epoch [{epoch + 1:>3}/{args.pretrain_epochs}]  "
                    f"train_loss: {train_loss:.6f}  val_loss: {val_loss:.6f}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_encoder_state = copy.deepcopy(encoder.state_dict())
                    best_head_state = copy.deepcopy(head.state_dict())

        elif config["objective"] == "infograph":
            head = LocalGlobalDiscriminator(args.hidden).to(device)
            optimizer = torch.optim.Adam(
                list(encoder.parameters()) + list(head.parameters()), lr=args.lr
            )

            for epoch in range(args.pretrain_epochs):
                train_loss = pretrain_infograph(
                    encoder=encoder,
                    discriminator=head,
                    loader=train_loader,
                    optimizer=optimizer,
                    device=device,
                    desc=f"[{method_name}] pretrain {epoch + 1:>3}/{args.pretrain_epochs}",
                )
                val_loss = validate_infograph(
                    encoder=encoder,
                    discriminator=head,
                    loader=val_loader,
                    device=device,
                )
                print(
                    f"Epoch [{epoch + 1:>3}/{args.pretrain_epochs}]  "
                    f"train_loss: {train_loss:.6f}  val_loss: {val_loss:.6f}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_encoder_state = copy.deepcopy(encoder.state_dict())
                    best_head_state = copy.deepcopy(head.state_dict())
        else:
            raise ValueError(f"Unsupported objective: {config['objective']}")

        encoder.load_state_dict(best_encoder_state)
        torch.save(
            {
                "method": method_name,
                "objective": config["objective"],
                "description": config["description"],
                "encoder_state_dict": best_encoder_state,
                "head_state_dict": best_head_state,
                "hidden": args.hidden,
                "input_dim": 5,
            },
            checkpoint_path,
        )
        print(f"Saved pretrained checkpoint -> {checkpoint_path}")

        set_seed(args.seed)
        metrics = train_probe(
            encoder=encoder,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            hidden_dim=args.hidden,
            probe_epochs=args.probe_epochs,
            probe_lr=args.probe_lr,
            device=device,
            result_prefix=os.path.join(RESULTS_DIR, method_name),
        )

        row = {
            "method": method_name,
            "objective": config["objective"],
            "description": config["description"],
            "pretrain_best_val_loss": best_val_loss,
            "checkpoint_path": checkpoint_path,
        }
        row.update(metrics)
        summary_rows.append(row)

    save_summary(summary_rows, args)


if __name__ == "__main__":
    main()
