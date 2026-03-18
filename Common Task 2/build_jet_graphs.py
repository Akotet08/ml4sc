"""
Build graph representations for the jet images used in Common Task 2 / Task 3.

This script mirrors the graph-construction code used in the notebook:
  - keep only non-zero pixels
  - use `[ECAL, HCAL, Tracks]` as node features
  - use `(row, col)` pixel coordinates as node positions
  - connect each node to its k nearest neighbours in coordinate space

Outputs:
  data/jet_graphs.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="Build jet graphs from image events.")
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="k for kNN graph edges. The notebook used k=5 when saving jet_graphs.pt.",
    )
    parser.add_argument(
        "--x-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "x.npy",
        help="Path to x.npy",
    )
    parser.add_argument(
        "--y-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "y.npy",
        help="Path to y.npy",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "jet_graphs.pt",
        help="Path to save the graph dataset.",
    )
    return parser.parse_args()


def img_to_adj(image: np.ndarray, k: int = 7):
    rows, cols = np.where(image.any(axis=-1))
    num_nodes = len(rows)
    assert num_nodes == len(cols)

    node_feat = image[rows, cols]
    coords = np.stack([rows, cols], axis=-1)

    k = min(k, num_nodes - 1)
    knn = NearestNeighbors(n_neighbors=k + 1)
    knn.fit(coords)
    _, indices = knn.kneighbors(coords)

    src = np.repeat(np.arange(num_nodes), k)
    dst = indices[:, 1:].ravel()
    edge_index = np.stack([src, dst], axis=0)
    return node_feat, coords, edge_index


def image_to_graph(image: np.ndarray, label: int, k: int) -> Data:
    node_feat, coords, edge_index = img_to_adj(image, k=k)
    return Data(
        x=torch.tensor(node_feat, dtype=torch.float),
        pos=torch.tensor(coords, dtype=torch.float),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        y=torch.tensor([label], dtype=torch.long),
    )


def main():
    args = parse_args()

    x = np.load(args.x_path)
    y = np.load(args.y_path)
    print(f"Loaded {len(x):,} events from {args.x_path}")

    data_list = []
    for idx in range(len(x)):
        data_list.append(image_to_graph(x[idx], int(y[idx]), args.k))

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data_list, args.output_path)
    print(f"Saved {len(data_list):,} graphs -> {args.output_path}")


if __name__ == "__main__":
    main()
