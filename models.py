"""
UNet-style Convolutional AutoEncoder
- Input:  (N, 3, 125, 125)
- Output: (N, 3, 125, 125)
- Skip connections from encoder to decoder (UNet)
- BatchNorm after every conv
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch):
    """Two conv layers each followed by BatchNorm + ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1       = conv_block(3,   32)
        self.enc2       = conv_block(32,  64)
        self.enc3       = conv_block(64,  128)
        self.bottleneck = conv_block(128, 256)
        self.pool       = nn.MaxPool2d(2)

        self.dec3 = conv_block(256 + 128, 128)
        self.dec2 = conv_block(128 + 64,   64)
        self.dec1 = conv_block(64  + 32,   32)
        self.out  = nn.Conv2d(32, 3, kernel_size=1)

    def forward(self, x):
        # ── Encoder ───────────────────────────────────────────────────────
        s1 = self.enc1(x)               # (N, 32,  125, 125)
        s2 = self.enc2(self.pool(s1))   # (N, 64,   62,  62)
        s3 = self.enc3(self.pool(s2))   # (N, 128,  31,  31)
        bt = self.bottleneck(self.pool(s3))  # (N, 256, 15,  15)

        # ── Decoder (upsample → concat skip → conv block) ─────────────────
        d3 = F.interpolate(bt, size=s3.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))   # (N, 128, 31, 31)

        d2 = F.interpolate(d3, size=s2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))   # (N, 64, 62, 62)

        d1 = F.interpolate(d2, size=s1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(torch.cat([d1, s1], dim=1))   # (N, 32, 125, 125)


        return self.out(d1)                           # (N, 3, 125, 125)


# ─────────────────────────────────────────────────────────────────────────────
# GNN Classifier — Graph Attention Network (GAT) for quark/gluon jet tagging
# Input:  Data(x=(N_nodes, 3), edge_index=(2, E))
# Output: logits (batch_size, 2)
# ─────────────────────────────────────────────────────────────────────────────

from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


class JetGAT(nn.Module):
    """
    3-layer GAT encoder + global pooling + MLP classifier.

    GATConv with multiple heads lets each node attend differently to
    each neighbour — useful for jets where nearby hits have varying
    physical correlations.
    """

    def __init__(
        self,
        in_channels: int = 3,    # ECAL, HCAL, Tracks (or 5 if pos included)
        hidden:      int = 64,
        heads:       int = 4,
        num_classes: int = 2,
        dropout:     float = 0.1,
    ):
        super().__init__()

        # ── GAT layers ────────────────────────────────────────────────────────
        # concat=True (default): output dim = hidden * heads
        # Last layer uses concat=False so output dim = hidden (heads averaged)
        self.conv1 = GATConv(in_channels,    hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, hidden, heads=heads, dropout=dropout)
        self.conv3 = GATConv(hidden * heads, hidden, heads=1, concat=False, dropout=dropout)

        self.bn1 = nn.BatchNorm1d(hidden * heads)
        self.bn2 = nn.BatchNorm1d(hidden * heads)
        self.bn3 = nn.BatchNorm1d(hidden)

        # ── MLP classifier head ───────────────────────────────────────────────
        # Global mean + max pooling concatenated → 2 * hidden per graph
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, edge_index, batch):
        """
        Args:
            x          : (total_nodes, 3)   node features across the batch
            edge_index : (2, total_edges)   graph connectivity
            batch      : (total_nodes,)     which graph each node belongs to
        Returns:
            logits     : (batch_size, num_classes)
        """
        x = F.elu(self.bn1(self.conv1(x, edge_index)))   # (N, hidden*heads)
        x = F.elu(self.bn2(self.conv2(x, edge_index)))   # (N, hidden*heads)
        x = F.elu(self.bn3(self.conv3(x, edge_index)))   # (N, hidden)

        # Pool all nodes per graph → one vector per event
        x = torch.cat([
            global_mean_pool(x, batch),   # (B, hidden)
            global_max_pool(x, batch),    # (B, hidden)
        ], dim=1)                         # (B, 2*hidden)

        return self.mlp(x)                # (B, num_classes)

    def encode(self, x, edge_index, batch):
        """Return pooled graph embedding (before MLP head). Used for contrastive pretraining."""
        x = F.elu(self.bn1(self.conv1(x, edge_index)))
        x = F.elu(self.bn2(self.conv2(x, edge_index)))
        x = F.elu(self.bn3(self.conv3(x, edge_index)))
        return torch.cat([
            global_mean_pool(x, batch),
            global_max_pool(x, batch),
        ], dim=1)                         # (B, 2*hidden)


# ─────────────────────────────────────────────────────────────────────────────
# Projection Head — maps encoder embeddings to contrastive space (SimCLR)
# Discarded after pretraining; only the JetGAT encoder is kept.
# ─────────────────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """2-layer MLP projection head for SimCLR contrastive learning."""
    def __init__(self, in_dim: int = 128, proj_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)   # (B, proj_dim)

# ─────────────────────────────────────────────────────────────────────────────
# SimGCL-style Noisy GCN (Contrastive Learning with Representation Perturbation)
# ─────────────────────────────────────────────────────────────────────────────
from torch_geometric.nn import GCNConv

class NoisyGCNConv(nn.Module):
    """
    GCN layer + embedding-level noise injection (SimGCL style).

    During training, after the standard GCN forward pass, uniform random noise
    is added to the output node embeddings, scaled by each node's embedding
    norm so perturbation is proportional to signal magnitude.

    This is the true SimGCL approach: the weights stay clean, and we perturb
    the representations directly.
    """
    def __init__(self, in_channels: int, out_channels: int, eps: float = 0.1):
        super().__init__()
        self.eps = eps
        self.conv = GCNConv(in_channels, out_channels)

    def forward(self, x, edge_index):
        out = self.conv(x, edge_index)
        if self.training and self.eps > 0:
            # Uniform noise in [-eps, eps], scaled by per-node embedding norm
            noise = (torch.rand_like(out) * 2 - 1) * self.eps
            out = out + noise * out.norm(dim=-1, keepdim=True)
        return out


class NoisyGCN(nn.Module):
    """
    Encoder using NoisyGCNConv layers + BatchNorm + ELU.
    Used for contrastive pretraining.
    """
    def __init__(
        self, 
        in_channels: int = 3, 
        hidden:      int = 64, 
        num_classes: int = 2,
        eps:         float = 0.1
    ):
        super().__init__()
        self.conv1 = NoisyGCNConv(in_channels, hidden, eps)
        self.bn1   = nn.BatchNorm1d(hidden)
        
        self.conv2 = NoisyGCNConv(hidden, hidden, eps)
        self.bn2   = nn.BatchNorm1d(hidden)
        
        self.conv3 = NoisyGCNConv(hidden, hidden, eps)
        self.bn3   = nn.BatchNorm1d(hidden)

        # Linear probe head (used later for evaluation)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes)
        )

    def encode(self, x, edge_index, batch):
        """Returns pooled graph embedding (before MLP)."""
        x = F.elu(self.bn1(self.conv1(x, edge_index)))
        x = F.elu(self.bn2(self.conv2(x, edge_index)))
        x = F.elu(self.bn3(self.conv3(x, edge_index)))
        
        return torch.cat([
            global_mean_pool(x, batch),
            global_max_pool(x, batch),
        ], dim=1)                         # (B, 2*hidden)

    def forward(self, x, edge_index, batch):
        """Classification forward pass."""
        emb = self.encode(x, edge_index, batch)
        return self.mlp(emb)


# ─────────────────────────────────────────────────────────────────────────────
# Source: "FINER: Flexible spectral-bias tuning in Implicit NEural Representation
#          by Variable-periodic Activation Functions"  (CVPR 2024)
# FINER-style INR model for per-event jet reconstruction.
# Maps continuous (η, φ) coordinates → (ECAL, HCAL, Tracks) energy values.
# ─────────────────────────────────────────────────────────────────────────────


class FINERLayer(nn.Module):
    """
    Single FINER layer: linear + variable-periodic activation.

    FINER activation (from official CVPR 2024 code):
        x    = W·input + b
        scale = |x| + 1          ← data-dependent scale — the key innovation
        out  = sin(ω₀ · scale · x)

    This is variable-periodic: neurons with large pre-activations automatically
    operate at higher effective frequency, giving multi-scale frequency support
    without changing the architecture.  Compare to SIREN which uses:
        out = sin(ω₀ · x)        ← fixed frequency

    The first layer additionally gets a wide bias init (first_bias_scale)
    to kick-start frequency diversity.
    """

    def __init__(
        self,
        in_features:      int,
        out_features:     int,
        omega_0:          float = 30.0,
        is_first:         bool  = False,
        first_bias_scale: float = None,   # wide bias init for first layer only
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.linear  = nn.Linear(in_features, out_features)
        self._init_weights(in_features, is_first)
        if is_first and first_bias_scale is not None:
            with torch.no_grad():
                self.linear.bias.uniform_(-first_bias_scale, first_bias_scale)

    def _init_weights(self, in_features, is_first):
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_features, 1 / in_features)
            else:
                bound = (6 / in_features) ** 0.5 / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        scale = torch.abs(x) + 1         # variable-periodic scale
        return torch.sin(self.omega_0 * scale * x)


class JetFINER(nn.Module):
    """
    FINER-style Implicit Neural Representation for a single jet event.

    Treats each jet as a continuous function:
        f : (η, φ) → (ECAL energy, HCAL energy, Track pT)

    Training: given the non-zero pixel positions and their energy values
    from one event, fit the INR so that f(η_i, φ_i) ≈ energy_i for all hits.

    Input:   coords  (N, 2)   — normalised (η, φ) in [0, 1]
    Output:  energies (N, 3)  — predicted channel values (passed through ReLU
                                 since energies are non-negative)
    """

    def __init__(
        self,
        hidden:           int   = 256,
        num_layers:       int   = 4,
        omega_0:          float = 30.0,
        first_bias_scale: float = 10.0,   # wide bias only on first layer (official paper)
    ):
        super().__init__()

        layers = [FINERLayer(2, hidden, omega_0=omega_0,
                             is_first=True, first_bias_scale=first_bias_scale)]
        for _ in range(num_layers - 2):
            layers.append(FINERLayer(hidden, hidden, omega_0=omega_0))
        layers.append(nn.Linear(hidden, 3))   # output: 3 energy channels

        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: (N, 2) — normalised (η, φ) coordinates in [-1, 1]
        Returns:
            (N, 3) — predicted energy deposits
        """
        return self.net(coords)
