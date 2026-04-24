"""
model.py — Self-Pruning Neural Network Architecture
=====================================================
Defines PrunableLinear (custom gated layer) and the full
CNN + PrunableLinear classifier for CIFAR-10.

Author  : AI Engineering Intern Candidate
Dataset : CIFAR-10 (via torchvision)
Platform: Kaggle GPU / Local GPU
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
# 1. PrunableLinear — Core Custom Layer
# ──────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A fully-connected layer augmented with learnable gate scores.

    During forward pass:
        gates          = sigmoid(gate_scores)          ∈ (0, 1)
        pruned_weights = weight ⊙ gates                (element-wise)
        output         = input @ pruned_weights.T + bias

    Gradients flow through weight, bias, AND gate_scores —
    so the network learns both what to compute and what to prune.

    Args:
        in_features  : number of input features
        out_features : number of output neurons
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()

        self.in_features  = in_features
        self.out_features = out_features

        # Learnable weight matrix (no nn.Linear used, as per spec)
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # Learnable bias vector
        self.bias = nn.Parameter(
            torch.zeros(out_features)
        )

        # Gate scores — same shape as weight, initialised near zero
        # so initial gates ≈ sigmoid(0) = 0.5  (half-open at start)
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        # Kaiming init for weight (good default for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Soft binary gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Mask weights — near-zero gates ≈ pruned connections
        pruned_weights = self.weight * gates

        # Standard linear transformation with masked weights
        return F.linear(x, pruned_weights, self.bias)

    def sparsity(self) -> float:
        """
        Returns the fraction of weights with gate < 0.5
        (i.e., effectively pruned) as a percentage.
        """
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            pruned = (gates < 0.5).float().mean().item()
        return pruned * 100.0

    def active_weights(self) -> int:
        """Number of connections with gate ≥ 0.5."""
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            return int((gates >= 0.5).sum().item())

    def pruned_weights(self) -> int:
        """Number of connections with gate < 0.5."""
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            return int((gates < 0.5).sum().item())

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ──────────────────────────────────────────────
# 2. CNN Feature Extractor
# ──────────────────────────────────────────────

class ConvBlock(nn.Module):
    """
    Reusable Conv → BN → ReLU block.
    Keeps the backbone clean and readable.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 padding: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ──────────────────────────────────────────────
# 3. Full Classifier: CNN + PrunableLinear head
# ──────────────────────────────────────────────

class SelfPruningCIFARNet(nn.Module):
    """
    CIFAR-10 Classifier with a self-pruning classification head.

    Architecture
    ────────────
    Input  : (B, 3, 32, 32)

    Backbone (standard CNN, frozen-style — parameters NOT gated):
      Block 1 : Conv 3→64,  MaxPool → (B, 64, 16, 16)
      Block 2 : Conv 64→128, MaxPool → (B, 128, 8, 8)
      Block 3 : Conv 128→256, MaxPool → (B, 256, 4, 4)
      AdaptiveAvgPool                → (B, 256, 1, 1)
      Flatten                        → (B, 256)

    Classifier Head (PrunableLinear layers — gated):
      PrunableLinear(256 → 256) → ReLU → Dropout(0.3)
      PrunableLinear(256 → 10)           (logits)

    Why CNN + PrunableLinear head?
    - CNN extracts rich spatial features efficiently on GPU.
    - PrunableLinear layers concentrate the gating mechanism
      in the part of the model where over-parameterisation matters most.
    - Keeps training fast on Kaggle (< 10 min for 20 epochs).
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3) -> None:
        super().__init__()

        # ── CNN backbone ──────────────────────────────────
        self.features = nn.Sequential(
            ConvBlock(3,   64),
            ConvBlock(64,  64),
            nn.MaxPool2d(2, 2),          # 32 → 16

            ConvBlock(64,  128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2, 2),          # 16 → 8

            ConvBlock(128, 256),
            ConvBlock(256, 256),
            nn.MaxPool2d(2, 2),          # 8  → 4

            nn.AdaptiveAvgPool2d((1, 1)) # 4  → 1
        )

        # ── Self-pruning classifier head ──────────────────
        self.classifier = nn.Sequential(
            PrunableLinear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            PrunableLinear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)   # flatten
        x = self.classifier(x)
        return x

    def prunable_layers(self) -> list[PrunableLinear]:
        """Returns all PrunableLinear layers for loss / stats."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 penalty on all gate activations.

        SparsityLoss = Σ_layers  Σ_connections  sigmoid(gate_score)

        Minimising this pushes gates toward 0 (pruned).
        Combined with cross-entropy, the network learns to keep only
        gates that genuinely help classification.
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers():
            total = total + torch.sigmoid(layer.gate_scores).sum()
        return total

    def model_stats(self) -> dict:
        """Aggregate sparsity stats across all PrunableLinear layers."""
        layers    = self.prunable_layers()
        active    = sum(l.active_weights()  for l in layers)
        pruned    = sum(l.pruned_weights()  for l in layers)
        total_w   = active + pruned
        sparsity  = (pruned / total_w * 100) if total_w > 0 else 0.0
        total_par = sum(p.numel() for p in self.parameters())

        return {
            "active_weights"  : active,
            "pruned_weights"  : pruned,
            "total_prunable"  : total_w,
            "sparsity_pct"    : round(sparsity, 2),
            "total_parameters": total_par,
        }
