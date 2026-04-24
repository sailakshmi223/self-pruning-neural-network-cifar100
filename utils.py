"""
utils.py — Shared Utilities
============================
Seed control, data loading, metrics logging, checkpoint helpers,
gate histogram plotting, and results table rendering.

Author  : AI Engineering Intern Candidate
Platform: Kaggle GPU / Local
"""

import os
import time
import random
import logging
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────

def get_logger(name: str = "self_pruning") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s — %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """
    Lock all RNG sources so every run is reproducible.
    Critical for fair comparison across lambda values.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False   # trades speed for reproducibility


# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────

def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


# ──────────────────────────────────────────────
# Data Loaders
# ──────────────────────────────────────────────

def get_cifar10_loaders(
    data_dir: str  = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, test_loader) for CIFAR-10.

    Augmentation strategy:
    - Random horizontal flip + random crop with padding → regularisation
    - Normalise with CIFAR-10 channel means & stds
    These are standard settings used in published CIFAR-10 benchmarks.
    """

    MEAN = (0.4914, 0.4822, 0.4465)
    STD  = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = datasets.CIFAR10(
        root=data_dir, train=True,
        download=True, transform=train_transform
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False,
        download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> float:
    """Returns top-1 accuracy (%) on the given loader."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total * 100.0


# ──────────────────────────────────────────────
# Checkpoint helpers
# ──────────────────────────────────────────────

def save_checkpoint(model: nn.Module, path: str, meta: dict = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"state_dict": model.state_dict()}
    if meta:
        payload.update(meta)
    torch.save(payload, path)


def load_checkpoint(model: nn.Module, path: str,
                    device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    return {k: v for k, v in ckpt.items() if k != "state_dict"}


# ──────────────────────────────────────────────
# Gate Histogram Visualisation
# ──────────────────────────────────────────────

def plot_gate_histograms(model: nn.Module, lambda_val: float,
                         save_path: str = None) -> None:
    """
    Plots sigmoid(gate_scores) distribution for each PrunableLinear layer.

    Interpretation:
    - Bimodal distribution (spikes near 0 and 1) = healthy pruning
    - Most mass near 0 = high sparsity (high lambda)
    - Uniform distribution = low lambda, network hasn't learned to prune
    """
    from model import PrunableLinear

    layers = [m for m in model.modules() if isinstance(m, PrunableLinear)]
    n      = len(layers)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f"Gate Activation Distribution  |  λ = {lambda_val}",
        fontsize=14, fontweight="bold"
    )

    for i, (ax, layer) in enumerate(zip(axes, layers)):
        with torch.no_grad():
            gates = torch.sigmoid(layer.gate_scores).cpu().numpy().flatten()

        ax.hist(gates, bins=50, color="#4A90D9", edgecolor="white",
                alpha=0.85)
        ax.axvline(0.5, color="crimson", linestyle="--",
                   linewidth=1.5, label="Prune threshold (0.5)")
        ax.set_title(f"Layer {i+1}  ({layer.in_features}→{layer.out_features})",
                     fontsize=11)
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.set_xlim(0, 1)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()


# ──────────────────────────────────────────────
# Training Curve Plot
# ──────────────────────────────────────────────

def plot_training_curves(history: dict, lambda_val: float,
                         save_path: str = None) -> None:
    """
    Plots train loss and val accuracy curves for a single lambda run.
    history keys: 'loss', 'val_acc'
    """
    epochs = range(1, len(history["loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training Curves  |  λ = {lambda_val}",
                 fontsize=13, fontweight="bold")

    ax1.plot(epochs, history["loss"], color="#E74C3C", linewidth=1.8)
    ax1.set_title("Total Loss (CE + λ·Sparsity)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["val_acc"], color="#27AE60", linewidth=1.8)
    ax2.set_title("Validation Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.show()


# ──────────────────────────────────────────────
# Results Summary Table
# ──────────────────────────────────────────────

def print_results_table(results: list[dict]) -> None:
    """
    Prints a clean ASCII results table.
    Each dict in results should have keys:
        lambda, accuracy, sparsity_pct, active_weights, pruned_weights,
        total_parameters, training_time_s
    """
    header = (
        f"{'Lambda':>10} | {'Accuracy':>10} | {'Sparsity%':>10} | "
        f"{'Active W':>10} | {'Pruned W':>10} | "
        f"{'Total Params':>13} | {'Time (s)':>9}"
    )
    sep = "-" * len(header)

    print("\n" + sep)
    print(header)
    print(sep)

    for r in results:
        print(
            f"{r['lambda']:>10.4f} | "
            f"{r['accuracy']:>9.2f}% | "
            f"{r['sparsity_pct']:>9.2f}% | "
            f"{r['active_weights']:>10,} | "
            f"{r['pruned_weights']:>10,} | "
            f"{r['total_parameters']:>13,} | "
            f"{r['training_time_s']:>8.1f}s"
        )

    print(sep + "\n")
