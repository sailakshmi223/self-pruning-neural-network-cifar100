"""
train.py — Training Engine
===========================
Handles the full training loop with:
  - Combined loss (CrossEntropy + λ·SparsityLoss)
  - Epoch-level logging
  - Learning-rate scheduling (CosineAnnealingLR)
  - Early stopping
  - Best-model checkpointing

Author  : AI Engineering Intern Candidate
Platform: Kaggle GPU / Local
"""

import os
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import SelfPruningCIFARNet
from utils import evaluate, save_checkpoint, get_logger

logger = get_logger()


# ──────────────────────────────────────────────
# Core Training Function
# ──────────────────────────────────────────────

def train_model(
    model        : SelfPruningCIFARNet,
    train_loader : DataLoader,
    test_loader  : DataLoader,
    device       : torch.device,
    lambda_val   : float,
    epochs       : int  = 20,
    lr           : float = 1e-3,
    weight_decay : float = 1e-4,
    patience     : int  = 7,
    ckpt_dir     : str  = "./checkpoints",
    tag          : str  = "run",
) -> dict:
    """
    Trains SelfPruningCIFARNet for a single lambda value.

    Loss function:
        L_total = CrossEntropyLoss(logits, labels)
                + lambda_val * SparsityLoss

    SparsityLoss = Σ_{all PrunableLinear layers} Σ_{connections} sigmoid(gate)

    Minimising sigmoid(gate) pushes gate_scores toward −∞,
    which drives gates toward 0 (pruned connections).

    Args:
        model        : SelfPruningCIFARNet instance
        train_loader : DataLoader for training split
        test_loader  : DataLoader for test split
        device       : torch.device (cuda / cpu)
        lambda_val   : sparsity penalty coefficient
        epochs       : maximum training epochs
        lr           : initial learning rate (Adam)
        weight_decay : L2 regularisation on all parameters
        patience     : early stopping — tolerate this many epochs
                       without val_acc improvement before stopping
        ckpt_dir     : directory to save best model checkpoint
        tag          : human-readable run label for filenames / logs

    Returns:
        dict with keys:
            history          : {'loss': [...], 'val_acc': [...]}
            best_val_acc     : float
            final_stats      : dict from model.model_stats()
            training_time_s  : float
    """

    model.to(device)

    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    # Cosine annealing decays LR smoothly to near-zero by epoch `epochs`
    # Better than step decay for this architecture — avoids abrupt LR jumps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=epochs, eta_min=1e-5
    )

    ce_loss = nn.CrossEntropyLoss()

    history   = {"loss": [], "val_acc": []}
    best_acc  = 0.0
    no_improve = 0
    ckpt_path  = os.path.join(ckpt_dir, f"best_model_{tag}.pth")

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        loop = tqdm(
            train_loader,
            desc=f"[λ={lambda_val}] Epoch {epoch:02d}/{epochs}",
            leave=False,
        )

        for images, labels in loop:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimiser.zero_grad()

            logits = model(images)

            # ── Combined loss ──────────────────────────
            loss_ce      = ce_loss(logits, labels)
            loss_sparse  = model.sparsity_loss()
            loss         = loss_ce + lambda_val * loss_sparse

            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()
            n_batches  += 1

            loop.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        avg_loss = epoch_loss / n_batches
        val_acc  = evaluate(model, test_loader, device)

        history["loss"].append(avg_loss)
        history["val_acc"].append(val_acc)

        # ── Logging ────────────────────────────────────
        stats = model.model_stats()
        logger.info(
            f"λ={lambda_val} | Epoch {epoch:02d}/{epochs} | "
            f"Loss={avg_loss:.4f} | ValAcc={val_acc:.2f}% | "
            f"Sparsity={stats['sparsity_pct']:.1f}% | "
            f"LR={scheduler.get_last_lr()[0]:.6f}"
        )

        # ── Best-model checkpoint ──────────────────────
        if val_acc > best_acc:
            best_acc   = val_acc
            no_improve = 0
            save_checkpoint(
                model, ckpt_path,
                meta={"epoch": epoch, "val_acc": val_acc,
                      "lambda": lambda_val}
            )
        else:
            no_improve += 1

        # ── Early stopping ─────────────────────────────
        if no_improve >= patience:
            logger.info(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {patience} epochs)."
            )
            break

    elapsed = time.time() - start_time
    final_stats = model.model_stats()

    logger.info(
        f"\n{'─'*60}\n"
        f"  Run complete  |  λ={lambda_val}\n"
        f"  Best Val Acc : {best_acc:.2f}%\n"
        f"  Sparsity     : {final_stats['sparsity_pct']:.2f}%\n"
        f"  Active Wts   : {final_stats['active_weights']:,}\n"
        f"  Pruned Wts   : {final_stats['pruned_weights']:,}\n"
        f"  Time         : {elapsed:.1f}s\n"
        f"{'─'*60}"
    )

    return {
        "history"         : history,
        "best_val_acc"    : best_acc,
        "final_stats"     : final_stats,
        "training_time_s" : elapsed,
    }
