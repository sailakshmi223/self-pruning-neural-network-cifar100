"""
main.py — Experiment Orchestrator
===================================
Runs self-pruning experiments across three lambda values,
collects metrics, plots results, and saves a final report.

Usage:
    python main.py                         # default lambdas
    python main.py --lambdas 0.0001 0.001 0.01
    python main.py --epochs 30 --batch_size 64

Author  : AI Engineering Intern Candidate
Platform: Kaggle GPU / Local
"""

import argparse
import os

import torch

from model import SelfPruningCIFARNet
from train import train_model
from utils import (
    get_cifar10_loaders,
    get_device,
    get_logger,
    plot_gate_histograms,
    plot_training_curves,
    print_results_table,
    set_seed,
)

logger = get_logger()


# ──────────────────────────────────────────────
# CLI Arguments
# ──────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — CIFAR-10"
    )
    parser.add_argument(
        "--lambdas", nargs="+", type=float,
        default=[0.0001, 0.001, 0.01],
        help="Sparsity penalty coefficients to sweep (default: 0.0001 0.001 0.01)"
    )
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch_size", type=int,   default=128)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--data_dir",   type=str,   default="./data")
    parser.add_argument("--ckpt_dir",   type=str,   default="./checkpoints")
    parser.add_argument("--plots_dir",  type=str,   default="./plots")
    return parser.parse_args()


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    device = get_device()

    logger.info(f"Device        : {device}")
    logger.info(f"Lambda values : {args.lambdas}")
    logger.info(f"Epochs        : {args.epochs}")
    logger.info(f"Batch size    : {args.batch_size}")

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.plots_dir, exist_ok=True)

    # Load data once — reuse across all lambda runs
    set_seed(args.seed)
    train_loader, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size
    )

    all_results = []

    for lam in args.lambdas:
        logger.info(f"\n{'═'*60}")
        logger.info(f"  Starting experiment  |  λ = {lam}")
        logger.info(f"{'═'*60}")

        # Re-seed before each run for fair comparison
        set_seed(args.seed)

        model = SelfPruningCIFARNet(num_classes=10).to(device)
        tag   = f"lambda_{lam}"

        result = train_model(
            model        = model,
            train_loader = train_loader,
            test_loader  = test_loader,
            device       = device,
            lambda_val   = lam,
            epochs       = args.epochs,
            lr           = args.lr,
            ckpt_dir     = args.ckpt_dir,
            tag          = tag,
        )

        stats = result["final_stats"]

        # Collect metrics for summary table
        all_results.append({
            "lambda"           : lam,
            "accuracy"         : result["best_val_acc"],
            "sparsity_pct"     : stats["sparsity_pct"],
            "active_weights"   : stats["active_weights"],
            "pruned_weights"   : stats["pruned_weights"],
            "total_parameters" : stats["total_parameters"],
            "training_time_s"  : result["training_time_s"],
        })

        # ── Plots ──────────────────────────────────────
        plot_training_curves(
            result["history"], lam,
            save_path=os.path.join(args.plots_dir, f"curves_{tag}.png")
        )
        plot_gate_histograms(
            model, lam,
            save_path=os.path.join(args.plots_dir, f"gates_{tag}.png")
        )

    # ── Final summary ──────────────────────────────────
    print_results_table(all_results)


if __name__ == "__main__":
    main()
