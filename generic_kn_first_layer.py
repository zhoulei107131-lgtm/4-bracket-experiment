#!/usr/bin/env python3
"""
generic_kn_first_layer.py

First-layer GENERIC toy experiment.

Goal
----
Study only the "what to learn" layer:
- keep the reversible GENERIC structure fixed,
- learn only the irreversible geometry,
- compare direct PSD-matrix learning against a 4-bracket-generated
  irreversible field built from a Kulkarni–Nomizu construction.

Mathematical setup
------------------
State x = (q, p, s) in R^3
H(q,p,s) = 0.5 q^2 + 0.5 p^2 + s
S(q,p,s) = s
J = [[0,1,0],[-1,0,0],[0,0,0]]

Reversible field:
    X_rev = J grad(H) = (p, -q, 0)

Toy irreversible ground truth:
    Y_irr,true = (0, -gamma p, gamma p^2)

Models
------
1) DirectMSoft
   Learns M(x) = L(x)L(x)^T and predicts Y_irr = M grad(S)
   Does not enforce G grad(H) = 0 exactly.

2) KN4BracketIrreversible
   Learns symmetric PSD tensors sigma = B B^T and mu = C C^T,
   forms the Kulkarni–Nomizu 4-bracket parent, contracts with grad(H),
   and induces G via:

       G = (h^T mu h) sigma + (h^T sigma h) mu
           - (sigma h)(mu h)^T - (mu h)(sigma h)^T

   Then predicts Y_irr = G grad(S).

Diagnostics
-----------
- data loss on irreversible field fit
- degeneracy error ||G grad(H)||^2
- negative entropy production fraction for grad(S)^T G grad(S)
- vector field slice plots on (q,p) plane for fixed s
- scatter plots for degeneracy and entropy production

This script intentionally does NOT implement second-layer manifold
optimization or third-layer structure-preserving rollout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Reproducibility helpers
# =========================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# Fixed toy GENERIC system
# =========================

J_FIXED = torch.tensor(
    [[0.0, 1.0, 0.0],
     [-1.0, 0.0, 0.0],
     [0.0, 0.0, 0.0]],
    dtype=torch.float32,
)


def grad_H(x: torch.Tensor) -> torch.Tensor:
    """Gradient of H(q,p,s) = 0.5 q^2 + 0.5 p^2 + s."""
    q, p, s = x.unbind(dim=-1)
    return torch.stack([q, p, torch.ones_like(s)], dim=-1)


def grad_S(x: torch.Tensor) -> torch.Tensor:
    """Gradient of S(q,p,s) = s."""
    out = torch.zeros_like(x)
    # Support both single-state shape [3] and batched shape [B, 3].
    out[..., 2] = 1.0
    return out


def x_rev_true(x: torch.Tensor) -> torch.Tensor:
    """Reversible vector field X_rev = J grad(H)."""
    h = grad_H(x)
    return h @ J_FIXED.T.to(x.device)


def y_irr_true(x: torch.Tensor, gamma: float = 0.1) -> torch.Tensor:
    """Toy irreversible vector field (0, -gamma p, gamma p^2)."""
    q, p, s = x.unbind(dim=-1)
    zeros = torch.zeros_like(q)
    return torch.stack([zeros, -gamma * p, gamma * p * p], dim=-1)


def xdot_true(x: torch.Tensor, gamma: float = 0.1) -> torch.Tensor:
    return x_rev_true(x) + y_irr_true(x, gamma=gamma)


def m_true(x: torch.Tensor, gamma: float = 0.1) -> torch.Tensor:
    """One exact M_true for the toy irreversible dynamics."""
    q, p, s = x.unbind(dim=-1)
    B = x.shape[0]
    M = torch.zeros(B, 3, 3, device=x.device, dtype=x.dtype)
    M[:, 1, 1] = gamma
    M[:, 1, 2] = -gamma * p
    M[:, 2, 1] = -gamma * p
    M[:, 2, 2] = gamma * p * p
    return M


# =========================
# Data sampler
# =========================

def sample_states(
    n: int,
    q_range: Tuple[float, float] = (-1.5, 1.5),
    p_range: Tuple[float, float] = (-1.5, 1.5),
    s_range: Tuple[float, float] = (0.0, 1.0),
    device: str = "cpu",
) -> torch.Tensor:
    q = torch.empty(n, device=device).uniform_(*q_range)
    p = torch.empty(n, device=device).uniform_(*p_range)
    s = torch.empty(n, device=device).uniform_(*s_range)
    return torch.stack([q, p, s], dim=-1)


class TensorDatasetFixed:
    """Tiny fixed dataset wrapper for repeated mini-batch sampling."""

    def __init__(self, x: torch.Tensor, gamma: float) -> None:
        self.x = x
        self.y = y_irr_true(x, gamma=gamma)

    def __len__(self) -> int:
        return self.x.shape[0]

    def sample_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(self), (batch_size,), device=self.x.device)
        return self.x[idx], self.y[idx]


# =========================
# Small networks
# =========================

class FactorMLP(nn.Module):
    """Maps x in R^3 to a factor matrix in R^{3 x rank}."""

    def __init__(
        self,
        in_dim: int = 3,
        hidden: int = 64,
        rank: int = 2,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.rank = rank

        if activation == "relu":
            act: nn.Module = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()
        else:
            act = nn.Tanh()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            act,
            nn.Linear(hidden, hidden),
            act,
            nn.Linear(hidden, 3 * rank),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.view(-1, 3, self.rank)


# =========================
# Models
# =========================

class DirectMSoft(nn.Module):
    """Baseline: learn M = L L^T directly."""

    def __init__(self, hidden: int = 64, rank: int = 3, activation: str = "tanh") -> None:
        super().__init__()
        self.net = FactorMLP(hidden=hidden, rank=rank, activation=activation)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        L = self.net(x)                            # [B, 3, r]
        M = L @ L.transpose(-1, -2)               # [B, 3, 3]
        s_col = grad_S(x).unsqueeze(-1)
        y_irr = (M @ s_col).squeeze(-1)

        if return_aux:
            aux = {"G": M, "grad_H": grad_H(x), "grad_S": grad_S(x)}
            return y_irr, aux
        return y_irr


class KN4BracketIrreversible(nn.Module):
    """
    Learn sigma = B B^T and mu = C C^T, induce G by contracting the
    Kulkarni–Nomizu 4-parent with h = grad(H), then set Y_irr = G grad(S).
    """

    def __init__(self, hidden: int = 64, rank: int = 2, activation: str = "tanh") -> None:
        super().__init__()
        self.sigma_net = FactorMLP(hidden=hidden, rank=rank, activation=activation)
        self.mu_net = FactorMLP(hidden=hidden, rank=rank, activation=activation)

    def sigma_mu(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = self.sigma_net(x)
        C = self.mu_net(x)
        sigma = B @ B.transpose(-1, -2)
        mu = C @ C.transpose(-1, -2)
        return sigma, mu

    def induced_G(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = grad_H(x)                              # [B, 3]
        sigma, mu = self.sigma_mu(x)               # [B, 3, 3], [B, 3, 3]
        h_col = h.unsqueeze(-1)                    # [B, 3, 1]

        sigma_h = sigma @ h_col                    # [B, 3, 1]
        mu_h = mu @ h_col                          # [B, 3, 1]

        a = (h_col.transpose(-1, -2) @ mu @ h_col).squeeze(-1).squeeze(-1)     # [B]
        b = (h_col.transpose(-1, -2) @ sigma @ h_col).squeeze(-1).squeeze(-1)  # [B]

        G = (
            a[:, None, None] * sigma
            + b[:, None, None] * mu
            - sigma_h @ mu_h.transpose(-1, -2)
            - mu_h @ sigma_h.transpose(-1, -2)
        )
        return G, sigma, mu, h

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        G, sigma, mu, h = self.induced_G(x)
        s_col = grad_S(x).unsqueeze(-1)
        y_irr = (G @ s_col).squeeze(-1)

        if return_aux:
            aux = {
                "G": G,
                "sigma": sigma,
                "mu": mu,
                "grad_H": h,
                "grad_S": grad_S(x),
            }
            return y_irr, aux
        return y_irr


# =========================
# Diagnostics
# =========================

def degeneracy_error(G: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    gh = (G @ h.unsqueeze(-1)).squeeze(-1)
    return (gh.pow(2).sum(dim=-1)).mean()


def entropy_production(G: torch.Tensor, sgrad: torch.Tensor) -> torch.Tensor:
    s_col = sgrad.unsqueeze(-1)
    return (s_col.transpose(-1, -2) @ G @ s_col).squeeze(-1).squeeze(-1)


def negative_entropy_rate(ent_prod: torch.Tensor, tol: float = 1e-7) -> torch.Tensor:
    # A small tolerance avoids counting float32 roundoff as true negativity.
    return (ent_prod < -tol).float().mean()


def symmetry_error(G: torch.Tensor) -> torch.Tensor:
    return torch.mean((G - G.transpose(-1, -2)).pow(2))


def mean_rank_estimate(G: torch.Tensor, tol: float = 1e-6) -> float:
    with torch.no_grad():
        evals = torch.linalg.eigvalsh(G)
        ranks = (evals > tol).sum(dim=-1).float()
    return float(ranks.mean().item())


def collect_batch_metrics(y_pred: torch.Tensor, y_true: torch.Tensor, aux: Dict[str, torch.Tensor]) -> Dict[str, float]:
    G = aux["G"]
    h = aux["grad_H"]
    sgrad = aux["grad_S"]
    ent_prod = entropy_production(G, sgrad)
    return {
        "loss_data": float(F.mse_loss(y_pred, y_true).item()),
        "loss_deg": float(degeneracy_error(G, h).item()),
        "symmetry_error": float(symmetry_error(G).item()),
        "neg_entropy_rate": float(negative_entropy_rate(ent_prod).item()),
        "entropy_min": float(ent_prod.min().item()),
        "entropy_mean": float(ent_prod.mean().item()),
        "rank_estimate": float(mean_rank_estimate(G)),
    }


# =========================
# Model / optimizer builders
# =========================

def build_model(args: argparse.Namespace) -> nn.Module:
    if args.model_type == "kn4":
        return KN4BracketIrreversible(hidden=args.hidden, rank=args.rank, activation=args.activation)
    if args.model_type == "direct_m":
        return DirectMSoft(hidden=args.hidden, rank=max(args.rank, 1), activation=args.activation)
    raise ValueError(f"Unknown model_type: {args.model_type}")


def build_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    if args.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    return torch.optim.Adam(model.parameters(), lr=args.lr)


# =========================
# Train / eval loops
# =========================

@dataclass
class EpochStats:
    epoch: int
    train: Dict[str, float]
    val: Dict[str, float]


def average_metrics(metric_list: List[Dict[str, float]]) -> Dict[str, float]:
    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}


def train_one_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataset: TensorDatasetFixed,
    batch_size: int,
    steps_per_epoch: int,
    device: str,
    deg_weight: float = 0.0,
) -> Dict[str, float]:
    model.train()
    metrics: List[Dict[str, float]] = []

    for _ in range(steps_per_epoch):
        x, y_true = dataset.sample_batch(batch_size)
        y_pred, aux = model(x, return_aux=True)
        loss_data = F.mse_loss(y_pred, y_true)
        loss_deg = degeneracy_error(aux["G"], aux["grad_H"])
        loss = loss_data + deg_weight * loss_deg

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_metrics = collect_batch_metrics(y_pred, y_true, aux)
        batch_metrics["loss_total"] = float(loss.item())
        metrics.append(batch_metrics)

    return average_metrics(metrics)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataset: TensorDatasetFixed,
    batch_size: int,
    device: str,
) -> Dict[str, float]:
    model.eval()
    metrics: List[Dict[str, float]] = []
    n = len(dataset)
    num_batches = math.ceil(n / batch_size)

    for i in range(num_batches):
        sl = slice(i * batch_size, min((i + 1) * batch_size, n))
        x = dataset.x[sl]
        y_true = dataset.y[sl]
        y_pred, aux = model(x, return_aux=True)
        batch_metrics = collect_batch_metrics(y_pred, y_true, aux)
        batch_metrics["loss_total"] = batch_metrics["loss_data"]
        metrics.append(batch_metrics)

    return average_metrics(metrics)


# =========================
# Plotting
# =========================

def plot_training_curves(history: List[EpochStats], outdir: Path, title: str) -> None:
    epochs = [h.epoch for h in history]
    train_loss = [h.train["loss_data"] for h in history]
    val_loss = [h.val["loss_data"] for h in history]
    train_deg = [h.train["loss_deg"] for h in history]
    val_deg = [h.val["loss_deg"] for h in history]
    train_neg = [h.train["neg_entropy_rate"] for h in history]
    val_neg = [h.val["neg_entropy_rate"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="val")
    axes[0].set_title("Irreversible field MSE")
    axes[0].set_xlabel("epoch")
    axes[0].set_yscale("log")
    axes[0].legend()

    axes[1].plot(epochs, train_deg, label="train")
    axes[1].plot(epochs, val_deg, label="val")
    axes[1].set_title(r"Degeneracy $\|G\nabla H\|^2$")
    axes[1].set_xlabel("epoch")
    axes[1].set_yscale("log")
    axes[1].legend()

    axes[2].plot(epochs, train_neg, label="train")
    axes[2].plot(epochs, val_neg, label="val")
    axes[2].set_title("Negative entropy rate fraction")
    axes[2].set_xlabel("epoch")
    axes[2].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outdir / "training_curves.png", dpi=180)
    plt.close(fig)


@torch.no_grad()
def plot_vector_field_slice(
    model: nn.Module,
    outdir: Path,
    gamma: float,
    device: str,
    s_value: float = 0.0,
    grid_n: int = 25,
    q_range: Tuple[float, float] = (-1.5, 1.5),
    p_range: Tuple[float, float] = (-1.5, 1.5),
) -> None:
    model.eval()
    q = np.linspace(q_range[0], q_range[1], grid_n)
    p = np.linspace(p_range[0], p_range[1], grid_n)
    QQ, PP = np.meshgrid(q, p)
    SS = np.full_like(QQ, s_value)

    x_np = np.stack([QQ.ravel(), PP.ravel(), SS.ravel()], axis=-1)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)

    y_true = y_irr_true(x, gamma=gamma).cpu().numpy()
    y_pred, _ = model(x, return_aux=True)
    y_pred = y_pred.cpu().numpy()

    U_true = y_true[:, 0].reshape(QQ.shape)
    V_true = y_true[:, 1].reshape(QQ.shape)
    U_pred = y_pred[:, 0].reshape(QQ.shape)
    V_pred = y_pred[:, 1].reshape(QQ.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].quiver(QQ, PP, U_true, V_true)
    axes[0].set_title(f"True irreversible field at s={s_value}")
    axes[1].quiver(QQ, PP, U_pred, V_pred)
    axes[1].set_title(f"Learned irreversible field at s={s_value}")
    for ax in axes:
        ax.set_xlabel("q")
        ax.set_ylabel("p")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(outdir / f"vector_field_slice_s_{s_value:.2f}.png", dpi=180)
    plt.close(fig)


@torch.no_grad()
def plot_diagnostics_scatter(
    model: nn.Module,
    dataset: TensorDatasetFixed,
    outdir: Path,
    device: str,
    max_points: int = 3000,
) -> None:
    model.eval()
    x = dataset.x[:max_points]
    y_pred, aux = model(x, return_aux=True)

    G = aux["G"]
    h = aux["grad_H"]
    sgrad = aux["grad_S"]
    gh = (G @ h.unsqueeze(-1)).squeeze(-1)
    gh_norm2 = gh.pow(2).sum(dim=-1).cpu().numpy()
    # Clamp for log-plot stability when degeneracy is numerically/exactly zero.
    gh_norm2_plot = np.maximum(gh_norm2, 1e-16)
    ent = entropy_production(G, sgrad).cpu().numpy()
    p = x[:, 1].cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(p, gh_norm2_plot, s=6, alpha=0.5)
    axes[0].set_title(r"$\|G\nabla H\|^2$ vs p")
    axes[0].set_xlabel("p")
    axes[0].set_yscale("log")

    axes[1].scatter(p, ent, s=6, alpha=0.5)
    axes[1].set_title(r"$\nabla S^T G \nabla S$ vs p")
    axes[1].set_xlabel("p")

    fig.tight_layout()
    fig.savefig(outdir / "diagnostics_scatter.png", dpi=180)
    plt.close(fig)


# =========================
# Save / report helpers
# =========================

def save_json(obj: Dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def print_metrics(prefix: str, metrics: Dict[str, float]) -> None:
    ordered = [
        "loss_total",
        "loss_data",
        "loss_deg",
        "symmetry_error",
        "neg_entropy_rate",
        "entropy_min",
        "entropy_mean",
        "rank_estimate",
    ]
    parts = [prefix]
    for key in ordered:
        if key in metrics:
            parts.append(f"{key}={metrics[key]:.6e}")
    print(" | ".join(parts))


# =========================
# Main runner
# =========================

def run_experiment(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device == "auto":
        device = "cpu"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Save config early.
    save_json(vars(args), outdir / "config.json")

    # Build datasets.
    x_train = sample_states(args.n_train, device=device)
    x_val = sample_states(args.n_val, device=device)
    train_dataset = TensorDatasetFixed(x_train, gamma=args.gamma)
    val_dataset = TensorDatasetFixed(x_val, gamma=args.gamma)

    # Build model and optimizer.
    model = build_model(args).to(device)
    optimizer = build_optimizer(model, args)

    history: List[EpochStats] = []
    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            optimizer=optimizer,
            dataset=train_dataset,
            batch_size=args.batch_size,
            steps_per_epoch=args.steps_per_epoch,
            device=device,
            deg_weight=args.deg_weight,
        )
        val_metrics = evaluate(model, val_dataset, batch_size=args.eval_batch_size, device=device)
        history.append(EpochStats(epoch=epoch, train=train_metrics, val=val_metrics))

        if val_metrics["loss_data"] < best_val:
            best_val = val_metrics["loss_data"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print_metrics(f"[epoch {epoch:04d}] train", train_metrics)
            print_metrics(f"[epoch {epoch:04d}] val  ", val_metrics)

    # Restore best state for final reporting and plots.
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), outdir / "model.pt")

    final_train = evaluate(model, train_dataset, batch_size=args.eval_batch_size, device=device)
    final_val = evaluate(model, val_dataset, batch_size=args.eval_batch_size, device=device)
    summary = {
        "model_type": args.model_type,
        "final_train": final_train,
        "final_val": final_val,
        "best_val_loss_data": best_val,
    }
    save_json(summary, outdir / "summary.json")

    # Save history.
    history_json = [
        {"epoch": h.epoch, "train": h.train, "val": h.val}
        for h in history
    ]
    save_json({"history": history_json}, outdir / "history.json")

    plot_training_curves(history, outdir, title=f"{args.model_type} first-layer toy")
    plot_vector_field_slice(model, outdir, gamma=args.gamma, device=device, s_value=args.slice_s, grid_n=args.grid_n)
    plot_diagnostics_scatter(model, val_dataset, outdir, device=device, max_points=min(args.n_val, args.max_scatter_points))

    print("\nSaved outputs to:", outdir)
    print_metrics("[final train]", final_train)
    print_metrics("[final val]  ", final_val)


# =========================
# Argument parser
# =========================

def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="First-layer GENERIC KN 4-bracket toy experiment")

    parser.add_argument("--model_type", type=str, default="kn4", choices=["kn4", "direct_m"])
    parser.add_argument("--outdir", type=str, default="runs/kn4_first_layer")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--n_train", type=int, default=8000)
    parser.add_argument("--n_val", type=int, default=2000)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--steps_per_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])

    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--activation", type=str, default="tanh", choices=["tanh", "relu", "gelu"])
    parser.add_argument(
        "--deg_weight",
        type=float,
        default=0.0,
        help="Optional weight on ||G grad(H)||^2. Keep 0.0 for the clean first-layer study.",
    )

    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--slice_s", type=float, default=0.0)
    parser.add_argument("--grid_n", type=int, default=25)
    parser.add_argument("--max_scatter_points", type=int, default=3000)

    return parser


if __name__ == "__main__":
    parser = make_parser()
    args = parser.parse_args()
    run_experiment(args)
