"""Métriques d'évaluation (Micro/Macro Top-K, Few/Medium/Many-shot, parcimonie du gradient & diagnostics)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def get_shot_masks(class_counts: np.ndarray) -> Dict[str, np.ndarray]:
    """Découpe officielle de Liu et al. (2019) & Garcin et al. (2022) :
      - few-shot    : n_y < 20
      - medium-shot : 20 <= n_y <= 100
      - many-shot   : n_y > 100
    """
    counts = np.asarray(class_counts)
    return {
        "few": counts < 20,
        "medium": (counts >= 20) & (counts <= 100),
        "many": counts > 100,
    }


@torch.no_grad()
def compute_topk_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ks: Sequence[int] = (1, 3, 5),
    class_counts: Optional[np.ndarray] = None,
    num_classes: int = 100,
) -> Dict[str, float]:
    """Calcule micro top-K, macro top-K, tranches few/medium/many-shot et taux d'apparition top-K."""
    max_k = max(ks)
    top_indices = torch.topk(logits, k=max_k, dim=1).indices.cpu().numpy()  # (N, max_k)
    y_true = targets.cpu().numpy()  # (N,)

    metrics: Dict[str, float] = {}
    shot_masks = get_shot_masks(class_counts) if class_counts is not None else None

    for k in ks:
        hits = (top_indices[:, :k] == y_true[:, None]).any(axis=1).astype(np.float64)
        metrics[f"micro_top{k}"] = float(100.0 * hits.mean())

        per_class_acc = np.full(num_classes, np.nan, dtype=np.float64)
        for c in range(num_classes):
            mask_c = y_true == c
            if mask_c.any():
                per_class_acc[c] = 100.0 * hits[mask_c].mean()

        metrics[f"macro_top{k}"] = float(np.nanmean(per_class_acc))

        if shot_masks is not None:
            for shot_name, smask in shot_masks.items():
                if smask.any():
                    metrics[f"{shot_name}_top{k}"] = float(np.nanmean(per_class_acc[smask]))
                    # Diagnostic : fraction des prédictions top-K contenant au moins une classe de cette tranche
                    pred_in_shot = np.isin(top_indices[:, :k], np.where(smask)[0])
                    metrics[f"pred_freq_{shot_name}_top{k}"] = float(100.0 * pred_in_shot.mean())

    return metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    ks: Sequence[int] = (1, 3, 5),
    class_counts: Optional[np.ndarray] = None,
    num_classes: int = 100,
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> Dict[str, float]:
    """Évalue un modèle sur un DataLoader et renvoie toutes les métriques Top-K."""
    model.eval()
    all_logits, all_targets = [], []
    use_amp = amp_dtype is not None and str(device).startswith("cuda")
    for x, y in loader:
        if use_amp:
            x = x.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        all_logits.append(logits.float().cpu())
        all_targets.append(y)
    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    return compute_topk_metrics(
        logits_cat, targets_cat, ks=ks, class_counts=class_counts, num_classes=num_classes
    )


def measure_gradient_sparsity(
    model: nn.Module,
    loss_fn: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    max_batches: int = 60,
    tol: float = 1e-10,
) -> Dict[str, float]:
    """Mesure le nombre moyen de coordonnées non nulles de grad_s l(s, y) (Figure 2 du papier)."""
    model.eval()
    total_nonzero = 0.0
    total_samples = 0
    total_active_samples = 0

    for b_idx, (x, y) in enumerate(loader):
        if b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.no_grad():
            logits = model(x).float()
        logits.requires_grad_(True)
        loss = loss_fn(logits, y)
        grad_s = torch.autograd.grad(loss, logits)[0]  # (N, L)
        nnz_per_sample = (grad_s.abs() > tol).sum(dim=1).float()
        total_nonzero += float(nnz_per_sample.sum().item())
        total_active_samples += int((nnz_per_sample > 0).sum().item())
        total_samples += logits.size(0)

    L = logits.size(1)
    avg_nnz = total_nonzero / max(1, total_samples)
    return {
        "avg_nonzero_coords": avg_nnz,
        "pct_nonzero_coords": 100.0 * avg_nnz / L,
        "pct_active_samples": 100.0 * total_active_samples / max(1, total_samples),
        "dim_L": int(L),
    }
