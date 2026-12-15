"""Boucle d'entraînement générique (SGD + Nesterov, AMP bf16, early stopping, DRW, diagnostics)."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .losses import LDAMLoss, compute_drw_weights
from .metrics import evaluate_model, get_shot_masks, measure_gradient_sparsity


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def train_and_evaluate(
    model: nn.Module,
    loss_fn: nn.Module,
    data: Dict,
    epochs: int = 200,
    lr: float = 0.1,
    momentum: float = 0.9,
    nesterov: bool = True,
    weight_decay: float = 1e-4,
    milestones: Optional[Sequence[int]] = None,
    lr_gamma: float = 0.1,
    scheduler_type: str = "multistep",
    warmup_epochs: int = 0,
    select_metric: str = "micro_top5",
    eval_ks: Sequence[int] = (1, 3, 5),
    device: str = "cuda",
    amp_dtype: Optional[torch.dtype] = torch.bfloat16,
    drw_epoch: Optional[int] = None,
    drw_beta: float = 0.9999,
    log_every: int = 20,
    measure_epoch1_sparsity: bool = False,
    save_json_path: Optional[str] = None,
    skip_if_exists: bool = True,
    run_label: str = "run",
    extra_meta: Optional[Dict] = None,
) -> Dict:
    """Entraîne `model` avec `loss_fn`, sélectionne le meilleur modèle sur val et évalue sur test."""
    if skip_if_exists and save_json_path and os.path.exists(save_json_path):
        print(f"[SKIP] Déjà calculé : {save_json_path}", flush=True)
        with open(save_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        model = model.to(dev, memory_format=torch.channels_last)
    else:
        model = model.to(dev)
    loss_fn = loss_fn.to(dev)

    if milestones is None:
        milestones = [int(0.5 * epochs), int(0.75 * epochs)]

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        nesterov=nesterov,
        weight_decay=weight_decay,
    )
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=list(milestones), gamma=lr_gamma
        )

    train_loader = data["train_loader"]
    val_loader = data["val_loader"]
    test_loader = data["test_loader"]
    class_counts = data["class_counts"]
    num_classes = data.get("num_classes", 100)
    use_amp = amp_dtype is not None and dev.type == "cuda"

    best_val_score = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, float] = {}
    best_state = None
    history: List[Dict] = []
    epoch_times: List[float] = []
    sparsity_epoch1: Optional[Dict[str, float]] = None

    t_start_total = time.time()

    for epoch in range(1, epochs + 1):
        # Warmup linéaire optionnel (Cao et al., 2019 sur CIFAR-100-LT avec couches cosinus)
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            w_lr = lr * (epoch / float(warmup_epochs))
            for pg in optimizer.param_groups:
                pg["lr"] = w_lr

        # Activation optionnelle de DRW (Deferred Re-Weighting, Cao et al. 2019)
        if drw_epoch is not None and epoch == drw_epoch and isinstance(loss_fn, LDAMLoss):
            drw_w = compute_drw_weights(class_counts, beta=drw_beta).to(dev)
            loss_fn.set_class_weights(drw_w)

        model.train()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()

        running_loss = 0.0
        n_samples = 0
        for x, y in train_loader:
            if dev.type == "cuda":
                x = x.to(dev, memory_format=torch.channels_last, non_blocking=True)
            else:
                x = x.to(dev)
            y = y.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

        if dev.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.time() - t0
        epoch_times.append(ep_time)
        if warmup_epochs == 0 or epoch >= warmup_epochs:
            scheduler.step()

        train_loss = running_loss / max(1, n_samples)

        if measure_epoch1_sparsity and epoch == 1:
            sparsity_epoch1 = measure_gradient_sparsity(
                model, loss_fn, train_loader, dev, max_batches=80
            )

        # Évaluation validation : fréquente en fin d'entraînement et périodique avant
        do_eval = (
            epoch == 1
            or epoch == epochs
            or epoch % 5 == 0
            or epoch >= int(0.65 * epochs)
        )
        if do_eval:
            val_metrics = evaluate_model(
                model, val_loader, dev, ks=eval_ks,
                class_counts=class_counts, num_classes=num_classes, amp_dtype=amp_dtype,
            )
            cur_score = val_metrics[select_metric]
            if cur_score > best_val_score:
                best_val_score = cur_score
                best_epoch = epoch
                best_val_metrics = dict(val_metrics)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            rec = {"epoch": epoch, "train_loss": round(train_loss, 5), "lr": optimizer.param_groups[0]["lr"], "ep_time_s": round(ep_time, 2)}
            rec.update({f"val_{k}": round(v, 3) for k, v in val_metrics.items()})
            history.append(rec)

            if epoch == 1 or epoch == epochs or epoch % log_every == 0:
                print(
                    f"[{run_label}] ep {epoch:3d}/{epochs} | loss={train_loss:.4f} | "
                    f"val_{select_metric}={cur_score:.2f}% (best={best_val_score:.2f}% @ep{best_epoch}) | "
                    f"{ep_time:.2f}s/ep",
                    flush=True,
                )

    # Restaure le meilleur modèle sur validation et évalue sur le jeu de test officiel
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate_model(
        model, test_loader, dev, ks=eval_ks,
        class_counts=class_counts, num_classes=num_classes, amp_dtype=amp_dtype,
    )

    # Diagnostic des normes des poids ||w_k||_2 par tranche few / medium / many-shot
    weight_norm_diag = {}
    if hasattr(model, "classifier_weight_norms"):
        wnorms = model.classifier_weight_norms().numpy()
        masks = get_shot_masks(class_counts)
        weight_norm_diag["all_mean"] = float(wnorms.mean())
        weight_norm_diag["all_std"] = float(wnorms.std())
        for sname, smask in masks.items():
            if smask.any():
                weight_norm_diag[f"{sname}_mean"] = float(wnorms[smask].mean())
        weight_norm_diag["per_class"] = [round(float(x), 4) for x in wnorms]

    total_time = time.time() - t_start_total
    result = {
        "run_label": run_label,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "select_metric": select_metric,
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "avg_epoch_time_s": float(np.mean(epoch_times)),
        "total_time_s": float(total_time),
        "sparsity_epoch1": sparsity_epoch1,
        "weight_norm_diag": weight_norm_diag,
        "history": history,
    }
    if extra_meta:
        result["meta"] = extra_meta

    print(
        f"==> DONE [{run_label}] | best_val({select_metric})={best_val_score:.2f}% @ep{best_epoch} | "
        f"TEST micro_top1={test_metrics['micro_top1']:.2f}%, micro_top5={test_metrics['micro_top5']:.2f}%, "
        f"macro_top5={test_metrics['macro_top5']:.2f}% | total={total_time/60:.1f} min",
        flush=True,
    )

    if save_json_path:
        os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return result
