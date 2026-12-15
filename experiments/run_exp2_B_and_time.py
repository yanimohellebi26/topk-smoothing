"""Expérience 2 : Influence de B (Table 3) & Temps de calcul en fonction de K (Figure 3).

- Partie 2a : Entraîne sur CIFAR-100 avec Noised Balanced (K=5, eps=0.2) pour
  B in {1, 2, 3, 5, 10, 50} et montre que même B=1 (<= 2 coords actives) apprend parfaitement.
- Partie 2b : Mesure le temps exact par époque sur DenseNet-BC 40-40 (exact modèle Fig. 3,
  bs=64, 45 000 images = 704 batches/époque) pour K in {5, 10, 20, 30, 40, 50},
  comparant CE, Noised Balanced (B=3, 10, 50) et Smoothed Hinge (Berrada et al., 2018).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_cifar100_balanced
from src.losses import NoisedTopKHingeLoss, SmoothTopKHingeLoss
from src.models import build_model
from src.trainer import seed_everything, train_and_evaluate


B_GRID = [1, 2, 3, 5, 10, 50]
K_GRID_TIME = [5, 10, 20, 30, 40, 50]


def run_exp2b_timing_densenet(out_dir: Path, batch_size: int = 64, n_batches_bench: int = 40) -> dict:
    """Reproduit exactement la Figure 3 (durée moyenne d'une époque vs K sur DenseNet-BC 40-40)."""
    summary_path = out_dir / "exp2b_timing_vs_K_densenet40.json"
    if summary_path.exists():
        print(f"[SKIP] Déjà calculé : {summary_path}", flush=True)
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n=== EXP 2B : Temps par époque en fonction de K sur DenseNet-BC 40-40 (Figure 3) ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("densenet40", num_classes=100).to(
        dev, memory_format=torch.channels_last if dev.type == "cuda" else torch.contiguous_format
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=1e-4)

    x = torch.randn(batch_size, 3, 32, 32, device=dev)
    if dev.type == "cuda":
        x = x.to(memory_format=torch.channels_last)
    y = torch.randint(0, 100, (batch_size,), device=dev)

    batches_per_epoch = 45000.0 / batch_size  # 703.125 batches pour 45 000 images CIFAR-100

    methods = [
        ("ce", lambda K: nn.CrossEntropyLoss()),
        ("noised_B3", lambda K: NoisedTopKHingeLoss(K=K, eps=0.2, B=3)),
        ("noised_B10", lambda K: NoisedTopKHingeLoss(K=K, eps=0.2, B=10)),
        ("noised_B50", lambda K: NoisedTopKHingeLoss(K=K, eps=0.2, B=50)),
        ("berrada", lambda K: SmoothTopKHingeLoss(K=K, tau=1.0)),
    ]

    timing = {
        "arch": "densenet40",
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "batch_size": batch_size,
        "batches_per_epoch": batches_per_epoch,
        "K_values": K_GRID_TIME,
        "epoch_seconds": {name: [] for name, _ in methods},
        "loss_only_ms_per_batch": {name: [] for name, _ in methods},
    }

    # Warmup GPU général
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out = model(x)
        nn.CrossEntropyLoss()(out.float(), y).backward()
        opt.step()

    for name, loss_builder in methods:
        for K in K_GRID_TIME:
            loss_fn = loss_builder(K).to(dev)
            # Warmup spécifique
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    out = model(x)
                loss_fn(out, y).backward()
                opt.step()

            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_batches_bench):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    out = model(x)
                loss_fn(out, y).backward()
                opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ep_sec = (time.perf_counter() - t0) / n_batches_bench * batches_per_epoch

            # Mesure isolée du coût forward+backward de la PERTE SEULE (très instructif !)
            logits_det = torch.randn(batch_size, 100, device=dev, requires_grad=True)
            for _ in range(5):
                l_tmp = loss_fn(logits_det, y)
                torch.autograd.grad(l_tmp, logits_det)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(50):
                l_tmp = loss_fn(logits_det, y)
                torch.autograd.grad(l_tmp, logits_det)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            loss_ms = (time.perf_counter() - t1) / 50.0 * 1000.0

            timing["epoch_seconds"][name].append(round(ep_sec, 2))
            timing["loss_only_ms_per_batch"][name].append(round(loss_ms, 3))
            print(
                f"  [Timing DenseNet40] {name:11s} | K={K:2d} -> "
                f"{ep_sec:6.2f} s/ep (perte seule: {loss_ms:6.3f} ms/batch)",
                flush=True,
            )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    return timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "exp2_B_and_time"))
    parser.add_argument("--arch", default="resnet32")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-B", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_exp2b_timing_densenet(out_dir=out_dir, batch_size=64, n_batches_bench=35)

    if not args.skip_B:
        print(f"\n=== EXP 2A : Influence du nombre de tirages Monte Carlo B ({args.arch}, {args.epochs} ep) ===", flush=True)
        data = load_cifar100_balanced(
            data_dir=args.data_dir, noise_prob=0.0, batch_size=args.batch_size, split_seed=0
        )
        b_summary = []
        for B in B_GRID:
            seed_everything(args.seed)
            model = build_model(args.arch, num_classes=100)
            loss_fn = NoisedTopKHingeLoss(K=5, eps=0.2, B=B, noise_type="gaussian")
            res = train_and_evaluate(
                model=model,
                loss_fn=loss_fn,
                data=data,
                epochs=args.epochs,
                lr=0.1,
                weight_decay=1e-4,
                scheduler_type="cosine",
                select_metric="micro_top5",
                eval_ks=(1, 5),
                measure_epoch1_sparsity=True,
                save_json_path=str(out_dir / f"mc_B{B}.json"),
                run_label=f"Exp2a B={B}",
                extra_meta={"arch": args.arch, "K": 5, "eps": 0.2, "B": B, "seed": args.seed},
            )
            b_summary.append({
                "B": B,
                "best_val_top5": res["best_val_metrics"]["micro_top5"],
                "test_top5": res["test_metrics"]["micro_top5"],
                "test_top1": res["test_metrics"]["micro_top1"],
                "avg_epoch_time_s": res["avg_epoch_time_s"],
                "sparsity_ep1": res["sparsity_epoch1"],
            })

        with open(out_dir / "exp2a_B_summary.json", "w", encoding="utf-8") as f:
            json.dump({"arch": args.arch, "epochs": args.epochs, "runs": b_summary}, f, indent=2)


if __name__ == "__main__":
    main()
