"""Expérience 1 : Transition de phase en epsilon (Table 2) & Parcimonie du gradient (Figure 2).

- Partie 1a : Entraîne sur CIFAR-100 (45k/5k/10k) avec Noised Balanced (K=5, B=10)
  pour eps in {0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0}.
- Partie 1b : Mesure la parcimonie exacte du gradient (nb moyen de coordonnées non nulles
  de grad_s l(s, y) sur L=100) en 1re époque sur DenseNet-BC 40-40 (exact modèle du papier)
  pour K in {3, 5, 10}, B=3 et 7 valeurs d'epsilon, comparé à CE et Berrada (100/100).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_cifar100_balanced
from src.losses import NoisedTopKHingeLoss, SmoothTopKHingeLoss
from src.metrics import measure_gradient_sparsity
from src.models import build_model
from src.trainer import seed_everything, train_and_evaluate


EPS_GRID_PHASE = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
EPS_GRID_SPARSITY = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def run_exp1b_sparsity_densenet(data_dir: str, out_dir: Path, seed: int = 0) -> dict:
    """Reproduit la Figure 2 de Garcin et al. (2022) sur DenseNet-BC 40-40 (1re époque)."""
    summary_path = out_dir / "exp1b_sparsity_densenet40.json"
    if summary_path.exists():
        print(f"[SKIP] Déjà calculé : {summary_path}", flush=True)
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n=== EXP 1B : Parcimonie du gradient sur DenseNet-BC 40-40 (Figure 2) ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_cifar100_balanced(data_dir=data_dir, noise_prob=0.0, batch_size=64, split_seed=0)
    train_loader = data["train_loader"]

    results = {"arch": "densenet40", "B": 3, "dim_L": 100, "by_K": {}, "baselines": {}}

    # On entraîne 1 époque rapide avec CE pour disposer de logits représentatifs de l'époque 1
    # (ainsi que des mesures exactes par époque 1 entraînée sous Noised bal. pour K=5)
    for K in [3, 5, 10]:
        results["by_K"][str(K)] = []
        for eps in EPS_GRID_SPARSITY:
            seed_everything(seed)
            model = build_model("densenet40", num_classes=100).to(
                dev, memory_format=torch.channels_last if dev.type == "cuda" else torch.contiguous_format
            )
            loss_fn = NoisedTopKHingeLoss(K=K, eps=eps, B=3).to(dev)
            opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=1e-4)

            # 120 pas de SGD (~1/6 d'époque 1, suffisant pour que les logits sortent de l'init aléatoire
            # tout en restant dans la dynamique de la 1re époque comme en Fig. 2)
            model.train()
            for step, (x, y) in enumerate(train_loader):
                if step >= 120:
                    break
                if dev.type == "cuda":
                    x = x.to(dev, memory_format=torch.channels_last, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()

            sp = measure_gradient_sparsity(model, loss_fn, train_loader, dev, max_batches=50)
            entry = {"eps": eps, **sp}
            results["by_K"][str(K)].append(entry)
            print(
                f"  [Fig.2 DenseNet40] K={K:2d}, eps={eps:7.0e} -> "
                f"avg_nnz={sp['avg_nonzero_coords']:.2f}/100 ({sp['pct_nonzero_coords']:.2f}%)",
                flush=True,
            )

    # Baselines denses : CE et Berrada (100/100)
    seed_everything(seed)
    model_ref = build_model("densenet40", num_classes=100).to(dev)
    sp_ce = measure_gradient_sparsity(model_ref, torch.nn.CrossEntropyLoss(), train_loader, dev, max_batches=20)
    sp_berr = measure_gradient_sparsity(model_ref, SmoothTopKHingeLoss(K=5, tau=1.0), train_loader, dev, max_batches=20)
    results["baselines"]["ce"] = sp_ce
    results["baselines"]["berrada_K5"] = sp_berr
    print(f"  [Baselines] CE={sp_ce['avg_nonzero_coords']:.1f}/100 | Berrada={sp_berr['avg_nonzero_coords']:.1f}/100", flush=True)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "exp1_eps_sparsity"))
    parser.add_argument("--arch", default="resnet32")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-sparsity", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Partie 1a : Transition de phase en epsilon (Table 2)
    print(f"\n=== EXP 1A : Transition de phase en epsilon ({args.arch}, {args.epochs} ep) ===", flush=True)
    data = load_cifar100_balanced(
        data_dir=args.data_dir, noise_prob=0.0, batch_size=args.batch_size, split_seed=0
    )
    phase_summary = []
    for eps in EPS_GRID_PHASE:
        seed_everything(args.seed)
        model = build_model(args.arch, num_classes=100)
        loss_fn = NoisedTopKHingeLoss(K=5, eps=eps, B=10, noise_type="gaussian")
        tag = f"eps_{eps:.0e}" if eps > 0 else "eps_0"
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
            save_json_path=str(out_dir / f"phase_{tag}.json"),
            run_label=f"Exp1a {tag}",
            extra_meta={"arch": args.arch, "K": 5, "B": 10, "eps": eps, "seed": args.seed},
        )
        phase_summary.append({
            "eps": eps,
            "best_val_top5": res["best_val_metrics"]["micro_top5"],
            "test_top5": res["test_metrics"]["micro_top5"],
            "test_top1": res["test_metrics"]["micro_top1"],
            "best_epoch": res["best_epoch"],
            "sparsity_ep1": res["sparsity_epoch1"],
        })

    with open(out_dir / "exp1a_phase_summary.json", "w", encoding="utf-8") as f:
        json.dump({"arch": args.arch, "epochs": args.epochs, "runs": phase_summary}, f, indent=2)

    if not args.skip_sparsity:
        run_exp1b_sparsity_densenet(args.data_dir, out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
