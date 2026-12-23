"""Expérience 3 : Robustesse au bruit intra-superclasse sur CIFAR-100 (Tables 4 & 7).

Compare Cross-Entropy (l_CE), Smoothed Hinge (Berrada et al., K=5, tau=1.0)
et Noised Balanced (Garcin et al., K=5, eps=0.2, B=10) pour des taux de bruit
intra-superclasse p in {0.0, 0.2, 0.4}, sur plusieurs seeds, en mesurant à la fois
Top-5 accuracy (Table 4) et Top-1 accuracy (Table 7, cas mal spécifié).

--losses et --eps permettent de relancer une partie de la grille, dans un autre --out-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_cifar100_balanced
from src.losses import build_loss
from src.models import build_model
from src.trainer import seed_everything, train_and_evaluate

OUT_PAR_DEFAUT = ROOT / "results" / "exp3_cifar_noise"
EPS_PAR_DEFAUT = 0.2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(OUT_PAR_DEFAUT))
    parser.add_argument("--arch", default="resnet32")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--noise-grid", type=float, nargs="+", default=[0.0, 0.2, 0.4])
    parser.add_argument("--losses", nargs="+", choices=["ce", "berrada", "noised_bal"], default=["ce", "berrada", "noised_bal"])
    parser.add_argument("--eps", type=float, default=EPS_PAR_DEFAUT, help="bruit de la perte lissée (noised_bal)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    partiel = args.eps != EPS_PAR_DEFAUT or set(args.losses) != {"ce", "berrada", "noised_bal"}
    if partiel and out_dir.resolve() == OUT_PAR_DEFAUT.resolve():
        # Les noms de fichiers ne contiennent pas eps et le résumé serait écrasé.
        parser.error("--eps ou --losses modifiés : indiquer un autre --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    loss_configs = [
        ("ce", dict(name="ce")),
        ("berrada", dict(name="smooth_hinge", K=5, tau=1.0)),
        ("noised_bal", dict(name="noised_bal", K=5, eps=args.eps, B=10)),
    ]
    loss_configs = [(nom, cfg) for nom, cfg in loss_configs if nom in args.losses]

    aggregated = {}

    for p in args.noise_grid:
        p_key = f"p{int(round(p * 10)):02d}"
        aggregated[p_key] = {"noise_prob": p, "methods": {}}

        for lname, lcfg in loss_configs:
            top5_scores, top1_scores, val_top5_scores = [], [], []
            for seed in args.seeds:
                data = load_cifar100_balanced(
                    data_dir=args.data_dir,
                    noise_prob=p,
                    batch_size=args.batch_size,
                    split_seed=0,
                    noise_seed=100 + seed,
                )
                seed_everything(seed)
                model = build_model(args.arch, num_classes=100)
                loss_fn = build_loss(**lcfg)

                # Berrada (2018) utilise tau=1.0 ; un lr=0.1 fonctionne proprement (papier Sec. 4.4)
                res = train_and_evaluate(
                    model=model,
                    loss_fn=loss_fn,
                    data=data,
                    epochs=args.epochs,
                    lr=0.1,
                    weight_decay=1e-4,
                    scheduler_type="cosine",
                    select_metric="micro_top5",
                    eval_ks=(1, 3, 5),
                    save_json_path=str(out_dir / f"{lname}_{p_key}_seed{seed}.json"),
                    run_label=f"Exp3 {lname} p={p:.1f} s={seed}",
                    extra_meta={
                        "arch": args.arch,
                        "loss": lname,
                        "eps": lcfg.get("eps"),
                        "noise_prob": p,
                        "actual_noise_rate": data["actual_noise_rate"],
                        "seed": seed,
                    },
                )
                top5_scores.append(res["test_metrics"]["micro_top5"])
                top1_scores.append(res["test_metrics"]["micro_top1"])
                val_top5_scores.append(res["best_val_metrics"]["micro_top5"])

            aggregated[p_key]["methods"][lname] = {
                "test_top5_mean": float(np.mean(top5_scores)),
                "test_top5_std": float(np.std(top5_scores, ddof=1)) if len(top5_scores) > 1 else 0.0,
                "test_top1_mean": float(np.mean(top1_scores)),
                "test_top1_std": float(np.std(top1_scores, ddof=1)) if len(top1_scores) > 1 else 0.0,
                "val_top5_mean": float(np.mean(val_top5_scores)),
                "seeds": args.seeds,
                "raw_top5": top5_scores,
                "raw_top1": top1_scores,
            }

    with open(out_dir / "exp3_noise_summary.json", "w", encoding="utf-8") as f:
        json.dump({"arch": args.arch, "epochs": args.epochs, "results": aggregated}, f, indent=2)

    print("\n=== RÉSUMÉ EXP 3 (CIFAR-100 BRUITÉ) ===", flush=True)
    for p_key, entry in aggregated.items():
        print(f"Bruit p = {entry['noise_prob']:.1f} :", flush=True)
        for lname, st in entry["methods"].items():
            print(
                f"  {lname:12s} | Top-5 = {st['test_top5_mean']:.2f} ± {st['test_top5_std']:.2f}% | "
                f"Top-1 = {st['test_top1_mean']:.2f} ± {st['test_top1_std']:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
