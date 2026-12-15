"""Expérience 4 : Classification déséquilibrée CIFAR-100-LT (IF=100) + 4 Ablations Originales.

Protocole canonique CIFAR-100-LT (Cao et al., NeurIPS 2019 ; Menon et al., ICLR 2021) :
  - ResNet-32 CIFAR, 200 époques, MultiStepLR [160, 180], bs=128, wd=2e-4, plusieurs seeds.
  - Évaluation en Macro-average Top-1 / Top-3 / Top-5 + tranches Few (<20) / Medium / Many (>100).
  - Diagnostic mécanique du crash few-shot de Berrada et al. : normes ||w_k||_2 et fréquence
    d'apparition des classes rares dans le Top-5 prédit !

Compare les 10 variantes (6 baselines/méthodes du papier + 4 ablations originales M2) :
  1. ce                  : Cross-Entropy
  2. focal               : Focal Loss (gamma=2.0)
  3. berrada             : Smoothed Top-K Hinge (K=5, tau=0.1)
  4. ldam                : LDAM (m_max=0.5, scale=30, cosinus)
  5. ldam_drw            : [ABLATION 1] LDAM-DRW (Deferred Re-Weighting à l'époque 160)
  6. logit_adj           : [ABLATION 2] Logit Adjustment (Menon et al., ICLR 2021)
  7. noised_bal          : Noised Balanced (K=5, eps=0.2, B=5, sans cosinus ni marges)
  8. noised_cos_only     : [ABLATION 3] Normalisation cosinus SEULE (marge uniforme 0.28, sans C/n_y^{1/4})
  9. noised_imbal_gauss  : Noised Imbalanced Gaussien (K=5, eps=0.10, B=5, m_max=0.5, scale=15)
 10. noised_imbal_gumbel : [ABLATION 4] Noised Imbalanced Gumbel (bruit Gumbel standardisé)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_cifar100_longtail
from src.losses import build_loss
from src.metrics import get_shot_masks
from src.models import build_model
from src.trainer import seed_everything, train_and_evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "exp4_longtail_ablations"))
    parser.add_argument("--arch", default="resnet32")
    parser.add_argument("--imbalance-factor", type=float, default=100.0)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_cifar100_longtail(
        data_dir=args.data_dir,
        imbalance_factor=args.imbalance_factor,
        batch_size=args.batch_size,
        split_seed=0,
    )
    class_counts = data["class_counts"]
    masks = get_shot_masks(class_counts)
    print(
        f"CIFAR-100-LT (IF={args.imbalance_factor:.0f}) : total_train={int(class_counts.sum())} | "
        f"many={int(masks['many'].sum())} cl., medium={int(masks['medium'].sum())} cl., "
        f"few={int(masks['few'].sum())} cl. (min={int(class_counts.min())}, max={int(class_counts.max())})",
        flush=True,
    )

    drw_ep = int(0.80 * args.epochs)  # 160 sur 200 (exact Cao et al. 2019)
    milestones = [int(0.80 * args.epochs), int(0.90 * args.epochs)]  # [160, 180] (exact Cao et al. 2019)
    K = args.K

    method_specs = [
        ("ce", dict(use_cosine=False, scale=1.0, drw=None, loss=dict(name="ce"))),
        ("focal", dict(use_cosine=False, scale=1.0, drw=None, loss=dict(name="focal", gamma=2.0))),
        ("berrada", dict(use_cosine=False, scale=1.0, drw=None, loss=dict(name="smooth_hinge", K=K, tau=0.1))),
        ("ldam", dict(
            use_cosine=True, scale=30.0, drw=None,
            loss=dict(name="ldam", max_margin=0.5, scale=30.0, cosine_already_scaled=True, class_counts=class_counts),
        )),
        ("ldam_drw", dict(
            use_cosine=True, scale=30.0, drw=drw_ep,
            loss=dict(name="ldam_drw", max_margin=0.5, scale=30.0, cosine_already_scaled=True, class_counts=class_counts),
        )),
        ("logit_adj", dict(
            use_cosine=False, scale=1.0, drw=None,
            loss=dict(name="logit_adj", tau=1.0, class_counts=class_counts),
        )),
        ("noised_bal", dict(
            use_cosine=False, scale=1.0, drw=None,
            loss=dict(name="noised_bal", K=K, eps=0.2, B=5),
        )),
        ("noised_cos_only", dict(
            use_cosine=True, scale=15.0, drw=None,
            loss=dict(
                name="noised_bal", K=K, eps=0.10, B=5,
                max_margin=0.28, scale=15.0, cosine_already_scaled=True,
            ),
        )),
        ("noised_imbal_gauss", dict(
            use_cosine=True, scale=15.0, drw=None,
            loss=dict(
                name="noised_imbal", K=K, eps=0.10, B=5, noise_type="gaussian",
                max_margin=0.5, scale=15.0, cosine_already_scaled=True, class_counts=class_counts,
            ),
        )),
        ("noised_imbal_gumbel", dict(
            use_cosine=True, scale=15.0, drw=None,
            loss=dict(
                name="noised_imbal", K=K, eps=0.10, B=5, noise_type="gumbel",
                max_margin=0.5, scale=15.0, cosine_already_scaled=True, class_counts=class_counts,
            ),
        )),
    ]

    summary = {
        "arch": args.arch,
        "imbalance_factor": args.imbalance_factor,
        "K": K,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "class_counts": [int(c) for c in class_counts],
        "shot_counts": {k: int(v.sum()) for k, v in masks.items()},
        "methods": {},
    }

    keys_to_agg = [
        "macro_top5", "few_top5", "medium_top5", "many_top5",
        "macro_top3", "few_top3",
        "macro_top1", "few_top1", "medium_top1", "many_top1",
        "pred_freq_few_top5", "pred_freq_many_top5",
    ]

    for mname, spec in method_specs:
        runs_m = []
        for seed in args.seeds:
            seed_everything(seed)
            model = build_model(
                args.arch, num_classes=100,
                use_cosine=spec["use_cosine"], cosine_scale=spec["scale"],
            )
            loss_fn = build_loss(**spec["loss"])
            res = train_and_evaluate(
                model=model,
                loss_fn=loss_fn,
                data=data,
                epochs=args.epochs,
                lr=0.1,
                weight_decay=2e-4,
                milestones=milestones,
                scheduler_type="multistep",
                warmup_epochs=5,
                select_metric=f"macro_top{K}",
                eval_ks=(1, 3, 5),
                drw_epoch=spec["drw"],
                log_every=40,
                save_json_path=str(out_dir / f"{mname}_seed{seed}.json"),
                run_label=f"Exp4 {mname} s={seed}",
                extra_meta={
                    "arch": args.arch,
                    "method": mname,
                    "K": K,
                    "use_cosine": spec["use_cosine"],
                    "scale": spec["scale"],
                    "seed": seed,
                },
            )
            runs_m.append(res)

        agg = {}
        for k in keys_to_agg:
            vals = [r["test_metrics"][k] for r in runs_m if k in r["test_metrics"]]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        # Diagnostic normes des poids ||w_k||_2 (moyenne par tranche)
        for shot in ("few", "medium", "many"):
            wvals = [r["weight_norm_diag"][f"{shot}_mean"] for r in runs_m if f"{shot}_mean" in r["weight_norm_diag"]]
            if wvals:
                agg[f"wnorm_{shot}_mean"] = float(np.mean(wvals))

        summary["methods"][mname] = agg

    with open(out_dir / "exp4_longtail_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RÉSUMÉ EXP 4 (CIFAR-100-LT IF=100, K=5) ===", flush=True)
    header = f"{'Méthode':21s} | {'Macro T5':9s} | {'Few T5':8s} | {'Med T5':8s} | {'Many T5':8s} | {'Macro T1':9s} | {'FreqFewT5':9s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for mname, st in summary["methods"].items():
        print(
            f"{mname:21s} | {st['macro_top5_mean']:5.2f}±{st['macro_top5_std']:3.1f} | "
            f"{st['few_top5_mean']:6.2f}% | {st['medium_top5_mean']:6.2f}% | {st['many_top5_mean']:6.2f}% | "
            f"{st['macro_top1_mean']:5.2f}±{st['macro_top1_std']:3.1f} | {st['pred_freq_few_top5_mean']:7.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
