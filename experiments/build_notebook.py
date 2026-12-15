"""Construit un Notebook Jupyter pédagogique complet (.ipynb) prêt à présenter ou relancer.

Génère `experiments/experiments_topk_smoothing.ipynb` sans dépendance externe
(format JSON nbformat 4.5 standard), incluant :
  - Vérification de l'environnement GPU & tests mathématiques des pertes (calibration, Berrada vs brute-force)
  - Visualisation des résultats réels obtenus sur GPU pour les 4 expériences + 4 ablations
  - Cellules prêtes à l'emploi pour relancer n'importe quelle expérience individuellement
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str, fig_names: list[str] | None = None) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
        "_embed_figs": fig_names or [],
    }


def build_notebook() -> Path:
    cells = [
        md_cell(
            """# Étude Expérimentale — *Stochastic Smoothing of the Top-$K$ Calibrated Hinge Loss*
**Article :** Garcin, Servajean, Joly & Salmon (ICML 2022) — `arXiv:2202.02193v2`

Ce notebook rassemble l'ensemble du protocole expérimental M2 exécuté sur GPU :
1. **Vérifications mathématiques** : exactitude de notre implémentation diviser-pour-régner de Berrada et al. (2018), contre-exemple de calibration ($\\boldsymbol{\\pi}=(0{,}40;\\ 0{,}35;\\ 0{,}25)$) et borne de parcimonie $\\le B+1$.
2. **Expérience 1** : Transition de phase en $\\epsilon$ (Table 2) et parcimonie du gradient sur **DenseNet-BC 40-40** (Figure 2).
3. **Expérience 2** : Insensibilité au nombre de tirages Monte Carlo $B$ (Table 3) et temps de calcul par époque en fonction de $K$ sur **DenseNet-BC 40-40** (Figure 3).
4. **Expérience 3** : Robustesse au bruit intra-superclasse sur **CIFAR-100** ($p \\in \\{0;\\ 0{,}2;\\ 0{,}4\\}$, Tables 4 & 7).
5. **Expérience 4** : Classification déséquilibrée **CIFAR-100-LT ($\\mathrm{IF}=100$)** + **4 ablations originales** (*LDAM-DRW*, *Logit Adjustment*, *normalisation cosinus seule*, *bruit Gumbel vs Gaussien*) + **diagnostic mécanique de l'effondrement de Berrada sur les classes rares**."""
        ),
        code_cell(
            """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path.cwd()
if not (ROOT / "src").exists() and (ROOT / "experiments" / "src").exists():
    ROOT = ROOT / "experiments"
sys.path.insert(0, str(ROOT))

print("PyTorch :", torch.__version__)
print("CUDA    :", torch.cuda.is_available(), "| GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
"""
        ),
        md_cell(
            """## 1. Vérifications mathématiques & tests unitaires des fonctions de perte
Avant tout entraînement profond, nous vérifions que :
- `SmoothTopKHingeLoss` (algorithme diviser-pour-régner en espace log de Berrada et al., 2018) coïncide à $< 10^{-5}$ avec l'énumération brute des $\\binom{L}{K}$ sous-ensembles (valeur **et** gradient) ;
- le contre-exemple $\\boldsymbol{\\pi}=(0{,}40;\\ 0{,}35;\\ 0{,}25)$ confirme la non-calibration de $\\ell_{\\mathrm{Hinge}}^1$ vs la calibration de $\\ell_{\\mathrm{Cal.Hinge}}^1$ ;
- le gradient de `NoisedTopKHingeLoss` possède au plus $B+1$ coordonnées non nulles ;
- les marges LDAM $m_y = C/n_y^{1/4}$ et la couche `CosineLinear` respectent leurs invariants."""
        ),
        code_cell(
            """from tests.test_losses_and_models import (
    test_smooth_topk_exact_vs_bruteforce,
    test_calibration_counterexample,
    test_noised_sparsity_and_cosine,
    test_models_forward_backward,
)

test_smooth_topk_exact_vs_bruteforce()
test_calibration_counterexample()
test_noised_sparsity_and_cosine()
test_models_forward_backward()
"""
        ),
        md_cell(
            """## 2. Expérience 1 — Transition de phase en $\\epsilon$ (Table 2) & Parcimonie du gradient (Figure 2)
On observe un seuil net entre $\\epsilon = 10^{-3}$ (bruit trop faible, les scores proches de $\\operatorname{top}_{K+1}$ ne permutent pas $\\Rightarrow$ échec de SGD) et $\\epsilon \\ge 10^{-2}$ (lissage actif $\\Rightarrow$ convergence haute et stable). En parallèle, sur **DenseNet-BC 40-40**, le nombre moyen de coordonnées non nulles de $\\nabla_{\\mathbf{s}}\\ell$ reste $\\le 4/100$ (contre $100/100$ pour CE et Berrada)."""
        ),
        code_cell(
            """p1a = RES_DIR / "exp1_eps_sparsity" / "exp1a_phase_summary.json"
p1b = RES_DIR / "exp1_eps_sparsity" / "exp1b_sparsity_densenet40.json"

if p1a.exists():
    d1a = json.loads(p1a.read_text(encoding="utf-8"))
    print(f"Architecture : {d1a['arch']} | Époques : {d1a['epochs']}")
    print(f"{'epsilon':>10s} | {'Best Val T5':>11s} | {'Test T5':>9s} | {'Test T1':>9s} | {'Coords != 0 (ep1)':>17s}")
    print("-" * 68)
    for r in d1a["runs"]:
        nnz = r["sparsity_ep1"]["avg_nonzero_coords"] if r.get("sparsity_ep1") else float("nan")
        print(f"{r['eps']:10.0e} | {r['best_val_top5']:10.2f}% | {r['test_top5']:8.2f}% | {r['test_top1']:8.2f}% | {nnz:13.2f}/100")

img1 = FIG_DIR / "exp1_phase_and_sparsity.png"
if img1.exists():
    plt.figure(figsize=(12, 4.3))
    plt.imshow(plt.imread(img1))
    plt.axis("off")
    plt.show()
""",
            fig_names=["exp1_phase_and_sparsity.png"],
        ),
        md_cell(
            """## 3. Expérience 2 — Insensibilité à $B$ (Table 3) & Coût de calcul en fonction de $K$ (Figure 3)
Deux résultats majeurs :
1. **Insensibilité à $B$ :** même avec $B = 1$ (au plus **2** coordonnées non nulles dans le gradient par exemple !), SGD converge au même niveau que $B = 50$, car les tirages aléatoires sont renouvelés à chaque mini-batch.
2. **Coût constant en $K$ sur DenseNet-BC 40-40 :** alors que le temps de `SmoothTopKHingeLoss` (Berrada et al.) croît linéairement avec $K$, celui de `NoisedTopKHingeLoss` reste plat grâce à la parallélisation GPU de `torch.topk`."""
        ),
        code_cell(
            """p2a = RES_DIR / "exp2_B_and_time" / "exp2a_B_summary.json"
p2b = RES_DIR / "exp2_B_and_time" / "exp2b_timing_vs_K_densenet40.json"

if p2a.exists():
    d2a = json.loads(p2a.read_text(encoding="utf-8"))
    print("--- Influence de B (Table 3) ---")
    for r in d2a["runs"]:
        print(f"  B={r['B']:2d} | Val Top-5 = {r['best_val_top5']:.2f}% | Test Top-5 = {r['test_top5']:.2f}% | {r['avg_epoch_time_s']:.2f} s/ep")

if p2b.exists():
    d2b = json.loads(p2b.read_text(encoding="utf-8"))
    print("\\n--- Durée estimée d'une époque DenseNet-BC 40-40 (secondes) en fonction de K ---")
    print("  K          :", d2b["K_values"])
    for m, vals in d2b["epoch_seconds"].items():
        print(f"  {m:10s} :", vals)

img2 = FIG_DIR / "exp2_B_and_timing.png"
if img2.exists():
    plt.figure(figsize=(12, 4.3))
    plt.imshow(plt.imread(img2))
    plt.axis("off")
    plt.show()
""",
            fig_names=["exp2_B_and_timing.png"],
        ),
        md_cell(
            """## 4. Expérience 3 — Robustesse au bruit intra-superclasse sur CIFAR-100 (Tables 4 & 7)
Avec probabilité $p \\in \\{0{,}0;\\ 0{,}2;\\ 0{,}4\\}$, chaque étiquette d'entraînement est remplacée aléatoirement par une autre classe de la **même super-classe** (20 super-classes de 5 classes). Un classifieur top-5 parfait peut donc toujours atteindre 100\\,%, mais la Cross-Entropy gaspille de la capacité à mémoriser les erreurs intra-superclasses."""
        ),
        code_cell(
            """p3 = RES_DIR / "exp3_cifar_noise" / "exp3_noise_summary.json"
if p3.exists():
    d3 = json.loads(p3.read_text(encoding="utf-8"))
    for p_key, entry in sorted(d3["results"].items()):
        print(f"\\nBruit intra-superclasse p = {entry['noise_prob']:.1f} :")
        for lname, st in entry["methods"].items():
            print(f"  {lname:12s} | Top-5 = {st['test_top5_mean']:5.2f} ± {st['test_top5_std']:.2f}% | Top-1 = {st['test_top1_mean']:5.2f} ± {st['test_top1_std']:.2f}%")

p3_diag = RES_DIR / "exp3_cifar_noise" / "exp3_diag_eps1_and_120ep.json"
if p3_diag.exists():
    dd = json.loads(p3_diag.read_text(encoding="utf-8"))
    t5 = [r["test_top5"] for r in dd["eps1_45ep_p04"]]
    t1 = [r["test_top1"] for r in dd["eps1_45ep_p04"]]
    print(f"\\n[Diagnostic eps=1.0 à p=0.4 (45 ep)] Top-5 = {np.mean(t5):.2f} ± {np.std(t5, ddof=1):.2f}% | Top-1 = {np.mean(t1):.2f} ± {np.std(t1, ddof=1):.2f}%")
    c120, n120 = dd["long120ep_p04"]["ce"], dd["long120ep_p04"]["noised_eps1"]
    print(f"[Diagnostic 120 ep à p=0.4] CE : best val={c120['best_val_top5']:.2f}% -> ep120={c120['final_val_top5']:.2f}% (test={c120['test_top5']:.2f}%)")
    print(f"[Diagnostic 120 ep à p=0.4] Noised (eps=1) : best val={n120['best_val_top5']:.2f}% -> ep120={n120['final_val_top5']:.2f}% (test={n120['test_top5']:.2f}%)")

img3 = FIG_DIR / "exp3_cifar_noise.png"
if img3.exists():
    plt.figure(figsize=(12, 4.3))
    plt.imshow(plt.imread(img3))
    plt.axis("off")
    plt.show()
""",
            fig_names=["exp3_cifar_noise.png"],
        ),
        md_cell(
            """## 5. Expérience 4 — Classification déséquilibrée CIFAR-100-LT ($\\mathrm{IF}=100$) & 4 Ablations Originales
Au-delà de la comparaison du papier (CE, Focal, Berrada, LDAM, Noised bal., Noised imbal.), nous testons **4 ablations critiques** identifiées dans notre analyse théorique :
1. **LDAM-DRW** (*Deferred Re-Weighting* à l'époque 160, variante complète de Cao et al., 2019 absente du papier) ;
2. **Logit Adjustment** (Menon et al., ICLR 2021 — baseline moderne Bayes-consistante pour le risque équilibré) ;
3. **Normalisation cosinus seule** ($m_y = \\text{cte}$) pour isoler l'apport propre des marges inégales $C / n_y^{1/4}$ ;
4. **Bruit Gumbel vs bruit Gaussien** (tous deux autorisés par le théorème de Berthet et al., 2020) ;
5. **Diagnostic mécanique de l'effondrement de Berrada** sur les classes *few-shot* via les normes $\\|\\mathbf{w}_k\\|_2$ et la fréquence d'apparition dans le Top-5."""
        ),
        code_cell(
            """p4 = RES_DIR / "exp4_longtail_ablations" / "exp4_longtail_summary.json"
if p4.exists():
    d4 = json.loads(p4.read_text(encoding="utf-8"))
    print(f"CIFAR-100-LT (IF={d4['imbalance_factor']:.0f}, {d4['arch']}, {d4['epochs']} ep, K={d4['K']})")
    print(f"{'Méthode':21s} | {'Macro T5':11s} | {'Few T5':8s} | {'Med T5':8s} | {'Many T5':8s} | {'Macro T1':11s} | {'FreqFewT5':9s}")
    print("-" * 92)
    for m, st in d4["methods"].items():
        print(
            f"{m:21s} | {st['macro_top5_mean']:5.2f} ± {st['macro_top5_std']:3.1f} | "
            f"{st['few_top5_mean']:6.2f}% | {st['medium_top5_mean']:6.2f}% | {st['many_top5_mean']:6.2f}% | "
            f"{st['macro_top1_mean']:5.2f} ± {st['macro_top1_std']:3.1f} | {st['pred_freq_few_top5_mean']:7.2f}%"
        )

for fname in ["exp4_longtail_comparison.png", "exp4_berrada_diagnostic.png", "exp4_training_curves.png"]:
    fpath = FIG_DIR / fname
    if fpath.exists():
        plt.figure(figsize=(12, 4.5))
        plt.imshow(plt.imread(fpath))
        plt.axis("off")
        plt.show()
""",
            fig_names=["exp4_longtail_comparison.png", "exp4_berrada_diagnostic.png", "exp4_training_curves.png"],
        ),
        md_cell(
            """## 6. Relancer une expérience ou tester vos propres hyperparamètres
Les scripts CLI sont entièrement modulaires et reprennent automatiquement là où ils se sont arrêtés (`skip_if_exists=True`) :
```bash
python3 run_exp1_eps_sparsity.py --arch densenet40 --epochs 150
python3 run_exp2_B_and_time.py --epochs 100
python3 run_exp3_cifar_noise.py --arch densenet40 --epochs 200 --seeds 0 1 2
python3 run_exp4_longtail_ablations.py --epochs 200 --seeds 0 1 2
python3 plot_results.py
```"""
        ),
    ]

    # Exécution réelle des cellules pour peupler toutes les sorties (tables + figures PNG inline)
    import matplotlib
    matplotlib.use("Agg")
    old_cwd = os.getcwd()
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    ns: dict = {}
    exec_count = 0
    fig_dir = ROOT / "results" / "figures"

    try:
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            embed_figs = cell.pop("_embed_figs", [])
            exec_count += 1
            cell["execution_count"] = exec_count
            buf = io.StringIO()
            src = "".join(cell["source"])
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"<nb-cell-{exec_count}>", "exec"), ns)
            out_text = buf.getvalue()
            outputs = []
            if out_text:
                outputs.append({
                    "name": "stdout",
                    "output_type": "stream",
                    "text": out_text.splitlines(keepends=True),
                })
            for fn in embed_figs:
                fp = fig_dir / fn
                if fp.exists():
                    b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                    outputs.append({
                        "data": {"image/png": b64, "text/plain": [f"<Figure {fn}>"]},
                        "metadata": {},
                        "output_type": "display_data",
                    })
            cell["outputs"] = outputs
    finally:
        os.chdir(old_cwd)

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = ROOT / "experiments_topk_smoothing.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"[NB] Notebook exécuté et sauvegardé : {out_path} ({exec_count} cellules exécutées)")
    return out_path


if __name__ == "__main__":
    build_notebook()
