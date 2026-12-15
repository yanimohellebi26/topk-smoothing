# Partie Expérimentale M2 — *Stochastic Smoothing of the Top-$K$ Calibrated Hinge Loss*

Reproduction complète et ablations originales de **Garcin, Servajean, Joly & Salmon (ICML 2022)** (`arXiv:2202.02193v2`) en PyTorch CUDA.

## Structure du dossier

```text
experiments/
├── src/
│   ├── losses.py       # 9 pertes : CE, Focal, LDAM (+DRW), LogitAdj, Hinge, CalHinge,
│   │                   #            Berrada exact (diviser-pour-régner espace log), Noised (Gauss & Gumbel)
│   ├── models.py       # DenseNet-BC 40-40 (exact papier), ResNet-32 CIFAR, CosineLinear (norm. L2)
│   ├── datasets.py     # CIFAR-100 (45k/5k/10k + bruit intra-superclasse p), CIFAR-100-LT (IF=100),
│   │                   # DataLoader vectorisé résident sur GPU
│   ├── metrics.py      # Micro/Macro Top-K, tranches few/medium/many-shot, parcimonie du gradient
│   └── trainer.py      # Boucle SGD + Nesterov + AMP bf16 + warmup + early stopping + diagnostic ||w_k||
├── tests/
│   └── test_losses_and_models.py   # Tests unitaires mathématiques (Berrada vs brute-force, calibration...)
├── run_exp1_eps_sparsity.py        # Exp 1 : Transition en epsilon (Table 2) & Parcimonie DenseNet 40-40 (Fig. 2)
├── run_exp2_B_and_time.py          # Exp 2 : Influence de B (Table 3) & Temps vs K DenseNet 40-40 (Fig. 3)
├── run_exp3_cifar_noise.py         # Exp 3 : Bruit intra-superclasse CIFAR-100 p in {0, 0.2, 0.4} (Tables 4 & 7)
├── run_exp4_longtail_ablations.py  # Exp 4 : CIFAR-100-LT (IF=100) + 4 ablations originales + diagnostic Berrada
├── run_all.py                      # Orchestrateur complet (reprise automatique)
├── plot_results.py                 # Génère toutes les figures PDF/PNG dans results/figures/
├── build_report_tex.py             # Compile ../rapport_experimental_topk.pdf à partir des JSON réels
├── build_notebook.py               # Génère le notebook pédagogique experiments_topk_smoothing.ipynb
└── experiments_topk_smoothing.ipynb
```

## Exécution rapide

```bash
# 1. Vérifier toutes les identités mathématiques et gradients
python3 tests/test_losses_and_models.py

# 2. Lancer toute la suite expérimentale (saute automatiquement les runs déjà sauvegardés)
python3 run_all.py

# 3. Régénérer tous les graphiques et le rapport PDF
python3 plot_results.py
python3 build_report_tex.py
```
