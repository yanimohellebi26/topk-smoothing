# Lissage stochastique de la perte hinge top-K calibrée

Reproduction et ablations de l'article de Garcin, Servajean, Joly et Salmon, *Stochastic smoothing of the top-K calibrated hinge loss for deep imbalanced classification* (ICML 2022, [arXiv:2202.02193](https://arxiv.org/abs/2202.02193)). Projet de Master 2.

![Synthèse des quatre expériences](slide_experimental_topk.png)

## Contenu

| Fichier | Rôle |
|---|---|
| [`Guide complet - Stochastic smoothing top-K hinge loss.pdf`](Guide%20complet%20-%20Stochastic%20smoothing%20top-K%20hinge%20loss.pdf) | Explication de l'article en 56 pages : notions de base, définitions et propositions, preuves de l'annexe réécrites, lecture critique, questions d'oral avec réponses |
| [`slide_experimental_topk.pdf`](slide_experimental_topk.pdf) | Slide 16:9 qui résume les résultats expérimentaux (source `.tex` et version PNG à côté) |
| [`experiments/`](experiments/) | Code PyTorch, tests, résultats JSON bruts, figures et notebook |

## Expériences

Entraînements sur une RTX 4070 (PyTorch CUDA, bf16), avec DenseNet-BC 40-40 et ResNet-32 sur CIFAR-100 et CIFAR-100-LT (facteur de déséquilibre 100).

1. **Transition en ε et parcimonie du gradient** (Table 2, Fig. 2) : sans bruit la perte échoue (6,4 %), à partir de ε ≥ 0,1 la précision top-5 monte à 87,9 % avec moins de 3,8 coordonnées actives sur 100.
2. **Coût en fonction de K et influence de B** (Fig. 3, Table 3) : 28,4 s par époque de K = 5 à K = 50, contre 49,5 s pour la perte de Berrada ; B = 1 suffit (85,6 %).
3. **Bruit intra-superclasse sur CIFAR-100** (Tables 4 et 7) : ε doit être réglé selon le backbone ; sur 120 époques la cross-entropy sur-apprend le bruit alors que la perte lissée reste stable.
4. **CIFAR-100-LT et ablations** : la perte lissée dépasse LDAM de 2,5 points, le bruit de Gumbel donne le même résultat que le bruit gaussien, mais LDAM-DRW (68,2 %) et Logit Adjustment (71,0 %), absents de la comparaison de l'article, font nettement mieux.

Le détail de la structure du code et des scripts est dans [`experiments/README.md`](experiments/README.md).

## Lancer

```bash
pip install -r requirements.txt
cd experiments
python3 tests/test_losses_and_models.py   # vérifications mathématiques des pertes
python3 run_all.py                        # toutes les expériences, reprise automatique
python3 plot_results.py                   # figures dans results/figures/
python3 build_slide.py                    # régénère la slide à la racine
```

CIFAR-100 est téléchargé par torchvision dans `experiments/data/` au premier lancement. Un GPU CUDA est nécessaire pour tenir des temps raisonnables.
