# Lissage stochastique de la perte hinge top-K calibrée

[![Tests](https://github.com/yanimohellebi26/topk-smoothing/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yanimohellebi26/topk-smoothing/actions/workflows/ci.yml)

Reproduction et ablations de l'article de Garcin, Servajean, Joly et Salmon, *Stochastic smoothing of the top-K calibrated hinge loss for deep imbalanced classification* (ICML 2022, [arXiv:2202.02193](https://arxiv.org/abs/2202.02193)). Projet de Master 2.

**[Page interactive : topk-smoothing.vercel.app](https://topk-smoothing.vercel.app)**. Un curseur règle le bruit ε : la perte et son gradient se recalculent dans le navigateur, à côté des résultats mesurés.

![Synthèse des quatre expériences](slide_experimental_topk.png)

*La slide donne des scores de validation pour les expériences 1 et 2 et ne commente pas la place de l'entropie croisée. Les scores de test, plus bas, font foi.*

## Contenu

| Fichier | Rôle |
|---|---|
| [`Guide complet - Stochastic smoothing top-K hinge loss.pdf`](Guide%20complet%20-%20Stochastic%20smoothing%20top-K%20hinge%20loss.pdf) | Explication de l'article en 56 pages : notions de base, définitions et propositions, preuves de l'annexe réécrites, lecture critique, questions d'oral avec réponses |
| [`slide_experimental_topk.pdf`](slide_experimental_topk.pdf) | Slide 16:9 qui résume les résultats expérimentaux (source `.tex` et version PNG à côté) |
| [`experiments/`](experiments/) | Code PyTorch, tests, résultats JSON bruts, figures et notebook |
| [`demo/`](demo/) | Page interactive, sans dépendance ni étape de build |

## Expériences

**Résultat principal : dans cette reproduction, la perte lissée ne bat pas l'entropie croisée.** Sa parcimonie et son coût indépendant de K sont confirmés, pas son avantage en précision.

Entraînements sur une RTX 4070 (PyTorch CUDA, bf16). Toutes les précisions viennent d'un ResNet-32, sur CIFAR-100 ou CIFAR-100-LT (facteur de déséquilibre 100). DenseNet-BC 40-40 ne sert qu'à mesurer la parcimonie du gradient et le temps de calcul. Les scores sont mesurés sur le jeu de test, avec une graine (expériences 1 et 2) ou deux (expériences 3 et 4) : un écart de quelques dixièmes n'est pas significatif.

1. **Transition en ε et parcimonie du gradient** (Table 2, Fig. 2) : avec B = 10 et 40 époques, la précision top-5 est de 6,5 % sans bruit, 10,9 % à ε = 0,01, 82,7 % à ε = 0,1 et 87,0 % à ε = 1, puis redescend à 85,3 % à ε = 100. Au plus 3,8 coordonnées du gradient sur 100 sont actives sur DenseNet avec B = 3, et 9 à 10 sur le ResNet-32 des scores ci-dessus (B = 10).
2. **Coût en fonction de K et influence de B** (Fig. 3, Table 3) : sur DenseNet, environ 28,4 s par époque de K = 5 à K = 50, alors que la perte de Berrada passe de 34,0 s à K = 5 à 49,5 s à K = 50. Sur ResNet-32 (ε = 0,2, 40 époques), B = 1 apprend déjà (84,7 % de top-5), 2 à 3 points sous B = 2 à 50 (86,5 à 87,4 %).
3. **Bruit intra-superclasse sur CIFAR-100** (Tables 4 et 7) : avec ε = 0,2 et 45 époques, la perte lissée est derrière l'entropie croisée à chaque niveau de bruit (top-5 : 87,3 contre 89,3 % sans bruit, 83,5 contre 85,2 % à p = 0,2, 71,7 contre 82,3 % à p = 0,4). À p = 0,4, ε = 1 la ramène à égalité en top-5 (82,3 %), mais pas en top-1 (46,6 contre 53,3 %). Un essai de 120 époques (p = 0,4, une exécution par perte) donne la même image : 84,0 contre 83,8 % en top-5, 48,8 contre 56,0 % en top-1. En validation, l'entropie croisée y perd 2,5 points entre sa meilleure époque et la dernière, la perte lissée 0,1.
4. **CIFAR-100-LT et ablations** : en top-5 macro (200 époques), la perte lissée déséquilibrée atteint 65,7 %, avec un bruit gaussien comme avec un bruit de Gumbel. Elle dépasse LDAM (63,2 %) mais reste derrière la perte focale (66,3 %) et l'entropie croisée (66,7 %). LDAM-DRW (68,2 %) et Logit Adjustment (71,0 %), absents de la comparaison de l'article, font nettement mieux.

Chaque chiffre se retrouve dans un fichier JSON de [`experiments/results/`](experiments/results/). Les essais à ε = 1 et à 120 époques de l'expérience 3 (`exp3_diag_eps1_and_120ep.json`) ont été lancés à part : `run_all.py` ne les refait pas.

Le détail de la structure du code et des scripts est dans [`experiments/README.md`](experiments/README.md).

## Lancer

```bash
pip install -r requirements.txt
cd experiments
python3 tests/test_losses_and_models.py   # vérifications mathématiques des pertes
python3 tests/test_demo_js.py             # la perte de la page = losses.py (demande Node)
python3 run_all.py                        # toutes les expériences, reprise automatique
python3 plot_results.py                   # figures dans results/figures/
python3 build_slide.py                    # régénère la slide à la racine
python3 build_demo_data.py                # régénère demo/donnees.js depuis les JSON
```

L'expérience 3 accepte `--losses` et `--eps`, avec un dossier de sortie à part :

```bash
python3 run_exp3_cifar_noise.py --epochs 45 --losses noised_bal --eps 1.0 --seeds 0 1 2 --out-dir results/exp3_eps1
```

CIFAR-100 est téléchargé par torchvision dans `experiments/data/` au premier lancement. Un GPU CUDA est nécessaire pour tenir des temps raisonnables.

Pour ouvrir la page en local : `python3 -m http.server --directory demo`, puis <http://localhost:8000>.
