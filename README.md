# Lissage stochastique de la perte hinge top-K calibrée

[![Tests](https://github.com/yanimohellebi26/topk-smoothing/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yanimohellebi26/topk-smoothing/actions/workflows/ci.yml)

> **In English.** A PyTorch reproduction of Garcin et al. (ICML 2022), who smooth the top-K hinge loss so that a network can learn from it. The smoothing works as described: top-5 accuracy goes from 6.5% without noise to 87.0% with it, and the cost does not depend on K. In this reproduction, however, the loss does not beat cross-entropy: 65.7% against 66.7% on the imbalanced version of CIFAR-100. Accuracies come from a ResNet-32 with one to three seeds. [Move the noise slider yourself](https://topk-smoothing.vercel.app/en/).

Reproduction et ablations de l'article de Garcin, Servajean, Joly et Salmon, *Stochastic smoothing of the top-K calibrated hinge loss for deep imbalanced classification* (ICML 2022, [arXiv:2202.02193](https://arxiv.org/abs/2202.02193)). Projet de Master 2.

**[Page interactive : topk-smoothing.vercel.app](https://topk-smoothing.vercel.app)**. Un curseur règle le bruit ε : la perte et son gradient se recalculent dans le navigateur, à côté des résultats mesurés. La page existe aussi [en anglais](https://topk-smoothing.vercel.app/en/).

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

Entraînements sur une RTX 4070 (PyTorch CUDA, bf16) ; dans l'expérience 3, les essais à ε = 1 et la troisième graine de l'entropie croisée ont tourné sur une L40S. Toutes les précisions viennent d'un ResNet-32, sur CIFAR-100 ou CIFAR-100-LT (facteur de déséquilibre 100). DenseNet-BC 40-40 ne sert qu'à mesurer la parcimonie du gradient et le temps de calcul. Les scores sont mesurés sur le jeu de test, avec une graine (expériences 1 et 2), deux ou trois (expérience 3) ou deux (expérience 4) : un écart de quelques dixièmes n'est pas significatif.

1. **Transition en ε et parcimonie du gradient** (Table 2, Fig. 2) : avec B = 10 et 40 époques, la précision top-5 est de 6,5 % sans bruit, 10,9 % à ε = 0,01, 82,7 % à ε = 0,1 et 87,0 % à ε = 1, puis redescend à 85,3 % à ε = 100. Au plus 3,8 coordonnées du gradient sur 100 sont actives sur DenseNet avec B = 3, et 9 à 10 sur le ResNet-32 des scores ci-dessus (B = 10).
2. **Coût en fonction de K et influence de B** (Fig. 3, Table 3) : sur DenseNet, environ 28,4 s par époque de K = 5 à K = 50, alors que la perte de Berrada passe de 34,0 s à K = 5 à 49,5 s à K = 50. Sur ResNet-32 (ε = 0,2, 40 époques), B = 1 apprend déjà (84,7 % de top-5), 2 à 3 points sous B = 2 à 50 (86,5 à 87,4 %).
3. **Bruit intra-superclasse sur CIFAR-100** (Tables 4 et 7), 45 époques : même avec ε = 1, la valeur retenue sur la validation de l'expérience 1, la perte lissée reste 1,6 point derrière l'entropie croisée en top-5 sans bruit. L'écart se réduit à 0,4 point à p = 0,2 et s'annule à p = 0,4. En top-1, elle perd entre 6,4 et 10,5 points selon le niveau. Avec ε = 0,2, elle est derrière partout.

   | p | Perte | Graines | Top-5 de test | Top-1 de test |
   |---|---|---|---|---|
   | 0 | entropie croisée | 3 | 89,4 ± 0,3 % | 64,9 ± 0,4 % |
   | 0 | lissée, ε = 1 | 3 | 87,8 ± 0,3 % | 54,4 ± 0,2 % |
   | 0 | lissée, ε = 0,2 | 2 | 87,3 ± 0,5 % | 54,4 ± 0,3 % |
   | 0,2 | entropie croisée | 3 | 85,3 ± 0,1 % | 59,0 ± 0,3 % |
   | 0,2 | lissée, ε = 1 | 3 | 84,9 ± 0,0 % | 51,6 ± 0,3 % |
   | 0,2 | lissée, ε = 0,2 | 2 | 83,5 ± 0,3 % | 45,5 ± 0,1 % |
   | 0,4 | entropie croisée | 3 | 82,2 ± 0,0 % | 53,6 ± 0,5 % |
   | 0,4 | lissée, ε = 1 | 3 | 82,4 ± 0,2 % | 47,1 ± 0,2 % |
   | 0,4 | lissée, ε = 0,2 | 2 | 71,7 ± 1,7 % | 25,2 ± 1,0 % |

   Un essai de 120 époques (p = 0,4, ε = 1, une exécution par perte) donne la même image : 84,0 contre 83,8 % en top-5, 48,8 contre 56,0 % en top-1. En validation, l'entropie croisée y perd 2,5 points entre sa meilleure époque et la dernière, la perte lissée 0,1.
4. **CIFAR-100-LT et ablations** : en top-5 macro (200 époques), la perte lissée déséquilibrée atteint 65,7 %, avec un bruit gaussien comme avec un bruit de Gumbel. Elle dépasse LDAM (63,2 %) mais reste derrière la perte focale (66,3 %) et l'entropie croisée (66,7 %). LDAM-DRW (68,2 %) et Logit Adjustment (71,0 %), absents de la comparaison de l'article, font nettement mieux.

Chaque chiffre se retrouve dans un fichier JSON de [`experiments/results/`](experiments/results/). `run_all.py` ne refait ni l'essai de 120 époques (`exp3_diag_eps1_and_120ep.json`), ni les dossiers `exp3_eps1` et `exp3_ce_graine2`, dont les commandes sont plus bas.

Le détail de la structure du code et des scripts est dans [`experiments/README.md`](experiments/README.md).

## Limites

- **Peu de graines.** Une seule pour les expériences 1 et 2, deux ou trois ensuite : un écart de quelques dixièmes de point ne veut rien dire.
- **Un seul réseau pour les précisions**, un ResNet-32. DenseNet-BC 40-40 ne sert qu'à mesurer la parcimonie du gradient et le temps de calcul.
- **Entraînements courts.** 40 à 45 époques pour les expériences 1 à 3, 200 pour CIFAR-100-LT. Un seul essai de 120 époques vérifie que l'image reste la même.
- **CIFAR-100 seulement**, équilibré ou non. Les résultats ne disent rien de jeux de données plus grands ou naturellement déséquilibrés.
- **Deux machines.** Une partie de l'expérience 3 a tourné sur une L40S, le reste sur une RTX 4070.

## Figures reprises de l'article

Les figures 1, 6 et 7 du guide PDF sont les figures 1, 2 et 3 de l'article de Garcin, Servajean, Joly et Salmon ([arXiv:2202.02193](https://arxiv.org/abs/2202.02193)), publié sur arXiv sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Elles restent sous cette licence. Les autres figures du dépôt ont été calculées pour ce projet.

## Lancer

```bash
pip install -r requirements.txt
cd experiments
python3 tests/test_losses_and_models.py   # vérifications mathématiques des pertes
python3 tests/test_demo_js.py             # la perte de la page = losses.py (demande Node)
node ../demo/tests/langues.mjs            # pages française et anglaise : même structure, mêmes textes
python3 run_all.py                        # toutes les expériences, reprise automatique
python3 plot_results.py                   # figures dans results/figures/
python3 build_slide.py                    # régénère la slide à la racine
python3 build_demo_data.py                # régénère demo/donnees.js depuis les JSON
```

L'expérience 3 accepte `--losses` et `--eps`, avec un dossier de sortie à part :

```bash
python3 run_exp3_cifar_noise.py --epochs 45 --losses noised_bal --eps 1.0 --seeds 0 1 2 --out-dir results/exp3_eps1
python3 run_exp3_cifar_noise.py --epochs 45 --losses ce --seeds 2 --out-dir results/exp3_ce_graine2
```

CIFAR-100 est téléchargé par torchvision dans `experiments/data/` au premier lancement. Un GPU CUDA est nécessaire pour tenir des temps raisonnables.

Pour ouvrir la page en local : `python3 -m http.server --directory demo`, puis <http://localhost:8000>.
