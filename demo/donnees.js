// Fichier généré par experiments/build_demo_data.py depuis experiments/results/. Ne pas modifier à la main.
export default {
 "epsilon": {
  "epoques": 40,
  "graines": 1,
  "B": 10,
  "points": [
   {
    "eps": 0.0,
    "top5": 6.47,
    "top1": 1.34,
    "nonNuls": 1.89
   },
   {
    "eps": 0.0001,
    "top5": 7.07,
    "top1": 1.81,
    "nonNuls": 1.85
   },
   {
    "eps": 0.001,
    "top5": 6.89,
    "top1": 1.61,
    "nonNuls": 2.52
   },
   {
    "eps": 0.01,
    "top5": 10.92,
    "top1": 2.45,
    "nonNuls": 9.59
   },
   {
    "eps": 0.1,
    "top5": 82.67,
    "top1": 47.43,
    "nonNuls": 9.79
   },
   {
    "eps": 1.0,
    "top5": 87.04,
    "top1": 54.29,
    "nonNuls": 8.91
   },
   {
    "eps": 10.0,
    "top5": 86.61,
    "top1": 52.04,
    "nonNuls": 9.17
   },
   {
    "eps": 100.0,
    "top5": 85.28,
    "top1": 50.38,
    "nonNuls": 8.99
   }
  ]
 },
 "bruit": {
  "epoques": 45,
  "niveaux": [
   {
    "p": 0.0,
    "ce": {
     "top5": 89.41,
     "ecart5": 0.277,
     "top1": 64.933,
     "ecart1": 0.429,
     "graines": 3
    },
    "lissee": [
     {
      "eps": 0.2,
      "top5": 87.26,
      "ecart5": 0.453,
      "top1": 54.41,
      "ecart1": 0.339,
      "graines": 2
     },
     {
      "eps": 1.0,
      "top5": 87.817,
      "ecart5": 0.271,
      "top1": 54.443,
      "ecart1": 0.241,
      "graines": 3
     }
    ]
   },
   {
    "p": 0.2,
    "ce": {
     "top5": 85.27,
     "ecart5": 0.108,
     "top1": 59.033,
     "ecart1": 0.311,
     "graines": 3
    },
    "lissee": [
     {
      "eps": 0.2,
      "top5": 83.45,
      "ecart5": 0.325,
      "top1": 45.55,
      "ecart1": 0.141,
      "graines": 2
     },
     {
      "eps": 1.0,
      "top5": 84.89,
      "ecart5": 0.044,
      "top1": 51.597,
      "ecart1": 0.335,
      "graines": 3
     }
    ]
   },
   {
    "p": 0.4,
    "ce": {
     "top5": 82.243,
     "ecart5": 0.023,
     "top1": 53.557,
     "ecart1": 0.525,
     "graines": 3
    },
    "lissee": [
     {
      "eps": 0.2,
      "top5": 71.665,
      "ecart5": 1.732,
      "top1": 25.235,
      "ecart1": 1.025,
      "graines": 2
     },
     {
      "eps": 1.0,
      "top5": 82.367,
      "ecart5": 0.239,
      "top1": 47.127,
      "ecart1": 0.211,
      "graines": 3
     }
    ]
   }
  ]
 },
 "temps": {
  "K": [
   5,
   10,
   20,
   30,
   40,
   50
  ],
  "ce": [
   28.79,
   28.93,
   28.93,
   28.92,
   28.96,
   28.96
  ],
  "lissee": [
   28.43,
   28.44,
   28.43,
   28.42,
   28.45,
   28.46
  ],
  "berrada": [
   33.95,
   36.37,
   40.71,
   43.58,
   46.6,
   49.53
  ]
 },
 "desequilibre": {
  "epoques": 200,
  "graines": 2,
  "methodes": {
   "ce": {
    "top5": 66.67,
    "ecart5": 0.113
   },
   "focal": {
    "top5": 66.285,
    "ecart5": 0.983
   },
   "berrada": {
    "top5": 65.645,
    "ecart5": 0.318
   },
   "ldam": {
    "top5": 63.215,
    "ecart5": 0.177
   },
   "ldam_drw": {
    "top5": 68.195,
    "ecart5": 0.064
   },
   "logit_adj": {
    "top5": 71.04,
    "ecart5": 0.523
   },
   "noised_bal": {
    "top5": 65.025,
    "ecart5": 0.643
   },
   "noised_cos_only": {
    "top5": 65.7,
    "ecart5": 0.806
   },
   "noised_imbal_gauss": {
    "top5": 65.67,
    "ecart5": 0.099
   },
   "noised_imbal_gumbel": {
    "top5": 65.695,
    "ecart5": 0.332
   }
  }
 }
};
