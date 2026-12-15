"""Orchestrateur principal lançant les 4 expériences dans l'ordre optimal sur GPU.

Temps total estimé sur RTX 4070 Laptop GPU (~1h30) :
  - Exp 1 (Transition eps + Fig. 2 DenseNet-BC 40-40)       : ~14 min
  - Exp 2 (Influence B + Fig. 3 Temps vs K DenseNet 40-40)  : ~13 min
  - Exp 4 (CIFAR-100-LT IF=100, 10 méthodes x 2 seeds, 200e): ~32 min
  - Exp 3 (CIFAR-100 bruité p=0, 0.2, 0.4 x 2 seeds, 80 ep) : ~40 min
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 78}\n>>> {title}\n>>> CMD: {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f">>> TERMINÉ [{title}] en {(time.time() - t0) / 60:.1f} min\n", flush=True)


def main():
    py = sys.executable
    t_all = time.time()

    run_step(
        "EXP 1 : Transition de phase en epsilon + Parcimonie du gradient (DenseNet 40-40)",
        [py, str(ROOT / "run_exp1_eps_sparsity.py"), "--epochs", "40", "--batch-size", "128"],
    )
    run_step(
        "EXP 2 : Temps vs K (DenseNet 40-40) + Influence de B",
        [py, str(ROOT / "run_exp2_B_and_time.py"), "--epochs", "40", "--batch-size", "128"],
    )
    run_step(
        "EXP 4 : CIFAR-100-LT (IF=100) + 4 Ablations Originales + Diagnostic Berrada (200 ep, 2 seeds)",
        [py, str(ROOT / "run_exp4_longtail_ablations.py"), "--epochs", "200", "--batch-size", "128", "--seeds", "0", "1"],
    )
    run_step(
        "EXP 3 : CIFAR-100 Bruit intra-superclasse (p=0, 0.2, 0.4, 45 ep, 2 seeds)",
        [py, str(ROOT / "run_exp3_cifar_noise.py"), "--epochs", "45", "--batch-size", "128", "--seeds", "0", "1"],
    )

    print(f"\nTOUTES LES EXPÉRIENCES TERMINÉES EN {(time.time() - t_all) / 60:.1f} MINUTES !", flush=True)


if __name__ == "__main__":
    main()
