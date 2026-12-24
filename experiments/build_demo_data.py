"""Écrit ../demo/donnees.js à partir des JSON de results/ : la page n'a aucun score saisi à la main."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SORTIE = ROOT.parent / "demo" / "donnees.js"


def lire(chemin: str) -> dict:
    return json.loads((RES / chemin).read_text(encoding="utf-8"))


def point(top5: list[float], top1: list[float], **extra) -> dict:
    return {
        **extra,
        "top5": round(statistics.mean(top5), 3),
        "ecart5": round(statistics.stdev(top5), 3),
        "top1": round(statistics.mean(top1), 3),
        "ecart1": round(statistics.stdev(top1), 3),
        "graines": len(top5),
    }


def construire() -> str:
    e1 = lire("exp1_eps_sparsity/exp1a_phase_summary.json")
    e2 = lire("exp2_B_and_time/exp2b_timing_vs_K_densenet40.json")
    e3 = lire("exp3_cifar_noise/exp3_noise_summary.json")
    e3_eps1 = lire("exp3_eps1/exp3_noise_summary.json")["results"]  # graines 0, 1, 2
    e3_ce = lire("exp3_ce_graine2/exp3_noise_summary.json")["results"]  # troisième graine
    e4 = lire("exp4_longtail_ablations/exp4_longtail_summary.json")

    niveaux = []
    for cle, entree in e3["results"].items():
        ce, lis = entree["methods"]["ce"], entree["methods"]["noised_bal"]
        ce3, eps1 = e3_ce[cle]["methods"]["ce"], e3_eps1[cle]["methods"]["noised_bal"]
        niveaux.append(
            {
                "p": entree["noise_prob"],
                "ce": point(ce["raw_top5"] + ce3["raw_top5"], ce["raw_top1"] + ce3["raw_top1"]),
                "lissee": [
                    point(lis["raw_top5"], lis["raw_top1"], eps=0.2),
                    point(eps1["raw_top5"], eps1["raw_top1"], eps=1.0),
                ],
            }
        )

    donnees = {
        "epsilon": {
            "epoques": e1["epochs"],
            "graines": 1,
            "B": 10,
            "points": [
                {
                    "eps": r["eps"],
                    "top5": round(r["test_top5"], 2),
                    "top1": round(r["test_top1"], 2),
                    "nonNuls": round(r["sparsity_ep1"]["avg_nonzero_coords"], 2),
                }
                for r in e1["runs"]
            ],
        },
        "bruit": {"epoques": e3["epochs"], "niveaux": niveaux},
        "temps": {
            "K": e2["K_values"],
            "ce": e2["epoch_seconds"]["ce"],
            "lissee": e2["epoch_seconds"]["noised_B10"],
            "berrada": e2["epoch_seconds"]["berrada"],
        },
        "desequilibre": {
            "epoques": e4["epochs"],
            "graines": len(e4["seeds"]),
            "methodes": {
                nom: {"top5": round(m["macro_top5_mean"], 3), "ecart5": round(m["macro_top5_std"], 3)}
                for nom, m in e4["methods"].items()
            },
        },
    }
    return (
        "// Fichier généré par experiments/build_demo_data.py depuis experiments/results/. Ne pas modifier à la main.\n"
        f"export default {json.dumps(donnees, indent=1, ensure_ascii=False)};\n"
    )


if __name__ == "__main__":
    SORTIE.write_text(construire(), encoding="utf-8")
    print(f"écrit : {SORTIE}")
