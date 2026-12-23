"""Compare la perte de la page interactive (../demo/perte.js) à losses.py, avec le même bruit injecté."""

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_demo_data import SORTIE, construire
from src.losses import NoisedTopKHingeLoss

NB_CAS = 400
# losses.py calcule en float32 : à eps = 100, l'arrondi seul peut dépasser 1e-5.
GRILLE_EPS = [0.0, 1e-3, 1e-2, 0.1, 0.2, 1.0, 3.0, 10.0]


def _cas_aleatoires():
    torch.manual_seed(0)
    cas = []
    for i in range(NB_CAS):
        L = int(torch.randint(12, 101, (1,)))
        B = [1, 2, 3, 5, 10, 50][i % 6]
        cas.append({
            "scores": (torch.randn(L) * 2.0).tolist(),
            "y": int(torch.randint(0, L, (1,))),
            "K": int(torch.randint(1, 11, (1,))),
            "eps": GRILLE_EPS[i % len(GRILLE_EPS)],
            "bruit": torch.randn(B, L).tolist(),
        })
    return cas


def test_js_identique_a_losses_py():
    cas = _cas_aleatoires()
    sortie = subprocess.run(
        ["node", str(ROOT.parent / "demo" / "tests" / "evaluer.mjs")],
        input=json.dumps(cas), capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    pire_perte = pire_grad = 0.0
    actifs = 0
    for c, js in zip(cas, json.loads(sortie), strict=True):
        s = torch.tensor([c["scores"]], requires_grad=True)
        y = torch.tensor([c["y"]])
        perte = NoisedTopKHingeLoss(K=c["K"], eps=c["eps"], B=len(c["bruit"]))
        perte._sample_noise = lambda *a, z=c["bruit"], **k: torch.tensor([z])
        for valeur, res in ((perte(s, y), js["lissee"]), (F.cross_entropy(s, y), js["ce"])):
            grad = torch.autograd.grad(valeur, s)[0][0]
            pire_perte = max(pire_perte, abs(valeur.item() - res["perte"]))
            pire_grad = max(pire_grad, (grad - torch.tensor(res["gradient"])).abs().max().item())
        assert js["lissee"]["nonNuls"] <= len(c["bruit"]) + 1
        actifs += js["lissee"]["perte"] > 0
    assert actifs >= 100, f"seulement {actifs} cas à perte non nulle"
    assert pire_perte < 1e-5, f"écart de perte : {pire_perte:.2e}"
    assert pire_grad < 1e-5, f"écart de gradient : {pire_grad:.2e}"
    print(f"[OK] perte.js = losses.py sur {NB_CAS} cas ({actifs} à perte non nulle) : perte {pire_perte:.1e}, gradient {pire_grad:.1e}")


def test_donnees_a_jour():
    assert SORTIE.read_text(encoding="utf-8") == construire(), "relancer python3 build_demo_data.py"
    print("[OK] demo/donnees.js correspond aux JSON de results/")


if __name__ == "__main__":
    test_js_identique_a_losses_py()
    test_donnees_a_jour()
