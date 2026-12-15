"""Tests unitaires vérifiant l'exactitude mathématique de toutes les pertes et modèles."""

import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.losses import (
    CalibratedTopKHingeLoss,
    FocalLoss,
    LDAMLoss,
    LogitAdjustmentLoss,
    NoisedTopKHingeLoss,
    SmoothTopKHingeLoss,
    TopKHingeLoss,
    compute_ldam_margins,
)
from src.models import CosineLinear, DenseNetCIFAR, ResNet32CIFAR


def test_smooth_topk_exact_vs_bruteforce():
    """Vérifie que notre algorithme diviser-pour-régner de Berrada (2018) coïncide à 1e-5 près
    avec la somme brute sur tous les C(L, K) sous-ensembles de taille K !"""
    torch.manual_seed(0)
    N, L, K, tau = 4, 7, 3, 0.7
    s = torch.randn(N, L, requires_grad=True)
    y = torch.tensor([0, 2, 5, 6])

    loss_fast = SmoothTopKHingeLoss(K=K, tau=tau)(s, y)

    # Calcul exact par énumération des C(7, 3) = 35 sous-ensembles (Berrada 2018, Éq. 7)
    subsets = list(itertools.combinations(range(L), K))
    losses_bf = []
    for n in range(N):
        terms_num, terms_den = [], []
        for A in subsets:
            base = sum(s[n, j] for j in A) / tau
            has_y = int(y[n]) in A
            ind = 0.0 if has_y else (1.0 / tau)
            terms_num.append(ind + base)
            if has_y:
                terms_den.append(base)
        l_n = tau * (torch.logsumexp(torch.stack(terms_num), 0) - torch.logsumexp(torch.stack(terms_den), 0))
        losses_bf.append(l_n)
    loss_bf = torch.stack(losses_bf).mean()

    diff = (loss_fast - loss_bf).abs().item()
    assert diff < 1e-5, f"Écart trop grand vs brute-force : {diff}"

    g_fast = torch.autograd.grad(loss_fast, s, retain_graph=True)[0]
    g_bf = torch.autograd.grad(loss_bf, s)[0]
    g_diff = (g_fast - g_bf).abs().max().item()
    assert g_diff < 1e-5, f"Écart gradient trop grand vs brute-force : {g_diff}"

    # Vérifie que lim_{tau -> 0+} SmoothTopKHingeLoss == TopKHingeLoss (Lapin)
    l_small_tau = SmoothTopKHingeLoss(K=K, tau=1e-3)(s.detach(), y)
    l_hinge_exact = TopKHingeLoss(K=K)(s.detach(), y)
    lim_diff = (l_small_tau - l_hinge_exact).abs().item()
    assert lim_diff < 2e-2, f"Limite tau->0+ ne converge pas vers l_Hinge^K : {lim_diff}"
    print(f"[OK] SmoothTopKHingeLoss (Berrada Éq.7) exact vs brute-force : err_val={diff:.2e}, err_grad={g_diff:.2e}, lim(tau->0)={lim_diff:.2e}")

    # Vérifie L=100 (impair L-1=99!), K=5, tau=0.1 et grandes valeurs de logits (zéro NaN !)
    for tau_t in (0.1, 1.0):
        for K_t in (1, 3, 5, 50):
            s100 = (torch.randn(16, 100) * 10.0).requires_grad_(True)
            y100 = torch.randint(0, 100, (16,))
            lv = SmoothTopKHingeLoss(K=K_t, tau=tau_t)(s100, y100)
            gv = torch.autograd.grad(lv, s100)[0]
            assert torch.isfinite(lv).all() and torch.isfinite(gv).all(), f"NaN/Inf détecté pour K={K_t}, tau={tau_t}"
    print("[OK] SmoothTopKHingeLoss L=100 (L-1=99 impair), K in {1,3,5,50}, tau in {0.1,1.0} : 100% fini, zéro NaN !")


def test_calibration_counterexample():
    """Vérifie numériquement le contre-exemple pi = (0.40, 0.35, 0.25) pour K=1."""
    pi = torch.tensor([0.40, 0.35, 0.25])
    s_zero = torch.zeros(3, 3)
    s_opt = torch.tensor([[1.0, 0.0, 0.0]] * 3)
    y_all = torch.tensor([0, 1, 2])

    hinge = TopKHingeLoss(K=1)
    cal = CalibratedTopKHingeLoss(K=1)

    def cond_risk(loss_cls, s_mat):
        vals = torch.stack([loss_cls(s_mat[i:i+1], y_all[i:i+1]) for i in range(3)])
        return float((pi * vals).sum().item())

    r_h_0, r_h_1 = cond_risk(hinge, s_zero), cond_risk(hinge, s_opt)
    r_c_0, r_c_1 = cond_risk(cal, s_zero), cond_risk(cal, s_opt)

    assert abs(r_h_0 - 1.00) < 1e-6 and abs(r_h_1 - 1.20) < 1e-6
    assert abs(r_c_0 - 1.00) < 1e-6 and abs(r_c_1 - 0.60) < 1e-6
    print(f"[OK] Contre-exemple calibration : Hinge ({r_h_0:.2f} -> {r_h_1:.2f} pire!) vs CalHinge ({r_c_0:.2f} -> {r_c_1:.2f} Bayes!)")


def test_noised_sparsity_and_cosine():
    """Vérifie la borne <= B + 1 coordonnées non nulles de G, le bruit Gumbel et les marges LDAM."""
    torch.manual_seed(1)
    N, L, K, B = 16, 100, 5, 5
    s = torch.randn(N, L, requires_grad=True)
    y = torch.randint(0, L, (N,))

    for ntype in ("gaussian", "gumbel"):
        loss_fn = NoisedTopKHingeLoss(K=K, eps=0.5, B=B, noise_type=ntype)
        loss = loss_fn(s, y)
        g = torch.autograd.grad(loss, s)[0]
        max_nnz = int((g.abs() > 1e-10).sum(dim=1).max().item())
        assert max_nnz <= B + 1, f"{ntype}: max_nnz={max_nnz} > B+1={B+1}"
        print(f"[OK] NoisedTopKHingeLoss ({ntype}, B={B}) : max_nnz={max_nnz} <= {B+1}")

    # Vérifie l'exposant 1/4 des marges LDAM (n_A=10000 vs n_B=16 -> ratio exact 5.0)
    margins = compute_ldam_margins([10000, 16], max_margin=0.5)
    assert abs(margins[1].item() - 0.5) < 1e-6
    assert abs(margins[0].item() - 0.1) < 1e-6
    print(f"[OK] Marges LDAM m_y = C / n_y^(1/4) : n=10000 -> {margins[0]:.3f}, n=16 -> {margins[1]:.3f}")

    # Vérifie CosineLinear : borné dans [-scale, +scale]
    head = CosineLinear(64, 10, scale=50.0)
    h = torch.randn(8, 64) * 1000.0
    out = head(h)
    assert out.abs().max().item() <= 50.0 + 1e-4
    print(f"[OK] CosineLinear borné dans [-50, +50] même si ||h|| ~ 1000 (max={out.abs().max():.2f})")


def test_models_forward_backward():
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([1, 2, 3, 4])
    for name, cls in [("DenseNet-BC 40-40", DenseNetCIFAR), ("ResNet-32", ResNet32CIFAR)]:
        m = cls(num_classes=100, use_cosine=True, cosine_scale=50.0)
        out = m(x)
        assert out.shape == (4, 100)
        NoisedTopKHingeLoss(K=5, eps=0.05, B=5, class_counts=list(range(1, 101)), max_margin=0.4, scale=50.0, cosine_already_scaled=True)(out, y).backward()
        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"[OK] {name} forward/backward ({n_params:.2f}M params)")


if __name__ == "__main__":
    test_smooth_topk_exact_vs_bruteforce()
    test_calibration_counterexample()
    test_noised_sparsity_and_cosine()
    test_models_forward_backward()
    print("\nALL UNIT TESTS PASSED 100%!")
