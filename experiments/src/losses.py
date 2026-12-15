"""Fonctions de perte pour la classification top-K équilibrée et déséquilibrée.

Implémente fidèlement toutes les pertes comparées dans Garcin et al. (ICML 2022),
ainsi que les baselines modernes et ablations originales :
  - Cross-Entropy (l_CE)
  - Focal Loss (Lin et al., 2017)
  - LDAM + DRW optionnel (Cao et al., 2019)
  - Logit Adjustment (Menon et al., 2021)  [ablation / baseline moderne]
  - Top-K Hinge (Lapin et al., 2015) et Calibrated Top-K Hinge (Yang & Koyejo, 2020)
  - Smoothed Top-K Hinge via diviser-pour-régner en espace log (Berrada et al., 2018)
  - Noised Top-K Hinge équilibrée (Éq. 10) et déséquilibrée (Éq. 13, Garcin et al., 2022)
    avec bruit Gaussien ou Gumbel (ablation Berthet et al., 2020) et marges uniformes/inégales.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# UTILITAIRES : MARGES INÉGALES & PONDÉRATION DRW
# ============================================================================
def compute_ldam_margins(
    class_counts: Sequence[int] | torch.Tensor,
    max_margin: float = 0.5,
) -> torch.Tensor:
    """Calcule m_y = C / n_y^{1/4} normalisé tel que max_y m_y = max_margin (Cao et al., 2019)."""
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1.0)
    margins = counts.pow(-0.25)
    margins = margins * (max_margin / margins.max())
    return margins


def compute_drw_weights(
    class_counts: Sequence[int] | torch.Tensor,
    beta: float = 0.9999,
) -> torch.Tensor:
    """Poids par nombre effectif d'exemples (Cui et al., 2019 ; Cao et al., 2019 DRW)."""
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1.0)
    eff_num = 1.0 - torch.pow(torch.tensor(beta, dtype=torch.float32), counts)
    weights = (1.0 - beta) / eff_num.clamp_min(1e-12)
    weights = weights / weights.sum() * len(counts)
    return weights


# ============================================================================
# 1. FOCAL LOSS (Lin et al., 2017)
# ============================================================================
class FocalLoss(nn.Module):
    """l_focal(s, y) = (1 - p_y)^gamma * l_CE(s, y), avec p_y = exp(-l_CE(s, y))."""

    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = float(gamma)
        if weight is not None:
            self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        ce = F.cross_entropy(logits_f, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


# ============================================================================
# 2. LDAM LOSS (+ support DRW, Cao et al., 2019)
# ============================================================================
class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin Loss (Cao et al., 2019).

    Attend idéalement des logits cosinus (normalisés L2, échelle 1 ou déjà mis à l'échelle) :
      - Si cosine_already_scaled=False : `logits` sont des cosinus bruts dans [-1, 1],
        la marge m_y est soustraite sur l'échelle [-1, 1], puis multipliée par `scale`.
      - Si cosine_already_scaled=True : `logits` sont déjà dans [-scale, +scale],
        on soustrait `scale * m_y` à la vraie classe.
    Les deux formulations sont strictement identiques mathématiquement.
    """

    def __init__(
        self,
        class_counts: Sequence[int] | torch.Tensor,
        max_margin: float = 0.5,
        scale: float = 30.0,
        cosine_already_scaled: bool = True,
        weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.scale = float(scale)
        self.cosine_already_scaled = bool(cosine_already_scaled)
        self.register_buffer("margins", compute_ldam_margins(class_counts, max_margin))
        self.register_buffer(
            "class_weight",
            torch.as_tensor(weight, dtype=torch.float32) if weight is not None else None,
        )

    def set_class_weights(self, weight: Optional[torch.Tensor]) -> None:
        if weight is None:
            self.class_weight = None
        else:
            self.class_weight = torch.as_tensor(weight, dtype=torch.float32, device=self.margins.device)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        batch_margins = self.margins[targets]
        idx = torch.arange(logits_f.size(0), device=logits_f.device)
        adjusted = logits_f.clone()
        if self.cosine_already_scaled:
            adjusted[idx, targets] -= self.scale * batch_margins
            return F.cross_entropy(adjusted, targets, weight=self.class_weight)
        else:
            adjusted[idx, targets] -= batch_margins
            return F.cross_entropy(self.scale * adjusted, targets, weight=self.class_weight)


# ============================================================================
# 3. LOGIT ADJUSTMENT LOSS (Menon et al., ICLR 2021) — Baseline long-tail moderne
# ============================================================================
class LogitAdjustmentLoss(nn.Module):
    """Cross-entropy avec ajustement de logits : CE(s + tau * log(pi), y).

    Bayes-consistante pour l'erreur équilibrée (macro-average).
    """

    def __init__(
        self,
        class_counts: Sequence[int] | torch.Tensor,
        tau: float = 1.0,
    ):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1.0)
        priors = counts / counts.sum()
        self.register_buffer("log_priors", torch.log(priors))
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        adjusted = logits_f + self.tau * self.log_priors.unsqueeze(0)
        return F.cross_entropy(adjusted, targets)


# ============================================================================
# 4. PERTES HINGE TOP-K BRUTES (Lapin 2015 ; Yang & Koyejo 2020)
# ============================================================================
class TopKHingeLoss(nn.Module):
    """Perte hinge top-K non calibrée de Lapin et al. (2015) : (1 + top_K(s_{\\y}) - s_y)_+."""

    def __init__(self, K: int = 5):
        super().__init__()
        self.K = int(K)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        N, L = logits_f.shape
        s_y = logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)
        # Masque la coordonnée y avec -inf pour obtenir s_{\y}
        masked = logits_f.clone()
        masked.scatter_(1, targets.unsqueeze(1), float("-inf"))
        topk_other = torch.topk(masked, k=self.K, dim=1).values[:, -1]
        return F.relu(1.0 + topk_other - s_y).mean()


class CalibratedTopKHingeLoss(nn.Module):
    """Perte hinge top-K calibrée de Yang & Koyejo (2020) : (1 + top_{K+1}(s) - s_y)_+."""

    def __init__(self, K: int = 5):
        super().__init__()
        self.K = int(K)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        s_y = logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)
        topk_plus_1 = torch.topk(logits_f, k=self.K + 1, dim=1).values[:, -1]
        return F.relu(1.0 + topk_plus_1 - s_y).mean()


# ============================================================================
# 5. SMOOTHED TOP-K HINGE LOSS (Berrada et al., ICLR 2018)
#    Implémentation exacte en espace log par diviser-pour-régner O(L K log L)
# ============================================================================
def _log_poly_mul_truncated(log_a: torch.Tensor, log_b: torch.Tensor, max_deg: int) -> torch.Tensor:
    """Multiplie deux lots de polynômes en espace log, tronqués au degré max_deg.

    log_a: (..., deg_a + 1), log_b: (..., deg_b + 1) -> (..., min(deg_a + deg_b, max_deg) + 1)
    Utilise logsumexp vectorisé sur toutes les paires (i, j) avec i + j = m.
    """
    da = log_a.size(-1) - 1
    db = log_b.size(-1) - 1
    dc = min(da + db, max_deg)
    out = []
    for m in range(dc + 1):
        i_min = max(0, m - db)
        i_max = min(da, m)
        a_slice = log_a[..., i_min : i_max + 1]
        # Indices j correspondants : m - i_min, ..., m - i_max (ordre inversé)
        j_indices = torch.arange(m - i_min, m - i_max - 1, -1, device=log_a.device)
        b_slice = log_b.index_select(-1, j_indices)
        out.append(torch.logsumexp(a_slice + b_slice, dim=-1))
    return torch.stack(out, dim=-1)


def log_elementary_symmetric_polynomials(u: torch.Tensor, K: int) -> torch.Tensor:
    """Calcule log(e_0(exp(u)), ..., log(e_K(exp(u)))) par diviser-pour-régner SANS -inf.

    u: (N, M) -> retourne (N, K + 1) où la colonne m vaut
        log sum_{|A|=m} exp(sum_{j in A} u_j).
    Algorithme 1 de Berrada et al. (ICLR 2018) : les éventuels polynômes impairs sont mis de
    côté à leur degré exact puis repliés à la fin, garantissant zéro -inf et zéro gradient NaN
    pour n'importe quel (L, K, tau).
    """
    N, M = u.shape
    polys = torch.stack([torch.zeros_like(u), u], dim=-1)  # (N, M, 2), 100% fini
    leftovers: list[torch.Tensor] = []

    while polys.size(1) > 1:
        num = polys.size(1)
        half = num // 2
        if num % 2 == 1:
            leftovers.append(polys[:, -1, :])  # (N, deg_cur + 1), 100% fini
        left = polys[:, : 2 * half : 2, :]
        right = polys[:, 1 : 2 * half : 2, :]
        polys = _log_poly_mul_truncated(left, right, max_deg=K)

    res = polys.squeeze(1)  # (N, deg + 1)
    for rem in leftovers:
        res = _log_poly_mul_truncated(res, rem, max_deg=K)
    return res  # (N, K + 1)


class SmoothTopKHingeLoss(nn.Module):
    """Perte Smoothed Top-K SVM (Hinge) exacte de Berrada et al. (ICLR 2018, Éq. 7).

    Lisse l_Hinge^K(s, y) = (1 + top_K(s_{\\y}) - s_y)_+ en réécrivant la charnière via
    les polynômes symétriques élémentaires sur les sous-ensembles de taille K :
      l(s, y) = tau * log sum_{|A|=K} exp(1_{y notin A}/tau + sum_{j in A} s_j/tau)
              - tau * log sum_{|A|=K, y in A} exp(sum_{j in A} s_j/tau)
              = tau * softplus(1/tau + log S_K(s_{\\y}/tau) - s_y/tau - log S_{K-1}(s_{\\y}/tau)).
    Vérifie exactement : lim_{tau -> 0+} l(s, y) = (1 + top_K(s_{\\y}) - s_y)_+ = l_Hinge^K(s, y).
    (Note : la Table 1 de Garcin et al. omet par coquille la contrainte `y in A` dans la
    seconde somme ; c'est bien cette formule de Berrada 2018 qui constitue la vraie perte SVM.)
    """

    def __init__(self, K: int = 5, tau: float = 1.0):
        super().__init__()
        self.K = int(K)
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        N, L = logits_f.shape
        # Invariance par translation : centre chaque ligne pour une stabilité numérique maximale
        logits_c = logits_f - logits_f.max(dim=1, keepdim=True).values
        u = logits_c / self.tau

        # Sépare u_y et u_{\y} de forme (N, L - 1)
        mask = torch.ones((N, L), dtype=torch.bool, device=logits_f.device)
        mask.scatter_(1, targets.unsqueeze(1), False)
        u_other = u[mask].view(N, L - 1)
        u_y = u.gather(1, targets.unsqueeze(1)).squeeze(1)

        if self.K == 1:
            log_s_km1 = torch.zeros(N, device=logits_f.device, dtype=logits_f.dtype)
            log_s_k = torch.logsumexp(u_other, dim=1)
        else:
            log_esps = log_elementary_symmetric_polynomials(u_other, self.K)  # (N, K + 1)
            log_s_km1 = log_esps[:, self.K - 1]
            log_s_k = log_esps[:, self.K]

        d = log_s_k - (u_y + log_s_km1)
        inv_tau = 1.0 / self.tau
        loss = self.tau * F.softplus(d + inv_tau)
        return loss.mean()


# ============================================================================
# 6. NOISED TOP-K HINGE LOSS (Garcin et al., ICML 2022 — Éq. 10 & Éq. 13)
#    Supporte bruit Gaussien (papier) & Gumbel (ablation), marges équilibrées/inégales,
#    et mise à l'échelle cosinus.
# ============================================================================
class NoisedTopKHingeLoss(nn.Module):
    """Perte hinge top-K calibrée lissée stochastiquement (Garcin et al., ICML 2022).

    Cas équilibré (Éq. 10, class_counts=None) :
      l(s, y) = (margin + mean_b top_{K+1}(s + eps * Z_b) - s_y)_+

    Cas déséquilibré (Éq. 13, class_counts fourni) :
      m_y = C / n_y^{1/4} avec max_y m_y = max_margin.
      Si cosine_already_scaled=True (logits dans [-scale, +scale]) :
        l(s, y) = (scale * m_y + mean_b top_{K+1}(s + (scale * eps) * Z_b) - s_y)_+
      ce qui est strictement égal à :
        scale * (m_y + mean_b top_{K+1}(c + eps * Z_b) - c_y)_+
      sur les cosinus bruts c in [-1, 1] (cf. Annexe E du papier : max_margin et eps
      partagent la même échelle angulaire que LDAM !).
    """

    def __init__(
        self,
        K: int = 5,
        eps: float = 0.2,
        B: int = 10,
        noise_type: str = "gaussian",
        class_counts: Optional[Sequence[int] | torch.Tensor] = None,
        max_margin: float = 1.0,
        scale: float = 1.0,
        cosine_already_scaled: bool = False,
        uniform_margin: bool = False,
    ):
        super().__init__()
        assert noise_type in ("gaussian", "gumbel"), f"noise_type inconnu: {noise_type}"
        self.K = int(K)
        self.eps = float(eps)
        self.B = int(B)
        self.noise_type = noise_type
        self.scale = float(scale)
        self.cosine_already_scaled = bool(cosine_already_scaled)
        self.max_margin = float(max_margin)

        if class_counts is not None and not uniform_margin:
            margins = compute_ldam_margins(class_counts, max_margin=max_margin)
            self.register_buffer("margins", margins)
        else:
            self.margins = None

    def _sample_noise(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.noise_type == "gaussian":
            return torch.randn(shape, device=device, dtype=dtype)
        # Bruit Gumbel standardisé (moyenne 0, écart-type 1) pour comparaison équitable en eps
        u = torch.rand(shape, device=device, dtype=dtype).clamp_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        euler_gamma = 0.5772156649015329
        std_gumbel = math.pi / math.sqrt(6.0)
        return (g - euler_gamma) / std_gumbel

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        N, L = logits_f.shape
        eff_scale = self.scale if self.cosine_already_scaled else 1.0
        eff_eps = self.eps * eff_scale

        if eff_eps == 0.0:
            smooth_topk = torch.topk(logits_f, k=self.K + 1, dim=1).values[:, -1]
        else:
            noise = self._sample_noise((N, self.B, L), device=logits_f.device, dtype=logits_f.dtype)
            perturbed = logits_f.unsqueeze(1) + eff_eps * noise  # (N, B, L)
            topk_plus_1 = torch.topk(perturbed, k=self.K + 1, dim=-1).values[..., -1]  # (N, B)
            smooth_topk = topk_plus_1.mean(dim=1)  # (N,)

        s_y = logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)

        if self.margins is not None:
            m_y = eff_scale * self.margins[targets]
        else:
            m_y = eff_scale * self.max_margin

        loss = F.relu(m_y + smooth_topk - s_y)
        if not self.cosine_already_scaled and self.scale != 1.0:
            loss = self.scale * loss
        return loss.mean()


# ============================================================================
# FACTORY CENTRALISÉE
# ============================================================================
def build_loss(
    name: str,
    K: int = 5,
    eps: float = 0.2,
    B: int = 10,
    tau: float = 1.0,
    gamma: float = 2.0,
    max_margin: float = 0.4,
    scale: float = 1.0,
    cosine_already_scaled: bool = False,
    class_counts: Optional[Sequence[int] | torch.Tensor] = None,
    noise_type: str = "gaussian",
) -> nn.Module:
    """Instancie proprement n'importe quelle perte par son identifiant."""
    name_l = name.lower()
    if name_l in ("ce", "cross_entropy"):
        return nn.CrossEntropyLoss()
    if name_l == "focal":
        return FocalLoss(gamma=gamma)
    if name_l in ("ldam", "ldam_drw"):
        assert class_counts is not None, "class_counts requis pour LDAM"
        return LDAMLoss(
            class_counts=class_counts,
            max_margin=max_margin,
            scale=scale,
            cosine_already_scaled=cosine_already_scaled,
        )
    if name_l in ("logit_adj", "logit_adjustment"):
        assert class_counts is not None, "class_counts requis pour LogitAdjustment"
        return LogitAdjustmentLoss(class_counts=class_counts, tau=tau)
    if name_l == "hinge":
        return TopKHingeLoss(K=K)
    if name_l == "cal_hinge":
        return CalibratedTopKHingeLoss(K=K)
    if name_l in ("smooth_hinge", "berrada"):
        return SmoothTopKHingeLoss(K=K, tau=tau)
    if name_l in ("noised_bal", "noised_balanced"):
        return NoisedTopKHingeLoss(
            K=K,
            eps=eps,
            B=B,
            noise_type=noise_type,
            class_counts=None,
            max_margin=max_margin if cosine_already_scaled else 1.0,
            scale=scale,
            cosine_already_scaled=cosine_already_scaled,
            uniform_margin=True,
        )
    if name_l in ("noised_imbal", "noised_imbalanced"):
        assert class_counts is not None, "class_counts requis pour Noised imbalanced"
        return NoisedTopKHingeLoss(
            K=K,
            eps=eps,
            B=B,
            noise_type=noise_type,
            class_counts=class_counts,
            max_margin=max_margin,
            scale=scale,
            cosine_already_scaled=cosine_already_scaled,
            uniform_margin=False,
        )
    raise ValueError(f"Perte inconnue : {name}")
