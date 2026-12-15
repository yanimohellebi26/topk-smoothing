"""Génère l'ensemble des figures vectorielles (PDF + PNG haute résolution) à partir des résultats JSON.

Produit dans `results/figures/` :
  1. exp1_phase_and_sparsity.{pdf,png}  : Transition de phase en epsilon + Parcimonie DenseNet 40-40
  2. exp2_B_and_timing.{pdf,png}        : Influence de B + Temps/époque vs K (DenseNet 40-40)
  3. exp3_cifar_noise.{pdf,png}         : Top-5 et Top-1 test sous bruit intra-superclasse p
  4. exp4_longtail_comparison.{pdf,png} : Macro/Few/Medium/Many-shot Top-5 sur CIFAR-100-LT (10 méthodes)
  5. exp4_berrada_diagnostic.{pdf,png}  : Normes ||w_k||_2 et fréquence Top-5 (diagnostic crash Berrada)
  6. exp4_training_curves.{pdf,png}     : Dynamique d'apprentissage (val macro Top-5 sur 200 époques)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
AMBERD = "#B45309"
CRIMSON = "#BE123C"
VIOLET = "#6D28D9"
SLATE = "#475569"
GRAY = "#CBD5E1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.9,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color=SLATE, linewidth=0.6)
    ax.set_axisbelow(True)


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220)
    plt.close(fig)
    print(f"[FIG] Sauvegardé : {FIG_DIR / stem}.pdf & .png")


def plot_exp1():
    p1a = RES_DIR / "exp1_eps_sparsity" / "exp1a_phase_summary.json"
    p1b = RES_DIR / "exp1_eps_sparsity" / "exp1b_sparsity_densenet40.json"
    if not p1a.exists() or not p1b.exists():
        print("[WARN] Exp 1 incomplète, figure ignorée.")
        return

    d1a = json.loads(p1a.read_text(encoding="utf-8"))
    d1b = json.loads(p1b.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85))

    # (a) Transition de phase en epsilon
    runs = d1a["runs"]
    eps0 = [r for r in runs if r["eps"] == 0.0][0]
    pos_runs = [r for r in runs if r["eps"] > 0.0]
    xs = [r["eps"] for r in pos_runs]
    y_val = [r["best_val_top5"] for r in pos_runs]
    y_test = [r["test_top5"] for r in pos_runs]

    ax1.axvspan(5e-5, 3.2e-2, color="#FFE4E6", alpha=0.55)
    ax1.axvspan(3.2e-2, 180, color="#ECFDF5", alpha=0.60)
    ax1.axhline(eps0["best_val_top5"], color=CRIMSON, ls="--", lw=1.6,
                label=fr"$\epsilon = 0$ ($\ell_{{\mathrm{{Cal.Hinge}}}}$) : {eps0['best_val_top5']:.1f}%")
    ax1.plot(xs, y_val, color=NAVY, lw=2.5, marker="o", ms=5.5, label="Meilleure Top-5 val (%)")
    ax1.plot(xs, y_test, color=TEAL, lw=2.0, ls=":", marker="s", ms=4.5, label="Top-5 test (%)")
    ax1.set_xscale("log")
    ax1.set_xlim(6e-5, 160); ax1.set_ylim(0, 104)
    ax1.text(1.4e-3, 68, "Bruit trop faible\n(échec SGD)", ha="center", fontsize=8, fontweight="bold", color=CRIMSON)
    ax1.text(4.5, 50, "Lissage efficace\n(plateau très robuste)", ha="center", fontsize=8, fontweight="bold", color=TEAL)
    ax1.set_xlabel(r"Paramètre de lissage $\epsilon$ (échelle log)", fontweight="bold")
    ax1.set_ylabel("Top-5 accuracy (%)", fontweight="bold")
    ax1.set_title("(a) Transition de phase en $\\epsilon$ (reproduction Table 2)", fontweight="bold", color=NAVY)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")
    clean_ax(ax1)

    # (b) Parcimonie du gradient sur DenseNet-BC 40-40 (Figure 2)
    colors_k = {"3": NAVY, "5": TEAL, "10": AMBER}
    markers_k = {"3": "o", "5": "s", "10": "^"}
    for k_str in ["3", "5", "10"]:
        entries = d1b["by_K"][k_str]
        ex = [e["eps"] for e in entries]
        ey = [e["avg_nonzero_coords"] for e in entries]
        ax2.plot(ex, ey, color=colors_k[k_str], lw=2.4, marker=markers_k[k_str], ms=5.5, label=f"Noised bal. (B=3, K={k_str})")
    ax2.axhline(4.0, color=SLATE, ls=":", lw=1.2, label="Borne mécanique B + 1 = 4")
    ax2.set_xscale("log")
    ax2.set_xlim(6e-5, 160); ax2.set_ylim(0, 4.55)
    ax2.text(3.8, 0.88, "CE & Berrada : 100 / 100 coords actives\n" + r"Noised bal. : $\leq$ 4 / 100 (< 4%)",
             ha="center", fontsize=7.6, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec=TEAL, lw=0.9))
    ax2.set_xlabel(r"Paramètre de lissage $\epsilon$ (échelle log)", fontweight="bold")
    ax2.set_ylabel(r"Nb moyen de coords $\neq 0$ (sur $L = 100$)", fontweight="bold")
    ax2.set_title("(b) Parcimonie du gradient — DenseNet 40-40 (Fig. 2)", fontweight="bold", color=NAVY)
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white")
    clean_ax(ax2)

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "exp1_phase_and_sparsity")


def plot_exp2():
    p2a = RES_DIR / "exp2_B_and_time" / "exp2a_B_summary.json"
    p2b = RES_DIR / "exp2_B_and_time" / "exp2b_timing_vs_K_densenet40.json"
    if not p2b.exists():
        print("[WARN] Exp 2 incomplète, figure ignorée.")
        return

    d2b = json.loads(p2b.read_text(encoding="utf-8"))
    has_2a = p2a.exists()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85))

    # (a) Influence de B (Table 3)
    if has_2a:
        d2a = json.loads(p2a.read_text(encoding="utf-8"))
        runs = d2a["runs"]
        bs = [str(r["B"]) for r in runs]
        vals = [r["best_val_top5"] for r in runs]
        tests = [r["test_top5"] for r in runs]
        x = np.arange(len(bs))
        w = 0.36
        b1 = ax1.bar(x - w/2, vals, width=w, color=NAVY, alpha=0.88, label="Top-5 val (%)")
        b2 = ax1.bar(x + w/2, tests, width=w, color=TEAL, alpha=0.90, label="Top-5 test (%)")
        for bar, v in zip(b2, tests):
            ax1.text(bar.get_x() + bar.get_width()/2, v + 0.35, f"{v:.1f}", ha="center", fontsize=7.4, fontweight="bold", color=TEAL)
        ax1.set_xticks(x); ax1.set_xticklabels([f"B={b}" for b in bs])
        ymin = max(0, min(min(vals), min(tests)) - 5.0)
        ax1.set_ylim(ymin, min(100, max(max(vals), max(tests)) + 3.5))
        ax1.set_xlabel("Nombre de tirages Monte Carlo B", fontweight="bold")
        ax1.set_ylabel("Top-5 accuracy (%)", fontweight="bold")
        ax1.set_title("(a) Quasi-insensibilité à B (reproduction Table 3)", fontweight="bold", color=NAVY)
        ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")
        clean_ax(ax1)

    # (b) Temps par époque en fonction de K (Figure 3 sur DenseNet-BC 40-40)
    Ks = d2b["K_values"]
    styles = [
        ("berrada", "Smoothed Hinge (Berrada)", CRIMSON, "--", "s"),
        ("noised_B50", "Noised bal. (B = 50)", VIOLET, "-.", "d"),
        ("noised_B10", "Noised bal. (B = 10)", AMBER, "-", "^"),
        ("noised_B3", "Noised bal. (B = 3)", TEAL, "-", "o"),
        ("ce", "Cross-Entropy (baseline)", SLATE, ":", None),
    ]
    for key, lbl, col, ls, mk in styles:
        ys = d2b["epoch_seconds"][key]
        ax2.plot(Ks, ys, color=col, lw=2.3, ls=ls, marker=mk, ms=5.0, label=lbl)

    gpu_short = d2b.get("gpu", "GPU").replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
    l_berr_50 = d2b["loss_only_ms_per_batch"]["berrada"][-1]
    l_b3_50 = d2b["loss_only_ms_per_batch"]["noised_B3"][-1]
    ratio_loss = l_berr_50 / max(l_b3_50, 1e-6)
    ax2.text(
        33.5, 34.2,
        f"Perte seule à K = 50 :\nBerrada : {l_berr_50:.1f} ms/batch\nNoised (B=3) : {l_b3_50:.2f} ms/batch (x{ratio_loss:.0f} !)",
        ha="center", fontsize=7.6, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.30", fc="#FFF1F2", ec=CRIMSON, lw=0.9),
    )
    ax2.set_xlabel("Valeur de K", fontweight="bold")
    ax2.set_ylabel("Durée estimée d'une époque (s)", fontweight="bold")
    ax2.set_title(f"(b) Coût vs K — DenseNet 40-40 sur {gpu_short} (Fig. 3)", fontweight="bold", color=NAVY)
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    clean_ax(ax2)

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "exp2_B_and_timing")


def plot_exp3():
    p3 = RES_DIR / "exp3_cifar_noise" / "exp3_noise_summary.json"
    if not p3.exists():
        print("[WARN] Exp 3 incomplète, figure ignorée.")
        return

    d3 = json.loads(p3.read_text(encoding="utf-8"))
    res = d3["results"]
    p_keys = sorted(res.keys(), key=lambda k: res[k]["noise_prob"])
    ps = [res[k]["noise_prob"] for k in p_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85))
    styles = [
        ("noised_bal", r"Noised bal. ($\epsilon=0{,}2, B=10$)", TEAL, "-", "o"),
        ("berrada", r"Smoothed Hinge (Berrada, $\tau=1{,}0$)", AMBER, "--", "s"),
        ("ce", r"Cross-Entropy ($\ell_{\mathrm{CE}}$)", CRIMSON, ":", "^"),
    ]

    for key, lbl, col, ls, mk in styles:
        m5 = [res[pk]["methods"][key]["test_top5_mean"] for pk in p_keys]
        s5 = [res[pk]["methods"][key]["test_top5_std"] for pk in p_keys]
        m1 = [res[pk]["methods"][key]["test_top1_mean"] for pk in p_keys]
        s1 = [res[pk]["methods"][key]["test_top1_std"] for pk in p_keys]
        ax1.errorbar(ps, m5, yerr=s5, color=col, lw=2.4, ls=ls, marker=mk, ms=5.5, capsize=3.5, label=lbl)
        ax2.errorbar(ps, m1, yerr=s1, color=col, lw=2.4, ls=ls, marker=mk, ms=5.5, capsize=3.5, label=lbl)

    ax1.set_title("(a) Top-5 test sous bruit intra-superclasse (Table 4)", fontweight="bold", color=NAVY)
    ax1.set_xlabel("Probabilité de bruit intra-superclasse p", fontweight="bold")
    ax1.set_ylabel("Top-5 accuracy test (%)", fontweight="bold")

    # Superpose le diagnostic eps=1.0 (optimum Exp 1 sur ResNet-32) à p=0.4 s'il existe
    p3_diag = RES_DIR / "exp3_cifar_noise" / "exp3_diag_eps1_and_120ep.json"
    if p3_diag.exists():
        dd = json.loads(p3_diag.read_text(encoding="utf-8"))
        e1_t5 = [r["test_top5"] for r in dd["eps1_45ep_p04"]]
        e1_t1 = [r["test_top1"] for r in dd["eps1_45ep_p04"]]
        m5_e1, s5_e1 = float(np.mean(e1_t5)), float(np.std(e1_t5, ddof=1))
        m1_e1, s1_e1 = float(np.mean(e1_t1)), float(np.std(e1_t1, ddof=1))
        ax1.errorbar([0.4], [m5_e1], yerr=[s5_e1], fmt="D", color=NAVY, ms=7.2, capsize=3.5, zorder=6,
                     label=r"Noised bal. ($\epsilon=1{,}0$, opt. Exp 1)")
        ax1.annotate(
            f"+{m5_e1 - res['p04']['methods']['noised_bal']['test_top5_mean']:.1f} pts\n" + r"($\epsilon=1{,}0$)",
            xy=(0.396, m5_e1 - 0.55), xytext=(0.335, 78.8),
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4),
            fontsize=7.6, fontweight="bold", color=NAVY, ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EEF2F7", ec=NAVY, lw=0.8),
        )
        ax2.errorbar([0.4], [m1_e1], yerr=[s1_e1], fmt="D", color=NAVY, ms=7.2, capsize=3.5, zorder=6,
                     label=r"Noised bal. ($\epsilon=1{,}0$, opt. Exp 1)")
        ax2.annotate(
            f"+{m1_e1 - res['p04']['methods']['noised_bal']['test_top1_mean']:.1f} pts\n" + r"($\epsilon=1{,}0$)",
            xy=(0.396, m1_e1 - 0.9), xytext=(0.335, 39.0),
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4),
            fontsize=7.6, fontweight="bold", color=NAVY, ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EEF2F7", ec=NAVY, lw=0.8),
        )

    ax1.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white")
    clean_ax(ax1)

    ax2.set_title("(b) Top-1 test (cas mal spécifié, Table 7)", fontweight="bold", color=NAVY)
    ax2.set_xlabel("Probabilité de bruit intra-superclasse p", fontweight="bold")
    ax2.set_ylabel("Top-1 accuracy test (%)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white")
    clean_ax(ax2)

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "exp3_cifar_noise")


def plot_exp4():
    p4 = RES_DIR / "exp4_longtail_ablations" / "exp4_longtail_summary.json"
    if not p4.exists():
        print("[WARN] Exp 4 incomplète, figures ignorées.")
        return

    d4 = json.loads(p4.read_text(encoding="utf-8"))
    methods_order = [
        ("ce", "Cross-Entropy", SLATE),
        ("focal", "Focal (g=2)", "#64748B"),
        ("berrada", "Berrada (LSE)", CRIMSON),
        ("ldam", "LDAM", NAVY),
        ("ldam_drw", "LDAM-DRW*", "#2563EB"),
        ("logit_adj", "Logit Adj.*", VIOLET),
        ("noised_bal", "Noised bal.", "#94A3B8"),
        ("noised_cos_only", "Noised cos*", AMBER),
        ("noised_imbal_gauss", "Noised imbal\n(Gauss)", TEAL),
        ("noised_imbal_gumbel", "Noised imbal\n(Gumbel)*", "#059669"),
    ]
    present = [(k, lbl, c) for k, lbl, c in methods_order if k in d4["methods"]]

    # --- Figure 4A : Comparaison complète Macro / Few / Medium / Many Top-5 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.15), gridspec_kw={"width_ratios": [1.15, 1.0]})
    x = np.arange(len(present))
    macro5 = [d4["methods"][k]["macro_top5_mean"] for k, _, _ in present]
    macro5_s = [d4["methods"][k]["macro_top5_std"] for k, _, _ in present]
    few5 = [d4["methods"][k]["few_top5_mean"] for k, _, _ in present]
    few5_s = [d4["methods"][k]["few_top5_std"] for k, _, _ in present]
    cols = [c for _, _, c in present]
    labels = [lbl for _, lbl, _ in present]

    b1 = ax1.bar(x, macro5, yerr=macro5_s, capsize=2.5, color=cols, alpha=0.90, width=0.68)
    for bar, v, s in zip(b1, macro5, macro5_s):
        ax1.text(bar.get_x() + bar.get_width()/2, v + s + 1.1, f"{v:.1f}", ha="center", fontsize=7.0, fontweight="bold", color=NAVY)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.4)
    ax1.set_ylim(0, max(macro5) + 12)
    ax1.set_ylabel("Macro Top-5 test (%)", fontweight="bold")
    ax1.set_title("(a) Macro-average Top-5 globale (* = ablations originales)", fontweight="bold", color=NAVY)
    clean_ax(ax1)

    b2 = ax2.bar(x, few5, yerr=few5_s, capsize=2.5, color=cols, alpha=0.90, width=0.68)
    for bar, v, s in zip(b2, few5, few5_s):
        ax2.text(bar.get_x() + bar.get_width()/2, v + s + 1.2, f"{v:.1f}", ha="center", fontsize=7.0, fontweight="bold", color=NAVY)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.4)
    ax2.set_ylim(0, max(few5) + 12)
    ax2.set_ylabel("Few-shot (< 20 img.) Top-5 (%)", fontweight="bold")
    ax2.set_title("(b) Performance sur les classes rares (Few-shot Top-5)", fontweight="bold", color=NAVY)
    clean_ax(ax2)

    plt.tight_layout(w_pad=1.4)
    save_both(fig, "exp4_longtail_comparison")

    # --- Figure 4B : Diagnostic mécanique du crash de Berrada (normes ||w_k|| & fréquence Top-5) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8))
    diag_keys = ["ce", "berrada", "logit_adj", "ldam_drw", "ldam", "noised_imbal_gauss"]
    diag_names = {
        "ce": "CE",
        "berrada": "Berrada",
        "logit_adj": "Logit Adj.",
        "ldam_drw": "LDAM-DRW",
        "ldam": "LDAM",
        "noised_imbal_gauss": "Noised imbal",
    }
    diag_cols = {
        "ce": SLATE,
        "berrada": CRIMSON,
        "logit_adj": VIOLET,
        "ldam_drw": "#2563EB",
        "ldam": NAVY,
        "noised_imbal_gauss": TEAL,
    }

    # (a) Norme des poids ||w_k||_2 par classe (pour les méthodes sans cosinus)
    counts = np.asarray(d4["class_counts"])
    min_c, max_c = int(counts.min()), int(counts.max())
    few_start = int(np.where(counts < 20)[0][0]) if np.any(counts < 20) else 68
    for mkey in ["ce", "berrada", "logit_adj"]:
        p_seed = RES_DIR / "exp4_longtail_ablations" / f"{mkey}_seed0.json"
        if p_seed.exists():
            rd = json.loads(p_seed.read_text(encoding="utf-8"))
            wn = np.asarray(rd["weight_norm_diag"]["per_class"])
            ax1.plot(np.arange(100), wn, color=diag_cols[mkey], lw=2.0, alpha=0.88, label=diag_names[mkey])
    ax1.axvspan(few_start, 99, color="#FFE4E6", alpha=0.50)
    ymax_w = ax1.get_ylim()[1]
    ax1.set_ylim(0.85, ymax_w + 0.12)
    ax1.text((few_start + 99) / 2.0, ymax_w - 0.18, "Classes\nfew-shot\n(< 20 img.)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=CRIMSON)
    ax1.set_xlabel(f"Index de classe (0 = {max_c} img. → 99 = {min_c} img.)", fontweight="bold")
    ax1.set_ylabel(r"Norme des poids $\|\mathbf{w}_k\|_2$", fontweight="bold")
    ax1.set_title(r"(a) Effondrement des normes $\|\mathbf{w}_k\|_2$ sur les classes rares", fontweight="bold", color=NAVY)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    clean_ax(ax1)

    # (b) Fréquence d'apparition des classes few-shot dans le Top-5 prédit (idéal uniforme = nb_few %)
    few_ideal = 100.0 * d4["shot_counts"]["few"] / 100.0
    dk_present = [k for k in diag_keys if k in d4["methods"]]
    freqs = [d4["methods"][k]["pred_freq_few_top5_mean"] for k in dk_present]
    bars = ax2.bar([diag_names[k] for k in dk_present], freqs, color=[diag_cols[k] for k in dk_present], alpha=0.90, width=0.58)
    ax2.axhline(few_ideal, color=AMBERD, ls="--", lw=1.6, label=f"Fréquence idéale équilibrée ({few_ideal:.0f}%)")
    for b, v in zip(bars, freqs):
        y_txt = v + 1.0 if abs(v - few_ideal) > 3.5 else (v + 1.8 if v >= few_ideal else v - 3.6)
        txt_col = "white" if (abs(v - few_ideal) <= 3.5 and v < few_ideal) else NAVY
        ax2.text(b.get_x() + b.get_width()/2, y_txt, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=txt_col)
    ax2.set_ylim(0, max(max(freqs), few_ideal) + 9)
    ax2.set_ylabel("Part des classes few-shot dans les Top-5 (%)", fontweight="bold")
    ax2.set_title("(b) Biais de prédiction Top-5 envers les classes rares", fontweight="bold", color=NAVY)
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
    clean_ax(ax2)

    plt.tight_layout(w_pad=1.5)
    save_both(fig, "exp4_berrada_diagnostic")

    # --- Figure 4C : Courbes d'apprentissage val macro Top-5 sur 200 époques ---
    fig, ax = plt.subplots(figsize=(8.8, 3.85))
    curve_specs = [
        ("ce", "Cross-Entropy", SLATE, ":"),
        ("berrada", "Berrada (LSE)", CRIMSON, "--"),
        ("ldam", "LDAM", NAVY, "-."),
        ("ldam_drw", "LDAM-DRW (DRW@160)", "#2563EB", "-"),
        ("logit_adj", "Logit Adjustment", VIOLET, "--"),
        ("noised_cos_only", "Noised cosinus seul", AMBER, ":"),
        ("noised_imbal_gauss", "Noised imbal. (Gaussien)", TEAL, "-"),
        ("noised_imbal_gumbel", "Noised imbal. (Gumbel)", "#059669", "-."),
    ]
    for mkey, lbl, col, ls in curve_specs:
        p_seed = RES_DIR / "exp4_longtail_ablations" / f"{mkey}_seed0.json"
        if p_seed.exists():
            rd = json.loads(p_seed.read_text(encoding="utf-8"))
            eps = [h["epoch"] for h in rd["history"]]
            vals = [h["val_macro_top5"] for h in rd["history"]]
            ax.plot(eps, vals, color=col, lw=2.1, ls=ls, label=lbl)
    ax.axvline(160, color=SLATE, ls=":", lw=1.3)
    ax.text(162.0, 38.5, "Époque 160 :\nLR / 10 (+ DRW)", fontsize=7.6, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=SLATE, lw=0.7))
    ax.set_xlabel("Époque", fontweight="bold")
    ax.set_ylabel("Macro Top-5 validation (%)", fontweight="bold")
    ax.set_title("Dynamique d'entraînement sur CIFAR-100-LT (IF=100, ResNet-32, seed 0)", fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", ncol=2)
    clean_ax(ax)
    save_both(fig, "exp4_training_curves")


if __name__ == "__main__":
    plot_exp1()
    plot_exp2()
    plot_exp3()
    plot_exp4()
    print("Génération des graphiques terminée.")
