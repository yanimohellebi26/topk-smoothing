"""Génère LA slide 16:9 de soutenance (PDF Beamer vectoriel + PNG 1920x1080) résumant les 4 expériences GPU.

Calibrée au millimètre pour un canevas Beamer 16:9 exact (16,0 cm x 9,0 cm), zéro débordement,
4 graphiques vectoriels au ratio 3:1 créés sur mesure à partir des résultats JSON réels.

Produit :
  - ../slide_experimental_topk.pdf  (1 slide 16:9 vectorielle)
  - ../slide_experimental_topk.png  (1920x1080 prêt pour PowerPoint / Google Slides)
  - ../slide_experimental_topk.tex  (source LaTeX/Beamer modifiable)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SLIDE_FIG_DIR = RES_DIR / "figs_slide"
SLIDE_FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_DIR = ROOT.parent
OUT_TEX = OUT_DIR / "slide_experimental_topk.tex"
OUT_PDF = OUT_DIR / "slide_experimental_topk.pdf"
OUT_PNG = OUT_DIR / "slide_experimental_topk.png"

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#BE123C"
VIOLET = "#6D28D9"
BLUE = "#2563EB"
SLATE = "#475569"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.95,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.33, color=SLATE, linewidth=0.6)
    ax.set_axisbelow(True)


def make_slide_figs():
    d1a = load_json(RES_DIR / "exp1_eps_sparsity" / "exp1a_phase_summary.json")
    d1b = load_json(RES_DIR / "exp1_eps_sparsity" / "exp1b_sparsity_densenet40.json")
    d2a = load_json(RES_DIR / "exp2_B_and_time" / "exp2a_B_summary.json")
    d2b = load_json(RES_DIR / "exp2_B_and_time" / "exp2b_timing_vs_K_densenet40.json")
    d3 = load_json(RES_DIR / "exp3_cifar_noise" / "exp3_noise_summary.json")
    d3d = load_json(RES_DIR / "exp3_cifar_noise" / "exp3_diag_eps1_and_120ep.json")
    d4 = load_json(RES_DIR / "exp4_longtail_ablations" / "exp4_longtail_summary.json")

    # Ratio exact 6.5 x 2.18 (~3:1) pour remplir chaque carte 16:9 sans marge vide !

    # ------------------------------------------------------------------
    # FIG S1 : Exp 1 — Transition en epsilon + Parcimonie DenseNet 40-40
    # ------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(6.5, 2.18))
    runs = d1a["runs"]
    eps0 = [r for r in runs if r["eps"] == 0.0][0]
    pos = [r for r in runs if r["eps"] > 0.0]
    xs = [r["eps"] for r in pos]
    y_val = [r["best_val_top5"] for r in pos]

    ax1.axvspan(5e-5, 3.2e-2, color="#FFE4E6", alpha=0.58)
    ax1.axvspan(3.2e-2, 180, color="#ECFDF5", alpha=0.62)
    ax1.axhline(eps0["best_val_top5"], color=CRIMSON, ls="--", lw=1.6)
    l1, = ax1.plot(xs, y_val, color=NAVY, lw=2.8, marker="o", ms=5.8, label="Top-5 val (%) — ResNet-32")
    ax1.set_xscale("log")
    ax1.set_xlim(6e-5, 160)
    ax1.set_ylim(0, 108)
    ax1.set_xlabel(r"Bruit $\epsilon$ (échelle log)", fontweight="bold", fontsize=9.8)
    ax1.set_ylabel("Top-5 val (%)", fontweight="bold", color=NAVY, fontsize=9.8)
    clean_ax(ax1)

    ax2 = ax1.twinx()
    sp_k5 = d1b["by_K"]["5"]
    spx = [e["eps"] for e in sp_k5]
    spy = [e["avg_nonzero_coords"] for e in sp_k5]
    l2, = ax2.plot(spx, spy, color=AMBER, lw=2.3, ls="-.", marker="s", ms=4.8,
                   label="Coords ≠ 0 / 100 — DenseNet 40-40")
    ax2.set_ylim(0, 5.2)
    ax2.set_ylabel("Coords ≠ 0 / 100", fontweight="bold", color=AMBER, fontsize=9.4)
    ax2.tick_params(axis="y", colors=AMBER)
    ax2.spines["top"].set_visible(False)

    ax1.text(1.1e-3, 25, "Échec SGD\n(ε=0 : 6,4%)", ha="center", fontsize=8.8, fontweight="bold", color=CRIMSON)
    ax1.annotate(
        "+72 pts !\n(pic 87,9%)",
        xy=(1.05e-1, 82.8), xytext=(1.2, 42),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.6),
        ha="center", fontsize=8.8, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=TEAL, lw=1.0),
    )
    ax1.text(7.5, 22, "Parcimonie ≤ 3,8/100\n(vs CE/Berrada : 100/100)", ha="center",
             fontsize=8.2, fontweight="bold", color="#92400E",
             bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec=AMBER, lw=0.9))

    handles = [l1, l2]
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper left",
               fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)
    fig.savefig(SLIDE_FIG_DIR / "s1_eps_sparsity.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG S2 : Exp 2 — Coût vs K (DenseNet 40-40) + Encart B=1..50
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 2.18))
    Ks = d2b["K_values"]
    ax.plot(Ks, d2b["epoch_seconds"]["berrada"], color=CRIMSON, lw=2.8, ls="--", marker="s", ms=5.6,
            label="Berrada (LSE)")
    ax.plot(Ks, d2b["epoch_seconds"]["noised_B50"], color=VIOLET, lw=2.0, ls="-.", marker="d", ms=4.6,
            label="Noised (B=50)")
    ax.plot(Ks, d2b["epoch_seconds"]["noised_B3"], color=TEAL, lw=2.8, ls="-", marker="o", ms=5.6,
            label="Noised (B=3)")
    ax.plot(Ks, d2b["epoch_seconds"]["ce"], color=SLATE, lw=2.0, ls=":", label="Cross-Entropy")

    ax.set_xlabel("Valeur de K (DenseNet-BC 40-40, RTX 4070)", fontweight="bold", fontsize=9.8)
    ax.set_ylabel("Durée / époque (s)", fontweight="bold", fontsize=9.8)
    ax.set_xlim(3.5, 52.0)
    ax.set_ylim(26.5, 52.5)
    clean_ax(ax)

    l_berr50 = d2b["loss_only_ms_per_batch"]["berrada"][-1]
    l_b350 = d2b["loss_only_ms_per_batch"]["noised_B3"][-1]
    ax.text(
        35.5, 36.8,
        f"Perte seule à K=50 : Berrada {l_berr50:.1f} ms\nvs Noised {l_b350:.2f} ms (×{l_berr50/l_b350:.0f} plus lent !)",
        ha="center", fontsize=8.3, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF1F2", ec=CRIMSON, lw=1.0),
    )

    b1_v = d2a["runs"][0]["best_val_top5"]
    b5_v = d2a["runs"][3]["best_val_top5"]
    b50_v = d2a["runs"][-1]["best_val_top5"]
    ax.text(
        50.8, 30.8,
        f"Insensible à B :  B=1 → {b1_v:.1f}%  |  B=5 → {b5_v:.1f}%  |  B=50 → {b50_v:.1f}%",
        ha="right", fontsize=7.9, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.20", fc="#F0FDFA", ec=TEAL, lw=0.9),
    )
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", ncol=2, columnspacing=0.9)
    fig.savefig(SLIDE_FIG_DIR / "s2_timing_B.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG S3 : Exp 3 — Robustesse au bruit + Diagnostic eps=1 & 120 ep
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 2.18))
    res3 = d3["results"]
    p_keys = ["p00", "p02", "p04"]
    ps = [0.0, 0.2, 0.4]

    for key, lbl, col, ls, mk in [
        ("ce", "Cross-Entropy", CRIMSON, ":", "^"),
        ("berrada", "Berrada (τ=1,0)", AMBER, "--", "s"),
        ("noised_bal", "Noised (ε=0,2)", TEAL, "-", "o"),
    ]:
        m5 = [res3[pk]["methods"][key]["test_top5_mean"] for pk in p_keys]
        s5 = [res3[pk]["methods"][key]["test_top5_std"] for pk in p_keys]
        ax.errorbar(ps, m5, yerr=s5, color=col, lw=2.6, ls=ls, marker=mk, ms=5.8, capsize=3.2, label=lbl)

    e1_vals = [r["test_top5"] for r in d3d["eps1_45ep_p04"]]
    e1_m, e1_s = float(np.mean(e1_vals)), float(np.std(e1_vals, ddof=1))
    ax.errorbar([0.4], [e1_m], yerr=[e1_s], fmt="D", color=NAVY, ms=7.6, capsize=3.2, zorder=6,
                label="Noised (ε=1,0, opt.)")

    ax.annotate(
        f"+{e1_m - res3['p04']['methods']['noised_bal']['test_top5_mean']:.1f} pts (ε=1,0)",
        xy=(0.395, e1_m - 0.55), xytext=(0.31, 77.2),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.6),
        ha="center", fontsize=8.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF2F7", ec=NAVY, lw=0.9),
    )

    c120 = d3d["long120ep_p04"]["ce"]
    n120 = d3d["long120ep_p04"]["noised_eps1"]
    ax.text(
        0.006, 70.0,
        f"Check 120 ép. (p=0,4) :\nCE mémorise : {c120['best_val_top5']:.1f}% → {c120['final_val_top5']:.1f}% (-2,5 pts)\n"
        f"Noised (ε=1) : {n120['best_val_top5']:.1f}% → {n120['final_val_top5']:.1f}% (-0,1 pt)",
        ha="left", va="bottom", fontsize=7.9, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=TEAL, lw=0.95),
    )
    ax.set_xticks([0.0, 0.2, 0.4])
    ax.set_xlim(-0.02, 0.425)
    ax.set_ylim(69.0, 91.5)
    ax.set_xlabel("Bruit intra-superclasse p (CIFAR-100, 45 ép.)", fontweight="bold", fontsize=9.8)
    ax.set_ylabel("Top-5 test (%)", fontweight="bold", fontsize=9.8)
    ax.legend(loc="upper right", fontsize=7.7, frameon=True, facecolor="white", ncol=2, columnspacing=0.8)
    clean_ax(ax)
    fig.savefig(SLIDE_FIG_DIR / "s3_noise.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG S4 : Exp 4 — CIFAR-100-LT (IF=100) + 4 Ablations (Macro & Few)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 2.18))
    m4 = d4["methods"]
    sel = [
        ("berrada", "Berrada", CRIMSON),
        ("ldam", "LDAM", NAVY),
        ("noised_cos_only", "Noised cos*", AMBER),
        ("noised_imbal_gauss", "Noised Gauss", TEAL),
        ("noised_imbal_gumbel", "Noised Gumb.*", "#059669"),
        ("ce", "CE", SLATE),
        ("ldam_drw", "LDAM-DRW*", BLUE),
        ("logit_adj", "Logit Adj.*", VIOLET),
    ]
    x = np.arange(len(sel))
    w = 0.39
    macro_v = [m4[k]["macro_top5_mean"] for k, _, _ in sel]
    few_v = [m4[k]["few_top5_mean"] for k, _, _ in sel]
    cols = [c for _, _, c in sel]

    b1 = ax.bar(x - w/2, macro_v, width=w, color=cols, alpha=0.92, label="Macro Top-5 (%)")
    b2 = ax.bar(x + w/2, few_v, width=w, color=cols, alpha=0.45, edgecolor=cols, linewidth=1.05,
                hatch="///", label="Few-shot Top-5 (<20)")

    for bar, v in zip(b1, macro_v):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.3, f"{v:.1f}", ha="center", fontsize=7.5, fontweight="bold", color=NAVY)
    for bar, v in zip(b2, few_v):
        ax.text(bar.get_x() + bar.get_width()/2, v + 1.3, f"{v:.1f}", ha="center", fontsize=7.0, fontweight="bold", color=SLATE)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in sel], rotation=15, ha="right", fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Top-5 test (%)", fontweight="bold", fontsize=9.8)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", ncol=1)
    clean_ax(ax)

    ax.annotate(
        "Omis du papier : +22,1 pts few-shot !",
        xy=(7.26, 70.0), xytext=(4.80, 90.0),
        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=1.6, connectionstyle="arc3,rad=-0.25"),
        ha="center", fontsize=8.0, fontweight="bold", color=VIOLET,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec=VIOLET, lw=0.95),
    )
    fig.savefig(SLIDE_FIG_DIR / "s4_longtail.pdf")
    plt.close(fig)
    print("[SLIDE FIGS] 4 figures 3:1 générées dans", SLIDE_FIG_DIR)


def build_slide_tex() -> str:
    return r"""\documentclass[11pt]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[french]{babel}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage[paperwidth=33.867cm, paperheight=19.05cm, margin=0.45cm]{geometry}
\usepackage[most]{tcolorbox}

\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\renewcommand{\familydefault}{\sfdefault}

\definecolor{navy}{HTML}{1B365D}
\definecolor{navylight}{HTML}{EEF2F7}
\definecolor{tealc}{HTML}{0F766E}
\definecolor{amberc}{HTML}{B45309}
\definecolor{crimsonc}{HTML}{BE123C}
\definecolor{violetc}{HTML}{6D28D9}
\definecolor{slatec}{HTML}{334155}
\definecolor{bgslide}{HTML}{F8FAFC}

\pagecolor{bgslide}

\newtcolorbox{expcard}[2]{
  enhanced,
  nobeforeafter,
  colback=white,
  colframe=#1,
  boxrule=1.0pt,
  toprule=2.6pt,
  arc=5pt,
  left=7pt, right=7pt, top=5pt, bottom=4.5pt,
  title={\fontsize{11.2}{12.5}\selectfont\bfseries #2},
  coltitle=white,
  colbacktitle=#1,
  toptitle=3.8pt, bottomtitle=3.8pt, lefttitle=8pt,
  boxsep=1.2pt,
  height=6.92cm,
}

\begin{document}

% ==================== BANDEAU TITRE (1.60 cm) ====================
\begin{tcolorbox}[
  enhanced, nobeforeafter, colback=navy, colframe=navy, arc=6pt,
  left=13pt, right=13pt, top=6pt, bottom=6pt, boxsep=1pt, width=\linewidth
]
  \begin{minipage}[c]{0.68\linewidth}
    {\fontsize{16.5}{18.5}\selectfont\bfseries\color{white} Reproduction expérimentale \& ablations critiques --- Garcin et al.\ (ICML 2022)}\\[3pt]
    {\fontsize{10.0}{11.5}\selectfont\color{navylight}\itshape Stochastic smoothing of the top-$K$ calibrated hinge loss \;|\; 4 expériences GPU + 4 ablations M2 + erratum Berrada Table~1 corrigé}
  \end{minipage}\hfill
  \begin{minipage}[c]{0.31\linewidth}
    \raggedleft
    {\fontsize{9.6}{12.2}\selectfont\color{white}
      \textbf{GPU :} NVIDIA RTX 4070 (PyTorch CUDA, \texttt{bf16})\\
      \textbf{Modèles :} DenseNet-BC 40-40 \& ResNet-32\\
      \textbf{Données :} CIFAR-100 \& CIFAR-100-LT ($\mathrm{IF}=100$)
    }
  \end{minipage}
\end{tcolorbox}

\vspace{0.20cm}

% ==================== RANGÉE 1 : EXP 1 & EXP 2 ====================
\noindent
\begin{minipage}[t]{0.493\linewidth}
  \begin{expcard}{navy}{1. Transition de phase en $\epsilon$ (Table 2) \& Parcimonie (Fig.\ 2)}
    \centering
    \includegraphics[width=0.985\linewidth, height=4.68cm, keepaspectratio]{experiments/results/figs_slide/s1_eps_sparsity.pdf}\\[3pt]
    {\fontsize{9.5}{11.4}\selectfont\color{slatec}\raggedright
      \textbf{\color{tealc}$\checkmark$ Validé :} échec sans bruit ($6{,}4\%$), saut brutal \textbf{+72\,pts} dès $\epsilon \ge 10^{-1}$ (pic $87{,}9\%$) tout en gardant un gradient ultra-parcimonieux (\textbf{$\le 3{,}8/100$} coords actives sur DenseNet 40-40).\par}
  \end{expcard}
\end{minipage}\hfill
\begin{minipage}[t]{0.493\linewidth}
  \begin{expcard}{tealc}{2. Coût plat en $K$ (Fig.\ 3, DenseNet 40-40) \& Insensibilité à $B$ (Table 3)}
    \centering
    \includegraphics[width=0.985\linewidth, height=4.68cm, keepaspectratio]{experiments/results/figs_slide/s2_timing_B.pdf}\\[3pt]
    {\fontsize{9.5}{11.4}\selectfont\color{slatec}\raggedright
      \textbf{\color{tealc}$\checkmark$ Validé :} \textbf{28,4\,s/ép.} constant de $K=5$ à $50$ contre \textbf{49,5\,s} pour Berrada (perte seule \textbf{$\times 112$}) ; même $B=1$ ($\le 2$ coords actives) converge à \textbf{85,6\%} !\par}
  \end{expcard}
\end{minipage}

\vspace{0.20cm}

% ==================== RANGÉE 2 : EXP 3 & EXP 4 ====================
\noindent
\begin{minipage}[t]{0.493\linewidth}
  \begin{expcard}{amberc}{3. Robustesse au bruit intra-superclasse CIFAR-100 (Tables 4 \& 7)}
    \centering
    \includegraphics[width=0.985\linewidth, height=4.68cm, keepaspectratio]{experiments/results/figs_slide/s3_noise.pdf}\\[3pt]
    {\fontsize{9.5}{11.4}\selectfont\color{slatec}\raggedright
      \textbf{\color{amberc}$\triangle$ Nuancé :} $\epsilon$ doit s'adapter au backbone ($0{,}2 \to 1{,}0$ : \textbf{+10,6\,pts}) ; sur 120 ép., $\ell_{\mathrm{CE}}$ sur-apprend ($-2{,}5$\,pts) tandis que Noised reste stable ($-0{,}1$\,pt, \textbf{+2,9\,pts} devant CE).\par}
  \end{expcard}
\end{minipage}\hfill
\begin{minipage}[t]{0.493\linewidth}
  \begin{expcard}{violetc}{4. Long-tail CIFAR-100-LT ($\mathrm{IF}=100$, 200 ép.) + 4 Ablations M2 (*)}
    \centering
    \includegraphics[width=0.985\linewidth, height=4.68cm, keepaspectratio]{experiments/results/figs_slide/s4_longtail.pdf}\\[3pt]
    {\fontsize{9.5}{11.4}\selectfont\color{slatec}\raggedright
      \textbf{\color{crimsonc}$\times$ Critique :} Noised bat LDAM ($+2{,}5$\,pts), Gumbel $\approx$ Gauss, Berrada chute ($\|\mathbf{w}\|$ $1{,}26$ vs $2{,}01$), mais \textbf{LDAM-DRW ($68{,}2\%$) \& Logit Adj.\ ($71{,}0\%$)} dominent nettement.\par}
  \end{expcard}
\end{minipage}

\vspace{0.18cm}

% ==================== BANDEAU VERDICT FINAL (1.15 cm) ====================
\begin{tcolorbox}[
  enhanced, nobeforeafter, colback=navylight, colframe=navy, boxrule=1.0pt, arc=4.5pt,
  left=12pt, right=12pt, top=5.5pt, bottom=5.5pt, boxsep=1pt, width=\linewidth
]
  {\fontsize{10.0}{12.5}\selectfont
    \textbf{\color{tealc}$\checkmark$ Confirmé :} transition $\epsilon$, parcimonie $<4\%$, coût plat en $K$ ($\times 112$), anti-mémorisation du bruit (120 ép.), bruit Gumbel $\approx$ Gaussien.
    \quad|\quad
    \textbf{\color{amberc}$\triangle$ Limite 1 :} $\epsilon$ dépend de l'architecture.
    \quad|\quad
    \textbf{\color{crimsonc}$\times$ Limite 2 (Long-Tail) :} omettre \textbf{LDAM-DRW} ($68{,}2\%$) et \textbf{Logit Adj.} ($71{,}0\%$, \textbf{$63{,}4\%$} \emph{few-shot}) surestime le gain en régime déséquilibré \emph{from scratch}.
  }
\end{tcolorbox}

\end{document}
"""


def main():
    make_slide_figs()
    OUT_TEX.write_text(build_slide_tex(), encoding="utf-8")
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", OUT_TEX.name],
            cwd=str(OUT_DIR),
            check=True,
            stdout=subprocess.DEVNULL,
        )
    for ext in (".aux", ".log", ".out", ".nav", ".snm", ".toc"):
        p = OUT_TEX.with_suffix(ext)
        if p.exists():
            p.unlink()

    # Export PNG 1920x1080 exact (13.333 in x 144 dpi = 1920 px)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "144", "-singlefile", str(OUT_PDF), str(OUT_PNG.with_suffix(""))],
        check=True,
    )
    print(f"[SLIDE OK] PDF : {OUT_PDF}")
    print(f"[SLIDE OK] PNG : {OUT_PNG}")


if __name__ == "__main__":
    main()
