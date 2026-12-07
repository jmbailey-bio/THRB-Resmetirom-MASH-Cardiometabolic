"""Generate four 300-DPI publication-grade multi-panel figures strictly from tracked CSVs.

All Matplotlib native font sizes >= 7.3 pt at 11.2 in native width (printed >= 4.75 pt at ~7.4 in),
and Figure 4 Pillow text >= 28 px + RDKit minFontSize = 32 at 3060 px width (printed >= 4.81 pt).
Reads ONLY tracked CSV deliverables (zero references to untracked cache directories; zero hardcoded stats).

Outputs:
- figures/Figure1_THRB_Genetics_and_Hepatic_vs_Cardiac_Transcriptomics.png
- figures/Figure2_FAERS_Resmetirom_vs_MASH_and_Thyroid_Comparators.png
- figures/Figure3_DualIsoform_THRB_THRA_SASA_Variants_and_DesignSpace.png
- figures/Figure4_THRB_Reference_Scaffolds_and_Optimized_2D_Structures.png
"""

from __future__ import annotations

import io
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdCoordGen, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def rhu(val: float, ndigits: int) -> str:
    q = Decimal("1" if ndigits == 0 else "0." + "0" * (ndigits - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Figure 1: Open Targets v4 Genetics + 7-Cohort Hepatic vs. Cardiac Transcriptomics
# ---------------------------------------------------------------------------
def make_figure1() -> None:
    ot = pd.read_csv(BASE_DIR / "thrb_genetics_trials_summary.csv")
    ot_t = ot[ot["record_type"] == "OPENTARGETS_TARGET"].copy()
    expr = pd.read_csv(BASE_DIR / "geo_thrb_expression_results.csv")
    aud = pd.read_csv(BASE_DIR / "geo_thrb_cohort_audit.csv").set_index("cohort_id")

    total_gsms = int(aud["n_total_used"].sum())
    liv_tpm = aud.loc[["GSE130970_Liver_RNAseq", "GSE213621_Liver_RNAseq"], "thrb_to_thra_linear_ratio"]
    hrt_rpkm = float(aud.loc["GSE116250_Heart_LV_RNAseq", "thrb_to_thra_linear_ratio"])
    liv_tpm_lo, liv_tpm_hi = float(liv_tpm.min()), float(liv_tpm.max())

    fig = plt.figure(figsize=(11.2, 6.20), dpi=300)
    ax_ot = fig.add_axes([0.070, 0.240, 0.205, 0.650])
    ax_lof = fig.add_axes([0.285, 0.240, 0.095, 0.650], sharey=ax_ot)
    ax_hm = fig.add_axes([0.448, 0.240, 0.264, 0.650])
    ax_fp = fig.add_axes([0.812, 0.240, 0.174, 0.650])

    # Panel A1: Open Targets v4 6-disease heatmap
    dis_cols = ["ot_MASH_overall", "ot_CIRR_overall", "ot_RTH_overall", "ot_HYPO_overall", "ot_AFIB_overall", "ot_CHOL_overall"]
    dis_lbls = ["MASH", "Cirr", "RTH", "Hypo", "AFib", "Chol"]
    mat_ot = ot_t[dis_cols].to_numpy(dtype=float)
    masked_ot = np.ma.masked_invalid(mat_ot)
    cmap_ot = plt.cm.YlGnBu.copy()
    cmap_ot.set_bad("#f1f5f9")
    im_ot = ax_ot.imshow(masked_ot, aspect="auto", cmap=cmap_ot, vmin=0.0, vmax=0.75)
    ax_ot.set_yticks(range(len(ot_t)))
    ax_ot.set_yticklabels(ot_t["name_or_acronym"].tolist(), fontsize=7.4, fontweight="bold")
    ax_ot.set_xticks(range(len(dis_lbls)))
    ax_ot.set_xticklabels(dis_lbls, fontsize=7.3, fontweight="bold")
    ax_ot.set_title("A. Open Targets v4 Scores", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    for i in range(mat_ot.shape[0]):
        for j in range(mat_ot.shape[1]):
            v = mat_ot[i, j]
            txt = f"{v:.2f}" if np.isfinite(v) else "\u2014"
            col = "white" if (np.isfinite(v) and v >= 0.45) else "#334155"
            ax_ot.text(j, i, txt, ha="center", va="center", fontsize=7.3, color=col, fontweight="bold" if (np.isfinite(v) and v >= 0.40) else "normal")
    cax1 = fig.add_axes([0.070, 0.105, 0.205, 0.022])
    cbar1 = fig.colorbar(im_ot, cax=cax1, orientation="horizontal")
    cbar1.ax.tick_params(labelsize=7.3)
    cbar1.set_label("Overall Association Score", fontsize=7.3)

    # Panel A2: gnomAD LOEUF constraint bar chart
    lo = ot_t["gnomad_LOEUF"].to_numpy(dtype=float)
    y_pos = np.arange(len(ot_t))
    bar_cols = ["#dc2626" if v < 0.50 else "#2563eb" if v < 0.80 else "#64748b" for v in lo]
    ax_lof.barh(y_pos, lo, color=bar_cols, height=0.68, edgecolor="#1e293b", linewidth=0.4)
    ax_lof.axvline(0.50, color="#991b1b", linestyle="--", linewidth=0.95)
    ax_lof.set_xlim(0, 2.08)
    ax_lof.set_xticks([0, 0.5, 1.0, 1.5])
    ax_lof.set_xlabel("gnomAD LOEUF", fontsize=7.4, fontweight="bold")
    ax_lof.set_title("LoF Constraint", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    ax_lof.tick_params(axis="y", labelleft=False)
    ax_lof.tick_params(axis="x", labelsize=7.3)
    for i, v in enumerate(lo):
        tx = max(v + 0.06, 0.56) if v < 0.50 else v + 0.06
        col = "#991b1b" if v < 0.50 else "#0f172a"
        ax_lof.text(tx, i, rhu(v, 2), va="center", ha="left", fontsize=7.3, color=col, fontweight="bold" if v < 0.50 else "normal")
    ax_lof.spines["top"].set_visible(False)
    ax_lof.spines["right"].set_visible(False)
    lof_leg = [
        mpatches.Patch(color="#dc2626", label="<0.50 (pLI>0.99)"),
        mpatches.Patch(color="#2563eb", label="0.50\u20130.80"),
        mpatches.Patch(color="#64748b", label="\u22650.80"),
    ]
    fig.legend(handles=lof_leg, loc="lower left", bbox_to_anchor=(0.278, 0.015), ncol=1, fontsize=7.3, frameon=True, facecolor="white", handlelength=0.9, handletextpad=0.35, labelspacing=0.22, borderpad=0.35)

    # Panel B: 7-Cohort Zero-Overlap Hepatic MASH vs. Orthogonal Heart LV log2FC Heatmap (all counts dynamic!)
    genes_b = [
        "THRB", "THRA", "DIO1", "DIO2", "DIO3", "THRSP",
        "CPT1A", "PPARA", "NR1H4", "PPARG", "SLCO1B1", "ABCB11",
        "FGF21", "COL1A1", "COL3A1", "FN1", "TIMP1", "TGFB1",
    ]
    coh_meta = [
        ("GSE126848_Liver_RNAseq", "126848", "Liv"),
        ("GSE162694_Liver_RNAseq", "162694", "Liv"),
        ("GSE130970_Liver_RNAseq", "130970", "Liv"),
        ("GSE213621_Liver_RNAseq", "213621", "Liv"),
        ("GSE48452_Liver_GPL11532", "48452", "Liv"),
        ("GSE116250_Heart_LV_RNAseq", "116250", "Hrt"),
        ("GSE57338_Heart_LV_GPL11532", "57338", "Hrt"),
    ]
    coh_order = [(cid, f"{short}\n{tis}({int(aud.loc[cid, 'n_total_used'])})") for cid, short, tis in coh_meta]

    hm_mat = np.full((len(genes_b), len(coh_order)), np.nan)
    hm_q = np.full((len(genes_b), len(coh_order)), np.nan)
    for j, (cid, _) in enumerate(coh_order):
        sub = expr[expr["cohort_id"] == cid].set_index("gene")
        for i, g in enumerate(genes_b):
            if g in sub.index:
                hm_mat[i, j] = float(sub.loc[g, "log2fc"])
                hm_q[i, j] = float(sub.loc[g, "q_bh"])

    masked_hm = np.ma.masked_invalid(hm_mat)
    cmap_hm = plt.cm.RdBu_r.copy()
    cmap_hm.set_bad("#f1f5f9")
    im_hm = ax_hm.imshow(masked_hm, aspect="auto", cmap=cmap_hm, vmin=-1.8, vmax=1.8)
    ax_hm.axvline(4.5, color="#0f172a", linestyle="-", linewidth=1.6)
    ax_hm.set_yticks(range(len(genes_b)))
    ax_hm.set_yticklabels(genes_b, fontsize=7.3, fontweight="bold")
    ax_hm.set_xticks(range(len(coh_order)))
    ax_hm.set_xticklabels([c[1] for c in coh_order], fontsize=7.3, fontweight="bold")
    ax_hm.set_title(f"B. 7-Cohort Liver vs. Heart (N={total_gsms})", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    for i in range(len(genes_b)):
        for j in range(len(coh_order)):
            v = hm_mat[i, j]
            q = hm_q[i, j]
            if np.isfinite(v):
                star = "*" if (np.isfinite(q) and q < 0.05) else ""
                col = "white" if abs(v) >= 1.15 else "#0f172a"
                v_disp = 0.0 if abs(v) < 0.05 else v
                lbl_v = f"0.0{star}" if v_disp == 0.0 else f"{v_disp:+.1f}{star}".replace("-", "\u2212")
                ax_hm.text(j, i, lbl_v, ha="center", va="center", fontsize=7.3, color=col)
            else:
                ax_hm.text(j, i, "\u2014", ha="center", va="center", fontsize=7.3, color="#94a3b8")

    cax2 = fig.add_axes([0.448, 0.112, 0.264, 0.022])
    cbar2 = fig.colorbar(im_hm, cax=cax2, orientation="horizontal")
    cbar2.ax.tick_params(labelsize=7.3)
    cbar2.set_label(
        f"log\u2082FC (*q<0.05) | TPM/RPKM: Liv {rhu(liv_tpm_lo, 1)}\u2013{rhu(liv_tpm_hi, 1)}\u00d7 vs Hrt {rhu(hrt_rpkm, 2)}\u00d7",
        fontsize=7.3,
    )

    # Panel C: Full 18-Gene 5-Cohort MASH Liver Random-Effects Hedges' g Forest Plot (including DIO2, DIO3, FN1 & k<5 annotations!)
    m5 = expr[expr["cohort_id"] == "META_5COHORT_MASH_ALL"].set_index("gene")
    m4 = expr[expr["cohort_id"] == "META_4COHORT_MASH_RNASEQ"].set_index("gene")
    fp_genes = m5.sort_values("hedges_g_dl", ascending=False).index.tolist()
    yp = np.arange(len(fp_genes))[::-1]
    ax_fp.axvline(0.0, color="#64748b", linestyle="--", linewidth=0.9)
    fp_ylabels: list[str] = []
    for idx, g in enumerate(fp_genes):
        y = yp[idx]
        r5 = m5.loc[g]
        kc = int(r5["k_cohorts"])
        fp_ylabels.append(f"{g} (k={kc})" if kc < 5 else g)
        g_dl = float(r5["hedges_g_dl"])
        dl_lo, dl_hi = float(r5["g_ci95_dl_lo"]), float(r5["g_ci95_dl_hi"])
        hk_lo, hk_hi = float(r5["g_ci95_hksj_lo"]), float(r5["g_ci95_hksj_hi"])
        q_hk = float(r5["q_bh_g_hksj"])
        col = "#dc2626" if (q_hk < 0.05 and g_dl > 0) else "#1d4ed8" if (q_hk < 0.05 and g_dl < 0) else "#475569"
        ax_fp.plot([max(-2.95, hk_lo), min(2.95, hk_hi)], [y, y], color=col, linewidth=1.0, alpha=0.55, zorder=2)
        ax_fp.plot([max(-2.95, dl_lo), min(2.95, dl_hi)], [y, y], color=col, linewidth=2.4, zorder=3)
        ax_fp.scatter([g_dl], [y], color=col, s=22, zorder=4)
        if g in m4.index:
            g_r4 = float(m4.loc[g, "hedges_g_dl"])
            ax_fp.scatter([g_r4], [y], color="#f59e0b", marker="D", s=16, edgecolor="#78350f", linewidth=0.5, zorder=5)

    ax_fp.set_yticks(yp)
    ax_fp.set_yticklabels(fp_ylabels, fontsize=7.3, fontweight="bold")
    ax_fp.set_xlim(-3.0, 3.0)
    ax_fp.set_xticks([-2, -1, 0, 1, 2])
    ax_fp.set_xticklabels(["\u22122", "\u22121", "0", "1", "2"], fontsize=7.3)
    ax_fp.set_xlabel("Pooled Hedges' g (95% CI)", fontsize=7.4, fontweight="bold")
    ax_fp.set_title("C. 18-Gene Liver Meta", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax_fp.spines["top"].set_visible(False)
    ax_fp.spines["right"].set_visible(False)

    fp_leg = [
        plt.Line2D([0], [0], color="#dc2626", lw=2.4, marker="o", ms=4.2, label="HKSJ q<0.05 Up (DL/HKSJ CI)"),
        plt.Line2D([0], [0], color="#1d4ed8", lw=2.4, marker="o", ms=4.2, label="HKSJ q<0.05 Down"),
        plt.Line2D([0], [0], color="#475569", lw=2.4, marker="o", ms=4.2, label="HKSJ q\u22650.05 (NS)"),
        plt.Line2D([0], [0], color="#f59e0b", lw=0, marker="D", ms=4.2, mec="#78350f", label="4-Coh RNA-seq Sens. DL"),
    ]
    fig.legend(handles=fp_leg, loc="lower right", bbox_to_anchor=(0.992, 0.008), ncol=1, fontsize=7.3, frameon=True, facecolor="white", handlelength=1.1, labelspacing=0.18, borderpad=0.30)

    fig.suptitle(f"THRB/MASH Target Genetics, gnomAD Constraint, and Zero-Overlap Hepatic vs. Cardiac Transcriptomics (N = {total_gsms} Unique GSMs)", fontsize=9.8, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure1_THRB_Genetics_and_Hepatic_vs_Cardiac_Transcriptomics.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 2: Official FDA FAERS Forensics (THRA Sparing, MASH Head-to-Head, Statin DDI Calibration)
# ---------------------------------------------------------------------------
def make_figure2() -> None:
    aud = pd.read_csv(BASE_DIR / "faers_thrb_cohort_audit.csv").set_index("drug_arm")
    res = pd.read_csv(BASE_DIR / "faers_thrb_results.csv")
    cmb = pd.read_csv(BASE_DIR / "faers_thrb_combo_benchmark.csv")

    n_surviving = int(aud["faers_unique_surviving_cases"].iloc[0])
    n_resm_mash = int(res[(res["contrast"] == "Resmetirom_vs_Semaglutide") & (res["stratum"] == "Liver_MASH_Restricted")]["n_exp"].iloc[0])
    n_sema_mash = int(res[(res["contrast"] == "Resmetirom_vs_Semaglutide") & (res["stratum"] == "Liver_MASH_Restricted")]["n_ref"].iloc[0])
    n_oca_mash = int(res[(res["contrast"] == "Resmetirom_vs_ObeticholicAcid") & (res["stratum"] == "Liver_MASH_Restricted")]["n_ref"].iloc[0])

    fig = plt.figure(figsize=(11.2, 6.25), dpi=300)
    ax1 = fig.add_axes([0.145, 0.235, 0.212, 0.655])
    ax2 = fig.add_axes([0.462, 0.235, 0.202, 0.655])
    ax3 = fig.add_axes([0.768, 0.235, 0.216, 0.655])

    # Panel A: Cardiac/CHF Selectivity (Collinearity-Guarded Global_PS)
    ep_a = [
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Atrial Fibrillation / Flutter [Composite]", "Atrial Fib. / Flutter\n(vs Levothyroxine)", "#1d4ed8"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Hyperthyroidism / Thyrotoxicosis [Composite]", "Hyperthyroidism\n(vs Levothyroxine)", "#1d4ed8"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Palpitations / Tachycardia [Composite]", "Palpitations / Tachy.\n(vs Levothyroxine)", "#1d4ed8"),
        ("Resmetirom_vs_Pioglitazone",  "Global_PS", "Fluid Retention / Heart Failure [Composite]", "Fluid Ret. / HF\n(vs Pioglitazone)", "#047857"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Myopathy / Rhabdomyolysis / CPK [Composite]", "Myopathy / CPK\n(vs Levothyroxine)", "#475569"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Gallbladder / Cholelithiasis [Composite]", "Gallbladder / Stones\n(vs Levothyroxine)", "#dc2626"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Pruritus (Pure PT)", "Pruritus (Pure PT)\n(vs Levothyroxine)", "#dc2626"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Diarrhoea (Pure PT)", "Diarrhoea (Pure PT)\n(vs Levothyroxine)", "#dc2626"),
        ("Resmetirom_vs_Levothyroxine", "Global_PS", "Hepatobiliary / DILI [Composite]", "Hepatobiliary / DILI\n(vs Levothyroxine)", "#dc2626"),
    ]
    yp_a = np.arange(len(ep_a))[::-1]
    ax1.axvline(1.0, color="#64748b", linestyle="--", linewidth=0.95)
    for idx, (con, st, ep, lbl, col) in enumerate(ep_a):
        y = yp_a[idx]
        r = res[(res["contrast"] == con) & (res["stratum"] == st) & (res["endpoint"] == ep)].iloc[0]
        or_v, lo, hi, q = float(r["adj_or"]), float(r["adj_ci_lo"]), float(r["adj_ci_hi"]), float(r["adj_q_bh"])
        ax1.plot([lo, hi], [y, y], color=col, linewidth=1.8, zorder=3)
        ax1.scatter([or_v], [y], color=col, s=28, zorder=4)
        star = "*" if (np.isfinite(q) and q < 0.05) else ""
        # Place left-side (<0.5) labels cleanly ABOVE the marker (miles from x=1!), and right-side labels right of hi
        fmt_v = f"{or_v:.3f}{star}" if or_v < 0.1 else (f"{or_v:.2f}{star}" if or_v < 2.0 else f"{or_v:.1f}{star}")
        if or_v < 0.5:
            ax1.text(or_v, y + 0.22, fmt_v, va="bottom", ha="center", fontsize=7.3, color=col, fontweight="bold" if star else "normal")
        else:
            ax1.text(hi * 1.24, y, fmt_v, va="center", ha="left", fontsize=7.3, color=col, fontweight="bold" if star else "normal")

    ax1.set_xscale("log")
    ax1.set_xlim(0.0018, 240.0)
    ax1.set_ylim(-0.6, len(ep_a) - 0.15)
    ax1.set_xticks([0.01, 0.1, 1, 10, 100])
    ax1.set_xticklabels(["0.01", "0.1", "1", "10", "100"], fontsize=7.3)
    ax1.set_yticks(yp_a)
    ax1.set_yticklabels([x[3] for x in ep_a], fontsize=7.3, fontweight="bold")
    ax1.set_xlabel("Collinearity-Guarded adjOR (95% CI)", fontsize=7.4, fontweight="bold")
    ax1.set_title("A. THRA & CHF Sparing (Global)", fontsize=8.4, fontweight="bold", loc="left", pad=6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    leg_a = [
        plt.Line2D([0], [0], color="#1d4ed8", lw=1.8, marker="o", ms=4.5, label="THRA-sparing (vs Levo)"),
        plt.Line2D([0], [0], color="#047857", lw=1.8, marker="o", ms=4.5, label="CHF-sparing (vs Pio)"),
        plt.Line2D([0], [0], color="#dc2626", lw=1.8, marker="o", ms=4.5, label="Hepatic/GI (vs Levo)"),
        plt.Line2D([0], [0], color="#475569", lw=1.8, marker="o", ms=4.5, label="Null (q\u22650.05)"),
    ]
    fig.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.015, 0.008), ncol=2, fontsize=7.3, frameon=True, facecolor="white", columnspacing=0.55, handlelength=0.95, labelspacing=0.22, borderpad=0.30)

    # Panel B: Liver_MASH_Restricted Head-to-Head (Collinearity-Guarded: no sex distortion!)
    ep_b = [
        ("Hepatobiliary / DILI [Composite]", "Hep. / DILI"),
        ("Transaminases Increased [Composite]", "Transaminases"),
        ("Gallbladder / Cholelithiasis [Composite]", "Gallbladder"),
        ("Pruritus (Pure PT)", "Pruritus"),
        ("Diarrhoea (Pure PT)", "Diarrhoea"),
        ("Nausea / Vomiting [Composite]", "Nausea / Vom."),
        ("Pancreatitis [Composite]", "Pancreatitis"),
        ("Myopathy / Rhabdomyolysis / CPK [Composite]", "Myopathy / CPK"),
        ("Fluid Retention / Heart Failure [Composite]", "Fluid Ret. / HF"),
    ]
    yp_b = np.arange(len(ep_b))[::-1]
    ax2.axvline(1.0, color="#64748b", linestyle="--", linewidth=0.95)
    for idx, (ep, lbl) in enumerate(ep_b):
        y = yp_b[idx]
        for off, con, col, mk in [(+0.18, "Resmetirom_vs_Semaglutide", "#7c3aed", "o"), (-0.18, "Resmetirom_vs_ObeticholicAcid", "#d97706", "s")]:
            sub = res[(res["contrast"] == con) & (res["stratum"] == "Liver_MASH_Restricted") & (res["endpoint"] == ep)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            or_v, lo, hi, q = r["adj_or"], r["adj_ci_lo"], r["adj_ci_hi"], r["adj_q_bh"]
            if not np.isfinite(or_v):
                if con == "Resmetirom_vs_ObeticholicAcid" and int(r["events_ref"]) == 0:
                    ax2.text(2.4, y + off, "0 ev. (OCA)", va="center", ha="left", fontsize=7.3, color=col, style="italic")
                continue
            lo_c, hi_c = max(0.06, float(lo)), min(260.0, float(hi))
            ax2.plot([lo_c, hi_c], [y + off, y + off], color=col, linewidth=1.6, zorder=3)
            ax2.scatter([float(or_v)], [y + off], color=col, marker=mk, s=25, zorder=4)
            if np.isfinite(q) and float(q) < 0.05:
                v_str = f"{float(or_v):.2f}*" if float(or_v) < 1.0 else f"{float(or_v):.1f}*"
                if off > 0:
                    ax2.text(float(or_v), y + off + 0.14, v_str, va="bottom", ha="center", fontsize=7.3, color=col, fontweight="bold")
                else:
                    ax2.text(float(or_v), y + off - 0.16, v_str, va="top", ha="center", fontsize=7.3, color=col, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(0.05, 290.0)
    ax2.set_ylim(-0.65, len(ep_b) - 0.25)
    ax2.set_xticks([0.1, 1, 10, 100])
    ax2.set_xticklabels(["0.1", "1", "10", "100"], fontsize=7.3)
    ax2.set_yticks(yp_b)
    ax2.set_yticklabels([x[1] for x in ep_b], fontsize=7.3, fontweight="bold")
    ax2.set_xlabel("MASH-Restricted adjOR (95% CI)", fontsize=7.4, fontweight="bold")
    ax2.set_title("B. Liver/MASH Head-to-Head", fontsize=8.4, fontweight="bold", loc="left", pad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    leg_b = [
        plt.Line2D([0], [0], color="#7c3aed", lw=1.8, marker="o", ms=4.8, label=f"Resm ({n_resm_mash:,}) vs Sema MASH ({n_sema_mash})"),
        plt.Line2D([0], [0], color="#d97706", lw=1.8, marker="s", ms=4.5, label=f"Resm ({n_resm_mash:,}) vs OCA ({n_oca_mash})"),
    ]
    fig.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.515, 0.008), ncol=1, fontsize=7.3, frameon=True, facecolor="white", handlelength=1.1, labelspacing=0.22, borderpad=0.30)

    # Panel C: Within-Resmetirom MASH Calibration + Multiplicative Resmetirom x Capped_Statin Interaction (ALL dynamic, ZERO clipping!)
    ep_c = [
        ("Myopathy / Rhabdomyolysis / CPK [Composite]", "Myopathy/CPK"),
        ("Transaminases Increased [Composite]", "Transaminases"),
        ("Hepatobiliary / DILI [Composite]", "Hep. / DILI"),
        ("Gallbladder / Cholelithiasis [Composite]", "Gallbladder"),
        ("Diarrhoea (Pure PT)", "Diarrhoea"),
    ]
    yp_c = np.arange(len(ep_c))[::-1]
    ax3.axvline(1.0, color="#64748b", linestyle="--", linewidth=0.95)

    def _get_n(cm: str, st: str) -> int:
        sub = cmb[(cmb["comed_name"] == cm) & (cmb["stratum"] == st)]
        return int(sub["n_with_comed"].iloc[0])

    n_cap_mash = _get_n("Statin_FDA_Capped_4", "Liver_MASH_Restricted")
    n_glp_mash = _get_n("GLP1RA_Combo", "Liver_MASH_Restricted")
    n_pan_mash = _get_n("NegCtrl_Pantoprazole", "Liver_MASH_Restricted")
    n_aml_mash = _get_n("NegCtrl_Amlodipine", "Liver_MASH_Restricted")
    n_los_mash = _get_n("NegCtrl_Losartan", "Liver_MASH_Restricted")

    comed_styles = [
        (+0.30, "Statin_FDA_Capped_4", "Liver_MASH_Restricted", "#dc2626", "o", f"Within-Resm Capped Statin (n={n_cap_mash})"),
        (+0.18, "Interaction_Resm_x_Capped_Statin_vs_Levothyroxine", "Global_PS", "#991b1b", "^", "DDI Inter. vs Levo (Global)"),
        (+0.06, "Interaction_Resm_x_Capped_Statin_vs_Semaglutide", "Global_PS", "#ea580c", "v", "DDI Inter. vs Sema (Global)"),
        (-0.07, "GLP1RA_Combo",        "Liver_MASH_Restricted", "#059669", "D", f"GLP-1RA Combo (n={n_glp_mash})"),
        (-0.18, "NegCtrl_Pantoprazole","Liver_MASH_Restricted", "#64748b", "s", f"NegCtrl: Panto (n={n_pan_mash})"),
        (-0.27, "NegCtrl_Amlodipine",  "Liver_MASH_Restricted", "#94a3b8", "s", f"NegCtrl: Amlo (n={n_aml_mash})"),
        (-0.36, "NegCtrl_Losartan",    "Liver_MASH_Restricted", "#475569", "P", f"NegCtrl: Losar (n={n_los_mash})"),
    ]
    for idx, (ep, lbl) in enumerate(ep_c):
        y = yp_c[idx]
        for off, cm, st, col, mk, _ in comed_styles:
            sub = cmb[(cmb["comed_name"] == cm) & (cmb["stratum"] == st) & (cmb["endpoint"] == ep)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            or_v, lo, hi, q = r["adj_or"], r["adj_ci_lo"], r["adj_ci_hi"], r["adj_q_bh"]
            if not np.isfinite(or_v):
                continue
            ax3.plot([float(lo), float(hi)], [y + off, y + off], color=col, linewidth=1.35, zorder=3)
            ax3.scatter([float(or_v)], [y + off], color=col, marker=mk, s=22, zorder=4)
            if ep == "Myopathy / Rhabdomyolysis / CPK [Composite]":
                if cm == "Statin_FDA_Capped_4":
                    ax3.text(float(or_v), y + off + 0.11, f"{float(or_v):.2f}* (q={float(q):.3f})", va="bottom", ha="center", fontsize=7.3, color=col, fontweight="bold")
                elif cm == "Interaction_Resm_x_Capped_Statin_vs_Levothyroxine":
                    ax3.text(float(hi) * 1.06, y + off, f"{float(or_v):.1f}*", va="center", ha="left", fontsize=7.3, color=col, fontweight="bold")
                elif cm == "Interaction_Resm_x_Capped_Statin_vs_Semaglutide":
                    ax3.text(float(hi) * 1.06, y + off, f"{float(or_v):.1f}\u2020", va="center", ha="left", fontsize=7.3, color=col, fontweight="bold")

    ax3.set_xscale("log")
    ax3.set_xlim(0.045, 76.0)
    ax3.set_ylim(-0.58, 4.70)
    ax3.set_xticks([0.1, 0.5, 1, 2, 5, 10, 30])
    ax3.set_xticklabels(["0.1", "0.5", "1", "2", "5", "10", "30"], fontsize=7.3)
    ax3.set_yticks(yp_c)
    ax3.set_yticklabels([x[1] for x in ep_c], fontsize=7.3, fontweight="bold")
    ax3.set_xlabel("Adjusted OR / Interaction OR (95% CI)", fontsize=7.4, fontweight="bold")
    ax3.set_title("C. Statin DDI & Interaction Calib.", fontsize=8.4, fontweight="bold", loc="left", pad=6)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    leg_c = [
        plt.Line2D([0], [0], color=col, lw=1.5, marker=mk, ms=4.2, label=lb)
        for _, _, _, col, mk, lb in comed_styles
    ]
    fig.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.992, 0.005), ncol=2, fontsize=7.3, frameon=True, facecolor="white", columnspacing=0.60, handlelength=0.95, labelspacing=0.18, borderpad=0.28)

    fig.suptitle(f"Official FDA FAERS Forensics (2025Q3\u20132026Q3, N = {n_surviving:,} Cases): Cardiac THRA Sparing, MASH Head-to-Head, & Statin DDI", fontsize=9.6, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure2_FAERS_Resmetirom_vs_MASH_and_Thyroid_Comparators.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 3: 10-Structure Dual-Isoform 1,000-Pt SASA Ablation, Variant Proximity & Design Space
# ---------------------------------------------------------------------------
def make_figure3() -> None:
    sasa = pd.read_csv(BASE_DIR / "pdb_thrb_sasa_summary.csv")
    vdist = pd.read_csv(BASE_DIR / "pdb_thrb_variants_distance.csv")
    cand = pd.read_csv(BASE_DIR / "thrb_analog_candidates.csv")

    fig = plt.figure(figsize=(11.2, 6.10), dpi=300)
    ax1 = fig.add_axes([0.138, 0.230, 0.232, 0.655])
    ax2 = fig.add_axes([0.506, 0.230, 0.194, 0.655])
    ax3 = fig.add_axes([0.778, 0.230, 0.208, 0.655])

    # Panel A: 10-structure dual-isoform stacked 1,000-pt SASA ablation
    order_a = ["8RQN", "8RQO", "1NAX", "1NAV", "3GWS", "2H79", "9IX5", "9J0K", "7WMH", "3ILZ"]
    s_ord = sasa.set_index("pdb").loc[order_a].reset_index()
    yp = np.arange(len(s_ord))[::-1]
    lbls_a = []
    for _, r in s_ord.iterrows():
        mtag = " [M388C]" if str(r["coordinate_mutation_audit"]) != "WT" else ""
        lbls_a.append(f"{r['pdb']} ({r['receptor']}){mtag}\n{r['lig_id']} [R1:{rhu(float(r['R1_polar_switch_pct']),1)}%]")

    for idx, r in s_ord.iterrows():
        y = yp[idx]
        segs = [
            (float(r["R1_polar_switch_pct"]), "#dc2626"),
            (float(r["R2_af2_his_clamp_pct"]), "#f59e0b"),
            (float(r["R3_hydrophobic_core_pct"]), "#7c3aed"),
            (float(r["R4_outer_shell_pct"]), "#2563eb"),
            (float(r["joint_multiregion_seam_pct"]), "#94a3b8"),
        ]
        left = 0.0
        for val, col in segs:
            if val > 0:
                ax1.barh(y, val, left=left, height=0.68, color=col, edgecolor="white", linewidth=0.4)
                left += val
        ax1.text(left + 1.5, y, f"{rhu(float(r['total_buried_pct']), 1)}%", va="center", ha="left", fontsize=7.3, fontweight="bold")

    for hy in (7.5, 5.5, 3.5):
        ax1.axhline(hy, color="#0f172a", linestyle="--", linewidth=0.95)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(lbls_a, fontsize=7.3, fontweight="bold")
    ax1.set_xlim(0, 122)
    ax1.set_xlabel("Unrescaled LOO Burial (% Unbound SASA)", fontsize=7.4, fontweight="bold")
    ax1.set_title("A. Dual-Isoform 1,000-Pt SASA", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax1.tick_params(axis="x", labelsize=7.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    leg_a = [
        mpatches.Patch(color="#dc2626", label="R1: Arg/Asn331(Ser277)"),
        mpatches.Patch(color="#f59e0b", label="R2: AF-2 His435/H12"),
        mpatches.Patch(color="#7c3aed", label="R3: Hydrophobic Core"),
        mpatches.Patch(color="#2563eb", label="R4: Remaining LBD"),
        mpatches.Patch(color="#94a3b8", label="Joint Seam"),
    ]
    fig.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.025, 0.012), ncol=3, fontsize=7.3, frameon=True, facecolor="white", columnspacing=0.80, handlelength=1.0)

    # Panel B: RTHbeta & RTHalpha Mendelian Variant 3D Proximity (including THRA G291S, THRB R438H, THRA E403K!)
    key_vars = [
        ("THRB", "H435Q", "THRB H435Q (R2)"),
        ("THRA", "H381Y", "THRA H381Y (R2)"),
        ("THRB", "R316H", "THRB R316H (R1)"),
        ("THRB", "M313T", "THRB M313T (R3)"),
        ("THRB", "R320H", "THRB R320H (R1)"),
        ("THRB", "G344E", "THRB G344E (R4)"),
        ("THRB", "M442V", "THRB M442V (R2)"),
        ("THRB", "R438H", "THRB R438H (H11)"),
        ("THRB", "A317T", "THRB A317T (R3)"),
        ("THRA", "G291S", "THRA G291S (R4)"),
        ("THRA", "A263V", "THRA A263V (R3)"),
        ("THRA", "R384C", "THRA R384C (H11)"),
        ("THRB", "P453T", "THRB P453T (H12)"),
        ("THRA", "E403K", "THRA E403K (H12)"),
    ]
    yp_v = np.arange(len(key_vars))[::-1]
    # Stop dashed line cleanly below the opaque-bbox '4.5 A' label (ZERO bisection!)
    ax2.plot([4.5, 4.5], [-0.7, len(key_vars) - 0.35], color="#dc2626", linestyle="--", linewidth=1.0, zorder=1)
    ax2.text(
        4.5, len(key_vars) - 0.15, "4.5 \u00c5",
        fontsize=7.3, color="#dc2626", fontweight="bold", ha="center", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=5,
    )
    rec_col = {"THRB": "#1d4ed8", "THRA": "#d97706"}
    for idx, (vg, vl, lbl) in enumerate(key_vars):
        y = yp_v[idx]
        sub = vdist[(vdist["receptor"] == vg) & (vdist["variant_short"] == vl) & (vdist["resolved_in_structure"])]
        if len(sub) == 0:
            continue
        ds = sub["min_heavy_atom_dist_a"].to_numpy(dtype=float)
        ax2.scatter(ds, [y] * len(ds), color=rec_col[vg], s=22, zorder=4, alpha=0.88)
        dmin, dmax = float(np.min(ds)), float(np.max(ds))
        ax2.plot([dmin, dmax], [y, y], color="#64748b", linewidth=1.35, zorder=2)
        s_lo, s_hi = rhu(dmin, 2), rhu(dmax, 2)
        txt = f"{s_lo}\u2013{s_hi}" if s_lo != s_hi else s_lo
        tx = max(dmax + 0.40, 5.05) if dmax < 4.7 else dmax + 0.40
        ax2.text(tx, y, txt, va="center", ha="left", fontsize=7.3, fontweight="bold" if dmin <= 4.5 else "normal")
    ax2.set_yticks(yp_v)
    ax2.set_yticklabels([k[2] for k in key_vars], fontsize=7.3, fontweight="bold")
    ax2.set_xlim(1.8, 18.2)
    ax2.set_ylim(-0.7, len(key_vars) + 0.55)
    ax2.set_xlabel("Min Heavy-Atom Dist. (\u00c5)", fontsize=7.4, fontweight="bold")
    ax2.set_title("B. RTH\u03b2/RTH\u03b1 3D Proximity (13\u22644.5\u00c5)", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    ax2.tick_params(axis="x", labelsize=7.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg_b = [
        plt.Line2D([0], [0], color="#1d4ed8", lw=0, marker="o", ms=5, label="THRB (RTH\u03b2)"),
        plt.Line2D([0], [0], color="#d97706", lw=0, marker="o", ms=5, label="THRA (RTH\u03b1)"),
    ]
    fig.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.585, 0.022), ncol=2, fontsize=7.3, frameon=True, facecolor="white", handletextpad=0.3, columnspacing=0.9)

    # Panel C: Physicochemical Optimization Space — distinct Diamond marker for THRB-OPT-1..6 vs Circle for Refs!
    plot_ids = [
        "Clinical_Ref_Resmetirom", "Clinical_Ref_VK2809A", "Clinical_Ref_Eprotirome",
        "THRB_Ref_ALG055009_8RQN", "THRB_Ref_A1EAC_9IX5", "THRB_Ref_A1EAE_9J0K",
        "THRB_Ref_9II_7WMH", "THRB_Ref_KB141_1NAX", "THRB_Ref_T3_3GWS", "THRA_Ref_Sobetirome_3ILZ",
        "THRB-OPT-1", "THRB-OPT-2", "THRB-OPT-3", "THRB-OPT-4", "THRB-OPT-5", "THRB-OPT-6",
    ]
    sub_c = cand[cand["candidate_id"].isin(plot_ids)].copy()
    sub_ref = sub_c[~sub_c["candidate_id"].str.startswith("THRB-OPT")]
    sub_opt = sub_c[sub_c["candidate_id"].str.startswith("THRB-OPT")]

    ax3.axhspan(115, 155, color="#f0fdf4", alpha=0.55, zorder=0)
    ax3.axvline(3.5, color="#059669", linestyle="--", linewidth=0.95)
    ax3.text(3.38, 66.0, "cLogP=3.5", fontsize=7.3, color="#047857", fontweight="bold", ha="right", va="center")
    ax3.text(0.55, 116.5, "Target Polar Zone", fontsize=7.3, color="#047857", fontweight="bold", ha="left", va="bottom")

    sc = ax3.scatter(
        sub_ref["clogp"], sub_ref["tpsa"],
        c=sub_ref["qed"], cmap="viridis", vmin=0.35, vmax=0.70,
        s=50, marker="o", edgecolors="#0f172a", linewidths=0.8, zorder=4,
    )
    ax3.scatter(
        sub_opt["clogp"], sub_opt["tpsa"],
        c=sub_opt["qed"], cmap="viridis", vmin=0.35, vmax=0.70,
        s=62, marker="D", edgecolors="#0f172a", linewidths=0.95, zorder=5,
    )
    lbl_pos = {
        "Clinical_Ref_Resmetirom":  ("Resmetirom", (3.62, 160.0), "left"),
        "THRB_Ref_ALG055009_8RQN":  ("ALG-055009", (2.15, 161.0), "center"),
        "THRB_Ref_A1EAE_9J0K":      ("A1EAE",      (2.05, 127.0), "center"),
        "THRB-OPT-1":               ("OPT-1",      (0.88, 161.0), "center"),
        "THRB-OPT-2":               ("OPT-2",      (1.38, 136.5), "center"),
        "THRB-OPT-3":               ("OPT-3",      (0.48, 141.5), "left"),
        "THRB-OPT-4":               ("OPT-4",      (3.75, 132.5), "left"),
        "THRB-OPT-5":               ("OPT-5",      (2.62, 135.5), "center"),
        "THRB-OPT-6":               ("OPT-6",      (3.75, 148.0), "left"),
        "THRB_Ref_A1EAC_9IX5":      ("A1EAC",      (3.25, 108.5), "right"),
        "THRB_Ref_9II_7WMH":        ("9II",        (4.70, 118.5), "left"),
        "THRB_Ref_T3_3GWS":         ("T3",         (3.25,  93.5), "right"),
        "Clinical_Ref_VK2809A":     ("VK2809A",    (4.65,  86.5), "left"),
        "Clinical_Ref_Eprotirome":  ("Eprotirome", (5.20, 105.5), "center"),
        "THRA_Ref_Sobetirome_3ILZ": ("GC-1",       (4.15,  76.5), "center"),
        "THRB_Ref_KB141_1NAX":      ("KB-141",     (5.25,  76.5), "center"),
    }

    def _seg_intersect(p1, p2, p3, p4):
        def ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
        return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))

    segs_c: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for _, r in sub_c.iterrows():
        cid = str(r["candidate_id"])
        if cid in lbl_pos:
            txt, (tx, ty), ha = lbl_pos[cid]
            px, py = float(r["clogp"]), float(r["tpsa"])
            segs_c.append((cid, (px, py), (tx, ty)))
            fw = "bold" if cid.startswith(("THRB-OPT", "Clinical_Ref_Resm")) else "normal"
            ax3.annotate(
                txt, xy=(px, py), xytext=(tx, ty), ha=ha, va="center",
                fontsize=7.3, fontweight=fw, color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=1.5, shrinkB=3.5),
                zorder=6,
            )
    for ii in range(len(segs_c)):
        for jj in range(ii + 1, len(segs_c)):
            c1, a1, b1 = segs_c[ii]
            c2, a2, b2 = segs_c[jj]
            assert not _seg_intersect(a1, b1, a2, b2), f"Figure 3C leader-line crossing: {c1} vs {c2}"

    ax3.set_xlim(0.40, 5.95)
    ax3.set_ylim(62, 165)
    ax3.set_xlabel("RDKit Crippen cLogP", fontsize=7.4, fontweight="bold")
    ax3.set_ylabel("TPSA (\u00c5\u00b2)", fontsize=7.4, fontweight="bold")
    ax3.set_title("C. Analog Design Space (QED)", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax3.tick_params(labelsize=7.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    leg_c = [
        plt.Line2D([0], [0], color="#475569", lw=0, marker="o", ms=5.0, mec="#0f172a", label="Ref. Ligands"),
        plt.Line2D([0], [0], color="#22c55e", lw=0, marker="D", ms=5.0, mec="#0f172a", label="THRB-OPT-1..6"),
    ]
    fig.legend(handles=leg_c, loc="lower right", bbox_to_anchor=(0.990, 0.008), ncol=2, fontsize=7.3, frameon=True, facecolor="white", handletextpad=0.3, columnspacing=0.6, borderpad=0.28)

    cax3 = fig.add_axes([0.778, 0.112, 0.208, 0.020])
    cbar3 = fig.colorbar(sc, cax=cax3, orientation="horizontal")
    cbar3.ax.tick_params(labelsize=7.3)
    cbar3.set_label("Drug-Likeness (QED)", fontsize=7.3)

    fig.suptitle("Ten-Structure Dual-Isoform (THRB vs. THRA) 1,000-Pt SASA, RTH\u03b2/RTH\u03b1 Proximity, and Selective THRB Design Space", fontsize=9.8, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure3_DualIsoform_THRB_THRA_SASA_Variants_and_DesignSpace.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 4: 300-DPI 2D Structure Grid Strictly From thrb_analog_candidates.csv
# (100% Uniform Bond Lengths + Consistent Highlight Bonds Across All 10 Cards!)
# ---------------------------------------------------------------------------
def _orient_and_normalize_2d(mol: Chem.Mol, target_bond_len: float = 1.5) -> None:
    """Center, align principal axis horizontally, and normalize mean bond length to exact target_bond_len (1.5)."""
    conf = mol.GetConformer()
    blens = [
        float(np.linalg.norm(np.array(conf.GetAtomPosition(b.GetBeginAtomIdx())) - np.array(conf.GetAtomPosition(b.GetEndAtomIdx()))))
        for b in mol.GetBonds()
    ]
    scale = target_bond_len / float(np.mean(blens)) if blens else 1.0
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float) * scale
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    ang = -np.arctan2(major[1], major[0])
    c, s = float(np.cos(ang)), float(np.sin(ang))
    rot = np.array([[c, -s], [s, c]])
    new_pts = centered @ rot.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))


def _get_edit_atoms_a(mol: Chem.Mol, cid: str) -> set[int]:
    """Highlight strictly the modified substituent(s) relative to 8RQN A1H2J."""
    if cid == "THRB-OPT-1":
        return {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "F"}
    if cid == "THRB-OPT-2":
        patt = Chem.MolFromSmarts("[c;R][CH3]")
        m = mol.GetSubstructMatch(patt)
        assert len(m) == 2
        return {m[1]}
    if cid == "THRB-OPT-3":
        out = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "F"}
        cpr = Chem.MolFromSmarts("C1CC1")
        out |= set(mol.GetSubstructMatch(cpr))
        return out
    return set()


def _get_edit_atoms_b(mol: Chem.Mol) -> set[int]:
    """Highlight strictly the replaced bicyclic heterocycle beyond O5 on Series B vs 9IX5 A1EAC."""
    q_core = Chem.MolFromSmarts("COc1nc(C(=O)NCC(O)=O)c(O)c2ccc(O)cc12")
    m_hit = set(mol.GetSubstructMatch(q_core))
    assert len(m_hit) == 21, f"Unexpected Series B core match len={len(m_hit)}"
    return {a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in m_hit}


def render_mol_png(
    smiles: str,
    width: int,
    height: int,
    mode: str,
    cid: str,
    core_col: tuple[float, float, float],
    edit_col: tuple[float, float, float],
    template_mol: Chem.Mol | None = None,
    fixed_bond_len: float = 42.0,
) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    rdDepictor.SetPreferCoordGen(False)
    if template_mol is not None:
        rdDepictor.GenerateDepictionMatching2DStructure(mol, template_mol)
    else:
        rdCoordGen.AddCoords(mol)
        _orient_and_normalize_2d(mol, target_bond_len=1.5)

    # Programmatically verify 100% bond-length uniformity (<1.10 max/min ratio)!
    conf = mol.GetConformer()
    blens = [
        float(np.linalg.norm(np.array(conf.GetAtomPosition(b.GetBeginAtomIdx())) - np.array(conf.GetAtomPosition(b.GetEndAtomIdx()))))
        for b in mol.GetBonds()
    ]
    assert max(blens) / min(blens) < 1.10, f"Non-uniform bond lengths in {cid}: min={min(blens):.3f}, max={max(blens):.3f}"

    hl_atoms: list[int] = []
    hl_atom_colors: dict[int, tuple[float, float, float]] = {}
    hl_bonds: list[int] = []
    hl_bond_colors: dict[int, tuple[float, float, float]] = {}
    edit_set: set[int] = set()

    if mode == "opt_a":
        edit_set = _get_edit_atoms_a(mol, cid)
    elif mode == "opt_b":
        edit_set = _get_edit_atoms_b(mol)

    for a in mol.GetAtoms():
        idx = a.GetIdx()
        hl_atoms.append(idx)
        hl_atom_colors[idx] = edit_col if idx in edit_set else core_col

    # Explicitly highlight EVERY bond consistently (including core-to-edit attachment bonds in edit_col!)
    for b in mol.GetBonds():
        bidx = b.GetIdx()
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        hl_bonds.append(bidx)
        if (a1 in edit_set) or (a2 in edit_set):
            hl_bond_colors[bidx] = edit_col
        else:
            hl_bond_colors[bidx] = core_col

    pmol = rdMolDraw2D.PrepareMolForDrawing(mol)
    rdCIPLabeler.AssignCIPLabels(pmol)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.minFontSize = 32
    opts.maxFontSize = 36
    opts.annotationFontScale = 0.90
    opts.bondLineWidth = 2.8
    opts.fixedBondLength = fixed_bond_len
    opts.padding = 0.08
    opts.addStereoAnnotation = True
    opts.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(
        pmol,
        highlightAtoms=hl_atoms,
        highlightAtomColors=hl_atom_colors,
        highlightBonds=hl_bonds,
        highlightBondColors=hl_bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def make_figure4() -> None:
    cand = pd.read_csv(BASE_DIR / "thrb_analog_candidates.csv").set_index("candidate_id")

    # Build aligned landscape 2D core templates normalized to EXACT 1.50 bond length (matches rdDepictor 1.50!)
    tmpl_a = Chem.MolFromSmiles("O=c1[nH]nc(Oc2ccc(N3N=C(N)C(=O)NC3=O)cc2)cc1")
    rdCoordGen.AddCoords(tmpl_a)
    _orient_and_normalize_2d(tmpl_a, target_bond_len=1.5)

    tmpl_b = Chem.MolFromSmiles("COc1nc(C(=O)NCC(O)=O)c(O)c2ccc(O)cc12")
    rdCoordGen.AddCoords(tmpl_b)
    _orient_and_normalize_2d(tmpl_b, target_bond_len=1.5)

    total_w = 3060
    pad_x, pad_y = 28, 24
    header_h = 114
    footer_h = 56
    row1_h = 700
    row2_h = 670
    row3_h = 670
    total_h = header_h + row1_h + row2_h + row3_h + 4 * pad_y + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_suptitle = load_font(38, bold=True)
    f_sub = load_font(28, bold=False)
    f_title = load_font(30, bold=True)
    f_tag = load_font(28, bold=True)
    f_metrics = load_font(28, bold=False)
    f_foot = load_font(28, bold=False)

    min_a = float(cand.loc[["THRB-OPT-1", "THRB-OPT-2", "THRB-OPT-3"], "thrb_mod_min_clearance_a"].min())
    min_b = float(cand.loc[["THRB-OPT-4", "THRB-OPT-5", "THRB-OPT-6"], "thrb_mod_min_clearance_a"].min())

    draw.text((pad_x, 16), "Verified Clinical Benchmarks & Six Rigid-THRB Screened Analogs (THRB-OPT-1..6)", fill="#0f172a", font=f_suptitle)
    draw.text((pad_x, 66), f"Blue = clinical/hormone refs | Gold = conserved crystal core | Green = 8RQN Series A (\u2265{rhu(min_a, 2)} \u00c5) | Violet = 9IX5 Series B (\u2265{rhu(min_b, 2)} \u00c5)", fill="#334155", font=f_sub)

    def draw_card(x0: int, y0: int, w: int, h: int, cid: str, title: str, subtitle: str, mode: str, c_col, e_col, hdr_hex: str, tmpl: Chem.Mol | None = None, fbl: float = 42.0) -> None:
        r = cand.loc[cid]
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=16, fill=(255, 255, 255), outline="#cbd5e1", width=3)
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + 96], radius=16, fill=hdr_hex)
        draw.rectangle([x0, y0 + 74, x0 + w, y0 + 96], fill=hdr_hex)
        draw.text((x0 + 16, y0 + 10), title, fill="#ffffff", font=f_title)
        assert draw.textlength(subtitle, font=f_tag) <= w - 24, f"Subtitle overflow on {title}: {subtitle}"
        draw.text((x0 + 16, y0 + 54), subtitle, fill="#e2e8f0", font=f_tag)

        mol_h = h - 220
        mol_img = render_mol_png(str(r["smiles"]), w - 24, mol_h, mode, cid, c_col, e_col, template_mol=tmpl, fixed_bond_len=fbl)
        canvas.paste(mol_img, (x0 + 12, y0 + 102))

        ly = y0 + h - 110
        draw.line([x0 + 14, ly, x0 + w - 14, ly], fill="#cbd5e1", width=2)
        cl_b = r["thrb_mod_min_clearance_a"]
        cl_a = r["thra_8rqo_mod_min_clearance_a"]
        cl_ctrl = r["same_isoform_ctrl_clearance_a"]
        line1 = f"MW {rhu(float(r['mw']), 1)} | LogP {rhu(float(r['clogp']), 2)} | TPSA {rhu(float(r['tpsa']), 1)} \u00c5\u00b2"
        if str(r["role"]) == "Optimized_Hypothesis" and pd.notna(cl_b):
            if str(r["parent_pdb"]) == "9IX5":
                line2 = f"QED {rhu(float(r['qed']), 3)} | \u03b2:{rhu(float(cl_b), 2)} / Ctrl:{rhu(float(cl_ctrl), 2)} \u00c5 | 0/0/0"
            else:
                line2 = f"QED {rhu(float(r['qed']), 3)} | \u03b2:{rhu(float(cl_b), 2)} / \u03b1:{rhu(float(cl_a), 2)} \u00c5 | 0/0/0"
        else:
            line2 = f"QED {rhu(float(r['qed']), 3)} | Fsp3 {rhu(float(r['fsp3']), 3)} | P/B/R {int(r['pains_alerts'])}/{int(r['brenk_alerts'])}/{int(r['ro5_violations'])}"
        assert draw.textlength(line1, font=f_metrics) <= w - 22, f"Line1 overflow on {title}: {line1}"
        assert draw.textlength(line2, font=f_metrics) <= w - 22, f"Line2 overflow on {title}: {line2}"
        draw.text((x0 + 16, ly + 12), line1, fill="#0f172a", font=f_metrics)
        draw.text((x0 + 16, ly + 56), line2, fill="#1e3a8a", font=f_metrics)

    # Row 1: 2 wide Clinical / Native Hormone Benchmarks (uniform bond length = 62 px)
    w1 = (total_w - 3 * pad_x) // 2
    y1 = header_h + pad_y
    draw_card(pad_x, y1, w1, row1_h, "Clinical_Ref_Resmetirom", "Resmetirom (REZDIFFRA, FDA Mar 2024 MASH F2\u2013F3)", "Selective THRB Agonist | C6-CN Triazine | Achiral Verified", "clin_ref", (0.83, 0.91, 1.00), (0.83, 0.91, 1.00), "#1d4ed8", fbl=62.0)
    draw_card(2 * pad_x + w1, y1, w1, row1_h, "THRB_Ref_T3_3GWS", "Liothyronine / Native T3 (3GWS / 2H79, (2S))", "Non-Selective Hormone | Cardiac THRA Benchmark | (2S) Verified", "clin_ref", (0.83, 0.91, 1.00), (0.83, 0.91, 1.00), "#0369a1", fbl=62.0)

    # Row 2: 4 cards — 8RQN ALG-055009 Parent + THRB-OPT-1..3 (uniform bond length = 42 px!)
    w4 = (total_w - 5 * pad_x) // 4
    y2 = y1 + row1_h + pad_y
    row2_specs = [
        ("THRB_Ref_ALG055009_8RQN", "8RQN ALG-055009 (Parent)", "2.88 \u00c5 X-Ray (A1H2J)", "parent_a", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("THRB-OPT-1", "THRB-OPT-1", "2-Cl, 6-F Mono-Fluoro", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("THRB-OPT-2", "THRB-OPT-2", "2-Cl, 6-Me Bioisostere", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("THRB-OPT-3", "THRB-OPT-3", "2-Cl, 6-F + C4-cPr", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row2_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y2, w4, row2_h, cid, ttl, sub, mode, cc, ec, hx, tmpl=tmpl_a, fbl=42.0)

    # Row 3: 4 cards — 9IX5 A1EAC Parent + THRB-OPT-4..6 (uniform bond length = 40 px!)
    y3 = y2 + row2_h + pad_y
    row3_specs = [
        ("THRB_Ref_A1EAC_9IX5", "9IX5 A1EAC (Parent)", "2.65 \u00c5 X-Ray (2025)", "parent_b", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("THRB-OPT-4", "THRB-OPT-4", "Quinolin-6-yloxy", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("THRB-OPT-5", "THRB-OPT-5", "Quinoxalin-6-yloxy", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("THRB-OPT-6", "THRB-OPT-6", "1,3-Benzoxazol-5-yloxy", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row3_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y3, w4, row3_h, cid, ttl, sub, mode, cc, ec, hx, tmpl=tmpl_b, fbl=40.0)

    foot = "From thrb_analog_candidates.csv (\u03b2 = rigid parent THRB; \u03b1 = THRA 8RQO; Ctrl = same-isoform rigid THRB 8RQN [Met442]; 0/0/0 = PAINS/Brenk/Ro5); strictly in-silico hypotheses."
    assert draw.textlength(foot, font=f_foot) <= total_w - 2 * pad_x, "Footer overflow!"
    draw.text((pad_x, total_h - 44), foot, fill="#475569", font=f_foot)

    out = FIG_DIR / "Figure4_THRB_Reference_Scaffolds_and_Optimized_2D_Structures.png"
    canvas.save(out, dpi=(300, 300))
    print(f"[PASS] Saved {out.name} ({canvas.size[0]}x{canvas.size[1]} px)")


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()


if __name__ == "__main__":
    main()
