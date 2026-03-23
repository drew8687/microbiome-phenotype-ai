"""
04_visualization.py — Figures microbiome publication-ready
===========================================================
Barplot composition | Heatmap taxons | Volcano-like plot | Ratio F/B
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import mannwhitneyu
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import *

console = Console()

PHYLUM_COLORS = {
    "Firmicutes":     "#3498db",
    "Bacteroidetes":  "#e74c3c",
    "Proteobacteria": "#f39c12",
    "Actinobacteria": "#2ecc71",
    "Verrucomicrobia":"#9b59b6",
    "Fusobacteria":   "#1abc9c",
    "Other":          "#95a5a6"
}


def load_data():
    otu_raw   = pd.read_csv(DATA_DIR / "otu_filtered.csv", index_col=0)
    otu_clr   = pd.read_csv(DATA_DIR / "otu_clr.csv", index_col=0)
    metadata  = pd.read_csv(DATA_DIR / "metadata.csv", index_col=0)
    taxa_info = pd.read_csv(DATA_DIR / "taxa_info.csv", index_col=0)
    taxa_rank = pd.read_csv(TABLES_DIR / "taxa_importance.csv")
    alpha_div = pd.read_csv(TABLES_DIR / "alpha_diversity.csv", index_col=0)
    return otu_raw, otu_clr, metadata, taxa_info, taxa_rank, alpha_div


def plot_taxa_composition_barplot(otu: pd.DataFrame,
                                   metadata: pd.DataFrame,
                                   taxa_info: pd.DataFrame):
    """Barplot empilé de la composition par phylum."""
    console.print("[cyan]📊 Barplot composition par phylum...[/cyan]")

    common = otu.index.intersection(metadata.index)
    meta   = metadata.loc[common]
    otu_c  = otu.loc[common]

    # Agréger par phylum
    phylum_abund = pd.DataFrame(index=otu_c.index)
    for phylum in PHYLUM_COLORS:
        if phylum == "Other":
            continue
        taxa_in_phylum = [t for t in otu_c.columns
                          if t in taxa_info.index
                          and taxa_info.loc[t, "phylum"] == phylum]
        if taxa_in_phylum:
            phylum_abund[phylum] = otu_c[taxa_in_phylum].sum(axis=1)

    # Colonne Other
    assigned   = phylum_abund.sum(axis=1)
    phylum_abund["Other"] = (1 - assigned).clip(lower=0)

    # Normaliser à 100%
    phylum_abund = phylum_abund.div(phylum_abund.sum(axis=1), axis=0) * 100

    # Trier par condition
    order = meta.sort_values("label").index
    phylum_abund = phylum_abund.loc[order]
    meta_ord     = meta.loc[order]

    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = np.zeros(len(phylum_abund))

    for phylum, color in PHYLUM_COLORS.items():
        if phylum in phylum_abund.columns:
            vals = phylum_abund[phylum].values
            ax.bar(range(len(phylum_abund)), vals, bottom=bottom,
                   color=color, label=phylum, width=1.0, linewidth=0)
            bottom += vals

    # Séparateur IBD / Sain
    n_ibd = (meta_ord["label"] == 0).sum()
    ax.axvline(x=n_ibd - 0.5, color="black", lw=2.5, linestyle="--")
    ax.text(n_ibd / 2, 103, "Sain (nonIBD)", ha="center", fontsize=10, fontweight="bold",
            color=PALETTE["nonIBD"])
    ax.text(n_ibd + (len(phylum_abund) - n_ibd) / 2, 103, "IBD (CD + UC)",
            ha="center", fontsize=10, fontweight="bold", color=PALETTE["IBD"])

    ax.set_xlim(-0.5, len(phylum_abund) - 0.5)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Échantillons", fontsize=11)
    ax.set_ylabel("Abondance relative (%)", fontsize=11)
    ax.set_title("Composition du Microbiome par Phylum — IBD vs Sain\n"
                 "Données 16S rRNA (structure HMP2)", fontsize=12, fontweight="bold")
    ax.set_xticks([])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "taxa_barplot.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] Barplot composition : results/figures/taxa_barplot.png")


def plot_top_taxa_heatmap(otu_clr: pd.DataFrame,
                           metadata: pd.DataFrame,
                           taxa_rank: pd.DataFrame):
    """Heatmap CLR des top 25 taxons discriminants."""
    console.print("[cyan]🗺 Heatmap top taxons...[/cyan]")

    top_taxa = taxa_rank.head(25)["taxon"].tolist()
    found    = [t for t in top_taxa if t in otu_clr.columns]

    common  = otu_clr.index.intersection(metadata.index)
    sub     = otu_clr.loc[common, found]
    meta    = metadata.loc[common]

    order   = meta.sort_values(["label", "diagnosis"]).index
    sub_ord = sub.loc[order]
    meta_ord = meta.loc[order]

    # Z-score
    sub_scaled = (sub_ord - sub_ord.mean()) / (sub_ord.std() + 1e-8)

    # Couleurs annotation
    col_colors = meta_ord["label"].map({1: PALETTE["IBD"], 0: PALETTE["nonIBD"]})

    fig, ax = plt.subplots(figsize=(15, 9))
    im = ax.imshow(sub_scaled.T, aspect="auto", cmap="RdBu_r",
                   vmin=-2.5, vmax=2.5, interpolation="nearest")

    # Barre de séparation IBD / Sain
    n_sain = (meta_ord["label"] == 0).sum()
    ax.axvline(x=n_sain - 0.5, color="black", lw=2.5)

    ax.set_yticks(range(len(found)))
    ax.set_yticklabels(found, fontsize=8, fontstyle="italic")
    ax.set_xticks([])
    ax.set_xlabel("Échantillons →", fontsize=10)
    ax.set_title("Heatmap CLR — Top 25 Taxons Discriminants\nIBD vs Sain (HMP2)",
                 fontsize=12, fontweight="bold")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, pad=0.02, shrink=0.7)
    cbar.set_label("Z-score (CLR)", fontsize=10)

    # Légende condition
    patches = [
        mpatches.Patch(color=PALETTE["nonIBD"], label="Sain (nonIBD)"),
        mpatches.Patch(color=PALETTE["IBD"],    label="IBD (CD + UC)")
    ]
    ax.legend(handles=patches, loc="upper right", fontsize=9,
              bbox_to_anchor=(1.12, 0.15))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "taxa_heatmap.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] Heatmap taxons : results/figures/taxa_heatmap.png")


def plot_firmicutes_bacteroidetes_ratio(otu: pd.DataFrame,
                                         metadata: pd.DataFrame,
                                         taxa_info: pd.DataFrame):
    """Ratio Firmicutes / Bacteroidetes — biomarqueur clé IBD."""
    console.print("[cyan]📐 Ratio Firmicutes/Bacteroidetes...[/cyan]")

    common = otu.index.intersection(metadata.index)
    meta   = metadata.loc[common]
    otu_c  = otu.loc[common]

    firm_taxa = [t for t in otu_c.columns
                 if t in taxa_info.index and taxa_info.loc[t, "phylum"] == "Firmicutes"]
    bact_taxa = [t for t in otu_c.columns
                 if t in taxa_info.index and taxa_info.loc[t, "phylum"] == "Bacteroidetes"]

    if not firm_taxa or not bact_taxa:
        console.print("   [yellow]Données insuffisantes pour le ratio F/B[/yellow]")
        return

    firm_sum = otu_c[firm_taxa].sum(axis=1)
    bact_sum = otu_c[bact_taxa].sum(axis=1)
    ratio    = np.log2((firm_sum + 1e-6) / (bact_sum + 1e-6))

    ratio_df = pd.DataFrame({
        "log2_ratio": ratio,
        "Groupe":     meta["label"].map({1: "IBD", 0: "Sain"})
    })

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Ratio Firmicutes / Bacteroidetes\nBiomarqueur clé de la dysbiose IBD",
                 fontsize=12, fontweight="bold")

    # Violin
    sns.violinplot(data=ratio_df, x="Groupe", y="log2_ratio",
                   palette={"IBD": PALETTE["IBD"], "Sain": PALETTE["nonIBD"]},
                   inner="box", ax=axes[0])
    _, p = mannwhitneyu(
        ratio_df[ratio_df["Groupe"] == "IBD"]["log2_ratio"],
        ratio_df[ratio_df["Groupe"] == "Sain"]["log2_ratio"],
        alternative="two-sided"
    )
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    axes[0].set_title(f"Ratio log₂(F/B)  [{stars}]", fontweight="bold")
    axes[0].set_ylabel("log₂(Firmicutes / Bacteroidetes)")
    axes[0].axhline(0, color="grey", linestyle="--", alpha=0.6)

    # Distribution par phylum
    phyla_means = {}
    for phylum in ["Firmicutes", "Bacteroidetes", "Proteobacteria", "Actinobacteria"]:
        taxa_p = [t for t in otu_c.columns
                  if t in taxa_info.index and taxa_info.loc[t, "phylum"] == phylum]
        if taxa_p:
            for group, label in [(1, "IBD"), (0, "Sain")]:
                mask   = meta["label"] == group
                mean_a = otu_c.loc[mask, taxa_p].sum(axis=1).mean() * 100
                phyla_means.setdefault(phylum, {})[label] = mean_a

    if phyla_means:
        phyla_df = pd.DataFrame(phyla_means).T
        phyla_df.plot(kind="bar", ax=axes[1],
                      color=[PALETTE["nonIBD"], PALETTE["IBD"]], alpha=0.85)
        axes[1].set_title("Abondance moyenne par phylum", fontweight="bold")
        axes[1].set_ylabel("Abondance relative (%)")
        axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=25, ha="right")
        axes[1].legend(title="Groupe")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fb_ratio.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] Ratio F/B : results/figures/fb_ratio.png")


def plot_importance_ranking(taxa_rank: pd.DataFrame):
    """Barplot horizontal des top taxons discriminants."""
    console.print("[cyan]📊 Barplot importance taxons...[/cyan]")

    top20 = taxa_rank.head(20).copy().sort_values("shap_importance")

    enrich_col = top20.get("enriched_in", pd.Series(["unknown"] * len(top20)))
    colors = [PALETTE["IBD"] if e == "IBD"
              else PALETTE["nonIBD"] if e == "nonIBD"
              else PALETTE["neutral"]
              for e in enrich_col]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(range(len(top20)), top20["shap_importance"],
                   color=list(reversed(colors)), edgecolor="white", height=0.7)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20["taxon"].values, fontsize=9, fontstyle="italic")
    ax.set_xlabel("Importance SHAP Moyenne |φ|", fontsize=11)
    ax.set_title("Classement des Taxons Discriminants — SHAP\n"
                 "XGBoost | IBD vs Sain (rouge=↑IBD | vert=↑Sain)",
                 fontsize=11, fontweight="bold")

    legend_patches = [
        mpatches.Patch(color=PALETTE["IBD"],    label="Enrichi dans IBD"),
        mpatches.Patch(color=PALETTE["nonIBD"], label="Enrichi chez le Sain"),
        mpatches.Patch(color=PALETTE["neutral"],label="Neutre / inconnu")
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_importance_bar.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] Importance taxons : results/figures/shap_importance_bar.png")


def main():
    console.print(Panel.fit(
        "[bold white]Pipeline Microbiome Phenotype AI[/bold white]\n"
        "[cyan]Étape 4/5 — Visualisation[/cyan]",
        border_style="blue"
    ))

    otu_raw, otu_clr, metadata, taxa_info, taxa_rank, alpha_div = load_data()

    plot_taxa_composition_barplot(otu_raw, metadata, taxa_info)
    plot_top_taxa_heatmap(otu_clr, metadata, taxa_rank)
    plot_firmicutes_bacteroidetes_ratio(otu_raw, metadata, taxa_info)
    plot_importance_ranking(taxa_rank)

    console.print("\n[bold green]✅ Étape 4 terminée — Toutes les figures générées[/bold green]")
    console.print("   results/figures/ → pcoa_plot.png | diversity_boxplot.png |")
    console.print("                      taxa_barplot.png | taxa_heatmap.png |")
    console.print("                      fb_ratio.png | shap_importance_bar.png | roc_curve.png")


if __name__ == "__main__":
    main()
