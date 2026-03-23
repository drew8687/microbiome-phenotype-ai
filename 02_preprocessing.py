"""
02_preprocessing.py — Transformations et métriques métagénomiques
==================================================================
Spécificités microbiome :
  - Données compositionnelles → CLR transformation (Aitchison)
  - Filtrage par prévalence et abondance
  - Calcul diversité α (Shannon, Chao1, Simpson)
  - Distances β (Bray-Curtis) pour PCoA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cdist, braycurtis
from scipy.stats import mannwhitneyu
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import *

console = Console()


# ── Transformations compositionnelles ────────────────────────

def clr_transform(df: pd.DataFrame, pseudocount: float = CLR_PSEUDOCOUNT) -> pd.DataFrame:
    """
    Centered Log-Ratio (CLR) transformation — standard pour données microbiome.
    Gère la compositionnalité et les zéros.
    """
    df_pseudo = df + pseudocount
    log_df    = np.log(df_pseudo)
    geom_mean = log_df.mean(axis=1)
    return log_df.subtract(geom_mean, axis=0)


def filter_taxa(otu: pd.DataFrame,
                min_prevalence: float = MIN_PREVALENCE,
                min_abundance:  float = MIN_ABUNDANCE) -> pd.DataFrame:
    """Filtre les taxons rares (faible prévalence ou abondance)."""
    n_initial = otu.shape[1]

    # Filtre prévalence (présent dans ≥ X% des échantillons)
    prevalence = (otu > min_abundance).mean(axis=0)
    mask_prev  = prevalence >= min_prevalence

    # Filtre abondance moyenne
    mean_abund = otu.mean(axis=0)
    mask_abund = mean_abund > min_abundance / 10

    otu_filtered = otu.loc[:, mask_prev & mask_abund]
    console.print(f"   Filtrage taxons : {n_initial} → [bold]{otu_filtered.shape[1]}[/bold] "
                  f"(prévalence ≥{min_prevalence*100:.0f}%)")
    return otu_filtered


# ── Diversité α ───────────────────────────────────────────────

def shannon_entropy(counts: pd.Series) -> float:
    """Indice de diversité de Shannon H'."""
    p = counts[counts > 0]
    p = p / p.sum()
    return -np.sum(p * np.log(p))


def simpson_index(counts: pd.Series) -> float:
    """Indice de dominance de Simpson (1 - D)."""
    p = counts / counts.sum()
    return 1 - np.sum(p ** 2)


def chao1_estimator(counts: pd.Series) -> float:
    """Estimateur de richesse Chao1."""
    s_obs = (counts > 0).sum()
    f1    = (counts == 1).sum()
    f2    = max((counts == 2).sum(), 1)
    return s_obs + (f1 ** 2) / (2 * f2)


def compute_alpha_diversity(otu: pd.DataFrame) -> pd.DataFrame:
    """Calcule les indices de diversité α pour chaque échantillon."""
    console.print("[cyan]   Calcul de la diversité α...[/cyan]")

    alpha = pd.DataFrame({
        "shannon":   otu.apply(shannon_entropy, axis=1),
        "simpson":   otu.apply(simpson_index, axis=1),
        "chao1":     otu.apply(chao1_estimator, axis=1),
        "richness":  (otu > 0).sum(axis=1),
        "evenness":  otu.apply(
            lambda s: shannon_entropy(s) / np.log((s > 0).sum() + 1), axis=1
        )
    })
    return alpha


# ── Diversité β — Bray-Curtis ─────────────────────────────────

def compute_bray_curtis_pcoa(otu: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule la matrice de distances Bray-Curtis et fait une PCoA (MDS).
    Retourne les coordonnées PCoA.
    """
    console.print("[cyan]   Calcul distances Bray-Curtis + PCoA...[/cyan]")

    dist_matrix = cdist(otu.values, otu.values, metric="braycurtis")

    # PCoA via MDS métrique
    mds = MDS(n_components=2, dissimilarity="precomputed",
              random_state=RANDOM_STATE, normalized_stress="auto")
    coords = mds.fit_transform(dist_matrix)

    pcoa_df = pd.DataFrame(
        coords,
        index   = otu.index,
        columns = ["PCoA1", "PCoA2"]
    )
    return pcoa_df, dist_matrix


def test_beta_diversity(dist_matrix: np.ndarray,
                         labels: pd.Series) -> dict:
    """Test PERMANOVA simplifié (distance inter vs intra groupes)."""
    ibd_idx    = np.where(labels == 1)[0]
    normal_idx = np.where(labels == 0)[0]

    inter = dist_matrix[np.ix_(ibd_idx, normal_idx)].mean()
    intra_ibd    = dist_matrix[np.ix_(ibd_idx, ibd_idx)].mean()
    intra_normal = dist_matrix[np.ix_(normal_idx, normal_idx)].mean()

    return {
        "inter_group_distance":       round(inter, 4),
        "intra_IBD_distance":         round(intra_ibd, 4),
        "intra_normal_distance":      round(intra_normal, 4),
        "beta_diversity_ratio":       round(inter / ((intra_ibd + intra_normal) / 2), 4)
    }


def main():
    console.print(Panel.fit(
        "[bold white]Pipeline Microbiome Phenotype AI[/bold white]\n"
        "[cyan]Étape 2/5 — Préprocessing Métagénomique[/cyan]\n"
        "[white]CLR transform | Diversité α/β | Filtrage taxons[/white]",
        border_style="blue"
    ))

    # Chargement
    otu      = pd.read_csv(DATA_DIR / "otu_table_raw.csv", index_col=0)
    metadata = pd.read_csv(DATA_DIR / "metadata.csv", index_col=0)
    taxa_info = pd.read_csv(DATA_DIR / "taxa_info.csv", index_col=0)

    console.print(f"[green]✓[/green] OTU table : {otu.shape}")

    # 1. Filtrage des taxons rares
    otu_filtered = filter_taxa(otu)

    # 2. CLR transformation (pour ML)
    console.print("[cyan]   CLR transformation (Aitchison)...[/cyan]")
    otu_clr = clr_transform(otu_filtered)
    console.print(f"[green]   ✓[/green] CLR appliqué")

    # 3. Diversité α
    alpha_div = compute_alpha_diversity(otu_filtered)
    alpha_div = alpha_div.join(metadata[["diagnosis", "label"]])
    alpha_div.to_csv(TABLES_DIR / "alpha_diversity.csv")

    # Stats diversité α par groupe
    ibd_shannon    = alpha_div[alpha_div["label"] == 1]["shannon"]
    normal_shannon = alpha_div[alpha_div["label"] == 0]["shannon"]
    stat, pval     = mannwhitneyu(ibd_shannon, normal_shannon, alternative="two-sided")

    console.print(f"\n   [bold]Diversité α — Shannon :[/bold]")
    console.print(f"   IBD    : {ibd_shannon.mean():.3f} ± {ibd_shannon.std():.3f}")
    console.print(f"   Sain   : {normal_shannon.mean():.3f} ± {normal_shannon.std():.3f}")
    console.print(f"   Mann-Whitney p = {pval:.4f} {'[red](significatif)[/red]' if pval < 0.05 else ''}")

    # 4. Diversité β
    pcoa_df, dist_matrix = compute_bray_curtis_pcoa(otu_filtered)
    beta_stats = test_beta_diversity(dist_matrix, metadata.loc[otu_filtered.index, "label"])
    pcoa_df    = pcoa_df.join(metadata[["diagnosis", "label"]])

    # 5. Figure diversité α
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Diversité α — IBD vs Contrôles Sains (HMP2)",
                 fontsize=13, fontweight="bold")

    for ax, metric, label in zip(axes,
                                  ["shannon", "chao1", "evenness"],
                                  ["Shannon H'", "Richesse Chao1", "Équitabilité"]):
        data_plot = alpha_div[["label", metric]].copy()
        data_plot["Groupe"] = data_plot["label"].map({1: "IBD", 0: "Sain"})

        sns.violinplot(data=data_plot, x="Groupe", y=metric,
                       palette={"IBD": PALETTE["IBD"], "Sain": PALETTE["nonIBD"]},
                       inner="box", ax=ax)

        _, p = mannwhitneyu(
            data_plot[data_plot["Groupe"] == "IBD"][metric],
            data_plot[data_plot["Groupe"] == "Sain"][metric],
            alternative="two-sided"
        )
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        y_max = data_plot[metric].max()
        ax.annotate(stars, xy=(0.5, 0.92), xycoords="axes fraction",
                    ha="center", fontsize=14,
                    color="black" if stars == "ns" else "#e74c3c")
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "diversity_boxplot.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] Diversité α : results/figures/diversity_boxplot.png")

    # 6. Figure PCoA
    fig, ax = plt.subplots(figsize=(9, 7))
    for group, color, label in [
        (0, PALETTE["nonIBD"], "Sain (nonIBD)"),
        (1, PALETTE["IBD"],    "IBD (CD + UC)")
    ]:
        mask = pcoa_df["label"] == group
        ax.scatter(pcoa_df.loc[mask, "PCoA1"],
                   pcoa_df.loc[mask, "PCoA2"],
                   c=color, alpha=0.7, s=55, label=label, edgecolors="white", linewidth=0.5)

    ax.set_xlabel("PCoA 1 (Bray-Curtis)", fontsize=12)
    ax.set_ylabel("PCoA 2 (Bray-Curtis)", fontsize=12)
    ax.set_title("PCoA — Structure du Microbiome Intestinal\n"
                 f"Distance inter-groupes : {beta_stats['inter_group_distance']:.3f}",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pcoa_plot.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] PCoA : results/figures/pcoa_plot.png")

    # Sauvegarde
    otu_clr.to_csv(DATA_DIR / "otu_clr.csv")
    otu_filtered.to_csv(DATA_DIR / "otu_filtered.csv")
    pcoa_df.to_csv(DATA_DIR / "pcoa_coords.csv")
    pd.DataFrame([beta_stats]).to_csv(TABLES_DIR / "beta_diversity.csv", index=False)

    # Résumé
    tbl = Table(title="Résumé Préprocessing", header_style="bold cyan")
    tbl.add_column("Métrique")
    tbl.add_column("Valeur", style="green", justify="right")
    tbl.add_row("Taxons après filtrage",     str(otu_clr.shape[1]))
    tbl.add_row("Shannon IBD (moy)",         f"{ibd_shannon.mean():.3f}")
    tbl.add_row("Shannon Sain (moy)",        f"{normal_shannon.mean():.3f}")
    tbl.add_row("Dist. inter-groupes (BC)",  str(beta_stats["inter_group_distance"]))
    tbl.add_row("Ratio β-diversité",         str(beta_stats["beta_diversity_ratio"]))
    console.print(tbl)

    console.print("\n[bold green]✅ Étape 2 terminée[/bold green]")


if __name__ == "__main__":
    main()
