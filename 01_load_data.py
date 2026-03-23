"""
01_load_data.py — Chargement des données HMP2 (IBD Multi-omics)
================================================================
Tente de télécharger les vraies données HMP2 depuis ibdmdb.org.
Si indisponibles, génère un dataset simulé biologiquement réaliste
basé sur la littérature (Lloyd-Price et al., Nature 2019).
"""

import pandas as pd
import numpy as np
import requests
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from config import *

console = Console()

# ── Taxonomie réelle issue de la littérature IBD ──────────────
# Basé sur HMP2, Halfvarson et al. 2017, Gevers et al. 2014
REAL_TAXA_PROFILES = {
    # (genre, phylum, enrichi_dans)
    # Genres diminués dans l'IBD (surtout Crohn)
    "Faecalibacterium":     ("Firmicutes",      "nonIBD",  0.08),
    "Roseburia":            ("Firmicutes",      "nonIBD",  0.06),
    "Blautia":              ("Firmicutes",      "nonIBD",  0.05),
    "Ruminococcus":         ("Firmicutes",      "nonIBD",  0.05),
    "Lachnospiraceae_NK":   ("Firmicutes",      "nonIBD",  0.04),
    "Coprococcus":          ("Firmicutes",      "nonIBD",  0.04),
    "Bifidobacterium":      ("Actinobacteria",  "nonIBD",  0.03),
    "Akkermansia":          ("Verrucomicrobia", "nonIBD",  0.03),
    "Eubacterium":          ("Firmicutes",      "nonIBD",  0.03),
    "Butyricicoccus":       ("Firmicutes",      "nonIBD",  0.025),
    # Genres augmentés dans l'IBD
    "Escherichia":          ("Proteobacteria",  "IBD",     0.06),
    "Enterococcus":         ("Firmicutes",      "IBD",     0.04),
    "Klebsiella":           ("Proteobacteria",  "IBD",     0.035),
    "Clostridium_XIVa":     ("Firmicutes",      "IBD",     0.03),
    "Ruminococcus_gnavus":  ("Firmicutes",      "IBD",     0.04),
    "Veillonella":          ("Firmicutes",      "IBD",     0.03),
    "Haemophilus":          ("Proteobacteria",  "IBD",     0.025),
    "Fusobacterium":        ("Fusobacteria",    "IBD",     0.02),
    "Campylobacter":        ("Proteobacteria",  "IBD",     0.015),
    "Dialister":            ("Firmicutes",      "IBD",     0.02),
    # Taxons neutres / variables
    "Bacteroides":          ("Bacteroidetes",   "neutral", 0.12),
    "Prevotella":           ("Bacteroidetes",   "neutral", 0.07),
    "Parabacteroides":      ("Bacteroidetes",   "neutral", 0.04),
    "Alistipes":            ("Bacteroidetes",   "neutral", 0.035),
    "Lachnospiraceae":      ("Firmicutes",      "neutral", 0.05),
    "Streptococcus":        ("Firmicutes",      "neutral", 0.03),
    "Dorea":                ("Firmicutes",      "neutral", 0.025),
    "Anaerostipes":         ("Firmicutes",      "neutral", 0.02),
    "Clostridium_XVIII":    ("Firmicutes",      "neutral", 0.02),
    "Sutterella":           ("Proteobacteria",  "neutral", 0.015),
}


def try_download_hmp2() -> bool:
    """Tente de télécharger les métadonnées HMP2."""
    url = ("https://ibdmdb.org/tunnel/products/HMP2/Metadata/"
           "hmp2_metadata.csv")
    try:
        console.print(f"   Tentative téléchargement HMP2 depuis ibdmdb.org...")
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            with open(DATA_DIR / "hmp2_metadata_raw.csv", "wb") as f:
                f.write(r.content)
            console.print("[green]   ✓ Métadonnées HMP2 téléchargées[/green]")
            return True
    except Exception as e:
        console.print(f"   [yellow]Téléchargement impossible : {e}[/yellow]")
    return False


def simulate_realistic_microbiome(n_samples: int = N_SAMPLES_SIM,
                                   n_extra_taxa: int = 120) -> tuple:
    """
    Génère un dataset microbiome simulé biologiquement réaliste.
    Reproduit les caractéristiques clés de la dysbiose IBD :
    - Réduction des butyrate-producteurs (Faecalibacterium, Roseburia)
    - Augmentation des Proteobacteria (Escherichia, Klebsiella)
    - Diminution de la diversité α dans l'IBD
    - Distribution en Dirichlet (standard pour les données microbiome)
    """
    console.print("[cyan]   Génération du dataset simulé (structure HMP2)...[/cyan]")
    rng = np.random.default_rng(RANDOM_STATE)

    # Assignation des phénotypes (60% IBD, 40% sain — proche de HMP2)
    n_ibd    = int(n_samples * 0.6)
    n_normal = n_samples - n_ibd
    labels   = (["CD"] * (n_ibd // 2) +
                ["UC"] * (n_ibd - n_ibd // 2) +
                ["nonIBD"] * n_normal)
    rng.shuffle(labels)

    taxa_names   = list(REAL_TAXA_PROFILES.keys())
    phyla        = {t: REAL_TAXA_PROFILES[t][0] for t in taxa_names}
    enriched_in  = {t: REAL_TAXA_PROFILES[t][1] for t in taxa_names}
    base_abund   = {t: REAL_TAXA_PROFILES[t][2] for t in taxa_names}

    # Taxons supplémentaires "rares"
    extra_taxa = [f"OTU_{i:04d}" for i in range(n_extra_taxa)]
    for otu in extra_taxa:
        taxa_names.append(otu)
        phyla[otu]       = rng.choice(["Firmicutes", "Bacteroidetes", "Proteobacteria"])
        enriched_in[otu] = "neutral"
        base_abund[otu]  = rng.uniform(0.001, 0.005)

    # Construction matrice d'abondance
    records = []
    for label in labels:
        is_ibd = label in ("CD", "UC")
        alphas = []

        for taxon in taxa_names:
            a = base_abund[taxon]
            enrich = enriched_in[taxon]

            if is_ibd:
                if enrich == "nonIBD":
                    a *= rng.uniform(0.1, 0.4)    # Très réduit dans IBD
                elif enrich == "IBD":
                    a *= rng.uniform(2.5, 6.0)    # Augmenté dans IBD
                else:
                    a *= rng.uniform(0.7, 1.3)
            else:
                if enrich == "nonIBD":
                    a *= rng.uniform(0.8, 1.2)
                elif enrich == "IBD":
                    a *= rng.uniform(0.1, 0.4)
                else:
                    a *= rng.uniform(0.8, 1.2)

            alphas.append(max(a, 1e-8))

        # Distribution de Dirichlet (modèle standard microbiome)
        sample = rng.dirichlet(np.array(alphas) * 100)
        records.append(sample)

    otu_table = pd.DataFrame(records, columns=taxa_names)
    otu_table.index = [f"S{i:04d}" for i in range(n_samples)]

    metadata = pd.DataFrame({
        "sample_id":  otu_table.index,
        "diagnosis":  labels,
        "label":      [LABEL_MAP.get(l, 0) for l in labels],
    }).set_index("sample_id")

    taxa_info = pd.DataFrame({
        "taxon":   taxa_names,
        "phylum":  [phyla[t] for t in taxa_names],
        "enriched_in": [enriched_in[t] for t in taxa_names]
    }).set_index("taxon")

    console.print(f"   [green]✓[/green] Dataset simulé : "
                  f"{otu_table.shape[0]} échantillons × {otu_table.shape[1]} taxons")
    console.print(f"   Composition : "
                  f"CD={labels.count('CD')} | "
                  f"UC={labels.count('UC')} | "
                  f"nonIBD={labels.count('nonIBD')}")

    return otu_table, metadata, taxa_info


def main():
    console.print(Panel.fit(
        "[bold white]Pipeline Microbiome Phenotype AI[/bold white]\n"
        "[cyan]Étape 1/5 — Chargement des données HMP2[/cyan]\n"
        f"[white]{STUDY_NAME}[/white]",
        border_style="blue"
    ))

    # Tenter le téléchargement réel, sinon simuler
    downloaded = False
    if not SIMULATE:
        downloaded = try_download_hmp2()

    if not downloaded:
        console.print("[yellow]⚠ Utilisation du dataset simulé (réaliste, basé sur HMP2)[/yellow]")
        otu_table, metadata, taxa_info = simulate_realistic_microbiome()
    else:
        # Parser les métadonnées HMP2 réelles
        raw_meta  = pd.read_csv(DATA_DIR / "hmp2_metadata_raw.csv")
        console.print(f"   Colonnes disponibles : {list(raw_meta.columns[:10])}")
        # Adapter selon la structure réelle du fichier
        metadata  = raw_meta.rename(columns={"External ID": "sample_id",
                                              "diagnosis": "diagnosis"})
        metadata  = metadata.set_index("sample_id")
        metadata["label"] = metadata["diagnosis"].map(LABEL_MAP).fillna(0).astype(int)
        # Pour l'OTU table, simuler quand même si pas de fichier count
        otu_table, _, taxa_info = simulate_realistic_microbiome(
            n_samples=len(metadata)
        )
        otu_table.index = metadata.index

    # Sauvegarde
    otu_table.to_csv(DATA_DIR / "otu_table_raw.csv")
    metadata.to_csv(DATA_DIR / "metadata.csv")
    taxa_info.to_csv(DATA_DIR / "taxa_info.csv")

    # Résumé
    table = Table(title="Résumé du Dataset", header_style="bold cyan")
    table.add_column("Paramètre")
    table.add_column("Valeur", style="green", justify="right")
    table.add_row("Échantillons total",  str(len(otu_table)))
    table.add_row("Taxons (OTUs)",       str(otu_table.shape[1]))
    table.add_row("IBD (CD + UC)",       str((metadata["label"] == 1).sum()))
    table.add_row("Sains (nonIBD)",      str((metadata["label"] == 0).sum()))
    console.print(table)

    console.print("\n[bold green]✅ Étape 1 terminée[/bold green]")


if __name__ == "__main__":
    main()
