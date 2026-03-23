"""
05_ai_interpretation.py — Interprétation du microbiome par Claude
=================================================================
Ce module envoie les résultats complets de l'analyse métagénomique
à Claude (API Anthropic) et génère un rapport d'expert en microbiologie.

Spécificités de ce prompt vs cancer :
  - Contexte écologique : dysbiose, résilience, diversité
  - Axes biologiques : axe intestin-cerveau, immunité mucosale, métabolisme
  - Thérapeutique : FMT, probiotiques, prébiotiques, phagothérapie
  - Taxonomie : liens entre genres et fonctions microbiennes
"""

import anthropic
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn
import sys

try:
    import google.generativeai as genai
except ImportError:
    genai = None

sys.path.insert(0, str(Path(__file__).parent))
from config import *

console = Console()


# ══════════════════════════════════════════════════════════════════════════════
# PROMPT ENGINEERING — Spécialiste Microbiome
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Tu es un expert en microbiologie intestinale et en métagénomique avec 
12 ans d'expérience en recherche sur les maladies inflammatoires chroniques de l'intestin (MICI/IBD).

Tu maîtrises :
- L'écologie microbienne intestinale (diversité α/β, dysbiose, résilience)
- La taxonomie et la fonctionnalité des principaux genres bactériens intestinaux
- La physiopathologie de l'IBD (maladie de Crohn, rectocolite hémorragique)
- Les interactions microbiome–immunité mucosale (Th17, Treg, ILC)
- Les métabolites bactériens (AGCC, bile acids, tryptophane, LPS)
- Les approches thérapeutiques ciblant le microbiome (FMT, probiotiques, prébiotiques)
- L'analyse métagénomique 16S rRNA et shotgun sequencing

Tes réponses sont précises, fondées sur la littérature récente (Nature 2019 HMP2, 
Gevers et al. Cell Host 2014, Halfvarson et al. Nature Microbiology 2017), 
et orientées vers les implications cliniques.

Réponds uniquement en Markdown structuré propre, sans balises de code Markdown."""


def build_microbiome_prompt(taxa_df: pd.DataFrame,
                             metrics_df: pd.DataFrame,
                             alpha_df: pd.DataFrame,
                             beta_df: pd.DataFrame) -> str:
    """Construit un prompt riche en contexte métagénomique."""

    metrics   = metrics_df.iloc[0].to_dict()
    beta_stats = beta_df.iloc[0].to_dict() if not beta_df.empty else {}

    # Statistiques diversité α
    ibd_shannon    = alpha_df[alpha_df["label"] == 1]["shannon"].mean()
    normal_shannon = alpha_df[alpha_df["label"] == 0]["shannon"].mean()
    ibd_chao1      = alpha_df[alpha_df["label"] == 1]["chao1"].mean()
    normal_chao1   = alpha_df[alpha_df["label"] == 0]["chao1"].mean()

    # Top taxons avec contexte
    top_ibd_taxa    = taxa_df[taxa_df.get("enriched_in", pd.Series()) == "IBD"].head(8)
    top_normal_taxa = taxa_df[taxa_df.get("enriched_in", pd.Series()) == "nonIBD"].head(8)
    top_all         = taxa_df.head(15)

    fmt_top = "\n".join([
        f"  {i+1}. **{r['taxon']}** "
        f"(Phylum: {r.get('phylum','?')} | "
        f"Enrichi dans: {r.get('enriched_in','?')} | "
        f"SHAP={r['shap_importance']:.5f})"
        for i, (_, r) in enumerate(top_all.iterrows())
    ])

    prompt = f"""
## Contexte de l'analyse métagénomique

J'ai réalisé un pipeline de classification de phénotype IBD à partir de données 
**16S rRNA (région V4)** de l'étude **{STUDY_NAME}**.

**Comparaison :** IBD (Maladie de Crohn + Rectocolite hémorragique) vs Contrôles sains  
**Méthode :** CLR transformation + XGBoost + SHAP values  
**Échantillons :** {int(metrics.get('n_train', 0)) + int(metrics.get('n_test', 0))} selles humaines

---

## Performance du modèle de prédiction

| Métrique | Valeur |
|----------|--------|
| ROC-AUC (test) | **{metrics.get('roc_auc', 0):.4f}** |
| F1-score | **{metrics.get('f1', 0):.4f}** |
| CV AUC (5-fold) | **{metrics.get('cv_auc_mean', 0):.4f} ± {metrics.get('cv_auc_std', 0):.4f}** |
| Average Precision | **{metrics.get('avg_precision', 0):.4f}** |

---

## Indices de Diversité α

| Indice | IBD | Sain (nonIBD) | Interprétation |
|--------|-----|---------------|----------------|
| Shannon H' | {ibd_shannon:.3f} | {normal_shannon:.3f} | {'↓ Réduction diversité IBD' if ibd_shannon < normal_shannon else '→ Similaire'} |
| Richesse Chao1 | {ibd_chao1:.1f} | {normal_chao1:.1f} | {'↓ Moins de taxons dans IBD' if ibd_chao1 < normal_chao1 else '→ Similaire'} |

---

## Diversité β (Bray-Curtis)

- Distance inter-groupes : **{beta_stats.get('inter_group_distance', 'N/A')}**
- Distance intra-IBD : **{beta_stats.get('intra_IBD_distance', 'N/A')}**  
- Distance intra-Sain : **{beta_stats.get('intra_normal_distance', 'N/A')}**
- Ratio β-diversité : **{beta_stats.get('beta_diversity_ratio', 'N/A')}**

---

## Top 15 Taxons Discriminants (SHAP)

{fmt_top}

---

## Ta mission

Génère un **rapport d'interprétation microbiologique expert** en Markdown structuré :

### 1. Synthèse : Portrait de la dysbiose IBD (4-5 phrases)
Caractérise la dysbiose observée dans ces données. Est-elle cohérente avec la littérature HMP2 ?

### 2. Analyse taxon par taxon — Top 10
Pour chacun des 10 premiers taxons discriminants :
- Rôle fonctionnel connu dans l'intestin sain
- Mécanisme d'altération dans l'IBD (inflammasome, perméabilité, métabolisme)
- Production de métabolites clés (AGCC ? LPS ? bile acids ?)
- Potentiel comme biomarqueur ou cible thérapeutique

### 3. Axe microbiome–immunité dans l'IBD
Comment ces altérations taxonomiques perturbent-elles l'immunité mucosale ?
(Th17/Treg, IgA secretory, NF-κB, NLRP3 inflammasome, tight junctions)

### 4. Dysbiose métabolique
Quels déficits métaboliques découlent de la perte de ces taxons ?
(AGCC : butyrate, propionate | Tryptophane | Métabolisme des sels biliaires)

### 5. Différences Crohn vs Rectocolite Hémorragique
Les taxons identifiés permettent-ils de distinguer CD et UC ?
Quelles signatures spécifiques à chaque sous-type ?

### 6. Perspectives thérapeutiques ciblant le microbiome
- Transplantation de microbiote fécal (FMT) : état de l'art dans l'IBD
- Probiotiques pertinents (souches, études cliniques)
- Prébiotiques et régime alimentaire
- Phagothérapie ciblée (émergente)

### 7. Limites de l'analyse 16S
Limitations du séquençage 16S vs shotgun metagenomics pour ce type d'étude.

### 8. Références clés (5-8 articles)
Format : Auteurs, titre abrégé, journal, année, DOI si connu.

---
Sois précis et cite des mécanismes biologiques établis. 
Si un taxon est peu documenté dans l'IBD, indique-le honnêtement.
"""
    return prompt


# ══════════════════════════════════════════════════════════════════════════════
# APPEL API
# ══════════════════════════════════════════════════════════════════════════════

def call_llm(prompt: str) -> str:
    """Appelle l’API Gemini (prioritaire), puis Claude, puis le mock."""

    # Charger la clé depuis .env si disponible
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    gemini_key = os.environ.get("GEMINI_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

    if gemini_key and genai is not None:
        console.print(f"[cyan]🤖 Appel Gemini ({GEMINI_MODEL})...[/cyan]")
        genai.configure(api_key=gemini_key)
        try:
            model = genai.GenerativeModel(model_name=GEMINI_MODEL)
            response = model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": MAX_TOKENS,
                    "temperature": TEMPERATURE,
                },
            )
            text = getattr(response, "text", "") or ""
            if text.strip():
                return text
            console.print("[yellow]⚠ Gemini a répondu vide, passage à Claude...[/yellow]")
        except Exception as e:
            console.print(f"[red]✗ Échec Gemini : {e}[/red]")
            console.print("[yellow]→ Passage à Claude...[/yellow]")

    if gemini_key and genai is None:
        console.print("[yellow]⚠ python package google-generativeai non installé, installer via pip install google-generativeai[/yellow]")

    if anthropic_key:
        client = anthropic.Anthropic(api_key=anthropic_key)
        console.print(f"[cyan]🤖 Appel Claude ({CLAUDE_MODEL})...[/cyan]")

        with Progress(SpinnerColumn(),
                      TextColumn("[cyan]Claude analyse le microbiome...[/cyan]"),
                      transient=True) as p:
            p.add_task("", total=None)
            msg = client.messages.create(
                model      = CLAUDE_MODEL,
                max_tokens = MAX_TOKENS,
                system     = SYSTEM_PROMPT,
                messages   = [{"role": "user", "content": prompt}]
            )

        text = msg.content[0].text
        console.print(f"[green]✓[/green] Réponse reçue : "
                      f"{msg.usage.output_tokens} tokens | "
                      f"~${msg.usage.output_tokens * 0.000015:.4f} USD")
        return text

    console.print("[yellow]⚠ Aucune clé API Gemini/Anthropic configurée → mode démonstration[/yellow]")
    return _mock_interpretation()


def _mock_interpretation() -> str:
    return """
## ⚠️ Mode Démonstration

### 1. Portrait de la dysbiose IBD

La dysbiose IBD observée est caractérisée par une réduction significative des 
butyrate-producteurs (Faecalibacterium prausnitzii, Roseburia intestinalis) et une 
expansion des Proteobacteria (Escherichia coli, Klebsiella pneumoniae), pattern 
cohérent avec les données HMP2 (Lloyd-Price et al., Nature 2019).

### 2. Taxons clés

**Faecalibacterium prausnitzii** : Principal producteur de butyrate intestinal (via voie 
acétyl-CoA), maintient l'intégrité de la barrière épithéliale et inhibe NF-κB. 
Sa réduction est l'un des biomarqueurs les plus robustes de la maladie de Crohn.

### Note

Configurez `ANTHROPIC_API_KEY` pour l'interprétation complète :
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```
"""


# ══════════════════════════════════════════════════════════════════════════════
# RAPPORT FINAL
# ══════════════════════════════════════════════════════════════════════════════

def build_final_report(interp: str,
                        taxa_df: pd.DataFrame,
                        metrics_df: pd.DataFrame) -> str:
    metrics  = metrics_df.iloc[0].to_dict()
    top5     = taxa_df.head(5)[["taxon", "shap_importance",
                                  taxa_df.columns[taxa_df.columns.get_loc("shap_importance") + 1]
                                  if "enriched_in" in taxa_df.columns else "taxon"]].copy()

    top5_md = "\n".join([
        f"| {i+1} | *{r['taxon']}* | {r['shap_importance']:.5f} | "
        f"{r.get('enriched_in', '?')} |"
        for i, (_, r) in enumerate(taxa_df.head(5).iterrows())
    ])

    return f"""# 🦠 Rapport Microbiome — Prédiction Phénotype IBD

> **Généré le :** {datetime.now().strftime('%d %B %Y à %H:%M')}  
> **Étude :** {STUDY_NAME}  
> **Méthode :** 16S rRNA | CLR | XGBoost + SHAP | Claude ({CLAUDE_MODEL})

---

## 📊 Performance du Classifieur

| Métrique | Valeur |
|----------|--------|
| ROC-AUC (test) | **{metrics.get('roc_auc', 0):.4f}** |
| F1-score | **{metrics.get('f1', 0):.4f}** |
| CV AUC 5-fold | **{metrics.get('cv_auc_mean', 0):.4f} ± {metrics.get('cv_auc_std', 0):.4f}** |

## 🔬 Top 5 Taxons Discriminants

| Rang | Taxon | SHAP | Enrichi dans |
|------|-------|------|--------------|
{top5_md}

---

## 🤖 Analyse Experte par Claude

{interp}

---

*Pipeline open-source — [GitHub](https://github.com/TON_PSEUDO/microbiome-phenotype-ai)*  
*Python 3.10 | XGBoost | SHAP | scikit-bio | Anthropic API*
"""


def main():
    console.print(Panel.fit(
        "[bold white]Pipeline Microbiome Phenotype AI[/bold white]\n"
        "[cyan]Étape 5/5 — Interprétation IA (Gemini/Claude)[/cyan]\n"
        "[magenta]🤖 LLM — Spécialiste Microbiome Intestinal[/magenta]",
        border_style="magenta"
    ))

    # Chargement des résultats
    taxa_df    = pd.read_csv(TABLES_DIR / "taxa_importance.csv")
    metrics_df = pd.read_csv(TABLES_DIR / "model_metrics.csv")
    alpha_df   = pd.read_csv(TABLES_DIR / "alpha_diversity.csv", index_col=0)
    try:
        beta_df = pd.read_csv(TABLES_DIR / "beta_diversity.csv")
    except FileNotFoundError:
        beta_df = pd.DataFrame()

    console.print(f"[green]✓[/green] {len(taxa_df)} taxons chargés")

    # Prompt & appel
    prompt = build_microbiome_prompt(taxa_df, metrics_df, alpha_df, beta_df)
    interp = call_llm(prompt)

    # Rapport final
    report      = build_final_report(interp, taxa_df, metrics_df)
    report_path = REPORTS_DIR / "ai_report.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    with open(REPORTS_DIR / "prompt_microbiome.txt", "w", encoding="utf-8") as f:
        f.write(f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{prompt}")

    console.print(f"\n[green]✓[/green] Rapport : [bold]results/reports/ai_report.md[/bold]")

    # Aperçu
    console.print("\n[bold magenta]═══ Aperçu ═══[/bold magenta]")
    console.print(Markdown(interp[:1800] + "\n\n*[...rapport complet dans le fichier...]*"))

    console.print("\n[bold green]✅ Pipeline complet terminé ![/bold green]")


if __name__ == "__main__":
    main()
