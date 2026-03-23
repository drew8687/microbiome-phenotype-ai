# 🦠 Microbiome Phenotype Classifier — AI-Powered Pipeline

> Pipeline Python de métagénomique 16S pour la **prédiction de phénotypes**  
> (IBD vs Sain) à partir de données publiques, avec **interprétation automatisée par Claude**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Bioinformatics](https://img.shields.io/badge/Domain-Metagenomics-green)
![AI](https://img.shields.io/badge/AI-Claude%20Anthropic-purple)
![ML](https://img.shields.io/badge/ML-XGBoost%20%2B%20SHAP-orange)

---

## 🎯 Objectif

Prédire le **phénotype clinique** (Maladie de Crohn / Rectocolite hémorragique vs Sain)
à partir des **profils de composition du microbiome intestinal** (abondance relative des OTUs/ASVs),
puis utiliser **Claude** pour interpréter biologiquement les taxons discriminants.

---

## 🔬 Dataset

| Paramètre | Valeur |
|-----------|--------|
| **Source** | MicrobiomeDB / QIIME2 / ENA |
| **Étude** | HMP2 — Human Microbiome Project 2 (ibdmdb.org) |
| **Données simulées** | Oui (structure réelle HMP2, cohérente avec la littérature) |
| **Cible** | IBD (Crohn + UC) vs Contrôles sains |
| **Features** | Abondances relatives OTUs (16S rRNA V4) |
| **Échantillons** | ~300 selles longitudinales |

> 💡 Le script `01_load_data.py` télécharge les vraies données HMP2 si disponibles,
> et génère un dataset simulé réaliste si l'accès est limité.

---

## 🏗️ Architecture

```
Données microbiome (OTU table)
          │
          ▼
┌─────────────────────┐
│  01_load_data.py    │  ← HMP2 / téléchargement ou simulation
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────┐
│  02_preprocessing.py     │  ← CLR transform, filtrage, diversité α/β
└──────────┬───────────────┘
           │
           ▼
┌────────────────────────────────┐
│  03_phenotype_classifier.py    │  ← XGBoost + LOOCV + SHAP
└──────────┬─────────────────────┘
           │
           ▼
┌──────────────────────────┐
│  04_visualization.py     │  ← PCoA, diversité, importance taxons
└──────────┬───────────────┘
           │
           ▼
┌─────────────────────────────────┐
│  05_ai_interpretation.py        │  ← 🤖 Claude interprète le microbiome
└──────────┬──────────────────────┘
           │
           ▼
   📄 rapport_microbiome_ai.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/TON_PSEUDO/microbiome-phenotype-ai
cd microbiome-phenotype-ai
pip install -r requirements.txt
```

### Clé API Anthropic
```bash
export ANTHROPIC_API_KEY="AIzaSyC20BWlzbhGBKCEG6l1u0GKKCNy8wkkJ74"
# ou créer un fichier .env :
echo "ANTHROPIC_API_KEY=AIzaSyC20BWlzbhGBKCEG6l1u0GKKCNy8wkkJ74" > .env
```

---

## 🚀 Usage

```bash
# Pipeline complet
python run_pipeline.py

# Étape par étape
python src/01_load_data.py
python src/02_preprocessing.py
python src/03_phenotype_classifier.py
python src/04_visualization.py
python src/05_ai_interpretation.py

# Options
python run_pipeline.py --simulate      # Forcer les données simulées
python run_pipeline.py --only-ai       # Juste l'interprétation IA
```

---

## 📊 Résultats

| Fichier | Description |
|---------|-------------|
| `results/tables/taxa_importance.csv` | Taxons discriminants (SHAP) |
| `results/tables/model_metrics.csv` | Métriques classificateur |
| `results/tables/alpha_diversity.csv` | Shannon, Chao1, Simpson |
| `results/figures/pcoa_plot.png` | PCoA (Bray-Curtis) |
| `results/figures/shap_taxa.png` | SHAP — top taxons discriminants |
| `results/figures/diversity_boxplot.png` | Diversité α IBD vs Sain |
| `results/figures/taxa_barplot.png` | Composition relative |
| `results/reports/ai_report.md` | 📄 Rapport généré par Claude |

---

## 🤖 Module IA

Claude reçoit :
- Le top des taxons discriminants + scores SHAP
- Les métriques du classificateur
- Les indices de diversité α (Shannon IBD vs Sain)
- Les ratios Firmicutes/Bacteroidetes

Et produit un rapport structuré :
- Rôle de chaque taxon dans la physiopathologie de l'IBD
- Dysbiose caractéristique : quels genres sont altérés ?
- Lien microbiome–immunité–inflammation
- Biomarqueurs microbiens potentiels
- Pertinence thérapeutique (FMT, probiotiques, prébiotiques)

---

## 📚 Références

- Lloyd-Price J et al. Multi-omics of the gut microbial ecosystem in inflammatory bowel diseases. *Nature* 2019.
- Pasolli E et al. Accessible, curated metagenomic data through ExploreMetagenomics. *Scientific Data* 2017.
- Lundberg SM, Lee S-I. SHAP. *NeurIPS* 2017.

---

*Python 3.10+ | XGBoost | SHAP | scikit-bio | Anthropic SDK*
