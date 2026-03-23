"""
config.py — Configuration centralisée du pipeline Microbiome
"""
from pathlib import Path

# ── Répertoires ───────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent
DATA_DIR    = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR  = RESULTS_DIR / "tables"
REPORTS_DIR = RESULTS_DIR / "reports"

for d in [DATA_DIR, FIGURES_DIR, TABLES_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Dataset ───────────────────────────────────────────────────
STUDY_NAME  = "HMP2 — iHMP (IBD Multi-omics)"
PHENOTYPES  = {
    "CD":      "Maladie de Crohn",
    "UC":      "Rectocolite hémorragique",
    "nonIBD":  "Contrôle sain"
}
# Binarisation : IBD (CD + UC) vs nonIBD
LABEL_MAP   = {"CD": 1, "UC": 1, "nonIBD": 0}
CLASS_NAMES = ["Sain (nonIBD)", "IBD (CD + UC)"]

# ── Préprocessing métagénomique ────────────────────────────────
MIN_PREVALENCE    = 0.05   # Taxon présent dans ≥5% des échantillons
MIN_ABUNDANCE     = 1e-4   # Abondance relative minimale
CLR_PSEUDOCOUNT   = 1e-6   # Pseudocount pour CLR transformation

# ── Machine Learning ──────────────────────────────────────────
TEST_SIZE       = 0.25
RANDOM_STATE    = 42
CV_FOLDS        = 5
N_OPTUNA_TRIALS = 50       # Essais optimisation hyperparamètres

# ── Top taxons ────────────────────────────────────────────────
N_TOP_TAXA      = 25       # Nombre de taxons à reporter

# ── Simulation (fallback si données non disponibles) ──────────
N_SAMPLES_SIM   = 300
N_TAXA_SIM      = 150
SIMULATE        = True    # Forcer la simulation

# ── Anthropic / Gemini ─────────────────────────────────────────────────
CLAUDE_MODEL    = "claude-sonnet-4-20250514"
GEMINI_MODEL    = "gemini-pro"  # Try this model
MAX_TOKENS      = 4096
TEMPERATURE     = 0.3

# ── Visualisation ─────────────────────────────────────────────
PALETTE = {
    "IBD":      "#e74c3c",
    "CD":       "#c0392b",
    "UC":       "#e67e22",
    "nonIBD":   "#2ecc71",
    "neutral":  "#95a5a6",
    "highlight":"#9b59b6"
}
DPI     = 300
FIGSIZE = (10, 7)
