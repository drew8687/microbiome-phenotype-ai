"""
03_phenotype_classifier.py — XGBoost + Optuna + SHAP
=====================================================
Classifie IBD vs Sain à partir du profil de microbiome (CLR).
Pipeline :
  1. Optimisation hyperparamètres (Optuna)
  2. Validation croisée stratifiée (5-fold)
  3. SHAP values pour identifier les taxons discriminants
  4. Export du classement des taxons avec contexte phylogénétique
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import optuna
import warnings
from xgboost import XGBClassifier
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                      train_test_split)
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score,
                              roc_curve, confusion_matrix,
                              classification_report, average_precision_score)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import sys

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, str(Path(__file__).parent))
from config import *

console = Console()


def load_data():
    otu_clr   = pd.read_csv(DATA_DIR / "otu_clr.csv", index_col=0)
    metadata  = pd.read_csv(DATA_DIR / "metadata.csv", index_col=0)
    taxa_info = pd.read_csv(DATA_DIR / "taxa_info.csv", index_col=0)

    common = otu_clr.index.intersection(metadata.index)
    X = otu_clr.loc[common].fillna(0)
    y = metadata.loc[common, "label"]

    console.print(f"[green]✓[/green] X : {X.shape} | IBD={y.sum()} Sain={len(y)-y.sum()}")
    return X, y, taxa_info


def optimize_xgboost(X_train, y_train, n_trials: int = N_OPTUNA_TRIALS) -> dict:
    """Optimisation des hyperparamètres XGBoost avec Optuna."""
    console.print(f"[cyan]   Optimisation Optuna ({n_trials} essais)...[/cyan]")

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 500),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "scale_pos_weight":  (y_train == 0).sum() / max((y_train == 1).sum(), 1),
            "eval_metric":       "auc",
            "use_label_encoder": False,
            "random_state":      RANDOM_STATE,
            "n_jobs":            -1
        }
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            xgb = XGBClassifier(**params, verbosity=0)
            xgb.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            prob = xgb.predict_proba(X_train.iloc[val_idx])[:, 1]
            scores.append(roc_auc_score(y_train.iloc[val_idx], prob))
        return np.mean(scores)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    console.print(f"   [green]✓[/green] Meilleur AUC Optuna : {study.best_value:.4f}")
    return study.best_params


def train_and_evaluate(X: pd.DataFrame, y: pd.Series,
                        best_params: dict) -> tuple:
    """Entraîne le modèle final avec CV stratifiée."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # SMOTE pour équilibrer les classes si nécessaire
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # Modèle final
    best_params.update({
        "eval_metric":       "auc",
        "use_label_encoder": False,
        "random_state":      RANDOM_STATE,
        "n_jobs":            -1,
        "verbosity":         0
    })
    xgb = XGBClassifier(**best_params)

    # Cross-validation sur train
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        xgb, X_train_bal, y_train_bal, cv=cv,
        scoring=["roc_auc", "f1", "accuracy"], n_jobs=-1
    )

    # Entraînement final
    xgb.fit(X_train_bal, y_train_bal)
    y_pred       = xgb.predict(X_test)
    y_proba      = xgb.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":      accuracy_score(y_test, y_pred),
        "roc_auc":       roc_auc_score(y_test, y_proba),
        "f1":            f1_score(y_test, y_pred),
        "avg_precision": average_precision_score(y_test, y_proba),
        "cv_auc_mean":   cv_results["test_roc_auc"].mean(),
        "cv_auc_std":    cv_results["test_roc_auc"].std(),
        "cv_f1_mean":    cv_results["test_f1"].mean(),
        "n_train":       len(X_train),
        "n_test":        len(X_test)
    }

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    _plot_roc(fpr, tpr, metrics["roc_auc"])

    # Rapport de classification
    console.print("\n[bold]Rapport de classification :[/bold]")
    console.print(classification_report(
        y_test, y_pred,
        target_names=CLASS_NAMES
    ))

    return xgb, X_train_bal, X_test, y_test, metrics


def _plot_roc(fpr, tpr, auc_val):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=PALETTE["IBD"], lw=2.5,
            label=f"XGBoost (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1.5)
    ax.fill_between(fpr, tpr, alpha=0.08, color=PALETTE["IBD"])
    ax.set_xlabel("Taux de Faux Positifs", fontsize=12)
    ax.set_ylabel("Taux de Vrais Positifs", fontsize=12)
    ax.set_title("Courbe ROC — Prédiction Phénotype IBD\n"
                 "XGBoost + CLR-transformed 16S rRNA", fontsize=12, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] Courbe ROC : results/figures/roc_curve.png")


def compute_shap_taxa(model, X_train, X_test,
                       taxa_info: pd.DataFrame) -> pd.DataFrame:
    """SHAP values → classement des taxons discriminants."""
    console.print("[cyan]   Calcul SHAP values (taxons discriminants)...[/cyan]")

    explainer    = shap.TreeExplainer(model)
    shap_values  = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        shap_mat = shap_values[1]
    else:
        shap_mat = shap_values

    mean_shap = np.abs(shap_mat).mean(axis=0)

    # DataFrame résultats
    taxa_df = pd.DataFrame({
        "taxon":            X_test.columns,
        "shap_importance":  mean_shap,
        "xgb_importance":   model.feature_importances_
    }).sort_values("shap_importance", ascending=False)

    # Joindre info taxonomique
    if taxa_info is not None:
        taxa_df = taxa_df.merge(
            taxa_info.reset_index()[["taxon", "phylum", "enriched_in"]],
            on="taxon", how="left"
        )
        taxa_df["enriched_in"] = taxa_df["enriched_in"].fillna("unknown")

    # SHAP Summary plot
    plt.figure(figsize=(10, 9))
    shap.summary_plot(shap_mat, X_test, plot_type="dot",
                      max_display=20, show=False)
    plt.title("SHAP Values — Taxons Discriminants IBD vs Sain\n"
              "(Rouge = associé à IBD | Bleu = associé à la santé)",
              fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_taxa.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    console.print(f"[green]✓[/green] SHAP plot : results/figures/shap_taxa.png")

    return taxa_df, shap_mat


def main():
    console.print(Panel.fit(
        "[bold white]Pipeline Microbiome Phenotype AI[/bold white]\n"
        "[cyan]Étape 3/5 — Classificateur de Phénotype IBD[/cyan]\n"
        "[white]XGBoost + Optuna + SHAP[/white]",
        border_style="blue"
    ))

    X, y, taxa_info = load_data()

    # Optimisation
    best_params = optimize_xgboost(X, y, n_trials=N_OPTUNA_TRIALS)

    # Entraînement & évaluation
    console.print("[cyan]   Entraînement du modèle final...[/cyan]")
    model, X_tr, X_te, y_te, metrics = train_and_evaluate(X, y, best_params)

    # SHAP
    taxa_ranked, shap_mat = compute_shap_taxa(model, X_tr, X_te, taxa_info)

    # Sauvegarde
    taxa_ranked.to_csv(TABLES_DIR / "taxa_importance.csv", index=False)
    pd.DataFrame([metrics]).to_csv(TABLES_DIR / "model_metrics.csv", index=False)
    joblib.dump(model, DATA_DIR / "xgb_model.pkl")

    # Résumé métriques
    tbl = Table(title="Métriques XGBoost", header_style="bold cyan")
    tbl.add_column("Métrique")
    tbl.add_column("Valeur", style="green", justify="right")
    tbl.add_row("Accuracy",           f"{metrics['accuracy']:.4f}")
    tbl.add_row("ROC-AUC (test)",     f"{metrics['roc_auc']:.4f}")
    tbl.add_row("F1-score",           f"{metrics['f1']:.4f}")
    tbl.add_row("Avg Precision",      f"{metrics['avg_precision']:.4f}")
    tbl.add_row("CV AUC (5-fold)",    f"{metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")
    console.print(tbl)

    # Top 10 taxons
    console.print("\n[bold]Top 10 taxons discriminants :[/bold]")
    top_tbl = Table(header_style="bold magenta")
    top_tbl.add_column("Rang",    justify="center", style="cyan")
    top_tbl.add_column("Taxon",   style="white bold")
    top_tbl.add_column("Phylum",  style="yellow")
    top_tbl.add_column("Enrichi dans", style="red")
    top_tbl.add_column("SHAP",    justify="right", style="green")

    for i, row in taxa_ranked.head(10).iterrows():
        enrich = str(row.get("enriched_in", "?"))
        color  = "red" if enrich == "IBD" else "green" if enrich == "nonIBD" else "white"
        top_tbl.add_row(
            str(i + 1),
            row["taxon"],
            str(row.get("phylum", "?")),
            f"[{color}]{enrich}[/{color}]",
            f"{row['shap_importance']:.5f}"
        )
    console.print(top_tbl)

    console.print("\n[bold green]✅ Étape 3 terminée[/bold green]")


if __name__ == "__main__":
    main()
