"""
run_pipeline.py — Script maître Microbiome Phenotype AI
Usage :
  python run_pipeline.py              # pipeline complet
  python run_pipeline.py --simulate   # forcer simulation (pas de téléchargement)
  python run_pipeline.py --only-ai    # juste l'interprétation IA
  python run_pipeline.py --skip N     # sauter les N premières étapes
"""

import subprocess, sys, time, argparse
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

console = Console()

STEPS = [
    ("01_load_data.py",           "📥 Chargement données HMP2"),
    ("02_preprocessing.py",       "🔧 Préprocessing métagénomique (CLR, α/β)"),
    ("03_phenotype_classifier.py","🤖 Classificateur XGBoost + SHAP"),
    ("04_visualization.py",       "🎨 Visualisation"),
    ("05_ai_interpretation.py",   "💬 Interprétation IA (Claude)"),
]


def run(script, desc):
    console.rule(f"[bold cyan]{desc}[/bold cyan]")
    t0 = time.time()
    r  = subprocess.run([sys.executable, f"src/{script}"])
    t  = time.time() - t0
    if r.returncode != 0:
        console.print(f"[red bold]✗ Échec — {script}[/red bold]")
        sys.exit(1)
    console.print(f"[green]✓ OK ({t:.1f}s)[/green]\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--only-ai",  action="store_true")
    parser.add_argument("--skip",     type=int, default=0)
    args = parser.parse_args()

    if args.simulate:
        import sys as _sys
        # Injecter la flag dans config
        cfg = Path("src/config.py").read_text()
        cfg = cfg.replace("SIMULATE        = False", "SIMULATE        = True")
        Path("src/config.py").write_text(cfg)
        console.print("[yellow]⚡ Mode simulation activé[/yellow]")

    console.print(Panel.fit(
        "[bold white]🦠 MICROBIOME PHENOTYPE AI[/bold white]\n\n"
        "[cyan]Classification IBD vs Sain par métagénomique 16S[/cyan]\n"
        "[white]XGBoost + SHAP + Claude (Anthropic)[/white]",
        border_style="bold magenta", padding=(1, 3)
    ))

    steps = [STEPS[-1]] if args.only_ai else STEPS[args.skip:]
    t0    = time.time()

    for script, desc in steps:
        run(script, desc)

    elapsed = (time.time() - t0) / 60
    console.print(Panel.fit(
        f"[bold green]✅ Pipeline terminé en {elapsed:.1f} min[/bold green]\n\n"
        "[white]Résultats :[/white]\n"
        "  📄 results/reports/ai_report.md\n"
        "  📊 results/figures/pcoa_plot.png\n"
        "  📊 results/figures/shap_taxa.png\n"
        "  📊 results/figures/taxa_barplot.png\n"
        "  📋 results/tables/taxa_importance.csv",
        border_style="green", padding=(1, 2)
    ))


if __name__ == "__main__":
    main()
