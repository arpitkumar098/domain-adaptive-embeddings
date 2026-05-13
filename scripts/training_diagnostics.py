"""
Training Diagnostics & Visualization
=======================================
Extracts training metrics and generates diagnostic plots.

Shows:
- Validation NDCG@k over training steps (convergence)
- Accuracy/Recall progression
- Per-epoch metric comparison

Usage:
    python scripts/training_diagnostics.py
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table

console = Console()


def load_training_eval_log(model_dir: str) -> list[dict]:
    """Load the sentence-transformers evaluation CSV from training."""
    eval_dir = Path(model_dir) / "eval"
    csv_files = list(eval_dir.glob("*.csv"))
    if not csv_files:
        return []

    rows = []
    with open(csv_files[0], "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {}
            for k, v in row.items():
                try:
                    clean[k.strip()] = float(v)
                except (ValueError, TypeError):
                    clean[k.strip()] = v
            rows.append(clean)
    return rows


def print_convergence_table(rows: list[dict]):
    """Print training convergence metrics as a table."""
    table = Table(title="Training Convergence (Validation Metrics per Epoch)")
    table.add_column("Epoch", style="bold", justify="center")
    table.add_column("Step", justify="center")
    table.add_column("NDCG@10", style="green", justify="right")
    table.add_column("MRR@10", style="green", justify="right")
    table.add_column("Recall@1", justify="right")
    table.add_column("Recall@5", justify="right")
    table.add_column("Recall@10", justify="right")
    table.add_column("Precision@1", justify="right")

    for row in rows:
        table.add_row(
            str(int(row.get("epoch", 0))),
            str(int(row.get("steps", 0))),
            f"{row.get('cosine-NDCG@10', 0):.4f}",
            f"{row.get('cosine-MRR@10', 0):.4f}",
            f"{row.get('cosine-Recall@1', 0):.4f}",
            f"{row.get('cosine-Recall@5', 0):.4f}",
            f"{row.get('cosine-Recall@10', 0):.4f}",
            f"{row.get('cosine-Precision@1', 0):.4f}",
        )

    console.print(table)


def analyze_convergence(rows: list[dict]) -> dict:
    """Analyze training convergence and produce diagnostics."""
    if not rows:
        return {"status": "no_data"}

    ndcg_values = [r.get("cosine-NDCG@10", 0) for r in rows]
    mrr_values = [r.get("cosine-MRR@10", 0) for r in rows]

    analysis = {
        "total_epochs": len(rows),
        "total_steps": int(rows[-1].get("steps", 0)),
        "ndcg10": {
            "epoch_1": round(ndcg_values[0], 4) if len(ndcg_values) > 0 else None,
            "final": round(ndcg_values[-1], 4),
            "best": round(max(ndcg_values), 4),
            "best_epoch": ndcg_values.index(max(ndcg_values)) + 1,
            "delta_first_to_last": round(ndcg_values[-1] - ndcg_values[0], 4),
        },
        "mrr10": {
            "epoch_1": round(mrr_values[0], 4) if len(mrr_values) > 0 else None,
            "final": round(mrr_values[-1], 4),
        },
        "convergence_diagnosis": "",
    }

    # Diagnose convergence
    delta = ndcg_values[-1] - ndcg_values[0]
    if len(ndcg_values) >= 2 and ndcg_values[-1] < ndcg_values[0]:
        analysis["convergence_diagnosis"] = (
            "DEGRADING: Validation NDCG decreased during training. "
            "The model is likely overfitting on the small training set. "
            "Consider: more training data, lower learning rate, or fewer epochs."
        )
    elif len(ndcg_values) >= 2 and abs(delta) < 0.01:
        analysis["convergence_diagnosis"] = (
            "PLATEAU: Validation NDCG barely changed. "
            "The model converged very quickly (likely too few training steps). "
            "With only 45 steps total (15 steps/epoch * 3 epochs), "
            "the model barely received gradient signal. "
            "Need: 10-50x more training data to get meaningful updates."
        )
    elif delta > 0.01:
        analysis["convergence_diagnosis"] = (
            "IMPROVING: Validation NDCG increased during training. "
            "The model is learning. Consider training for more epochs."
        )

    return analysis


def generate_ascii_chart(rows: list[dict]):
    """Generate a simple ASCII chart of NDCG progression."""
    if not rows:
        return

    ndcg_values = [r.get("cosine-NDCG@10", 0) for r in rows]
    min_val = min(ndcg_values) - 0.05
    max_val = max(ndcg_values) + 0.05
    chart_width = 40

    console.print("\n[bold]NDCG@10 Convergence Chart[/bold]")
    console.print("-" * (chart_width + 20))

    for i, val in enumerate(ndcg_values):
        normalized = (val - min_val) / (max_val - min_val) if max_val > min_val else 0.5
        bar_len = int(normalized * chart_width)
        bar = "#" * bar_len
        console.print(f"  Epoch {i+1}: {val:.4f} |{bar}")

    console.print("-" * (chart_width + 20))


def main():
    console.print("[bold]Training Diagnostics[/bold]\n")

    # Find the latest model
    ft_dir = Path("models/finetuned")
    model_dirs = sorted(ft_dir.glob("domain-embedding-v1_*"))

    if not model_dirs:
        console.print("[red]No trained models found.[/red]")
        return

    latest = str(model_dirs[-1])
    console.print(f"Analyzing: {latest}\n")

    # Load eval log
    rows = load_training_eval_log(latest)
    if not rows:
        console.print("[red]No evaluation logs found in model directory.[/red]")
        return

    # Print convergence table
    print_convergence_table(rows)

    # ASCII chart
    generate_ascii_chart(rows)

    # Convergence analysis
    analysis = analyze_convergence(rows)

    console.print(f"\n[bold]Convergence Diagnosis:[/bold]")
    console.print(f"  {analysis['convergence_diagnosis']}")
    console.print(f"\n  Total steps: {analysis['total_steps']}")
    console.print(f"  Best NDCG@10: {analysis['ndcg10']['best']} (epoch {analysis['ndcg10']['best_epoch']})")
    console.print(f"  Final NDCG@10: {analysis['ndcg10']['final']}")
    console.print(f"  Delta (first->last): {analysis['ndcg10']['delta_first_to_last']:+.4f}")

    # Save diagnostics
    output_path = Path("results/metrics/training_diagnostics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(analysis, f, indent=2)
    console.print(f"\n  Saved to {output_path}")

    # Summary recommendation
    console.print(f"\n[bold]Training Summary:[/bold]")
    steps = analysis['total_steps']
    console.print(f"  - You trained for {steps} total gradient steps")
    console.print(f"  - For reference, strong fine-tuning typically uses 500-5000 steps")
    console.print(f"  - With 3000+ training pairs, you'd get ~187 steps/epoch = ~560 total steps")
    console.print(f"  - That's 12x more gradient signal than current {steps} steps")


if __name__ == "__main__":
    main()
