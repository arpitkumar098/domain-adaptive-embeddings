"""
Experiment Tracker
===================
Local experiment tracking system. Logs every training run with
hyperparameters, metrics, timestamps, and system info.

No external services needed (no W&B, no MLflow).
All data stored as JSON for full reproducibility.

Usage:
    # At start of training:
    tracker = ExperimentTracker()
    run_id = tracker.start_run(config=training_config, notes="baseline run")

    # After training:
    tracker.log_metrics(run_id, {"ndcg10": 0.9087, "mrr10": 0.9883})
    tracker.end_run(run_id)

    # View all experiments:
    python -m src.experiment_tracker
"""

import json
import os
import platform
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

console = Console()


class ExperimentTracker:
    """
    Local experiment tracker for ML training runs.

    Stores all experiments in a single JSON file for easy comparison.
    Each run records: config, metrics, timestamps, system info.
    """

    def __init__(self, log_path: str = "results/experiments.json"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.experiments = self._load()

    def _load(self) -> list[dict]:
        """Load existing experiments."""
        if self.log_path.exists():
            with open(self.log_path, "r") as f:
                return json.load(f)
        return []

    def _save(self):
        """Save experiments to disk."""
        with open(self.log_path, "w") as f:
            json.dump(self.experiments, f, indent=2, default=str)

    def start_run(
        self,
        config: dict,
        notes: str = "",
        tags: Optional[list[str]] = None,
    ) -> str:
        """
        Start a new experiment run.

        Args:
            config: Training configuration dict
            notes: Human-readable notes about this run
            tags: Optional tags for filtering

        Returns:
            Unique run ID
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

        run = {
            "run_id": run_id,
            "status": "running",
            "started_at": datetime.now().isoformat(),
            "ended_at": None,
            "duration_seconds": None,
            "notes": notes,
            "tags": tags or [],
            "config": {
                "base_model": config.get("base_model", "unknown"),
                "epochs": config.get("training", {}).get("epochs"),
                "batch_size": config.get("training", {}).get("batch_size"),
                "learning_rate": config.get("training", {}).get("learning_rate"),
                "warmup_ratio": config.get("training", {}).get("warmup_ratio"),
                "weight_decay": config.get("training", {}).get("weight_decay"),
                "loss_type": config.get("loss", {}).get("type"),
                "matryoshka_enabled": config.get("matryoshka", {}).get("enabled"),
                "matryoshka_dims": config.get("matryoshka", {}).get("dimensions"),
                "hard_negatives": config.get("hard_negatives", {}).get("num_negatives_per_query"),
            },
            "data": {
                "train_pairs": None,
                "val_pairs": None,
                "corpus_chunks": None,
            },
            "metrics": {},
            "system": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu": platform.processor() or "unknown",
                "gpu": "none (CPU-only)",
            },
        }

        self.experiments.append(run)
        self._save()
        console.print(f"[green]Experiment started: {run_id}[/green]")
        return run_id

    def log_metrics(self, run_id: str, metrics: dict):
        """Log metrics for a run."""
        for run in self.experiments:
            if run["run_id"] == run_id:
                run["metrics"].update(metrics)
                self._save()
                return
        raise ValueError(f"Run not found: {run_id}")

    def log_data_info(self, run_id: str, train_pairs: int, val_pairs: int, corpus_chunks: int):
        """Log training data information."""
        for run in self.experiments:
            if run["run_id"] == run_id:
                run["data"]["train_pairs"] = train_pairs
                run["data"]["val_pairs"] = val_pairs
                run["data"]["corpus_chunks"] = corpus_chunks
                self._save()
                return

    def end_run(self, run_id: str, status: str = "completed"):
        """Mark a run as completed."""
        for run in self.experiments:
            if run["run_id"] == run_id:
                run["status"] = status
                run["ended_at"] = datetime.now().isoformat()
                started = datetime.fromisoformat(run["started_at"])
                run["duration_seconds"] = (datetime.now() - started).total_seconds()
                self._save()
                console.print(f"[green]Experiment ended: {run_id} ({status})[/green]")
                return

    def compare_runs(self, metric_key: str = "ndcg10"):
        """Print comparison table of all runs."""
        table = Table(title="Experiment History")
        table.add_column("Run ID", style="cyan", max_width=25)
        table.add_column("Model", max_width=20)
        table.add_column("Epochs")
        table.add_column("LR")
        table.add_column("Train Pairs")
        table.add_column("NDCG@10", style="green")
        table.add_column("MRR@10", style="green")
        table.add_column("Status")
        table.add_column("Duration")
        table.add_column("Notes", max_width=25)

        for run in self.experiments:
            cfg = run.get("config", {})
            m = run.get("metrics", {})
            dur = run.get("duration_seconds")
            dur_str = f"{dur/60:.1f}min" if dur else "-"

            table.add_row(
                run["run_id"],
                str(cfg.get("base_model", "?")).split("/")[-1],
                str(cfg.get("epochs", "?")),
                f"{cfg.get('learning_rate', 0):.0e}" if cfg.get("learning_rate") else "?",
                str(run.get("data", {}).get("train_pairs", "?")),
                f"{m.get('ndcg10', 0):.4f}" if m.get("ndcg10") else "-",
                f"{m.get('mrr10', 0):.4f}" if m.get("mrr10") else "-",
                run.get("status", "?"),
                dur_str,
                (run.get("notes", "")[:25]),
            )

        console.print(table)

    def get_best_run(self, metric: str = "ndcg10") -> Optional[dict]:
        """Get the run with the best value for a given metric."""
        completed = [r for r in self.experiments if r["status"] == "completed"]
        if not completed:
            return None
        return max(completed, key=lambda r: r.get("metrics", {}).get(metric, 0))


def main():
    """Show all tracked experiments."""
    tracker = ExperimentTracker()

    if not tracker.experiments:
        console.print("[yellow]No experiments tracked yet.[/yellow]")
        console.print("The tracker auto-logs when you run scripts/train.py")
        return

    tracker.compare_runs()

    best = tracker.get_best_run()
    if best:
        console.print(f"\nBest run: {best['run_id']}")
        console.print(f"  NDCG@10: {best['metrics'].get('ndcg10', 'N/A')}")
        console.print(f"  Notes: {best.get('notes', '')}")


if __name__ == "__main__":
    main()
