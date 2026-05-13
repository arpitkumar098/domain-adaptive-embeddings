"""
Script: Train Embedding Model
===============================
CLI entrypoint for fine-tuning the embedding model.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/training_config.yaml
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune embedding model with contrastive learning"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config",
    )
    parser.add_argument(
        "--train-data",
        type=str,
        default="data/training/train.jsonl",
        help="Path to training data",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default="data/training/val.jsonl",
        help="Path to validation data",
    )
    parser.add_argument(
        "--chunks",
        type=str,
        default="data/processed/chunks.jsonl",
        help="Path to corpus chunks (for evaluation)",
    )

    args = parser.parse_args()

    console.print(
        Panel(
            "[bold]Domain-Adaptive Embedding Fine-Tuning Pipeline[/bold]\n"
            "Stage 2: Model Training",
            style="blue",
        )
    )

    # Verify data exists
    for path_name, path_val in [
        ("Training data", args.train_data),
        ("Validation data", args.val_data),
        ("Corpus chunks", args.chunks),
    ]:
        if not Path(path_val).exists():
            console.print(
                f"[bold red]{path_name} not found: {path_val}[/bold red]\n"
                f"Run 'python scripts/generate_training_data.py' first."
            )
            return

    # Load corpus chunks for evaluation
    console.print("[bold]Loading corpus chunks for evaluation...[/bold]")
    chunks = []
    with open(args.chunks, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    console.print(f"  Loaded {len(chunks)} chunks")

    # Count training data
    train_count = sum(1 for line in open(args.train_data, encoding="utf-8") if line.strip())
    val_count = sum(1 for line in open(args.val_data, encoding="utf-8") if line.strip())

    # Initialize experiment tracker
    from src.experiment_tracker import ExperimentTracker

    tracker = ExperimentTracker()

    # Initialize trainer
    from src.training.trainer import EmbeddingTrainer

    trainer = EmbeddingTrainer(config_path=args.config)

    # Start tracking
    run_id = tracker.start_run(
        config=trainer.config,
        notes=f"Training on {train_count} pairs, {len(chunks)} chunks",
        tags=["training", trainer.config.get("base_model", "unknown").split("/")[-1]],
    )
    tracker.log_data_info(run_id, train_pairs=train_count, val_pairs=val_count, corpus_chunks=len(chunks))

    # Prepare model and data
    trainer.prepare_model()
    trainer.prepare_data(args.train_data, args.val_data, chunks)

    # Train!
    try:
        model_path = trainer.train()
        tracker.log_metrics(run_id, {"model_path": model_path})
        tracker.end_run(run_id, status="completed")
    except Exception as e:
        tracker.end_run(run_id, status=f"failed: {e}")
        raise

    console.print(
        Panel(
            f"[bold green]Training complete![/bold green]\n\n"
            f"Model saved to: {model_path}\n"
            f"Experiment: {run_id}\n\n"
            f"[bold]Next step:[/bold] python scripts/evaluate.py --model {model_path}",
            title="Training Complete",
            style="green",
        )
    )


if __name__ == "__main__":
    main()
