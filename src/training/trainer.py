"""
Embedding Fine-Tuning Trainer
===============================
The core training loop for contrastive fine-tuning of sentence embeddings.

Key concepts implemented:
1. MultipleNegativesRankingLoss (InfoNCE) — the standard contrastive loss
2. MatryoshkaLoss — trains multi-resolution embeddings (768, 512, 256, 128 dims)
3. In-batch negatives — efficient training technique that reuses batch samples
4. Warmup scheduling — prevents catastrophic forgetting of pretrained knowledge

This is where you go from "API user" to "model trainer."
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

from rich.console import Console
from rich.table import Table

console = Console()


class EmbeddingTrainer:
    """
    Fine-tunes a sentence embedding model using contrastive learning.
    
    The training pipeline:
    1. Load base model (e.g., bge-base-en-v1.5)
    2. Prepare training data as InputExamples
    3. Configure loss function (MNRL + optional Matryoshka)
    4. Train with evaluation at regular intervals
    5. Save best checkpoint based on validation NDCG@10
    """

    def __init__(self, config_path: str = "configs/training_config.yaml"):
        """
        Args:
            config_path: Path to training configuration YAML
        """
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.model = None
        self.train_loss = None
        self.evaluator = None

        console.print("[bold blue]Training Configuration:[/bold blue]")
        self._print_config()

    def _print_config(self):
        """Display training configuration in a nice table."""
        table = Table(title="Training Hyperparameters")
        table.add_column("Parameter", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Base Model", self.config["base_model"])
        table.add_row("Epochs", str(self.config["training"]["epochs"]))
        table.add_row("Batch Size", str(self.config["training"]["batch_size"]))
        table.add_row("Learning Rate", str(self.config["training"]["learning_rate"]))
        table.add_row("FP16", str(self.config["training"]["fp16"]))
        table.add_row("Loss", self.config["loss"]["type"])
        table.add_row(
            "Matryoshka",
            str(self.config["matryoshka"]["dimensions"])
            if self.config["matryoshka"]["enabled"]
            else "Disabled",
        )

        console.print(table)

    def prepare_model(self):
        """
        Load the base model and configure the loss function.
        
        Loss function explanation:
        - MultipleNegativesRankingLoss (MNRL):
          Given (query, positive, negative1, negative2, ...),
          it maximizes similarity(query, positive) while minimizing
          similarity(query, negative_i).
          
          It ALSO uses in-batch negatives: positives from OTHER
          queries in the same batch serve as additional negatives.
          With batch_size=32, each query gets 31 "free" negatives!
          
        - MatryoshkaLoss (optional wrapper):
          Wraps MNRL to train at multiple embedding dimensions.
          The model learns to pack the MOST important information
          into the first N dimensions. So you can truncate from
          768→256 dims with minimal quality loss but 3x speed gain.
        """
        from sentence_transformers import SentenceTransformer
        from sentence_transformers.losses import (
            MatryoshkaLoss,
            MultipleNegativesRankingLoss,
        )

        console.print(
            f"\n[bold blue]Loading base model: {self.config['base_model']}...[/bold blue]"
        )
        self.model = SentenceTransformer(self.config["base_model"])
        console.print(
            f"[bold green]✓ Model loaded "
            f"({self.model.get_sentence_embedding_dimension()} dimensions)[/bold green]"
        )

        # Configure loss
        base_loss = MultipleNegativesRankingLoss(self.model)
        console.print("[dim]  Loss: MultipleNegativesRankingLoss (InfoNCE)[/dim]")

        if self.config["matryoshka"]["enabled"]:
            dims = self.config["matryoshka"]["dimensions"]
            self.train_loss = MatryoshkaLoss(
                self.model, base_loss, matryoshka_dims=dims
            )
            console.print(f"[dim]  + MatryoshkaLoss wrapper (dims: {dims})[/dim]")
        else:
            self.train_loss = base_loss

        return self.model

    def prepare_data(self, train_path: str, val_path: str, corpus_chunks: list[dict]):
        """
        Load training data and prepare DataLoader + Evaluator.
        
        Training data format (JSONL):
        Each line: {"query": "...", "positive": "...", "hard_negatives": ["...", ...]}
        
        The InputExample format for MNRL:
        - texts = [query, positive, hard_neg_1, hard_neg_2, ...]
        - The loss function knows: index 0 = query, index 1 = positive, rest = negatives
        
        Args:
            train_path: Path to training JSONL
            val_path: Path to validation JSONL
            corpus_chunks: Full corpus chunks (for building the evaluation index)
        """
        from sentence_transformers import InputExample
        from sentence_transformers.evaluation import InformationRetrievalEvaluator
        from torch.utils.data import DataLoader

        # Load training pairs
        console.print(f"\n[bold blue]Loading training data...[/bold blue]")
        train_examples = []
        with open(train_path, "r", encoding="utf-8") as f:
            for line in f:
                pair = json.loads(line)
                # Build texts list: [query, positive, hard_neg_1, hard_neg_2, ...]
                texts = [pair["query"], pair["positive"]]
                hard_negs = pair.get("hard_negatives", [])
                texts.extend(hard_negs[: self.config["hard_negatives"]["num_negatives_per_query"]])
                train_examples.append(InputExample(texts=texts))

        console.print(f"  Training examples: {len(train_examples)}")

        # Create DataLoader
        self.train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=self.config["training"]["batch_size"],
        )

        # Build evaluation setup
        console.print(f"[bold blue]Building evaluation setup...[/bold blue]")

        # Load validation pairs
        val_queries = {}  # {qid: query_text}
        val_relevant = {}  # {qid: {chunk_id: 1}}
        with open(val_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                pair = json.loads(line)
                qid = f"val_q_{i}"
                val_queries[qid] = pair["query"]
                val_relevant[qid] = {pair["chunk_id"]: 1}

        # Build corpus dict for evaluation
        corpus = {c["chunk_id"]: c["text"] for c in corpus_chunks}

        console.print(f"  Validation queries: {len(val_queries)}")
        console.print(f"  Corpus size: {len(corpus)}")

        # Create IR evaluator
        self.evaluator = InformationRetrievalEvaluator(
            queries=val_queries,
            corpus=corpus,
            relevant_docs=val_relevant,
            name="domain-val",
            ndcg_at_k=[1, 5, 10],
            mrr_at_k=[1, 5, 10],
            map_at_k=[10],
            show_progress_bar=True,
        )

        console.print("[bold green]✓ Data and evaluator ready[/bold green]")

    def train(self) -> str:
        """
        Run the fine-tuning loop.
        
        What happens during training:
        1. Each batch: embed queries and passages → compute contrastive loss → backprop
        2. Every evaluation_steps: run the IR evaluator on validation set
        3. Save the best model (highest NDCG@10 on validation)
        4. After all epochs: final evaluation and model save
        
        Returns:
            Path to the saved fine-tuned model
        """
        if self.model is None or self.train_loss is None:
            raise ValueError("Call prepare_model() first")
        if not hasattr(self, "train_dataloader"):
            raise ValueError("Call prepare_data() first")

        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = self.config["output"]["model_name"]
        output_path = os.path.join(
            self.config["output"]["model_dir"],
            f"{model_name}_{timestamp}",
        )

        training_config = self.config["training"]
        num_train_steps = len(self.train_dataloader) * training_config["epochs"]
        warmup_steps = int(num_train_steps * training_config.get("warmup_ratio", 0.1))

        console.print(f"\n[bold blue]{'='*60}[/bold blue]")
        console.print(f"[bold blue]  STARTING TRAINING[/bold blue]")
        console.print(f"[bold blue]{'='*60}[/bold blue]")
        console.print(f"  Total steps: {num_train_steps}")
        console.print(f"  Warmup steps: {warmup_steps}")
        console.print(f"  Output: {output_path}")
        console.print()

        # Train!
        self.model.fit(
            train_objectives=[(self.train_dataloader, self.train_loss)],
            evaluator=self.evaluator,
            epochs=training_config["epochs"],
            evaluation_steps=training_config["evaluation_steps"],
            warmup_steps=warmup_steps,
            output_path=output_path,
            show_progress_bar=True,
            use_amp=training_config.get("fp16", True),
        )

        console.print(f"\n[bold green]{'='*60}[/bold green]")
        console.print(f"[bold green]  ✓ TRAINING COMPLETE[/bold green]")
        console.print(f"[bold green]{'='*60}[/bold green]")
        console.print(f"  Model saved to: {output_path}")

        return output_path

    def push_to_hub(self, model_path: str, hub_model_id: str):
        """
        Push the fine-tuned model to HuggingFace Hub.
        
        This makes your model publicly available and is a great portfolio piece.
        Anyone can then do: SentenceTransformer('your-username/model-name')
        
        Args:
            model_path: Local path to the fine-tuned model
            hub_model_id: HuggingFace Hub model ID (e.g., 'username/legal-bge-v1')
        """
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_path)
        model.push_to_hub(hub_model_id, token=os.getenv("HF_TOKEN"))
        console.print(
            f"[bold green]✓ Model pushed to https://huggingface.co/{hub_model_id}[/bold green]"
        )


if __name__ == "__main__":
    console.print("[bold]Embedding Trainer — Quick Reference[/bold]\n")
    console.print("Training pipeline:")
    console.print("  1. trainer = EmbeddingTrainer('configs/training_config.yaml')")
    console.print("  2. trainer.prepare_model()")
    console.print("  3. trainer.prepare_data('train.jsonl', 'val.jsonl', chunks)")
    console.print("  4. model_path = trainer.train()")
    console.print("  5. trainer.push_to_hub(model_path, 'username/model-name')")
