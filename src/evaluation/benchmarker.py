"""
Benchmarker
============
Runs the full evaluation suite: embeds queries, retrieves from FAISS,
computes IR metrics, and compares multiple models side-by-side.

This is where you prove your fine-tuned model is better than the baselines.
"""

import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

from rich.console import Console
from rich.table import Table

from src.evaluation.ir_metrics import (
    bootstrap_confidence_interval,
    compute_all_metrics,
    ndcg_at_k,
)

console = Console()


class RetrievalBenchmarker:
    """
    Benchmarks multiple embedding models on the same IR task.
    
    For each model:
    1. Embed all corpus chunks
    2. Embed all evaluation queries
    3. Retrieve top-k via FAISS
    4. Compute IR metrics (NDCG, MRR, MAP, Recall)
    5. Compute latency statistics
    6. Compute bootstrap confidence intervals
    """

    def __init__(self, config_path: str = "configs/eval_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

    def benchmark_model(
        self,
        model_name: str,
        model_path: str,
        corpus_chunks: list[dict],
        eval_queries: dict[str, str],
        eval_qrels: dict[str, dict[str, float]],
        k_values: list[int] = [1, 5, 10, 20],
        matryoshka_dim: Optional[int] = None,
    ) -> dict:
        """
        Benchmark a single model on the evaluation set.
        
        Args:
            model_name: Human-readable name for this model
            model_path: Path or HuggingFace model ID
            corpus_chunks: List of chunk dicts with 'chunk_id' and 'text'
            eval_queries: {query_id: query_text}
            eval_qrels: {query_id: {chunk_id: relevance_score}}
            k_values: Cutoff values for metrics
            matryoshka_dim: If set, truncate embeddings to this dimension
            
        Returns:
            Dict with all metrics, latency stats, and per-query scores
        """
        import faiss
        from sentence_transformers import SentenceTransformer

        console.print(f"\n[bold blue]Benchmarking: {model_name}[/bold blue]")
        console.print(f"  Model: {model_path}")
        if matryoshka_dim:
            console.print(f"  Matryoshka dimension: {matryoshka_dim}")

        # Load model
        model = SentenceTransformer(model_path)
        if matryoshka_dim:
            model.truncate_dim = matryoshka_dim

        # Embed corpus
        corpus_ids = [c["chunk_id"] for c in corpus_chunks]
        corpus_texts = [c["text"] for c in corpus_chunks]

        console.print(f"  Embedding {len(corpus_texts)} corpus chunks...")
        t_start = time.time()
        corpus_embeddings = model.encode(
            corpus_texts,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        corpus_embed_time = time.time() - t_start

        # Build FAISS index
        dim = corpus_embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(corpus_embeddings.astype(np.float32))

        # Embed and retrieve for each query
        query_ids = list(eval_queries.keys())
        query_texts = [eval_queries[qid] for qid in query_ids]

        console.print(f"  Embedding {len(query_texts)} queries...")
        t_start = time.time()
        query_embeddings = model.encode(
            query_texts,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        query_embed_time = time.time() - t_start

        # Retrieve
        max_k = max(k_values)
        t_start = time.time()
        scores, indices = index.search(
            query_embeddings.astype(np.float32), max_k
        )
        retrieval_time = time.time() - t_start

        # Build retrieved results
        all_retrieved = {}
        for i, qid in enumerate(query_ids):
            retrieved_ids = [corpus_ids[idx] for idx in indices[i] if idx >= 0]
            all_retrieved[qid] = retrieved_ids

        # Compute metrics
        metrics = compute_all_metrics(all_retrieved, eval_qrels, k_values)

        # Compute per-query NDCG@10 for bootstrap CI
        per_query_ndcg10 = [
            ndcg_at_k(
                all_retrieved.get(qid, []),
                eval_qrels.get(qid, {}),
                10,
            )
            for qid in query_ids
        ]
        mean, ci_lower, ci_upper = bootstrap_confidence_interval(
            per_query_ndcg10,
            n_bootstrap=self.config.get("statistics", {}).get("bootstrap_samples", 1000),
        )

        # Latency stats
        per_query_latency = query_embed_time / len(query_ids)

        result = {
            "model_name": model_name,
            "model_path": model_path,
            "embedding_dim": dim,
            "metrics": metrics,
            "ndcg10_ci": {
                "mean": mean,
                "lower": ci_lower,
                "upper": ci_upper,
            },
            "latency": {
                "corpus_embed_total_s": round(corpus_embed_time, 2),
                "query_embed_per_query_ms": round(per_query_latency * 1000, 2),
                "retrieval_total_ms": round(retrieval_time * 1000, 2),
            },
            "per_query_ndcg10": per_query_ndcg10,
        }

        # Print summary
        self._print_model_results(result)

        return result

    def compare_models(
        self,
        results: list[dict],
        primary_metric: str = "NDCG@10",
    ):
        """
        Print a comparison table of multiple model benchmarks.
        
        Args:
            results: List of result dicts from benchmark_model()
            primary_metric: Metric to highlight as the main comparison
        """
        table = Table(title="Model Comparison (Retrieval Quality)")
        table.add_column("Model", style="cyan", min_width=20)
        table.add_column("Dim", style="dim")
        table.add_column("NDCG@10", style="bold green")
        table.add_column("95% CI", style="dim")
        table.add_column("MRR@10", style="green")
        table.add_column("Recall@10", style="green")
        table.add_column("MAP@10", style="green")
        table.add_column("Latency/q", style="yellow")

        # Sort by primary metric (descending)
        sorted_results = sorted(
            results,
            key=lambda r: r["metrics"].get(primary_metric, 0),
            reverse=True,
        )

        for r in sorted_results:
            m = r["metrics"]
            ci = r["ndcg10_ci"]
            table.add_row(
                r["model_name"],
                str(r["embedding_dim"]),
                f"{m.get('NDCG@10', 0):.4f}",
                f"[{ci['lower']:.3f}, {ci['upper']:.3f}]",
                f"{m.get('MRR@10', 0):.4f}",
                f"{m.get('Recall@10', 0):.4f}",
                f"{m.get('MAP@10', 0):.4f}",
                f"{r['latency']['query_embed_per_query_ms']:.1f}ms",
            )

        console.print("\n")
        console.print(table)

        # Highlight winner
        winner = sorted_results[0]
        console.print(
            f"\n[bold green]🏆 Best model: {winner['model_name']} "
            f"(NDCG@10 = {winner['metrics'].get('NDCG@10', 0):.4f})[/bold green]"
        )

    def save_results(self, results: list[dict], output_path: str):
        """Save benchmark results to JSON."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Convert numpy values to native Python types
        serializable = []
        for r in results:
            clean = {**r}
            clean["per_query_ndcg10"] = [float(x) for x in r["per_query_ndcg10"]]
            serializable.append(clean)

        with open(output_file, "w") as f:
            json.dump(serializable, f, indent=2)

        console.print(f"[dim]Results saved to {output_file}[/dim]")

    def _print_model_results(self, result: dict):
        """Print results for a single model."""
        m = result["metrics"]
        ci = result["ndcg10_ci"]

        console.print(f"\n  [bold]Results for {result['model_name']}:[/bold]")
        console.print(f"    NDCG@10:   {m.get('NDCG@10', 0):.4f}  (95% CI: [{ci['lower']:.3f}, {ci['upper']:.3f}])")
        console.print(f"    MRR@10:    {m.get('MRR@10', 0):.4f}")
        console.print(f"    MAP@10:    {m.get('MAP@10', 0):.4f}")
        console.print(f"    Recall@1:  {m.get('Recall@1', 0):.4f}")
        console.print(f"    Recall@5:  {m.get('Recall@5', 0):.4f}")
        console.print(f"    Recall@10: {m.get('Recall@10', 0):.4f}")
        console.print(f"    Latency:   {result['latency']['query_embed_per_query_ms']:.1f}ms/query")
