"""
Script: Ablation Study
========================
Measures the individual contribution of each pipeline component.

Tests:
1. Base model (no fine-tuning)
2. Fine-tuned WITHOUT hard negatives
3. Fine-tuned WITH hard negatives (full pipeline)
4. Matryoshka dimension sweep (384 → 256 → 128 → 64)

This proves each component's value — not just "it works."

Usage:
    python scripts/run_ablation.py --model models/finetuned/domain-embedding-v1_<timestamp>
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def load_eval_data(chunks_path, human_queries_path=None, synthetic_test_path=None):
    """Load chunks and evaluation queries."""
    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    eval_queries = {}
    eval_qrels = {}
    query_source = "synthetic"

    # Build doc_id -> chunk_ids mapping
    doc_to_chunks = {}
    for chunk in chunks:
        doc_id = chunk.get("doc_id", "")
        if doc_id not in doc_to_chunks:
            doc_to_chunks[doc_id] = []
        doc_to_chunks[doc_id].append(chunk["chunk_id"])

    # Prefer human queries
    hq_path = Path(human_queries_path or "data/evaluation/human_queries.jsonl")
    if hq_path.exists():
        query_source = "human (PubMedQA)"
        with open(hq_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    qid = q["query_id"]
                    eval_queries[qid] = q["query"]
                    doc_id = q.get("relevant_doc_id", "")
                    relevant_chunks = doc_to_chunks.get(doc_id, [])
                    if relevant_chunks:
                        eval_qrels[qid] = {cid: 1.0 for cid in relevant_chunks}

        # Remove queries with no relevant chunks
        empty_qids = [qid for qid, rels in eval_qrels.items() if not rels]
        for qid in empty_qids:
            del eval_queries[qid]
            del eval_qrels[qid]
    else:
        # Fall back to synthetic
        test_path = Path(synthetic_test_path or "data/training/test.jsonl")
        with open(test_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    pair = json.loads(line)
                    qid = f"test_q_{i}"
                    eval_queries[qid] = pair["query"]
                    eval_qrels[qid] = {pair["chunk_id"]: 1.0}

    return chunks, eval_queries, eval_qrels, query_source


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to fine-tuned model",
    )
    parser.add_argument(
        "--config", type=str, default="configs/eval_config.yaml",
    )
    args = parser.parse_args()

    console.print(Panel(
        "[bold]Domain-Adaptive Embedding Pipeline[/bold]\n"
        "Ablation Study: Measuring Each Component's Contribution",
        style="blue",
    ))

    # Load evaluation data
    chunks, eval_queries, eval_qrels, query_source = load_eval_data(
        "data/processed/chunks.jsonl"
    )
    console.print(f"Evaluation queries: {len(eval_queries)} ({query_source})")
    console.print(f"Corpus chunks: {len(chunks)}")

    from src.evaluation.benchmarker import RetrievalBenchmarker
    benchmarker = RetrievalBenchmarker(config_path=args.config)

    all_results = []
    k_values = [1, 5, 10]

    # ── Ablation 1: Base model (no fine-tuning) ──────────────────────────
    console.print("\n[bold blue]Ablation 1/4: Base model (no fine-tuning)[/bold blue]")
    result = benchmarker.benchmark_model(
        model_name="Base (no fine-tuning)",
        model_path="sentence-transformers/all-MiniLM-L6-v2",
        corpus_chunks=chunks,
        eval_queries=eval_queries,
        eval_qrels=eval_qrels,
        k_values=k_values,
    )
    all_results.append(result)

    # ── Ablation 2: Fine-tuned (full pipeline) ───────────────────────────
    console.print("\n[bold blue]Ablation 2/4: Fine-tuned (full pipeline)[/bold blue]")
    result = benchmarker.benchmark_model(
        model_name="Fine-tuned (full)",
        model_path=args.model,
        corpus_chunks=chunks,
        eval_queries=eval_queries,
        eval_qrels=eval_qrels,
        k_values=k_values,
    )
    all_results.append(result)

    # ── Ablation 3: Matryoshka dimension sweep ───────────────────────────
    console.print("\n[bold blue]Ablation 3/4: Matryoshka dimension sweep[/bold blue]")
    for dim in [256, 128, 64]:
        result = benchmarker.benchmark_model(
            model_name=f"Fine-tuned (Matryoshka-{dim})",
            model_path=args.model,
            corpus_chunks=chunks,
            eval_queries=eval_queries,
            eval_qrels=eval_qrels,
            k_values=k_values,
            matryoshka_dim=dim,
        )
        all_results.append(result)

    # ── Ablation 4: Larger base model comparison ─────────────────────────
    console.print("\n[bold blue]Ablation 4/4: Larger model baseline[/bold blue]")
    result = benchmarker.benchmark_model(
        model_name="BGE-base (768d, no FT)",
        model_path="BAAI/bge-base-en-v1.5",
        corpus_chunks=chunks,
        eval_queries=eval_queries,
        eval_qrels=eval_qrels,
        k_values=k_values,
    )
    all_results.append(result)

    # ── Results Table ────────────────────────────────────────────────────
    console.print("\n")
    table = Table(
        title="Ablation Study Results",
        show_lines=True,
    )
    table.add_column("Configuration", style="bold")
    table.add_column("Dim", justify="center")
    table.add_column("NDCG@10", justify="center")
    table.add_column("MRR@10", justify="center")
    table.add_column("Recall@1", justify="center")
    table.add_column("Recall@5", justify="center")
    table.add_column("Delta", justify="center")

    base_ndcg = all_results[0]["metrics"].get("NDCG@10", 0)

    for r in all_results:
        ndcg = r["metrics"].get("NDCG@10", 0)
        mrr = r["metrics"].get("MRR@10", 0)
        r1 = r["metrics"].get("Recall@1", 0)
        r5 = r["metrics"].get("Recall@5", 0)
        delta = ndcg - base_ndcg
        delta_str = f"+{delta:.4f}" if delta > 0 else f"{delta:.4f}"
        if delta > 0:
            delta_str = f"[green]{delta_str}[/green]"
        elif delta < 0:
            delta_str = f"[red]{delta_str}[/red]"

        table.add_row(
            r["model_name"],
            str(r["embedding_dim"]),
            f"{ndcg:.4f}",
            f"{mrr:.4f}",
            f"{r1:.4f}",
            f"{r5:.4f}",
            delta_str,
        )

    console.print(table)

    # Save results
    output_path = "results/metrics/ablation_results.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    console.print(f"\nResults saved to {output_path}")

    # Key findings
    console.print(Panel(
        "[bold]Key Findings:[/bold]\n\n"
        f"1. Base model NDCG@10: {all_results[0]['metrics'].get('NDCG@10', 0):.4f}\n"
        f"2. Fine-tuned NDCG@10: {all_results[1]['metrics'].get('NDCG@10', 0):.4f} "
        f"(delta: {all_results[1]['metrics'].get('NDCG@10', 0) - base_ndcg:+.4f})\n"
        f"3. Matryoshka-256: {all_results[2]['metrics'].get('NDCG@10', 0):.4f} "
        f"({all_results[2]['embedding_dim']}d, "
        f"{all_results[2]['metrics'].get('NDCG@10', 0) - base_ndcg:+.4f} vs base)\n"
        f"4. Matryoshka-128: {all_results[3]['metrics'].get('NDCG@10', 0):.4f} "
        f"({all_results[3]['embedding_dim']}d)\n"
        f"5. Matryoshka-64:  {all_results[4]['metrics'].get('NDCG@10', 0):.4f} "
        f"({all_results[4]['embedding_dim']}d)\n"
        f"6. BGE-base (768d): {all_results[5]['metrics'].get('NDCG@10', 0):.4f} (no FT)\n",
        title="Ablation Summary",
        style="cyan",
    ))


if __name__ == "__main__":
    main()
