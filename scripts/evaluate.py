"""
Script: Evaluate & Benchmark Models
=====================================
CLI entrypoint for running the full evaluation suite.

Compares your fine-tuned model against multiple baselines
using standard IR metrics with bootstrap confidence intervals.

Usage:
    python scripts/evaluate.py --model models/finetuned/domain-embedding-v1
    python scripts/evaluate.py --model models/finetuned/domain-embedding-v1 --matryoshka 256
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
        description="Benchmark embedding models with IR evaluation metrics"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to fine-tuned model to evaluate",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval_config.yaml",
        help="Path to evaluation config",
    )
    parser.add_argument(
        "--chunks",
        type=str,
        default="data/processed/chunks.jsonl",
        help="Path to corpus chunks",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/training/test.jsonl",
        help="Path to test data (queries + relevance labels)",
    )
    parser.add_argument(
        "--matryoshka",
        type=int,
        default=None,
        help="Evaluate at specific Matryoshka dimension (e.g., 256)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/metrics/benchmark_results.json",
        help="Output path for results",
    )

    args = parser.parse_args()

    console.print(
        Panel(
            "[bold]Domain-Adaptive Embedding Fine-Tuning Pipeline[/bold]\n"
            "Stage 3: Evaluation & Benchmarking",
            style="blue",
        )
    )

    # Load corpus chunks
    console.print("[bold]Loading corpus chunks...[/bold]")
    chunks = []
    with open(args.chunks, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    console.print(f"  Loaded {len(chunks)} chunks")

    # Load test queries and relevance labels
    # PRIORITY: Use real human queries (contamination-free) over synthetic test queries
    human_queries_path = Path("data/evaluation/human_queries.jsonl")
    
    if human_queries_path.exists():
        console.print("[bold]Loading REAL human queries (contamination-free eval)...[/bold]")
        eval_queries = {}
        eval_qrels = {}
        
        # Build doc_id -> chunk_ids mapping (a doc may have multiple chunks)
        doc_to_chunks = {}
        for chunk in chunks:
            doc_id = chunk.get("doc_id", "")
            if doc_id not in doc_to_chunks:
                doc_to_chunks[doc_id] = []
            doc_to_chunks[doc_id].append(chunk["chunk_id"])
        
        with open(human_queries_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    qid = q["query_id"]
                    eval_queries[qid] = q["query"]
                    # Map doc_id to all its chunk_ids as relevant
                    doc_id = q.get("relevant_doc_id", "")
                    relevant_chunks = doc_to_chunks.get(doc_id, [])
                    if relevant_chunks:
                        eval_qrels[qid] = {cid: 1.0 for cid in relevant_chunks}
                    
        # Remove queries with no relevant chunks in our corpus
        empty_qids = [qid for qid, rels in eval_qrels.items() if not rels]
        for qid in empty_qids:
            del eval_queries[qid]
            del eval_qrels[qid]
        
        console.print(f"  Loaded {len(eval_queries)} human queries (from PubMedQA)")
        console.print(f"  [dim]Source: real human questions, NOT LLM-generated[/dim]")
    else:
        console.print("[bold]Loading synthetic test queries...[/bold]")
        console.print("[yellow]  Warning: Using synthetic queries. Run with PubMed data for proper eval.[/yellow]")
        eval_queries = {}
        eval_qrels = {}
        with open(args.test_data, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    pair = json.loads(line)
                    qid = f"test_q_{i}"
                    eval_queries[qid] = pair["query"]
                    eval_qrels[qid] = {pair["chunk_id"]: 1.0}
        console.print(f"  Loaded {len(eval_queries)} test queries")

    # Run benchmarks
    from src.evaluation.benchmarker import RetrievalBenchmarker

    benchmarker = RetrievalBenchmarker(config_path=args.config)

    all_results = []
    k_values = [1, 5, 10, 20]

    # Benchmark baselines
    import yaml

    with open(args.config, "r") as f:
        eval_config = yaml.safe_load(f)

    for baseline in eval_config.get("baseline_models", []):
        if baseline.get("type") == "local":
            result = benchmarker.benchmark_model(
                model_name=baseline["name"],
                model_path=baseline["model_id"],
                corpus_chunks=chunks,
                eval_queries=eval_queries,
                eval_qrels=eval_qrels,
                k_values=k_values,
            )
            all_results.append(result)

    # Benchmark fine-tuned model
    result = benchmarker.benchmark_model(
        model_name="Fine-tuned (yours)",
        model_path=args.model,
        corpus_chunks=chunks,
        eval_queries=eval_queries,
        eval_qrels=eval_qrels,
        k_values=k_values,
    )
    all_results.append(result)

    # If Matryoshka, also benchmark at reduced dimension
    if args.matryoshka:
        result_mat = benchmarker.benchmark_model(
            model_name=f"Fine-tuned (Matryoshka-{args.matryoshka})",
            model_path=args.model,
            corpus_chunks=chunks,
            eval_queries=eval_queries,
            eval_qrels=eval_qrels,
            k_values=k_values,
            matryoshka_dim=args.matryoshka,
        )
        all_results.append(result_mat)

    # Print comparison table
    benchmarker.compare_models(all_results)

    # Save results
    benchmarker.save_results(all_results, args.output)

    console.print(
        Panel(
            f"[bold green]Training complete![/bold green]\n\n"
            f"Models benchmarked: {len(all_results)}\n"
            f"Results saved to: {args.output}\n\n"
            f"[bold]Next steps:[/bold]\n"
            f"  python scripts/run_ablation.py --model {args.model}\n"
            f"  python scripts/significance_test.py",
            title="Evaluation Complete",
            style="green",
        )
    )


if __name__ == "__main__":
    main()
