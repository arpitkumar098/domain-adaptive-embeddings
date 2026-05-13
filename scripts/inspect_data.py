"""
Script: Inspect Training Data Quality
=======================================
Manually review synthetic training pairs to verify LLM output quality.

This addresses the critique: "You never checked if the LLM generates
hallucinated queries that don't match the passage."

Outputs:
- Sample pairs for manual inspection
- Quality statistics (query length, diversity, type distribution)
- Flagged low-quality pairs

Usage:
    python scripts/inspect_data.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def main():
    console.print(Panel(
        "[bold]Training Data Quality Inspection[/bold]",
        style="blue",
    ))

    # Load training pairs
    pairs_path = Path("data/training/enriched_pairs.jsonl")
    if not pairs_path.exists():
        console.print("[red]No training data found. Run data pipeline first.[/red]")
        return

    pairs = []
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))

    console.print(f"\nTotal training pairs: {len(pairs)}")

    # ── 1. Basic Statistics ──────────────────────────────────────────────
    console.print("\n[bold]1. Basic Statistics[/bold]")

    query_lengths = [len(p["query"]) for p in pairs]
    positive_lengths = [len(p["positive"]) for p in pairs]
    neg_counts = [len(p.get("hard_negatives", [])) for p in pairs]

    stats_table = Table(title="Data Statistics")
    stats_table.add_column("Metric", style="bold")
    stats_table.add_column("Value", justify="right")

    stats_table.add_row("Total pairs", str(len(pairs)))
    stats_table.add_row("Avg query length (chars)", f"{sum(query_lengths)/len(query_lengths):.0f}")
    stats_table.add_row("Min query length", str(min(query_lengths)))
    stats_table.add_row("Max query length", str(max(query_lengths)))
    stats_table.add_row("Avg passage length (chars)", f"{sum(positive_lengths)/len(positive_lengths):.0f}")
    stats_table.add_row("Avg hard negatives", f"{sum(neg_counts)/len(neg_counts):.1f}")
    stats_table.add_row("Pairs with 0 negatives", str(sum(1 for n in neg_counts if n == 0)))

    console.print(stats_table)

    # ── 2. Query Type Distribution ───────────────────────────────────────
    console.print("\n[bold]2. Query Type Distribution[/bold]")

    type_counts = Counter(p.get("query_type", "unknown") for p in pairs)
    type_table = Table(title="Query Types")
    type_table.add_column("Type", style="bold")
    type_table.add_column("Count", justify="right")
    type_table.add_column("Percentage", justify="right")

    for qt, count in type_counts.most_common():
        type_table.add_row(qt, str(count), f"{count/len(pairs)*100:.1f}%")

    console.print(type_table)

    # ── 3. Query Diversity Check ─────────────────────────────────────────
    console.print("\n[bold]3. Duplicate / Near-Duplicate Check[/bold]")

    queries = [p["query"].lower().strip() for p in pairs]
    unique_queries = set(queries)
    console.print(f"  Unique queries: {len(unique_queries)} / {len(queries)}")
    console.print(f"  Duplicates: {len(queries) - len(unique_queries)}")

    if len(queries) > len(unique_queries):
        dupes = Counter(queries)
        console.print("  Most duplicated:")
        for q, count in dupes.most_common(3):
            if count > 1:
                console.print(f"    [{count}x] {q[:80]}...")

    # ── 4. Quality Flags ─────────────────────────────────────────────────
    console.print("\n[bold]4. Quality Flags[/bold]")

    flags = {
        "too_short_query": [],     # < 15 chars
        "too_long_query": [],      # > 300 chars
        "yes_no_query": [],        # starts with "Does", "Is", "Can"
        "generic_query": [],       # very generic like "what is this about"
        "query_in_passage": [],    # query appears verbatim in passage
    }

    for i, p in enumerate(pairs):
        q = p["query"]
        pos = p["positive"].lower()

        if len(q) < 15:
            flags["too_short_query"].append((i, q))
        if len(q) > 300:
            flags["too_long_query"].append((i, q[:100]))
        if q.lower().startswith(("does ", "is ", "can ", "are ", "do ")):
            flags["yes_no_query"].append((i, q))
        if q.lower() in pos:
            flags["query_in_passage"].append((i, q))

    flag_table = Table(title="Quality Flags")
    flag_table.add_column("Flag", style="bold")
    flag_table.add_column("Count", justify="right")
    flag_table.add_column("Severity")

    for flag, items in flags.items():
        severity = "LOW" if len(items) < 5 else ("MED" if len(items) < 20 else "HIGH")
        color = "green" if severity == "LOW" else ("yellow" if severity == "MED" else "red")
        flag_table.add_row(flag, str(len(items)), f"[{color}]{severity}[/{color}]")

    console.print(flag_table)

    # ── 5. Sample Pairs for Manual Review ────────────────────────────────
    console.print("\n[bold]5. Sample Pairs for Manual Review[/bold]")
    console.print("[dim]Review these to verify query-passage relevance:[/dim]\n")

    import random
    random.seed(42)
    sample_indices = random.sample(range(len(pairs)), min(10, len(pairs)))

    for idx in sample_indices:
        p = pairs[idx]
        console.print(Panel(
            f"[bold cyan]Query:[/bold cyan] {p['query']}\n\n"
            f"[bold green]Passage (first 200 chars):[/bold green]\n{p['positive'][:200]}...\n\n"
            f"[dim]Type: {p.get('query_type', 'unknown')} | "
            f"Chunk: {p.get('chunk_id', 'N/A')} | "
            f"Hard negatives: {len(p.get('hard_negatives', []))}[/dim]",
            title=f"Pair #{idx}",
            border_style="dim",
        ))

    # ── 6. Save inspection report ────────────────────────────────────────
    report = {
        "total_pairs": len(pairs),
        "unique_queries": len(unique_queries),
        "duplicates": len(queries) - len(unique_queries),
        "avg_query_length": sum(query_lengths) / len(query_lengths),
        "avg_passage_length": sum(positive_lengths) / len(positive_lengths),
        "query_type_distribution": dict(type_counts),
        "quality_flags": {k: len(v) for k, v in flags.items()},
    }

    report_path = Path("results/metrics/data_quality_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    console.print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
