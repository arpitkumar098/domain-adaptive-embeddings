"""
Statistical Significance Testing
==================================
Paired bootstrap test to determine if the fine-tuned model's
improvement over the base model is statistically significant.

This is the test that separates "it looks better" from "it IS better."

Usage:
    python scripts/significance_test.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def paired_bootstrap_test(
    scores_a: list[float],
    scores_b: list[float],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap significance test.
    
    Tests H0: model_a and model_b have the same mean performance.
    Tests H1: model_b is better than model_a.
    
    This is the CORRECT test because:
    - Same queries evaluated on both models (paired)
    - Non-parametric (no normality assumption)
    - Handles small sample sizes well
    
    Args:
        scores_a: Per-query NDCG scores for model A (base)
        scores_b: Per-query NDCG scores for model B (fine-tuned)
        n_bootstrap: Number of bootstrap samples
        seed: Random seed for reproducibility
        
    Returns:
        Dict with p_value, mean_diff, ci_lower, ci_upper, significant
    """
    rng = np.random.RandomState(seed)
    a = np.array(scores_a)
    b = np.array(scores_b)
    n = len(a)
    
    assert len(a) == len(b), f"Score arrays must be same length: {len(a)} vs {len(b)}"
    
    # Observed difference (B - A)
    observed_diff = np.mean(b) - np.mean(a)
    
    # Bootstrap: resample paired differences
    diffs = b - a
    bootstrap_diffs = np.array([
        np.mean(rng.choice(diffs, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])
    
    # p-value: fraction of bootstrap samples where diff <= 0
    # (one-sided test: is B significantly BETTER than A?)
    p_value = float(np.mean(bootstrap_diffs <= 0))
    
    # 95% CI on the difference
    ci_lower = float(np.percentile(bootstrap_diffs, 2.5))
    ci_upper = float(np.percentile(bootstrap_diffs, 97.5))
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt((np.std(a)**2 + np.std(b)**2) / 2)
    cohens_d = observed_diff / pooled_std if pooled_std > 0 else 0.0
    
    return {
        "observed_diff": float(observed_diff),
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "significant_at_005": p_value < 0.05,
        "significant_at_001": p_value < 0.01,
        "cohens_d": float(cohens_d),
        "n_queries": n,
        "n_bootstrap": n_bootstrap,
    }


def main():
    console.print(Panel(
        "[bold]Paired Bootstrap Significance Test[/bold]\n"
        "H0: Fine-tuned model = Base model\n"
        "H1: Fine-tuned model > Base model",
        style="blue",
    ))
    
    # Load benchmark results
    results_path = Path("results/metrics/benchmark_results.json")
    if not results_path.exists():
        console.print("[red]No benchmark results found. Run evaluate.py first.[/red]")
        return
    
    with open(results_path) as f:
        results = json.load(f)
    
    # Find base and fine-tuned results
    base = next((r for r in results if "MiniLM" in r["model_name"]), None)
    ft = next((r for r in results if "Fine-tuned" in r["model_name"]), None)
    
    if not base or not ft:
        console.print("[red]Need both base and fine-tuned results.[/red]")
        return
    
    base_scores = base["per_query_ndcg10"]
    ft_scores = ft["per_query_ndcg10"]
    
    console.print(f"\nBase model: {base['model_name']} (n={len(base_scores)} queries)")
    console.print(f"Fine-tuned: {ft['model_name']} (n={len(ft_scores)} queries)")
    
    # Run test
    result = paired_bootstrap_test(base_scores, ft_scores)
    
    # Display results
    table = Table(title="Significance Test Results")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    
    table.add_row("Mean NDCG@10 (base)", f"{np.mean(base_scores):.4f}")
    table.add_row("Mean NDCG@10 (fine-tuned)", f"{np.mean(ft_scores):.4f}")
    table.add_row("Observed difference", f"{result['observed_diff']:+.4f}")
    table.add_row("", "")
    table.add_row("p-value (one-sided)", f"{result['p_value']:.4f}")
    
    sig_color = "green" if result["significant_at_005"] else "red"
    table.add_row(
        "Significant at alpha=0.05?",
        f"[{sig_color}]{'YES' if result['significant_at_005'] else 'NO'}[/{sig_color}]"
    )
    table.add_row(
        "Significant at alpha=0.01?",
        f"[{sig_color}]{'YES' if result['significant_at_001'] else 'NO'}[/{sig_color}]"
    )
    table.add_row("", "")
    table.add_row("95% CI of difference", f"[{result['ci_lower']:+.4f}, {result['ci_upper']:+.4f}]")
    table.add_row("Cohen's d (effect size)", f"{result['cohens_d']:.4f}")
    
    # Interpret effect size
    d = abs(result["cohens_d"])
    if d < 0.2:
        effect = "negligible"
    elif d < 0.5:
        effect = "small"
    elif d < 0.8:
        effect = "medium"
    else:
        effect = "large"
    table.add_row("Effect size interpretation", effect)
    
    console.print(table)
    
    # Conclusion
    if result["significant_at_005"]:
        console.print(Panel(
            f"[green]PASS: The improvement IS statistically significant (p={result['p_value']:.4f}).[/green]\n"
            f"Fine-tuning produced a real, measurable improvement of {result['observed_diff']:+.4f} NDCG@10.",
            title="Conclusion",
            style="green",
        ))
    else:
        console.print(Panel(
            f"[yellow]WARN: The improvement is NOT statistically significant (p={result['p_value']:.4f}).[/yellow]\n\n"
            f"The observed difference of {result['observed_diff']:+.4f} NDCG@10 could be due to chance.\n"
            f"95% CI includes zero: [{result['ci_lower']:+.4f}, {result['ci_upper']:+.4f}]\n\n"
            f"[bold]To achieve significance, consider:[/bold]\n"
            f"  1. More training data (current: 234 pairs -> target: 5000+)\n"
            f"  2. Larger base model (BGE-base-en-v1.5, 768d)\n"
            f"  3. Hyperparameter tuning (see docs/scaling_roadmap.md)",
            title="Conclusion",
            style="yellow",
        ))
    
    # Save results
    output_path = Path("results/metrics/significance_test.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    console.print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
