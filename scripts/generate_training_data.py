"""
Script: Generate Synthetic Training Data
==========================================
CLI entrypoint for the full data preparation pipeline:
1. Load corpus → 2. Chunk → 3. Generate synthetic queries → 4. Mine hard negatives → 5. Split

Usage:
    python scripts/generate_training_data.py --source cuad --max-docs 50
    python scripts/generate_training_data.py --source pubmed --num-docs 1000
    python scripts/generate_training_data.py --source local --path ./my_documents
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic training data for embedding fine-tuning"
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["cuad", "pubmed", "local_pdf", "local_text"],
        default="cuad",
        help="Corpus source to load",
    )
    parser.add_argument(
        "--max-docs", type=int, default=None, help="Max documents to load"
    )
    parser.add_argument(
        "--num-docs", type=int, default=2000, help="Number of docs (for pubmed)"
    )
    parser.add_argument(
        "--path", type=str, default=None, help="Path for local documents"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=512, help="Target chunk size in chars"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=50, help="Chunk overlap in chars"
    )
    parser.add_argument(
        "--queries-per-chunk",
        type=int,
        default=3,
        help="Queries to generate per chunk",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Max chunks to generate queries for (for testing)",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        choices=["google", "openai", "groq", "openrouter"],
        default="groq",
        help="LLM provider for synthetic data generation (default: groq)",
    )
    parser.add_argument(
        "--skip-mining",
        action="store_true",
        help="Skip hard negative mining (if you want to do it separately)",
    )

    args = parser.parse_args()

    console.print(
        Panel(
            "[bold]Domain-Adaptive Embedding Fine-Tuning Pipeline[/bold]\n"
            "Stage 1: Data Preparation",
            style="blue",
        )
    )

    # ── Step 1: Load corpus ──────────────────────────────────────────────
    console.print("\n[bold]Step 1/5: Loading corpus...[/bold]")
    from src.data_prep.corpus_loader import CorpusLoader

    loader = CorpusLoader()

    if args.source == "cuad":
        documents = loader.load_cuad_legal(max_docs=args.max_docs)
    elif args.source == "pubmed":
        documents = loader.load_pubmed_medical(num_docs=args.num_docs)
    elif args.source == "local_pdf":
        if not args.path:
            console.print("[red]--path required for local_pdf source[/red]")
            return
        documents = loader.load_local_pdfs(args.path)
    elif args.source == "local_text":
        if not args.path:
            console.print("[red]--path required for local_text source[/red]")
            return
        documents = loader.load_local_texts(args.path)

    if not documents:
        console.print("[bold red]No documents loaded. Exiting.[/bold red]")
        return

    # ── Step 2: Chunk documents ──────────────────────────────────────────
    console.print("\n[bold]Step 2/5: Chunking documents...[/bold]")
    from src.data_prep.chunker import DocumentChunker

    chunker = DocumentChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        strategy="sentence_window",
    )
    chunks = chunker.chunk_documents(documents)
    chunker.save_chunks(chunks, "data/processed/chunks.jsonl")

    # ── Step 3: Generate synthetic queries ───────────────────────────────
    console.print("\n[bold]Step 3/5: Generating synthetic training pairs...[/bold]")
    from src.data_prep.synthetic_generator import SyntheticDataGenerator

    generator = SyntheticDataGenerator(
        llm_provider=args.llm_provider,
        queries_per_chunk=args.queries_per_chunk,
    )
    pairs = generator.generate_training_pairs(
        chunks, max_chunks=args.max_chunks
    )

    if not pairs:
        console.print("[bold red]No pairs generated. Check your API key.[/bold red]")
        return

    # ── Step 4: Mine hard negatives ──────────────────────────────────────
    if not args.skip_mining:
        console.print("\n[bold]Step 4/5: Mining hard negatives...[/bold]")
        from src.mining.hard_negatives import HardNegativeMiner

        miner = HardNegativeMiner()
        miner.build_index(chunks)
        enriched_pairs = miner.mine_hard_negatives(pairs)
        miner.save_enriched_pairs(
            enriched_pairs, "data/training/enriched_pairs.jsonl"
        )
    else:
        console.print("\n[bold]Step 4/5: Skipping hard negative mining[/bold]")
        enriched_pairs = pairs

    # ── Step 5: Split into train/val/test ────────────────────────────────
    console.print("\n[bold]Step 5/5: Splitting data...[/bold]")
    splits = generator.split_train_val_test(enriched_pairs)

    # ── Summary ──────────────────────────────────────────────────────────
    console.print(
        Panel(
            f"[bold green]✓ Data preparation complete![/bold green]\n\n"
            f"Documents loaded: {len(documents)}\n"
            f"Chunks created: {len(chunks)}\n"
            f"Training pairs: {len(enriched_pairs)}\n"
            f"  Train: {len(splits['train'])}\n"
            f"  Val: {len(splits['val'])}\n"
            f"  Test: {len(splits['test'])}\n\n"
            f"[bold]Next step:[/bold] python scripts/train.py",
            title="Summary",
            style="green",
        )
    )


if __name__ == "__main__":
    main()
