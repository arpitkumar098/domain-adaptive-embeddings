"""
Hard Negative Mining
=====================
Finds semantically similar but IRRELEVANT passages for each query.

WHY this is critical:
- Easy negatives (random passages) are useless for training
  → The model already knows "contract law" ≠ "chocolate recipe"
- Hard negatives force the model to learn FINE-GRAINED distinctions
  → "contract termination" vs "contract renewal" — similar words, different meaning!

HOW it works:
1. Embed all corpus chunks with the BASE model (before fine-tuning)
2. For each training query, retrieve top-K most similar chunks
3. Remove the actual positive (relevant) chunk
4. The remaining top chunks are your hard negatives
   → They FOOL the current model but aren't actually relevant

This is the technique that separates good retrieval from great retrieval.
Papers: "Hard Negatives for Contrastive Learning" (Robinson et al.)
"""

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

from rich.console import Console
from rich.progress import track

console = Console()


class HardNegativeMiner:
    """
    Mines hard negative passages for contrastive training.
    
    A "hard negative" is a passage that:
    - Is semantically SIMILAR to the query (cosine sim > 0.3)
    - But is NOT actually relevant (not the positive passage)
    - Is hard enough to fool the current model
    
    The similarity thresholds are tunable:
    - min_similarity: below this = too easy, model already handles it
    - max_similarity: above this = might actually be relevant (false negative risk)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        num_negatives: int = 5,
        min_similarity: float = 0.3,
        max_similarity: float = 0.85,
    ):
        """
        Args:
            model_name: Base embedding model to use for mining
            num_negatives: Number of hard negatives per query
            min_similarity: Minimum cosine similarity threshold
            max_similarity: Maximum cosine similarity threshold
        """
        self.model_name = model_name
        self.num_negatives = num_negatives
        self.min_similarity = min_similarity
        self.max_similarity = max_similarity
        self.model = None
        self.chunk_embeddings = None
        self.chunk_ids = None

    def _load_model(self):
        """Lazy-load the embedding model."""
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            console.print(
                f"[bold blue]Loading base model: {self.model_name}...[/bold blue]"
            )
            self.model = SentenceTransformer(self.model_name)
            console.print("[bold green]✓ Model loaded[/bold green]")

    def build_index(self, chunks: list[dict], batch_size: int = 256):
        """
        Embed all corpus chunks and build a FAISS index for fast retrieval.
        
        This is a one-time operation. The index is kept in memory
        and reused for all hard negative queries.
        
        Args:
            chunks: List of chunk dicts with 'chunk_id' and 'text'
            batch_size: Batch size for embedding
        """
        import faiss

        self._load_model()

        console.print(
            f"[bold blue]Building FAISS index from {len(chunks)} chunks...[/bold blue]"
        )

        # Extract texts and IDs
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        chunk_texts = [c["text"] for c in chunks]

        # Create a mapping from chunk_id to text for later use
        self.chunk_text_map = {c["chunk_id"]: c["text"] for c in chunks}

        # Embed all chunks
        self.chunk_embeddings = self.model.encode(
            chunk_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # For cosine similarity via dot product
        )

        # Build FAISS index (Inner Product = cosine similarity with normalized vectors)
        dimension = self.chunk_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.chunk_embeddings.astype(np.float32))

        console.print(
            f"[bold green]✓ FAISS index built: {self.index.ntotal} vectors, "
            f"{dimension} dimensions[/bold green]"
        )

    def mine_hard_negatives(
        self,
        training_pairs: list[dict],
        top_k: int = 30,
    ) -> list[dict]:
        """
        Mine hard negatives for each training pair.
        
        For each (query, positive) pair:
        1. Embed the query
        2. Search the FAISS index for top-K similar chunks
        3. Filter out the positive chunk (and chunks from the same document)
        4. Filter by similarity thresholds
        5. Return top-N hard negatives
        
        Args:
            training_pairs: List of dicts with 'query', 'positive', 'chunk_id', 'doc_id'
            top_k: Number of candidates to retrieve before filtering
            
        Returns:
            Updated training pairs with 'hard_negatives' field added
        """
        self._load_model()

        if self.index is None:
            raise ValueError(
                "Index not built. Call build_index() first with your corpus chunks."
            )

        console.print(
            f"[bold blue]Mining hard negatives for {len(training_pairs)} pairs...[/bold blue]"
        )

        # Embed all queries
        queries = [p["query"] for p in training_pairs]
        query_embeddings = self.model.encode(
            queries,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        # Search FAISS index for each query
        scores, indices = self.index.search(
            query_embeddings.astype(np.float32), top_k
        )

        enriched_pairs = []
        stats = {"total": 0, "with_negatives": 0, "avg_negatives": 0}

        for i, pair in enumerate(
            track(training_pairs, description="Mining hard negatives...")
        ):
            positive_chunk_id = pair["chunk_id"]
            positive_doc_id = pair["doc_id"]

            hard_negatives = []
            for j in range(top_k):
                idx = indices[i][j]
                score = float(scores[i][j])
                candidate_id = self.chunk_ids[idx]

                # Skip: the positive passage itself
                if candidate_id == positive_chunk_id:
                    continue

                # Skip: chunks from the same document (might be relevant)
                if candidate_id.startswith(positive_doc_id):
                    continue

                # Filter by similarity thresholds
                if score < self.min_similarity:
                    continue  # Too easy
                if score > self.max_similarity:
                    continue  # Might be actually relevant

                hard_negatives.append(
                    {
                        "chunk_id": candidate_id,
                        "text": self.chunk_text_map[candidate_id],
                        "similarity": round(score, 4),
                    }
                )

                if len(hard_negatives) >= self.num_negatives:
                    break

            # Add hard negatives to the pair
            enriched_pair = {
                **pair,
                "hard_negatives": [hn["text"] for hn in hard_negatives],
                "hard_negative_ids": [hn["chunk_id"] for hn in hard_negatives],
                "hard_negative_scores": [hn["similarity"] for hn in hard_negatives],
            }
            enriched_pairs.append(enriched_pair)

            stats["total"] += 1
            if hard_negatives:
                stats["with_negatives"] += 1
                stats["avg_negatives"] += len(hard_negatives)

        # Report stats
        if stats["with_negatives"] > 0:
            stats["avg_negatives"] /= stats["with_negatives"]

        console.print(
            f"\n[bold green]✓ Hard negative mining complete:[/bold green]"
        )
        console.print(
            f"  Pairs with negatives: {stats['with_negatives']}/{stats['total']} "
            f"({stats['with_negatives']/stats['total']*100:.1f}%)"
        )
        console.print(
            f"  Average negatives per pair: {stats['avg_negatives']:.1f}"
        )

        return enriched_pairs

    def save_enriched_pairs(self, pairs: list[dict], output_path: str):
        """Save enriched training pairs to JSONL."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")

        console.print(f"[dim]Saved {len(pairs)} enriched pairs to {output_file}[/dim]")


if __name__ == "__main__":
    console.print("[bold]Hard Negative Miner — Info[/bold]\n")
    console.print("Usage:")
    console.print("  1. Build index: miner.build_index(chunks)")
    console.print("  2. Mine negatives: miner.mine_hard_negatives(training_pairs)")
    console.print("\nThe miner uses your BASE model's embeddings to find")
    console.print("passages that are similar-but-irrelevant — these are the")
    console.print("hard negatives that make your fine-tuned model strong.")
