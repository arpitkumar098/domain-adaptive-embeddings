"""
RAG Pipeline with Swappable Embeddings
========================================
A minimal but complete RAG pipeline designed to A/B test
different embedding models on the SAME pipeline.

The key insight: to prove fine-tuning helps, you swap ONLY
the embedding model and keep everything else identical.
Any improvement in answer quality is directly attributable
to the better embeddings.
"""

import json
import os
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

console = Console()


class RAGPipeline:
    """
    A RAG pipeline with swappable embedding models.
    
    Architecture:
    Query → Embed(model) → FAISS Retrieve → Re-rank → LLM Generate → Answer
    
    The embedding model is the ONLY variable.
    Everything else (retriever config, LLM, prompt) stays constant.
    """

    def __init__(
        self,
        embedding_model_path: str,
        llm_provider: str = "google",
        llm_model: str = "gemini-2.0-flash",
        top_k: int = 5,
    ):
        """
        Args:
            embedding_model_path: Local path or HuggingFace model ID
            llm_provider: 'google' or 'openai'
            llm_model: LLM model name for answer generation
            top_k: Number of chunks to retrieve
        """
        self.embedding_model_path = embedding_model_path
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.top_k = top_k
        self.model = None
        self.index = None
        self.chunk_texts = None
        self.chunk_ids = None

    def build(self, corpus_chunks: list[dict]):
        """
        Build the RAG pipeline: load model, embed corpus, build index.
        
        Args:
            corpus_chunks: List of chunk dicts with 'chunk_id' and 'text'
        """
        import faiss
        from sentence_transformers import SentenceTransformer

        # Load embedding model
        console.print(
            f"[bold blue]Building RAG pipeline with: "
            f"{self.embedding_model_path}[/bold blue]"
        )
        self.model = SentenceTransformer(self.embedding_model_path)

        # Store chunk data
        self.chunk_ids = [c["chunk_id"] for c in corpus_chunks]
        self.chunk_texts = [c["text"] for c in corpus_chunks]
        self.chunk_map = {c["chunk_id"]: c for c in corpus_chunks}

        # Embed corpus
        console.print(f"  Embedding {len(self.chunk_texts)} chunks...")
        corpus_embeddings = self.model.encode(
            self.chunk_texts,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        # Build FAISS index
        dim = corpus_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(corpus_embeddings.astype(np.float32))

        console.print(
            f"[bold green]✓ Pipeline ready ({dim}-dim, "
            f"{self.index.ntotal} chunks indexed)[/bold green]"
        )

        # Initialize LLM
        self._init_llm()

    def query(self, question: str) -> dict:
        """
        Run a RAG query: retrieve → generate → return.
        
        Args:
            question: User's question
            
        Returns:
            Dict with 'answer', 'retrieved_chunks', 'chunk_ids'
        """
        if self.index is None:
            raise ValueError("Pipeline not built. Call build() first.")

        # Embed query
        query_embedding = self.model.encode(
            [question], normalize_embeddings=True
        ).astype(np.float32)

        # Retrieve
        scores, indices = self.index.search(query_embedding, self.top_k)

        retrieved_chunks = []
        retrieved_ids = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                chunk_id = self.chunk_ids[idx]
                retrieved_chunks.append({
                    "chunk_id": chunk_id,
                    "text": self.chunk_texts[idx],
                    "score": float(score),
                })
                retrieved_ids.append(chunk_id)

        # Generate answer
        context = "\n\n---\n\n".join(
            f"[Source {i+1}]: {c['text']}" for i, c in enumerate(retrieved_chunks)
        )
        answer = self._generate_answer(question, context)

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "retrieved_chunk_ids": retrieved_ids,
            "model_used": self.embedding_model_path,
        }

    def _init_llm(self):
        """Initialize the LLM client for answer generation."""
        if self.llm_provider == "google":
            from google import genai

            api_key = os.getenv("GOOGLE_API_KEY")
            if api_key:
                self.llm_client = genai.Client(api_key=api_key)
            else:
                console.print(
                    "[yellow]Warning: GOOGLE_API_KEY not set. "
                    "Answer generation will be disabled.[/yellow]"
                )
                self.llm_client = None

        elif self.llm_provider == "openai":
            from openai import OpenAI

            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                self.llm_client = OpenAI(api_key=api_key)
            else:
                console.print(
                    "[yellow]Warning: OPENAI_API_KEY not set. "
                    "Answer generation will be disabled.[/yellow]"
                )
                self.llm_client = None

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate an answer using the LLM with retrieved context."""
        if self.llm_client is None:
            return "[LLM not configured — set API key in .env]"

        prompt = f"""Answer the following question based ONLY on the provided context.
If the context doesn't contain enough information, say "I don't have enough information to answer this."

Context:
{context}

Question: {question}

Answer:"""

        try:
            if self.llm_provider == "google":
                response = self.llm_client.models.generate_content(
                    model=self.llm_model,
                    contents=prompt,
                )
                return response.text

            elif self.llm_provider == "openai":
                response = self.llm_client.chat.completions.create(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                )
                return response.choices[0].message.content

        except Exception as e:
            return f"[Generation failed: {e}]"


def compare_rag_pipelines(
    base_model_path: str,
    finetuned_model_path: str,
    corpus_chunks: list[dict],
    test_queries: list[str],
    llm_provider: str = "google",
) -> dict:
    """
    Run the same queries through two RAG pipelines (base vs fine-tuned)
    and compare the results side-by-side.
    
    This is the ULTIMATE proof that fine-tuning helped:
    Same pipeline, same LLM, same corpus, same questions —
    only the embeddings changed.
    
    Args:
        base_model_path: Path to base embedding model
        finetuned_model_path: Path to fine-tuned embedding model
        corpus_chunks: Corpus chunks to index
        test_queries: List of test questions
        llm_provider: LLM provider for answer generation
        
    Returns:
        Dict with side-by-side comparison results
    """
    console.print("[bold blue]Building BASE pipeline...[/bold blue]")
    base_pipeline = RAGPipeline(base_model_path, llm_provider=llm_provider)
    base_pipeline.build(corpus_chunks)

    console.print("\n[bold blue]Building FINE-TUNED pipeline...[/bold blue]")
    ft_pipeline = RAGPipeline(finetuned_model_path, llm_provider=llm_provider)
    ft_pipeline.build(corpus_chunks)

    comparisons = []
    for query in test_queries:
        base_result = base_pipeline.query(query)
        ft_result = ft_pipeline.query(query)

        comparisons.append({
            "query": query,
            "base": {
                "answer": base_result["answer"],
                "retrieved_ids": base_result["retrieved_chunk_ids"],
                "top_score": base_result["retrieved_chunks"][0]["score"]
                if base_result["retrieved_chunks"]
                else 0,
            },
            "finetuned": {
                "answer": ft_result["answer"],
                "retrieved_ids": ft_result["retrieved_chunk_ids"],
                "top_score": ft_result["retrieved_chunks"][0]["score"]
                if ft_result["retrieved_chunks"]
                else 0,
            },
            "retrieval_overlap": len(
                set(base_result["retrieved_chunk_ids"])
                & set(ft_result["retrieved_chunk_ids"])
            )
            / max(
                len(base_result["retrieved_chunk_ids"]),
                len(ft_result["retrieved_chunk_ids"]),
                1,
            ),
        })

    # Summary stats
    avg_overlap = np.mean([c["retrieval_overlap"] for c in comparisons])
    console.print(f"\n[bold]Comparison Summary:[/bold]")
    console.print(f"  Queries tested: {len(comparisons)}")
    console.print(
        f"  Average retrieval overlap: {avg_overlap:.1%} "
        f"(lower = more different = fine-tuning changed retrieval)"
    )

    return {"comparisons": comparisons, "avg_retrieval_overlap": float(avg_overlap)}
