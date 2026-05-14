"""
Synthetic Training Data Generator
===================================
Uses LLMs to generate (query, positive_passage) training pairs
from raw corpus chunks. This is the MOST CRITICAL component —
training data quality determines 80% of final model quality.

The pipeline:
1. For each chunk, generate diverse query types using an LLM
2. Each query is paired with its source chunk (positive pair)
3. Hard negatives are mined separately (see hard_negatives.py)
4. Output: JSONL file of (query, positive, metadata) pairs

Why synthetic data generation matters:
- Manual labeling is expensive ($$$) and slow
- LLMs can generate diverse, high-quality training pairs at scale
- This technique is used in production at Google, Cohere, and Anthropic
- It's a cutting-edge approach (TART, InPars, Promptagator papers)
"""

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import track

load_dotenv()
console = Console()

# ── Query type definitions ───────────────────────────────────────────────────
# We generate DIVERSE query types to train robust embeddings.
# A model trained only on factoid queries won't handle conceptual ones well.

QUERY_TYPES = {
    "factoid": {
        "description": "Questions asking for a specific fact, name, date, or number",
        "examples": [
            "What is the termination notice period?",
            "Who are the parties to this agreement?",
            "What is the total contract value?",
        ],
    },
    "conceptual": {
        "description": "Questions asking to explain a concept or clause",
        "examples": [
            "Explain the indemnification obligations in this contract",
            "What does the non-compete clause cover?",
            "Describe the warranty provisions",
        ],
    },
    "yes_no": {
        "description": "Questions that can be answered with yes/no plus justification",
        "examples": [
            "Does this contract include a force majeure clause?",
            "Is there a limitation of liability?",
            "Can the agreement be assigned to a third party?",
        ],
    },
    "comparative": {
        "description": "Questions comparing aspects or seeking differences",
        "examples": [
            "How do the buyer's and seller's obligations differ?",
            "What is the difference between termination and expiration?",
        ],
    },
    "complex": {
        "description": "Multi-part questions requiring synthesis across the passage",
        "examples": [
            "What happens if the buyer breaches the payment terms and fails to cure?",
            "Under what conditions can either party terminate, and what are the consequences?",
        ],
    },
}


class SyntheticDataGenerator:
    """
    Generates synthetic (query, positive_passage) training pairs using an LLM.
    
    Design decisions:
    - We generate 3-5 queries per chunk to maximize training data
    - We vary query types to ensure diverse training signal
    - We include the query type as metadata for analysis
    - We use batch processing with rate limiting for API efficiency
    """

    def __init__(
        self,
        llm_provider: str = "google",
        model_name: Optional[str] = None,
        queries_per_chunk: int = 3,
        output_dir: str = "data/training",
    ):
        """
        Args:
            llm_provider: 'google', 'openai', 'groq', or 'openrouter'
            model_name: Model to use (defaults to provider's default)
            queries_per_chunk: Number of queries to generate per chunk
            output_dir: Where to save generated pairs
        """
        self.llm_provider = llm_provider
        self.queries_per_chunk = queries_per_chunk
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize LLM client
        if llm_provider == "google":
            self.model_name = model_name or "gemini-2.5-flash-lite"
            self._init_google()
        elif llm_provider == "openai":
            self.model_name = model_name or "gpt-4o-mini"
            self._init_openai()
        elif llm_provider == "groq":
            self.model_name = model_name or "llama-3.3-70b-versatile"
            self._init_groq()
        elif llm_provider == "openrouter":
            self.model_name = model_name or "google/gemini-2.0-flash-001"
            self._init_openrouter()
        else:
            raise ValueError(f"Unsupported provider: {llm_provider}")

    def _init_google(self):
        """Initialize Google Gemini client."""
        from google import genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found in environment. "
                "Set it in your .env file."
            )
        self.client = genai.Client(api_key=api_key)
        console.print(
            f"[bold green]✓ Initialized Google Gemini ({self.model_name})[/bold green]"
        )

    def _init_openai(self):
        """Initialize OpenAI client."""
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment. "
                "Set it in your .env file."
            )
        self.client = OpenAI(api_key=api_key)
        console.print(
            f"[bold green]✓ Initialized OpenAI ({self.model_name})[/bold green]"
        )

    def _init_groq(self):
        """Initialize Groq client (free, fast inference)."""
        from groq import Groq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in environment. "
                "Get your free key at: https://console.groq.com/keys"
            )
        self.client = Groq(api_key=api_key)
        console.print(
            f"[bold green]Initialized Groq ({self.model_name})[/bold green]"
        )

    def _init_openrouter(self):
        """Initialize OpenRouter client (OpenAI-compatible, many models)."""
        from openai import OpenAI

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found in environment. "
                "Get your key at: https://openrouter.ai/keys"
            )
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        # OpenRouter uses OpenAI-compatible API
        self.llm_provider = "openai"
        console.print(
            f"[bold green]Initialized OpenRouter ({self.model_name})[/bold green]"
        )

    def generate_training_pairs(
        self,
        chunks: list[dict],
        max_chunks: Optional[int] = None,
        save_every: int = 50,
    ) -> list[dict]:
        """
        Generate synthetic training pairs from corpus chunks.
        
        For each chunk, generates self.queries_per_chunk queries of varying types.
        Saves progress periodically in case of interruption.
        Supports resuming from previous runs by skipping already-processed chunks.
        
        Args:
            chunks: List of chunk dicts from DocumentChunker
            max_chunks: Limit number of chunks to process (for testing)
            save_every: Save intermediate results every N chunks
            
        Returns:
            List of training pair dicts
        """
        chunks_to_process = chunks[:max_chunks] if max_chunks else chunks
        all_pairs = []
        failed_count = 0
        consecutive_failures = 0

        # Resume support: load existing pairs and skip processed chunks
        existing_file = self.output_dir / "synthetic_pairs.jsonl"
        processed_chunk_ids = set()
        if existing_file.exists():
            with open(existing_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        pair = json.loads(line)
                        all_pairs.append(pair)
                        processed_chunk_ids.add(pair.get("chunk_id", ""))
            if processed_chunk_ids:
                console.print(
                    f"[cyan]Resuming: found {len(all_pairs)} existing pairs "
                    f"from {len(processed_chunk_ids)} chunks. Skipping those.[/cyan]"
                )

        remaining = [c for c in chunks_to_process if c["chunk_id"] not in processed_chunk_ids]

        console.print(
            f"[bold blue]Generating queries for {len(remaining)} chunks "
            f"({self.queries_per_chunk} queries/chunk)...[/bold blue]"
        )
        console.print(
            f"[dim]Expected output: ~{len(remaining) * self.queries_per_chunk} "
            f"new training pairs[/dim]"
        )

        for i, chunk in enumerate(remaining):
            try:
                # Randomly select query types for diversity
                query_types = random.sample(
                    list(QUERY_TYPES.keys()),
                    min(self.queries_per_chunk, len(QUERY_TYPES)),
                )

                pairs = self._generate_queries_for_chunk(chunk, query_types)
                all_pairs.extend(pairs)
                consecutive_failures = 0

                # Periodic save (safety net against crashes/API failures)
                if (i + 1) % save_every == 0:
                    self._save_pairs(all_pairs, "synthetic_pairs.jsonl")
                    console.print(
                        f"[dim]  Checkpoint: {len(all_pairs)} pairs saved "
                        f"({i + 1}/{len(remaining)} new chunks)[/dim]"
                    )

                # Rate limiting — Groq free tier needs ~8s between requests
                time.sleep(8)

            except Exception as e:
                failed_count += 1
                consecutive_failures += 1
                console.print(
                    f"[yellow]Warning: Failed on chunk {chunk['chunk_id']}: {e}[/yellow]"
                )
                # Save progress before potential exit
                self._save_pairs(all_pairs, "synthetic_pairs.jsonl")
                if consecutive_failures > 15:
                    console.print(
                        f"[bold red]15 consecutive failures. Saving {len(all_pairs)} pairs and stopping.[/bold red]"
                    )
                    break
                # Extra cooldown after failure
                time.sleep(15)

        # Final save
        output_file = "synthetic_pairs.jsonl"
        self._save_pairs(all_pairs, output_file)
        console.print(
            f"\n[bold green]Generated {len(all_pairs)} total training pairs "
            f"({failed_count} failures)[/bold green]"
        )

        return all_pairs

    def _generate_queries_for_chunk(
        self, chunk: dict, query_types: list[str]
    ) -> list[dict]:
        """
        Generate multiple queries for a single chunk using the LLM.
        
        The prompt is carefully engineered to:
        1. Provide the passage context
        2. Specify the desired query type with examples
        3. Request diverse, natural-sounding queries
        4. Avoid yes/no queries that are too simple
        """
        passage = chunk["text"]

        # Truncate very long passages (LLM context window management)
        if len(passage) > 2000:
            passage = passage[:2000] + "..."

        prompt = self._build_generation_prompt(passage, query_types)

        # Call LLM
        response_text = self._call_llm(prompt)
        if not response_text:
            return []

        # Parse response into individual queries
        queries = self._parse_llm_response(response_text)

        # Create training pairs
        pairs = []
        for query_data in queries:
            pair = {
                "query": query_data["query"],
                "positive": chunk["text"],  # The source chunk IS the positive
                "query_type": query_data.get("type", "unknown"),
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "metadata": {
                    "generation_model": self.model_name,
                    "doc_title": chunk.get("metadata", {}).get("doc_title", ""),
                },
            }
            pairs.append(pair)

        return pairs

    def _build_generation_prompt(
        self, passage: str, query_types: list[str]
    ) -> str:
        """Build the prompt for query generation."""
        type_descriptions = "\n".join(
            f"- {qt}: {QUERY_TYPES[qt]['description']}. "
            f"Example: \"{QUERY_TYPES[qt]['examples'][0]}\""
            for qt in query_types
        )

        prompt = f"""You are an expert at generating search queries for information retrieval training.

Given the following passage from a domain-specific document, generate {len(query_types)} diverse search queries that someone might use to find this passage.

PASSAGE:
\"\"\"
{passage}
\"\"\"

Generate one query of each type:
{type_descriptions}

REQUIREMENTS:
1. Each query should be natural — how a real person would search
2. The query should be answerable ONLY from the given passage
3. Avoid trivially simple queries like "What is X?" when X is a single word
4. Queries should be specific enough that the passage is the BEST answer
5. Do NOT copy phrases verbatim from the passage

OUTPUT FORMAT (JSON array):
[
  {{"query": "your query here", "type": "query_type"}},
  ...
]

Output ONLY the JSON array, nothing else."""

        return prompt

    def _call_llm(self, prompt: str, max_retries: int = 5) -> Optional[str]:
        """Call the LLM with retry logic for rate limits."""
        for attempt in range(max_retries):
            try:
                if self.llm_provider == "google":
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                    )
                    return response.text

                elif self.llm_provider in ("openai", "groq"):
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.7,
                    )
                    return response.choices[0].message.content

            except Exception as e:
                error_str = str(e)
                # Retry on rate limits AND transient server errors
                retryable = (
                    "429" in error_str
                    or "503" in error_str
                    or "500" in error_str
                    or "RESOURCE_EXHAUSTED" in error_str
                    or "UNAVAILABLE" in error_str
                    or "rate" in error_str.lower()
                    or "overloaded" in error_str.lower()
                    or "high demand" in error_str.lower()
                )
                if retryable:
                    wait_time = 15 * (2 ** attempt)  # 15s, 30s, 60s, 120s, 240s
                    console.print(
                        f"[yellow]Retrying (attempt {attempt + 1}/{max_retries}). "
                        f"Waiting {wait_time}s...[/yellow]"
                    )
                    time.sleep(wait_time)
                    continue
                else:
                    console.print(f"[yellow]LLM call failed: {e}[/yellow]")
                    return None

        console.print("[yellow]Max retries reached for this chunk.[/yellow]")
        return None

    def _parse_llm_response(self, response: str) -> list[dict]:
        """Parse LLM response into a list of query dicts."""
        try:
            # Clean up response — remove markdown code blocks if present
            cleaned = response.strip()
            if cleaned.startswith("```"):
                # Remove ```json and ``` wrappers
                lines = cleaned.split("\n")
                cleaned = "\n".join(lines[1:-1])

            queries = json.loads(cleaned)
            if isinstance(queries, list):
                return [q for q in queries if "query" in q and q["query"].strip()]
            return []

        except json.JSONDecodeError:
            # Fallback: try to extract queries line by line
            queries = []
            for line in response.split("\n"):
                line = line.strip().strip("-").strip("•").strip()
                if line and len(line) > 10 and "?" in line:
                    queries.append({"query": line, "type": "unknown"})
            return queries

    def _save_pairs(self, pairs: list[dict], filename: str):
        """Save training pairs to JSONL."""
        output_file = self.output_dir / filename
        with open(output_file, "w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    def split_train_val_test(
        self,
        pairs: list[dict],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42,
    ) -> dict[str, list[dict]]:
        """
        Split pairs into train/val/test sets.
        
        CRITICAL: Split by DOCUMENT, not by query!
        Otherwise you get data leakage (queries from same doc in train AND test).
        
        Args:
            pairs: List of all training pairs
            train_ratio: Fraction for training
            val_ratio: Fraction for validation (test = 1 - train - val)
            seed: Random seed for reproducibility
            
        Returns:
            Dict with 'train', 'val', 'test' lists
        """
        random.seed(seed)

        # Group pairs by document
        doc_pairs: dict[str, list[dict]] = {}
        for pair in pairs:
            doc_id = pair["doc_id"]
            if doc_id not in doc_pairs:
                doc_pairs[doc_id] = []
            doc_pairs[doc_id].append(pair)

        # Shuffle and split document IDs
        doc_ids = list(doc_pairs.keys())
        random.shuffle(doc_ids)

        n_train = int(len(doc_ids) * train_ratio)
        n_val = int(len(doc_ids) * val_ratio)

        train_doc_ids = set(doc_ids[:n_train])
        val_doc_ids = set(doc_ids[n_train : n_train + n_val])
        test_doc_ids = set(doc_ids[n_train + n_val :])

        splits = {
            "train": [p for did in train_doc_ids for p in doc_pairs[did]],
            "val": [p for did in val_doc_ids for p in doc_pairs[did]],
            "test": [p for did in test_doc_ids for p in doc_pairs[did]],
        }

        # Save each split
        for split_name, split_pairs in splits.items():
            random.shuffle(split_pairs)
            self._save_pairs(split_pairs, f"{split_name}.jsonl")
            console.print(
                f"  {split_name}: {len(split_pairs)} pairs "
                f"({len([d for d in (train_doc_ids if split_name == 'train' else val_doc_ids if split_name == 'val' else test_doc_ids)])} docs)"
            )

        console.print(
            f"[bold green]✓ Split into train/val/test "
            f"({len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])})[/bold green]"
        )

        return splits


if __name__ == "__main__":
    # Quick test with a sample chunk
    console.print("[bold]Synthetic Data Generator — Test Run[/bold]\n")

    sample_chunk = {
        "chunk_id": "test_001_chunk_0",
        "doc_id": "test_001",
        "text": (
            "This Agreement shall be governed by and construed in accordance with "
            "the laws of the State of Delaware. The total consideration for the "
            "transaction shall be $2,500,000 USD, payable in four quarterly "
            "installments. The Buyer, Acme Corporation, agrees to maintain "
            "confidentiality of all proprietary information for a period of "
            "five years following termination of this Agreement."
        ),
        "metadata": {"doc_title": "Sample Agreement"},
    }

    console.print("To test, set your GOOGLE_API_KEY in .env and run:")
    console.print("  python -m src.data_prep.synthetic_generator")
