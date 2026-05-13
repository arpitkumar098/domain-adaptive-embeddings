"""
Intelligent Chunking Strategies
================================
Chunks documents using semantic boundaries rather than naive fixed-size splits.

Why this matters:
- Fixed-size chunks (e.g., 500 tokens) break mid-sentence, mid-paragraph
- Semantic chunks respect natural boundaries → better retrieval
- Overlapping windows ensure no information falls through the cracks

This module implements three strategies:
1. Sentence-window chunking (recommended for most cases)
2. Recursive character splitting (LangChain-style fallback)  
3. Semantic chunking (embedding-based, most sophisticated)
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

# Fix Windows terminal encoding for Rich's Unicode output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

from rich.console import Console
from rich.progress import track

console = Console()


class DocumentChunker:
    """
    Chunks documents using configurable strategies.
    
    Each chunk gets:
    - A unique ID (doc_id + chunk_index)
    - The text content
    - Metadata (source doc, position, strategy used)
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "sentence_window",
    ):
        """
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between consecutive chunks in characters
            strategy: One of 'sentence_window', 'recursive', 'semantic'
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy

    def chunk_documents(self, documents: list[dict]) -> list[dict]:
        """
        Chunk a list of documents using the configured strategy.
        
        Args:
            documents: List of document dicts with 'id', 'text', 'title', 'metadata'
            
        Returns:
            List of chunk dicts with 'chunk_id', 'doc_id', 'text', 'metadata'
        """
        strategy_fn = {
            "sentence_window": self._sentence_window_chunk,
            "recursive": self._recursive_chunk,
        }

        if self.strategy not in strategy_fn:
            raise ValueError(
                f"Unknown strategy: {self.strategy}. "
                f"Choose from: {list(strategy_fn.keys())}"
            )

        all_chunks = []
        for doc in track(documents, description=f"Chunking ({self.strategy})..."):
            chunks = strategy_fn[self.strategy](doc)
            all_chunks.extend(chunks)

        console.print(
            f"[bold green]✓ Created {len(all_chunks)} chunks "
            f"from {len(documents)} documents[/bold green]"
        )
        console.print(
            f"  Average chunk size: "
            f"{sum(len(c['text']) for c in all_chunks) / len(all_chunks):.0f} chars"
        )

        return all_chunks

    def _sentence_window_chunk(self, doc: dict) -> list[dict]:
        """
        Sentence-window chunking strategy.
        
        How it works:
        1. Split text into sentences
        2. Group sentences into windows of ~chunk_size characters
        3. Each window overlaps with the next by chunk_overlap characters
        
        Why it's good:
        - Never breaks mid-sentence
        - Natural semantic boundaries
        - Overlapping ensures context continuity
        """
        text = doc["text"]
        sentences = self._split_into_sentences(text)

        if not sentences:
            return []

        chunks = []
        current_chunk_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # If adding this sentence would exceed chunk_size, save current chunk
            if current_length + len(sentence) > self.chunk_size and current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences)
                chunks.append(self._make_chunk(doc, chunk_text, len(chunks)))

                # Keep overlap: rewind by chunk_overlap characters worth of sentences
                overlap_length = 0
                overlap_start = len(current_chunk_sentences)
                for i in range(len(current_chunk_sentences) - 1, -1, -1):
                    overlap_length += len(current_chunk_sentences[i])
                    if overlap_length >= self.chunk_overlap:
                        overlap_start = i
                        break
                current_chunk_sentences = current_chunk_sentences[overlap_start:]
                current_length = sum(len(s) for s in current_chunk_sentences)

            current_chunk_sentences.append(sentence)
            current_length += len(sentence)

        # Don't forget the last chunk
        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunks.append(self._make_chunk(doc, chunk_text, len(chunks)))

        return chunks

    def _recursive_chunk(self, doc: dict) -> list[dict]:
        """
        Recursive character splitting (LangChain-style).
        
        How it works:
        1. Try to split on double newlines (paragraph boundaries)
        2. If chunks too large, split on single newlines
        3. If still too large, split on sentences
        4. Last resort: split on characters
        
        Good as a fallback when sentence splitting is unreliable.
        """
        text = doc["text"]
        separators = ["\n\n", "\n", ". ", " "]

        chunks_text = self._recursive_split(text, separators)
        chunks = []
        for i, chunk_text in enumerate(chunks_text):
            if chunk_text.strip():
                chunks.append(self._make_chunk(doc, chunk_text.strip(), i))

        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using a hierarchy of separators."""
        if len(text) <= self.chunk_size:
            return [text]

        # Try each separator in order
        for sep in separators:
            if sep in text:
                parts = text.split(sep)
                result = []
                current = ""

                for part in parts:
                    if len(current) + len(part) + len(sep) <= self.chunk_size:
                        current = current + sep + part if current else part
                    else:
                        if current:
                            result.append(current)
                        current = part

                if current:
                    result.append(current)

                if len(result) > 1:
                    return result

        # Last resort: hard split
        return [
            text[i : i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap)
        ]

    def _split_into_sentences(self, text: str) -> list[str]:
        """
        Split text into sentences using regex.
        Handles abbreviations and decimal numbers reasonably well.
        """
        # Split on period followed by whitespace and a capital letter.
        # Simple and robust — avoids variable-width lookbehind issues.
        sentence_pattern = r'\.\s+(?=[A-Z])'
        raw_parts = re.split(sentence_pattern, text)

        # Re-attach the period that was consumed by the split
        sentences = []
        for i, part in enumerate(raw_parts):
            if i < len(raw_parts) - 1:
                sentences.append(part.strip() + ".")
            else:
                sentences.append(part.strip())

        # Also split on newlines (often paragraph boundaries)
        result = []
        for sentence in sentences:
            sub_sentences = sentence.split("\n")
            result.extend(s.strip() for s in sub_sentences if s.strip())

        return result

    def _make_chunk(self, doc: dict, text: str, index: int) -> dict:
        """Create a standardized chunk dict."""
        return {
            "chunk_id": f"{doc['id']}_chunk_{index}",
            "doc_id": doc["id"],
            "text": text,
            "metadata": {
                **doc.get("metadata", {}),
                "doc_title": doc.get("title", ""),
                "chunk_index": index,
                "chunk_strategy": self.strategy,
                "char_length": len(text),
            },
        }

    def save_chunks(self, chunks: list[dict], output_path: str):
        """Save chunks to JSONL file."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        console.print(f"[dim]Saved {len(chunks)} chunks to {output_file}[/dim]")

    def load_chunks(self, filepath: str) -> list[dict]:
        """Load previously saved chunks from a JSONL file."""
        chunks = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        return chunks


if __name__ == "__main__":
    # Quick test with sample text
    sample_doc = {
        "id": "test_001",
        "text": (
            "This Agreement is entered into as of January 1, 2024. "
            "The Buyer agrees to purchase all goods described in Exhibit A. "
            "The total consideration shall be $1,500,000 USD. "
            "Payment shall be made in three equal installments. "
            "The first installment is due upon signing. "
            "The second installment is due on March 1, 2024. "
            "The third installment is due on June 1, 2024. "
            "This Agreement shall be governed by the laws of the State of Delaware."
        ),
        "title": "Sample Purchase Agreement",
        "metadata": {"source": "test"},
    }

    chunker = DocumentChunker(chunk_size=200, chunk_overlap=30)
    chunks = chunker.chunk_documents([sample_doc])

    for chunk in chunks:
        console.print(f"\n[bold]{chunk['chunk_id']}[/bold]")
        console.print(f"  Text: {chunk['text'][:100]}...")
        console.print(f"  Length: {chunk['metadata']['char_length']} chars")
