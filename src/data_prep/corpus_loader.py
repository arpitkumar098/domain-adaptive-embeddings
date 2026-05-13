"""
Corpus Loader
=============
Loads and preprocesses raw domain documents from various sources.
Supports: HuggingFace datasets, local PDFs, and text files.
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

from rich.console import Console
from rich.progress import track

console = Console()


class CorpusLoader:
    """
    Loads domain corpus from various sources and prepares it for chunking.
    
    Supported sources:
        - HuggingFace datasets (CUAD legal, PubMed, ArXiv)
        - Local PDF files
        - Local text/markdown files
    """

    def __init__(self, output_dir: str = "data/raw"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_cuad_legal(self, max_docs: Optional[int] = None) -> list[dict]:
        """
        Load diverse text passages from SQuAD dataset.
        
        SQuAD contains rich passages across many domains (history, science,
        literature, geography, etc.) — ideal for training general-purpose
        or domain-specific embeddings.
        
        We extract unique context passages and treat each as a 'document'.
        
        Args:
            max_docs: Maximum number of documents to load (None = all)
            
        Returns:
            List of document dicts with 'id', 'text', 'title', 'metadata'
        """
        from datasets import load_dataset

        console.print("[bold blue]Loading SQuAD passages dataset...[/bold blue]")

        ds = load_dataset("rajpurkar/squad", split="train")

        # SQuAD has duplicate contexts — we extract unique passages
        seen_contexts = set()
        documents = []

        for item in track(ds, description="Processing passages..."):
            context = item["context"]
            # Deduplicate by context hash (same passage appears multiple times)
            ctx_hash = hash(context[:500])
            if ctx_hash in seen_contexts:
                continue
            seen_contexts.add(ctx_hash)

            # Only keep passages with enough content (>200 chars)
            if len(context) < 200:
                continue

            doc = {
                "id": f"squad_{len(documents)}",
                "text": context,
                "title": item.get("title", f"Document {len(documents)}").replace("_", " "),
                "metadata": {
                    "source": "squad",
                    "type": "knowledge_passage",
                    "topic": item.get("title", "unknown"),
                },
            }
            documents.append(doc)

            if max_docs and len(documents) >= max_docs:
                break

        console.print(
            f"[bold green]✓ Loaded {len(documents)} unique passages[/bold green]"
        )
        self._save_documents(documents, "squad_passages.jsonl")
        return documents

    def load_pubmed_medical(self, num_docs: int = 500) -> list[dict]:
        """
        Load PubMedQA medical abstracts with REAL human-written questions.
        
        This dataset is ideal because it provides:
        1. Domain-specific passages (medical abstracts)
        2. Real human-written questions (for contamination-free evaluation)
        3. Expert-labeled answers (for quality validation)
        
        CRITICAL DESIGN DECISION:
        - Passages go to training (synthetic queries generated from them)
        - Real human questions are saved SEPARATELY for evaluation
        - This prevents train/test contamination
        
        Args:
            num_docs: Number of abstracts to load (max 1000 for pqa_labeled)
            
        Returns:
            List of document dicts
        """
        from datasets import load_dataset

        console.print("[bold blue]Loading PubMedQA medical abstracts...[/bold blue]")

        # pqa_labeled has 1000 expert-labeled samples with real human questions
        num_docs = min(num_docs, 1000)
        ds = load_dataset(
            "qiaojin/PubMedQA", "pqa_labeled", split=f"train[:{num_docs}]"
        )

        documents = []
        held_out_queries = []  # Real human questions for evaluation

        for i, item in enumerate(track(ds, description="Processing abstracts...")):
            # Combine context passages into full text
            context = item.get("context", {})
            if isinstance(context, dict):
                texts = context.get("contexts", [])
                labels = context.get("labels", [])
                text = " ".join(texts)
            elif isinstance(context, list):
                text = " ".join(context)
            else:
                text = str(context)

            if not text.strip() or len(text) < 100:
                continue

            doc_id = f"pubmed_{item.get('pubid', i)}"

            doc = {
                "id": doc_id,
                "text": text,
                "title": item.get("question", f"Medical Abstract {i}"),
                "metadata": {
                    "source": "pubmed",
                    "type": "medical_abstract",
                    "pubid": str(item.get("pubid", "")),
                    "decision": item.get("final_decision", ""),
                },
            }
            documents.append(doc)

            # Save the REAL human question for held-out evaluation
            human_question = item.get("question", "")
            if human_question:
                held_out_queries.append({
                    "query_id": f"human_q_{i}",
                    "query": human_question,
                    "relevant_doc_id": doc_id,
                    "source": "pubmedqa_human",
                    "answer": item.get("long_answer", ""),
                    "decision": item.get("final_decision", ""),
                })

        console.print(
            f"[bold green]Loaded {len(documents)} medical abstracts[/bold green]"
        )
        console.print(
            f"[bold green]Extracted {len(held_out_queries)} real human questions for evaluation[/bold green]"
        )

        self._save_documents(documents, "pubmed_abstracts.jsonl")

        # Save held-out human queries separately
        eval_dir = Path("data/evaluation")
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_path = eval_dir / "human_queries.jsonl"
        with open(eval_path, "w", encoding="utf-8") as f:
            for q in held_out_queries:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        console.print(
            f"[dim]Saved human queries to {eval_path}[/dim]"
        )

        return documents

    def load_local_pdfs(self, pdf_dir: str) -> list[dict]:
        """
        Load documents from a directory of PDF files.
        
        Args:
            pdf_dir: Path to directory containing PDF files
            
        Returns:
            List of document dicts
        """
        from pypdf import PdfReader

        pdf_path = Path(pdf_dir)
        if not pdf_path.exists():
            console.print(f"[bold red]Directory not found: {pdf_dir}[/bold red]")
            return []

        pdf_files = list(pdf_path.glob("*.pdf"))
        console.print(f"[bold blue]Loading {len(pdf_files)} PDF files...[/bold blue]")

        documents = []
        for pdf_file in track(pdf_files, description="Processing PDFs..."):
            try:
                reader = PdfReader(str(pdf_file))
                text = "\n".join(
                    page.extract_text() for page in reader.pages if page.extract_text()
                )

                if text.strip():
                    doc = {
                        "id": f"pdf_{pdf_file.stem}",
                        "text": text,
                        "title": pdf_file.stem,
                        "metadata": {
                            "source": "local_pdf",
                            "file_path": str(pdf_file),
                            "num_pages": len(reader.pages),
                        },
                    }
                    documents.append(doc)
            except Exception as e:
                console.print(
                    f"[yellow]Warning: Failed to process {pdf_file.name}: {e}[/yellow]"
                )

        console.print(
            f"[bold green]✓ Loaded {len(documents)} PDF documents[/bold green]"
        )
        self._save_documents(documents, "local_pdfs.jsonl")
        return documents

    def load_local_texts(self, text_dir: str) -> list[dict]:
        """
        Load documents from a directory of text/markdown files.
        
        Args:
            text_dir: Path to directory containing text files
            
        Returns:
            List of document dicts
        """
        text_path = Path(text_dir)
        if not text_path.exists():
            console.print(f"[bold red]Directory not found: {text_dir}[/bold red]")
            return []

        text_files = list(text_path.glob("*.txt")) + list(text_path.glob("*.md"))
        console.print(
            f"[bold blue]Loading {len(text_files)} text files...[/bold blue]"
        )

        documents = []
        for text_file in track(text_files, description="Processing text files..."):
            try:
                text = text_file.read_text(encoding="utf-8", errors="ignore")
                if text.strip():
                    doc = {
                        "id": f"txt_{text_file.stem}",
                        "text": text,
                        "title": text_file.stem,
                        "metadata": {
                            "source": "local_text",
                            "file_path": str(text_file),
                        },
                    }
                    documents.append(doc)
            except Exception as e:
                console.print(
                    f"[yellow]Warning: Failed to process {text_file.name}: {e}[/yellow]"
                )

        console.print(
            f"[bold green]✓ Loaded {len(documents)} text documents[/bold green]"
        )
        self._save_documents(documents, "local_texts.jsonl")
        return documents

    def _save_documents(self, documents: list[dict], filename: str):
        """Save documents to JSONL format."""
        output_file = self.output_dir / filename
        with open(output_file, "w", encoding="utf-8") as f:
            for doc in documents:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        console.print(f"[dim]Saved to {output_file}[/dim]")

    def load_documents(self, filepath: str) -> list[dict]:
        """Load previously saved documents from a JSONL file."""
        documents = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    documents.append(json.loads(line))
        return documents


if __name__ == "__main__":
    # Quick test: load CUAD dataset
    loader = CorpusLoader()
    docs = loader.load_cuad_legal(max_docs=10)
    console.print(f"\nSample document:")
    console.print(f"  Title: {docs[0]['title']}")
    console.print(f"  Text length: {len(docs[0]['text'])} chars")
    console.print(f"  Metadata: {docs[0]['metadata']}")
