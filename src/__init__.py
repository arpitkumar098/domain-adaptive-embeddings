"""
Domain-Adaptive Embedding Fine-Tuning Pipeline
================================================

An end-to-end pipeline for fine-tuning sentence embedding models
on domain-specific corpora using synthetic training data generation,
contrastive learning, and rigorous IR evaluation.
"""

import os
import sys

# Fix Windows terminal encoding for Unicode characters (✓, ⚠, etc.)
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

__version__ = "0.1.0"
