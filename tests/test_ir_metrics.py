"""
Unit Tests for IR Metrics
==========================
Tests the core evaluation metrics to ensure correctness.

Run: pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.ir_metrics import (
    ndcg_at_k,
    mrr_at_k,
    average_precision_at_k,
    recall_at_k,
    precision_at_k,
    document_recall_at_k,
    compute_all_metrics,
    bootstrap_confidence_interval,
)

from scripts.significance_test import paired_bootstrap_test
from src.config_validator import validate_config, TRAINING_SCHEMA


class TestNDCG:
    """Test NDCG@k computation."""

    def test_perfect_ranking(self):
        """If relevant doc is ranked #1, NDCG@1 = 1.0."""
        retrieved = ["d1", "d2", "d3"]
        relevant = {"d1": 1.0}
        assert ndcg_at_k(retrieved, relevant, 1) == 1.0

    def test_worst_ranking_at_1(self):
        """If relevant doc is NOT in top-1, NDCG@1 = 0.0."""
        retrieved = ["d2", "d1", "d3"]
        relevant = {"d1": 1.0}
        assert ndcg_at_k(retrieved, relevant, 1) == 0.0

    def test_relevant_at_rank_2(self):
        """NDCG@2 with relevant at rank 2 should be between 0 and 1."""
        retrieved = ["d2", "d1"]
        relevant = {"d1": 1.0}
        score = ndcg_at_k(retrieved, relevant, 2)
        assert 0 < score < 1

    def test_empty_retrieved(self):
        """Empty retrieval should return 0."""
        assert ndcg_at_k([], {"d1": 1.0}, 5) == 0.0

    def test_no_relevant(self):
        """No relevant docs should return 0."""
        assert ndcg_at_k(["d1", "d2"], {}, 5) == 0.0


class TestMRR:
    """Test MRR computation."""

    def test_first_position(self):
        """Relevant at rank 1 → RR = 1.0."""
        assert mrr_at_k(["d1", "d2"], {"d1": 1.0}, 5) == 1.0

    def test_second_position(self):
        """Relevant at rank 2 → RR = 0.5."""
        assert mrr_at_k(["d2", "d1"], {"d1": 1.0}, 5) == 0.5

    def test_third_position(self):
        """Relevant at rank 3 → RR = 1/3."""
        result = mrr_at_k(["d3", "d2", "d1"], {"d1": 1.0}, 5)
        assert abs(result - 1 / 3) < 1e-6

    def test_not_found(self):
        """Relevant doc not in top-k → RR = 0."""
        assert mrr_at_k(["d2", "d3"], {"d1": 1.0}, 2) == 0.0


class TestRecall:
    """Test Recall@k computation."""

    def test_all_found(self):
        """All relevant docs found → Recall = 1.0."""
        assert recall_at_k(["d1", "d2"], {"d1": 1.0, "d2": 1.0}, 5) == 1.0

    def test_half_found(self):
        """Half found → Recall = 0.5."""
        assert recall_at_k(["d1", "d3"], {"d1": 1.0, "d2": 1.0}, 5) == 0.5

    def test_none_found(self):
        """None found → Recall = 0.0."""
        assert recall_at_k(["d3", "d4"], {"d1": 1.0}, 5) == 0.0


class TestPrecision:
    """Test Precision@k computation."""

    def test_all_relevant(self):
        """All results relevant → Precision = 1.0."""
        assert precision_at_k(["d1", "d2"], {"d1": 1.0, "d2": 1.0}, 2) == 1.0

    def test_half_relevant(self):
        """Half relevant → Precision = 0.5."""
        assert precision_at_k(["d1", "d3"], {"d1": 1.0}, 2) == 0.5


class TestComputeAllMetrics:
    """Test the aggregate metrics computation."""

    def test_basic_aggregation(self):
        """Check that all expected metric keys are present."""
        retrieved = {"q1": ["d1", "d2"]}
        relevant = {"q1": {"d1": 1.0}}
        metrics = compute_all_metrics(retrieved, relevant, k_values=[1, 5])

        expected_keys = ["NDCG@1", "NDCG@5", "MRR@1", "MRR@5", "MAP@1", "MAP@5",
                         "Recall@1", "Recall@5", "Precision@1", "Precision@5"]
        for key in expected_keys:
            assert key in metrics

    def test_empty_queries(self):
        """Empty queries should return empty metrics."""
        assert compute_all_metrics({}, {}, [10]) == {}


class TestBootstrap:
    """Test bootstrap confidence intervals."""

    def test_deterministic_seed(self):
        """Same seed should produce same results."""
        scores = [0.5, 0.6, 0.7, 0.8, 0.9]
        m1, l1, u1 = bootstrap_confidence_interval(scores, seed=42)
        m2, l2, u2 = bootstrap_confidence_interval(scores, seed=42)
        assert m1 == m2
        assert l1 == l2
        assert u1 == u2

    def test_bounds_order(self):
        """Lower bound <= mean <= upper bound."""
        scores = [0.3, 0.5, 0.7, 0.9, 0.4, 0.6]
        mean, lower, upper = bootstrap_confidence_interval(scores)
        assert lower <= mean <= upper

    def test_perfect_scores(self):
        """All same scores -> CI should be very tight."""
        scores = [1.0, 1.0, 1.0, 1.0]
        mean, lower, upper = bootstrap_confidence_interval(scores)
        assert mean == 1.0
        assert abs(upper - lower) < 0.01


class TestDocumentRecall:
    """Test document-level Recall@k computation."""

    def test_chunk_to_doc_collapse(self):
        """Multiple chunks from same doc should count as one hit."""
        retrieved = ["doc1_chunk_0", "doc1_chunk_1", "doc1_chunk_2"]
        relevant_docs = {"doc1"}
        assert document_recall_at_k(retrieved, relevant_docs, 3) == 1.0

    def test_single_chunk_hit(self):
        """Finding any chunk from a relevant doc is a hit."""
        retrieved = ["doc2_chunk_0", "doc1_chunk_3", "doc3_chunk_0"]
        relevant_docs = {"doc1"}
        assert document_recall_at_k(retrieved, relevant_docs, 3) == 1.0

    def test_doc_not_found(self):
        """Doc not in top-k -> Recall = 0."""
        retrieved = ["doc2_chunk_0", "doc3_chunk_1"]
        relevant_docs = {"doc1"}
        assert document_recall_at_k(retrieved, relevant_docs, 2) == 0.0

    def test_multiple_relevant_docs(self):
        """Finding 1 of 2 relevant docs -> Recall = 0.5."""
        retrieved = ["doc1_chunk_0", "doc3_chunk_0"]
        relevant_docs = {"doc1", "doc2"}
        assert document_recall_at_k(retrieved, relevant_docs, 2) == 0.5

    def test_empty_relevant(self):
        """No relevant docs -> 0."""
        assert document_recall_at_k(["doc1_chunk_0"], set(), 1) == 0.0


class TestPairedBootstrap:
    """Test paired bootstrap significance test."""

    def test_identical_scores_not_significant(self):
        """Identical scores should not be significant."""
        scores = [0.5, 0.6, 0.7, 0.8, 0.9] * 10
        result = paired_bootstrap_test(scores, scores)
        assert not result["significant_at_005"]
        assert abs(result["observed_diff"]) < 1e-10

    def test_clearly_better_is_significant(self):
        """When B is clearly better, should be significant."""
        a = [0.3, 0.4, 0.5, 0.4, 0.3] * 20
        b = [0.8, 0.9, 0.85, 0.9, 0.8] * 20
        result = paired_bootstrap_test(a, b)
        assert result["significant_at_005"]
        assert result["observed_diff"] > 0

    def test_returns_all_keys(self):
        """Result should contain all expected keys."""
        a = [0.5, 0.6, 0.7]
        b = [0.6, 0.7, 0.8]
        result = paired_bootstrap_test(a, b)
        expected = ["observed_diff", "p_value", "ci_lower", "ci_upper",
                     "significant_at_005", "significant_at_001", "cohens_d",
                     "n_queries", "n_bootstrap"]
        for key in expected:
            assert key in result


class TestConfigValidator:
    """Test config validation."""

    def test_valid_config(self):
        """Valid config should produce no errors."""
        config = {
            "base_model": "test-model",
            "training": {
                "epochs": 3,
                "batch_size": 16,
                "learning_rate": 2e-5,
                "warmup_ratio": 0.1,
                "weight_decay": 0.01,
                "fp16": False,
                "max_grad_norm": 1.0,
            },
            "loss": {"type": "MultipleNegativesRankingLoss"},
        }
        errors = validate_config(config, TRAINING_SCHEMA)
        assert len(errors) == 0

    def test_missing_required(self):
        """Missing required key should produce error."""
        config = {"training": {"epochs": 3}}
        errors = validate_config(config, TRAINING_SCHEMA)
        assert any("base_model" in e for e in errors)

    def test_out_of_range(self):
        """Out-of-range value should produce error."""
        config = {
            "base_model": "test",
            "training": {
                "epochs": 999,
                "batch_size": 16,
                "learning_rate": 2e-5,
            },
            "loss": {"type": "MultipleNegativesRankingLoss"},
        }
        errors = validate_config(config, TRAINING_SCHEMA)
        assert any("maximum" in e for e in errors)

