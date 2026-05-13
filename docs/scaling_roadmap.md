# 🚀 Production Scaling Roadmap

> This document outlines the engineering plan for scaling this pipeline from a CPU-validated prototype to a GPU-accelerated production system. Each section includes exact commands, expected improvements, and compute estimates.

## Current State (CPU Baseline)

| Metric | Value |
|---|---|
| Base Model | all-MiniLM-L6-v2 (22M params, 384d) |
| Training Pairs | 234 |
| NDCG@10 (fine-tuned) | 0.9087 |
| NDCG@10 (base) | 0.9062 |
| Delta | +0.0026 (not statistically significant) |
| Training Time | ~60 min (CPU) |
| Corpus | 200 PubMedQA abstracts, 881 chunks |

---

## Phase 1: Scale Training Data (CPU, ~3 hours)

**Goal:** Generate 5000+ training pairs from all 1000 PubMedQA abstracts.

**Why:** 234 pairs is insufficient for contrastive learning. MNRL with in-batch negatives needs thousands of pairs for meaningful gradient signal.

**Command:**
```bash
python scripts/generate_training_data.py \
    --source pubmed \
    --num-docs 1000 \
    --max-chunks 1000 \
    --llm-provider groq
```

**Expected outcome:**
- ~4000-5000 training pairs (5 queries per chunk × ~1000 chunks)
- Better query diversity across more medical topics
- Estimated API cost: $0 (Groq free tier, ~3 hours with rate limiting)

**Expected improvement:** NDCG@10 delta of +0.01 to +0.03 (2-5x current lift)

---

## Phase 2: Upgrade Base Model to BGE-base (GPU recommended)

**Goal:** Fine-tune `BAAI/bge-base-en-v1.5` (109M params, 768d) instead of MiniLM.

**Why:** BGE-base already achieves 0.9402 NDCG@10 without fine-tuning. It has 5x more parameters — significantly more capacity to absorb domain-specific knowledge.

**Config change** (`configs/training_config.yaml`):
```yaml
base_model: "BAAI/bge-base-en-v1.5"

training:
  batch_size: 32        # GPU can handle larger batches
  learning_rate: 1e-5   # Lower LR for larger model
  epochs: 5             # More epochs with more data
  fp16: true            # Enable mixed precision on GPU

matryoshka:
  dimensions: [768, 512, 256, 128]  # Full 768d range
```

**Compute estimates:**

| Hardware | Training Time | Cost |
|---|---|---|
| CPU (current) | ~6 hours | $0 |
| NVIDIA T4 (Colab free) | ~20 min | $0 |
| NVIDIA A100 (Colab Pro) | ~5 min | ~$0.50 |
| AWS g4dn.xlarge | ~15 min | ~$0.50 |

**Expected improvement:** NDCG@10 of 0.945+ (surpassing unfine-tuned BGE-base)

**Free GPU options:**
- Google Colab (free tier, T4 GPU, 12 hours/session)
- Kaggle Notebooks (P100 GPU, 30 hours/week)
- Lightning.ai (free tier, GPU access)

---

## Phase 3: Hyperparameter Sweep (GPU recommended)

**Goal:** Systematic search over learning rate, batch size, epochs, and loss function.

**Implementation:** Add Optuna integration to `src/training/trainer.py`:

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-6, 5e-5, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    epochs = trial.suggest_int("epochs", 3, 10)
    warmup = trial.suggest_float("warmup_ratio", 0.05, 0.2)
    
    trainer = EmbeddingTrainer(config_override={
        "learning_rate": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "warmup_ratio": warmup,
    })
    result = trainer.train_and_evaluate()
    return result["ndcg@10"]

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)
```

**Search space:**

| Parameter | Range | Default |
|---|---|---|
| Learning rate | 1e-6 to 5e-5 (log scale) | 2e-5 |
| Batch size | {16, 32, 64, 128} | 16 |
| Epochs | 3-10 | 3 |
| Warmup ratio | 0.05-0.2 | 0.1 |
| Weight decay | 0.0-0.1 | 0.01 |
| Num hard negatives | {3, 5, 10} | 5 |

**Compute:** ~30 trials × 20 min/trial = 10 hours (GPU) or 60+ hours (CPU)

---

## Phase 4: Dynamic Hard Negative Mining (GPU recommended)

**Goal:** Re-mine hard negatives every epoch using the latest model weights.

**Why:** Static mining uses the BASE model's view of "hard." After 1 epoch of training, the model has learned — its hard negatives should update too. This is standard in state-of-the-art implementations (e.g., ANCE, DPR).

**Implementation plan:**
```python
# In trainer.py training loop:
for epoch in range(num_epochs):
    # Re-mine hard negatives with CURRENT model weights
    if epoch > 0:
        miner = HardNegativeMiner(model=self.model)  # Use current weights
        miner.build_index(corpus_chunks)
        enriched_pairs = miner.mine_hard_negatives(training_pairs)
        train_dataloader = self._build_dataloader(enriched_pairs)
    
    # Train one epoch
    self.model.fit(train_dataloader, ...)
```

**Expected improvement:** +0.01 to +0.02 NDCG@10 (from literature)

**Compute:** Adds ~5 min/epoch (GPU) for re-embedding corpus

---

## Phase 5: BEIR Benchmark Evaluation (GPU recommended)

**Goal:** Evaluate on standardized IR benchmarks to get industry-comparable numbers.

**Why:** PubMedQA is our domain-specific eval. BEIR tests generalization — does medical fine-tuning hurt performance on other domains?

**Implementation:**
```python
from beir import util, LoggingHandler
from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval

# Evaluate on multiple BEIR datasets
for dataset in ["nfcorpus", "scifact", "trec-covid", "fiqa"]:
    corpus, queries, qrels = GenericDataLoader(dataset).load()
    results = evaluate_model(model, corpus, queries)
    ndcg, map_, recall, precision = EvaluateRetrieval.evaluate(qrels, results, [1, 5, 10])
```

**Target datasets:**
| Dataset | Domain | Why |
|---|---|---|
| NFCorpus | Medical | Same domain — should improve |
| SciFact | Scientific | Adjacent domain — should maintain |
| TREC-COVID | Medical/COVID | Validates medical specialization |
| FiQA | Finance | Different domain — tests for catastrophic forgetting |

**Compute:** ~1 hour (GPU) for all 4 datasets

---

## Phase 6: Knowledge Distillation (GPU required)

**Goal:** Train MiniLM (384d) to match BGE-base (768d) performance using distillation.

**Why:** Best of both worlds — small model speed with large model quality. This is what production systems actually deploy.

**Implementation:**
```python
from sentence_transformers import SentenceTransformer
from sentence_transformers.losses import MSELoss

teacher = SentenceTransformer("path/to/finetuned-bge-base")
student = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Train student to match teacher's embeddings
train_loss = MSELoss(student)
# ... train with teacher embeddings as targets
```

**Expected outcome:** Student achieves >95% of teacher's NDCG@10 at 2x inference speed

---

## Phase 7: Multi-Task Fine-Tuning (GPU required)

**Goal:** Train on medical + legal + scientific data simultaneously.

**Why:** Proves the pipeline generalizes across domains, not just one dataset.

**Datasets:**
| Domain | Dataset | Training Pairs |
|---|---|---|
| Medical | PubMedQA | ~5000 |
| Legal | CUAD | ~3000 |
| Scientific | SciFact | ~2000 |

**Expected outcome:** A single model that outperforms domain-specific baselines on all 3 verticals

---

## Compute Cost Summary

| Phase | CPU Time | GPU Time | Cloud Cost |
|---|---|---|---|
| Phase 1: More data | 3 hours | N/A | $0 (Groq free) |
| Phase 2: BGE-base | 6 hours | 20 min | $0 (Colab free) |
| Phase 3: HP sweep | 60+ hours | 10 hours | ~$5 |
| Phase 4: Dynamic mining | N/A | +5 min/epoch | ~$0 |
| Phase 5: BEIR eval | 3 hours | 1 hour | ~$0.50 |
| Phase 6: Distillation | 8+ hours | 30 min | ~$0.50 |
| Phase 7: Multi-task | 12+ hours | 2 hours | ~$2 |
| **Total** | **~90 hours** | **~14 hours** | **~$8.50** |

> **Recommendation:** Use Google Colab free tier (T4 GPU) for Phases 2-5. Total cost: $0. Total time: ~12 hours across multiple sessions.
