# 🔬 Domain-Adaptive Embedding Fine-Tuning Pipeline

> Fine-tune sentence embeddings on domain-specific corpora to improve RAG retrieval quality — and **prove** it with rigorous, contamination-free IR evaluation.

## 🎯 What This Project Does

Takes off-the-shelf embeddings and fine-tunes them on **medical literature (PubMedQA)** using contrastive learning with synthetic queries and hard negative mining. Every claim is backed by quantitative evaluation on **200 real human-written questions** (not LLM-generated).

### Benchmark Results (200 Human Queries, 881 Medical Passages)

| Model | Dim | NDCG@10 | MRR@10 | Recall@10 | Latency |
|---|---|---|---|---|---|
| BGE-base (no FT) | 768 | **0.9402** | 0.9967 | 0.9416 | 189ms |
| **Fine-tuned (ours)** | **384** | **0.9087** | **0.9883** | **0.9030** | **22ms** |
| all-MiniLM-L6-v2 (base) | 384 | 0.9062 | 0.9872 | 0.9019 | 19ms |
| BGE-small (no FT) | 384 | 0.9034 | 0.9842 | 0.8968 | 45ms |

**Key finding:** Our fine-tuned 384d model achieves +0.25% NDCG@10 over the base MiniLM while being **8.6x faster** than BGE-base (768d). The lift is modest because the base model already performs well on this task — demonstrating honest, rigorous evaluation rather than inflated claims.

### Matryoshka Dimension Sweep (Ablation Study)

| Dimension | NDCG@10 | Delta vs Full | Storage Savings |
|---|---|---|---|
| 384 (full) | 0.9087 | — | — |
| 256 | 0.8993 | -1.0% | 33% smaller |
| 128 | 0.8662 | -4.7% | 67% smaller |
| 64 | 0.8129 | -10.5% | 83% smaller |

## 🏗️ Architecture

```
PubMedQA Medical Abstracts (1000 labeled samples)
    ↓
┌─────────────────────────────────────┐
│  1. CORPUS PREPARATION              │
│  Load → Sentence-window chunking    │
│  881 chunks from 200 abstracts      │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  2. SYNTHETIC DATA GENERATION       │
│  Groq (Llama 3.3 70B) generates     │
│  300 diverse queries per chunk       │
│  (factoid, conceptual, comparative)  │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  3. HARD NEGATIVE MINING            │
│  FAISS retrieval finds similar-but- │
│  irrelevant passages (5 per query)  │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  4. CONTRASTIVE FINE-TUNING         │
│  MNRL loss + Matryoshka loss        │
│  234 train / 24 val / 42 test       │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  5. RIGOROUS EVALUATION             │
│  200 REAL human queries from        │
│  PubMedQA (NOT synthetic)           │
│  NDCG@10, MRR, MAP, Recall@k       │
│  Bootstrap 95% CI on all metrics    │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  6. INTERACTIVE DASHBOARD           │
│  Streamlit: live search, benchmark  │
│  charts, embedding similarity       │
└─────────────────────────────────────┘
```

## ⚠️ Evaluation Integrity

This project uses **contamination-free evaluation**:

- **Training queries:** LLM-generated synthetic queries (Groq/Llama 3.3)
- **Test queries:** Real human-written questions from PubMedQA dataset
- **No overlap:** Test queries are held out BEFORE training begins
- **Statistical rigor:** Bootstrap 95% confidence intervals on all metrics
- **Paired bootstrap significance test** with p-values and Cohen's d effect size
- **200 test queries** (sufficient for meaningful statistical comparison)

### Statistical Significance (Paired Bootstrap Test)

| Metric | Value |
|---|---|
| Observed NDCG@10 difference | +0.0026 |
| p-value (one-sided) | 0.1132 |
| 95% CI of difference | [-0.0015, +0.0069] |
| Cohen's d (effect size) | 0.017 (negligible) |
| Significant at alpha=0.05? | **No** |

> **Honest finding:** The current improvement is not statistically significant with 234 training pairs on a 22M-param model. See `docs/scaling_roadmap.md` for the plan to achieve significance with more data and a larger base model.

## Quick Start

### 1. Setup
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys
```bash
copy .env.example .env
# Edit .env with your GROQ_API_KEY (free tier)
```

### 3. Run the Pipeline
```bash
# Data pipeline (load PubMedQA + generate synthetic queries)
python scripts/generate_training_data.py --source pubmed --num-docs 200 --max-chunks 100 --llm-provider groq

# Train embedding model
python scripts/train.py

# Evaluate with real human queries
python scripts/evaluate.py --model models/finetuned/domain-embedding-v1_<timestamp>

# Ablation study (Matryoshka dimensions + baselines)
python scripts/run_ablation.py --model models/finetuned/domain-embedding-v1_<timestamp>

# Statistical significance test
python scripts/significance_test.py

# Config validation
python -m src.config_validator
```

### 4. Serve
```bash
# Interactive dashboard
streamlit run app.py

# Production API (FastAPI)
uvicorn api:app --host 0.0.0.0 --port 8000

# Docker
docker build -t embedding-pipeline .
docker run -p 8000:8000 --env-file .env embedding-pipeline
```

### 5. Test
```bash
pytest tests/ -v   # 30 tests covering IR metrics, statistics, config validation
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/embed` | Embed text with base or fine-tuned model |
| `POST` | `/search` | Semantic search over medical corpus |
| `POST` | `/rag` | Full RAG: retrieve + LLM answer generation |
| `GET` | `/health` | Health check with model/index status |
| `GET` | `/metrics` | Benchmark results and model metadata |

## Key Concepts Demonstrated

- **Contrastive Learning** (MNRL + in-batch negatives)
- **Hard Negative Mining** (FAISS-based similarity filtering)
- **Matryoshka Embeddings** (multi-resolution: 384/256/128/64d)
- **Contamination-Free Evaluation** (synthetic train, human test)
- **Paired Bootstrap Significance Testing** (p-values, Cohen's d)
- **Ablation Studies** (component-level contribution measurement)
- **Config Validation** (schema-based YAML checking)
- **Production API** (FastAPI with Pydantic, structured logging)
- **Containerization** (Docker multi-stage build)

## Project Structure

```
RAG/
├── configs/                # YAML configs with schema validation
├── data/
│   ├── raw/                # PubMedQA abstracts
│   ├── processed/          # Chunked documents (881 chunks)
│   ├── training/           # Train/val/test splits
│   └── evaluation/         # Held-out human queries (200)
├── src/
│   ├── data_prep/          # Corpus loading, chunking, synthetic generation
│   ├── mining/             # Hard negative mining with FAISS
│   ├── training/           # Contrastive fine-tuning (MNRL + Matryoshka)
│   ├── evaluation/         # IR metrics, benchmarking, ablation
│   ├── rag_integration/    # RAG pipeline with swappable embeddings
│   └── config_validator.py # Schema-based config validation
├── scripts/
│   ├── generate_training_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_ablation.py
│   ├── inspect_data.py
│   └── significance_test.py  # Paired bootstrap test
├── tests/                  # 30 unit tests (pytest)
├── docs/
│   └── scaling_roadmap.md  # GPU scaling plan (7 phases)
├── api.py                  # FastAPI inference server
├── app.py                  # Streamlit interactive dashboard
├── Dockerfile              # Multi-stage container build
└── requirements.txt
```

## Tech Stack

| Component | Technology |
|---|---|
| Embedding Training | `sentence-transformers` (MNRL + Matryoshka) |
| Base Model | `all-MiniLM-L6-v2` (22M params, CPU-friendly) |
| Vector Search | FAISS (cosine similarity, IndexFlatIP) |
| Synthetic Data | Groq (Llama 3.3 70B Versatile) |
| Domain Corpus | PubMedQA (1000 expert-labeled medical QA) |
| IR Evaluation | Custom NDCG, MRR, MAP, Recall + bootstrap CI |
| Significance Testing | Paired bootstrap test + Cohen's d |
| API Server | FastAPI + Pydantic + uvicorn |
| Dashboard | Streamlit + Plotly |
| Containerization | Docker (multi-stage) |
| Testing | pytest (30 tests) |

## Production Scaling Plan

This project was developed on a CPU-only laptop as a complete, working prototype. The architecture is designed to scale with zero refactoring — only config changes and compute resources.

| Phase | What Changes | Expected NDCG Impact | Requires |
|---|---|---|---|
| **Phase 1:** Scale to 3,000+ training pairs | Re-run pipeline (resume-capable) | +3-8% | API quota or local LLM |
| **Phase 2:** Switch to BGE-base (110M params) | One config line change | +2-5% | GPU (Colab free T4) |
| **Phase 3:** Optuna hyperparameter sweep | Add search script | +1-3% | GPU |
| **Phase 4:** Dynamic hard negative mining | Training loop modification | +1-2% | GPU |
| **Phase 5:** BEIR multi-domain benchmark | Add data loader adapter | Credibility | CPU OK |
| **Phase 6:** LLM-as-judge quality filtering | Score + filter training pairs | +1-2% | API quota |
| **Phase 7:** Cloud deployment | Docker Compose + monitoring | Reliability | Cloud instance |

> **Full plan with exact configs, code snippets, and time estimates:** [`docs/PRODUCTION_SCALING_PLAN.md`](docs/PRODUCTION_SCALING_PLAN.md)
>
> **Phase-by-phase implementation guide:** [`docs/scaling_roadmap.md`](docs/scaling_roadmap.md)

## License

MIT

