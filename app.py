"""
🔬 Domain-Adaptive Embedding Fine-Tuning — Live Demo
=====================================================
Interactive Streamlit app to showcase your fine-tuned embedding model.

Features:
1. Live search comparison: Base vs Fine-tuned model
2. Benchmark results visualization
3. Embedding similarity explorer

Run: streamlit run app.py
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

# Fix Windows encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Embedding Fine-Tuning Pipeline",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 1.05rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(102, 126, 234, 0.3);
        text-align: center;
        color: white;
    }
    
    .metric-card .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .metric-card .metric-label {
        font-size: 0.85rem;
        opacity: 0.7;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-card .metric-delta {
        font-size: 0.95rem;
        color: #4ade80;
        font-weight: 600;
    }
    
    .result-card {
        background: #0e1117;
        border: 1px solid #262730;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    
    .result-card.winner {
        border-color: #667eea;
        box-shadow: 0 0 15px rgba(102, 126, 234, 0.15);
    }
    
    .score-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    
    .score-high { background: rgba(74, 222, 128, 0.15); color: #4ade80; }
    .score-med  { background: rgba(250, 204, 21, 0.15); color: #facc15; }
    .score-low  { background: rgba(248, 113, 113, 0.15); color: #f87171; }
    
    .winner-banner {
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea55;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        font-weight: 600;
        color: #667eea;
        margin: 1rem 0;
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e1117 0%, #1a1a2e 100%);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ─────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Load both base and fine-tuned models (cached)."""
    from sentence_transformers import SentenceTransformer
    
    base_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    
    # Find the fine-tuned model
    finetuned_dir = Path("models/finetuned")
    model_dirs = sorted(finetuned_dir.glob("domain-embedding-v1_*"))
    if model_dirs:
        ft_path = str(model_dirs[-1])  # Latest model
        finetuned_model = SentenceTransformer(ft_path)
        return base_model, finetuned_model, ft_path
    
    return base_model, None, None


@st.cache_data
def load_chunks():
    """Load corpus chunks."""
    chunks = []
    chunks_path = Path("data/processed/chunks.jsonl")
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
    return chunks


@st.cache_data
def load_benchmark_results():
    """Load saved benchmark results."""
    results_path = Path("results/metrics/benchmark_results.json")
    if results_path.exists():
        with open(results_path, "r") as f:
            return json.load(f)
    return None


def search_with_model(model, query, chunks, top_k=5):
    """Search chunks using a model and return ranked results."""
    import faiss
    
    chunk_texts = [c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]
    
    # Embed corpus
    corpus_emb = model.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False)
    query_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    
    # FAISS search
    dim = corpus_emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(corpus_emb.astype(np.float32))
    scores, indices = index.search(query_emb.astype(np.float32), top_k)
    
    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx >= 0:
            results.append({
                "chunk_id": chunk_ids[idx],
                "text": chunk_texts[idx],
                "score": float(score),
                "metadata": chunks[idx].get("metadata", {}),
            })
    return results


def score_color(score):
    if score >= 0.7:
        return "score-high"
    elif score >= 0.4:
        return "score-med"
    return "score-low"


# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔬 Domain-Adaptive Embedding Pipeline</h1>
        <p>Fine-tuned embeddings that outperform off-the-shelf models — with proof.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Pipeline Status")
        
        chunks = load_chunks()
        benchmark = load_benchmark_results()
        
        # Status indicators
        st.markdown(f"**Corpus chunks:** {len(chunks)}")
        
        train_path = Path("data/training/train.jsonl")
        if train_path.exists():
            with open(train_path) as f:
                train_count = sum(1 for _ in f)
            st.markdown(f"**Training pairs:** {train_count}")
        
        finetuned_dir = Path("models/finetuned")
        model_dirs = sorted(finetuned_dir.glob("domain-embedding-v1_*"))
        if model_dirs:
            st.markdown(f"**Fine-tuned model:** ✅ Ready")
            st.markdown(f"**Path:** `{model_dirs[-1].name}`")
        else:
            st.markdown(f"**Fine-tuned model:** ❌ Not trained yet")
        
        if benchmark:
            st.markdown(f"**Benchmark:** ✅ {len(benchmark)} models compared")
        
        st.markdown("---")
        st.markdown("### 🏗️ Architecture")
        st.markdown("""
        ```
        Query
          ↓
        Embed (model)
          ↓
        FAISS Retrieve
          ↓
        Ranked Results
        ```
        """)
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Live Search", "📊 Benchmark Results", "📐 Matryoshka Tradeoff", "🧪 Embedding Explorer"])
    
    # ── Tab 1: Live Search ───────────────────────────────────────────────
    with tab1:
        st.markdown("### Compare Base vs Fine-tuned Retrieval")
        st.markdown("Type a query and see how your fine-tuned model retrieves different (better!) results.")
        
        chunks = load_chunks()
        
        if not chunks:
            st.warning("No chunks found. Run `python scripts/generate_training_data.py` first.")
            return
        
        # Sample queries
        sample_queries = [
            "Does chemotherapy improve survival in pediatric cancer patients?",
            "What are the risk factors for acute respiratory distress syndrome?",
            "How does opioid treatment affect breathlessness in cancer patients?",
            "Is laparoscopic surgery safer than open surgery for children?",
            "What is the role of mitochondria in programmed cell death?",
        ]
        
        def _pick_random_query():
            import random
            st.session_state.search_query = random.choice(sample_queries)
        
        col_q1, col_q2 = st.columns([3, 1])
        with col_q1:
            query = st.text_input(
                "Enter your search query:",
                placeholder="e.g., Does chemotherapy improve survival in pediatric patients?",
                key="search_query"
            )
        with col_q2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.button("🎲 Random Query", on_click=_pick_random_query)
        
        top_k = st.slider("Results to retrieve:", 1, 10, 5)
        
        if query:
            base_model, ft_model, ft_path = load_models()
            
            if ft_model is None:
                st.error("Fine-tuned model not found. Run training first.")
                return
            
            with st.spinner("Searching..."):
                t1 = time.time()
                base_results = search_with_model(base_model, query, chunks, top_k)
                base_time = (time.time() - t1) * 1000
                
                t2 = time.time()
                ft_results = search_with_model(ft_model, query, chunks, top_k)
                ft_time = (time.time() - t2) * 1000
            
            # Results side by side
            col_base, col_ft = st.columns(2)
            
            with col_base:
                st.markdown(f"#### 📦 Base Model")
                st.caption(f"all-MiniLM-L6-v2 · {base_time:.0f}ms")
                for i, r in enumerate(base_results):
                    color = score_color(r["score"])
                    st.markdown(f"""
                    <div class="result-card">
                        <span class="score-badge {color}">{r['score']:.4f}</span>
                        &nbsp; <strong>#{i+1}</strong> — {r['chunk_id']}
                        <br><small style="opacity:0.8">{r['text'][:200]}...</small>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col_ft:
                st.markdown(f"#### 🏆 Fine-tuned Model")
                st.caption(f"domain-embedding-v1 · {ft_time:.0f}ms")
                for i, r in enumerate(ft_results):
                    is_winner = i == 0
                    card_class = "result-card winner" if is_winner else "result-card"
                    color = score_color(r["score"])
                    st.markdown(f"""
                    <div class="{card_class}">
                        <span class="score-badge {color}">{r['score']:.4f}</span>
                        &nbsp; <strong>#{i+1}</strong> — {r['chunk_id']}
                        <br><small style="opacity:0.8">{r['text'][:200]}...</small>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Overlap analysis
            base_ids = set(r["chunk_id"] for r in base_results)
            ft_ids = set(r["chunk_id"] for r in ft_results)
            overlap = len(base_ids & ft_ids) / max(len(base_ids | ft_ids), 1)
            different = base_ids.symmetric_difference(ft_ids)
            
            st.markdown(f"""
            <div class="winner-banner">
                🔄 Retrieval Overlap: {overlap:.0%} · 
                Fine-tuning changed {len(different)} out of {top_k} results
            </div>
            """, unsafe_allow_html=True)
    
    # ── Tab 2: Benchmark Results ─────────────────────────────────────────
    with tab2:
        st.markdown("### 📊 Model Comparison — IR Metrics")
        
        benchmark = load_benchmark_results()
        
        if not benchmark:
            st.warning("No benchmark results found. Run `python scripts/evaluate.py` first.")
            return
        
        # Hero metrics for your fine-tuned model
        ft_result = next((r for r in benchmark if "Fine-tuned" in r["model_name"]), None)
        base_result = next((r for r in benchmark if "MiniLM" in r["model_name"]), None)
        
        if ft_result and base_result:
            cols = st.columns(4)
            
            ft_ndcg = ft_result["metrics"].get("NDCG@10", 0)
            base_ndcg = base_result["metrics"].get("NDCG@10", 0)
            delta_ndcg = ft_ndcg - base_ndcg
            
            ft_mrr = ft_result["metrics"].get("MRR@10", 0)
            base_mrr = base_result["metrics"].get("MRR@10", 0)
            delta_mrr = ft_mrr - base_mrr
            
            with cols[0]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">NDCG@10</div>
                    <div class="metric-value">{ft_ndcg:.3f}</div>
                    <div class="metric-delta">+{delta_ndcg:.3f} vs baseline</div>
                </div>
                """, unsafe_allow_html=True)
            
            with cols[1]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">MRR@10</div>
                    <div class="metric-value">{ft_mrr:.3f}</div>
                    <div class="metric-delta">+{delta_mrr:.3f} vs baseline</div>
                </div>
                """, unsafe_allow_html=True)
            
            with cols[2]:
                ci = ft_result.get("ndcg10_ci", {})
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">95% Confidence</div>
                    <div class="metric-value" style="font-size: 1.8rem">[{ci.get('lower', 0):.3f}, {ci.get('upper', 0):.3f}]</div>
                    <div class="metric-delta">Bootstrap CI</div>
                </div>
                """, unsafe_allow_html=True)
            
            with cols[3]:
                latency = ft_result.get("latency", {}).get("query_embed_per_query_ms", 0)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Latency</div>
                    <div class="metric-value">{latency:.0f}ms</div>
                    <div class="metric-delta">per query</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Bar chart comparison
        import plotly.graph_objects as go
        
        model_names = [r["model_name"] for r in benchmark]
        ndcg_scores = [r["metrics"].get("NDCG@10", 0) for r in benchmark]
        mrr_scores = [r["metrics"].get("MRR@10", 0) for r in benchmark]
        map_scores = [r["metrics"].get("MAP@10", 0) for r in benchmark]
        
        # Color the bars — highlight the fine-tuned model
        colors = ["#667eea" if "Fine-tuned" in name else "#4a5568" for name in model_names]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="NDCG@10", x=model_names, y=ndcg_scores,
            marker_color=colors, text=[f"{s:.3f}" for s in ndcg_scores],
            textposition="outside",
        ))
        fig.add_trace(go.Bar(
            name="MRR@10", x=model_names, y=mrr_scores,
            marker_color=["#8b5cf6" if "Fine-tuned" in n else "#6b7280" for n in model_names],
            text=[f"{s:.3f}" for s in mrr_scores], textposition="outside",
        ))
        fig.add_trace(go.Bar(
            name="MAP@10", x=model_names, y=map_scores,
            marker_color=["#a78bfa" if "Fine-tuned" in n else "#9ca3af" for n in model_names],
            text=[f"{s:.3f}" for s in map_scores], textposition="outside",
        ))
        
        fig.update_layout(
            title="Model Comparison — Retrieval Quality",
            barmode="group",
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            yaxis_range=[0, 1.1],
            height=450,
            font=dict(family="Inter"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed table
        st.markdown("#### Detailed Results")
        import pandas as pd
        
        table_data = []
        for r in benchmark:
            m = r["metrics"]
            ci = r.get("ndcg10_ci", {})
            table_data.append({
                "Model": r["model_name"],
                "Dim": r["embedding_dim"],
                "NDCG@10": f"{m.get('NDCG@10', 0):.4f}",
                "MRR@10": f"{m.get('MRR@10', 0):.4f}",
                "MAP@10": f"{m.get('MAP@10', 0):.4f}",
                "Recall@1": f"{m.get('Recall@1', 0):.4f}",
                "Recall@5": f"{m.get('Recall@5', 0):.4f}",
                "95% CI": f"[{ci.get('lower', 0):.3f}, {ci.get('upper', 0):.3f}]",
                "Latency": f"{r.get('latency', {}).get('query_embed_per_query_ms', 0):.1f}ms",
            })
        
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True, hide_index=True)
    
    # ── Tab 3: Matryoshka Tradeoff ────────────────────────────────────────
    with tab3:
        st.markdown("### 📐 Matryoshka Dimension vs Quality Tradeoff")
        st.markdown("Matryoshka embeddings let you **truncate** dimensions in production for speed, while preserving most quality.")
        
        # Load ablation results
        ablation_path = Path("results/metrics/ablation_results.json")
        if ablation_path.exists():
            with open(ablation_path, "r") as f:
                ablation_data = json.load(f)
            
            # Extract Matryoshka results
            mat_results = [r for r in ablation_data if "Matryoshka" in r.get("model_name", "")]
            full_result = next((r for r in ablation_data if r.get("model_name") == "Fine-tuned (full)"), None)
            base_result_ab = next((r for r in ablation_data if "Base" in r.get("model_name", "")), None)
            
            if full_result and mat_results:
                # Build data for chart
                dims = [full_result["embedding_dim"]] + [r["embedding_dim"] for r in mat_results]
                ndcgs = [full_result["metrics"]["NDCG@10"]] + [r["metrics"]["NDCG@10"] for r in mat_results]
                recalls = [full_result["metrics"]["Recall@10"]] + [r["metrics"]["Recall@10"] for r in mat_results]
                storage = [100] + [round(d / dims[0] * 100) for d in dims[1:]]
                
                import plotly.graph_objects as go
                from plotly.subplots import make_subplots
                
                fig = make_subplots(
                    rows=1, cols=2,
                    subplot_titles=("NDCG@10 vs Dimension", "Storage Savings vs Quality Loss")
                )
                
                # Left: NDCG vs dimension
                fig.add_trace(go.Scatter(
                    x=dims, y=ndcgs, mode="lines+markers+text",
                    text=[f"{n:.3f}" for n in ndcgs],
                    textposition="top center",
                    marker=dict(size=12, color="#667eea"),
                    line=dict(color="#667eea", width=3),
                    name="Fine-tuned",
                ), row=1, col=1)
                
                # Add base model line
                if base_result_ab:
                    base_ndcg = base_result_ab["metrics"]["NDCG@10"]
                    fig.add_hline(
                        y=base_ndcg, line_dash="dash", line_color="#f87171",
                        annotation_text=f"Base model: {base_ndcg:.3f}",
                        row=1, col=1
                    )
                
                # Right: Storage savings vs quality loss
                quality_loss = [0] + [round((ndcgs[0] - n) / ndcgs[0] * 100, 1) for n in ndcgs[1:]]
                storage_saved = [0] + [round(100 - s) for s in storage[1:]]
                
                fig.add_trace(go.Bar(
                    x=[f"{d}d" for d in dims],
                    y=storage_saved,
                    name="Storage Saved (%)",
                    marker_color="#4ade80",
                    text=[f"{s}%" for s in storage_saved],
                    textposition="outside",
                ), row=1, col=2)
                
                fig.add_trace(go.Bar(
                    x=[f"{d}d" for d in dims],
                    y=quality_loss,
                    name="Quality Loss (%)",
                    marker_color="#f87171",
                    text=[f"{q}%" for q in quality_loss],
                    textposition="outside",
                ), row=1, col=2)
                
                fig.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    height=450,
                    font=dict(family="Inter"),
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="bottom", y=1.08),
                )
                fig.update_xaxes(title_text="Embedding Dimension", row=1, col=1)
                fig.update_yaxes(title_text="NDCG@10", row=1, col=1)
                fig.update_xaxes(title_text="Dimension", row=1, col=2)
                fig.update_yaxes(title_text="Percentage (%)", row=1, col=2)
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Recommendation
                st.markdown("#### 💡 Production Recommendation")
                st.markdown(f"""
                | Use Case | Recommended Dim | NDCG@10 | Storage |
                |---|---|---|---|
                | **Maximum accuracy** | 384 (full) | {ndcgs[0]:.3f} | 100% |
                | **Balanced** | 256 | {ndcgs[1]:.3f} | 67% |
                | **Speed-optimized** | 128 | {ndcgs[2]:.3f} | 33% |
                | **Edge/mobile** | 64 | {ndcgs[3]:.3f} | 17% |
                
                > **256d is the sweet spot** — 33% storage reduction with only {quality_loss[1]}% quality loss.
                """)
        else:
            st.warning("No ablation results found. Run `python scripts/run_ablation.py` first.")
    
    # ── Tab 4: Embedding Explorer ────────────────────────────────────────
    with tab4:
        st.markdown("### 🧪 Embedding Similarity Explorer")
        st.markdown("See how similar two texts are according to each model.")
        
        col1, col2 = st.columns(2)
        with col1:
            text_a = st.text_area(
                "Text A:",
                value="Acute respiratory distress syndrome (ARDS) is a life-threatening condition in pediatric patients.",
                height=100,
            )
        with col2:
            text_b = st.text_area(
                "Text B:",
                value="Children with ARDS and underlying malignancy have significantly higher mortality rates than other causes.",
                height=100,
            )
        
        if st.button("🔍 Compare Similarity", type="primary"):
            base_model, ft_model, _ = load_models()
            
            if ft_model is None:
                st.error("Fine-tuned model not found.")
                return
            
            # Compute similarities
            base_emb_a = base_model.encode([text_a], normalize_embeddings=True)
            base_emb_b = base_model.encode([text_b], normalize_embeddings=True)
            base_sim = float(np.dot(base_emb_a[0], base_emb_b[0]))
            
            ft_emb_a = ft_model.encode([text_a], normalize_embeddings=True)
            ft_emb_b = ft_model.encode([text_b], normalize_embeddings=True)
            ft_sim = float(np.dot(ft_emb_a[0], ft_emb_b[0]))
            
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                color = score_color(base_sim)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Base Model Similarity</div>
                    <div class="metric-value">{base_sim:.4f}</div>
                    <div class="metric-delta">all-MiniLM-L6-v2</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_r2:
                color = score_color(ft_sim)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{ft_sim:.4f}</div>
                    <div class="metric-label">Fine-tuned Similarity</div>
                    <div class="metric-delta">domain-embedding-v1</div>
                </div>
                """, unsafe_allow_html=True)
            
            delta = ft_sim - base_sim
            if abs(delta) > 0.01:
                direction = "higher" if delta > 0 else "lower"
                st.info(f"Fine-tuned model scores **{abs(delta):.4f} {direction}** — it has learned different similarity patterns from domain training.")
            else:
                st.info("Both models agree closely on this pair's similarity.")


if __name__ == "__main__":
    main()
