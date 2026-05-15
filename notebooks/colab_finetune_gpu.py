# ============================================================
# CELL 1: Install dependencies (paste this in first Colab cell)
# ============================================================
# !pip install -q sentence-transformers faiss-cpu

# ============================================================
# CELL 2: Upload files (paste this in second cell)
# ============================================================
import os, json
from google.colab import files

for folder in ["data/training", "data/processed", "data/evaluation", "models", "results"]:
    os.makedirs(folder, exist_ok=True)

file_map = {
    "data/training/train.jsonl": "train.jsonl",
    "data/training/val.jsonl": "val.jsonl",
    "data/processed/chunks.jsonl": "chunks.jsonl",
    "data/evaluation/human_queries.jsonl": "human_queries.jsonl",
}

for target, label in file_map.items():
    print(f"\n📁 Upload: {label}")
    uploaded = files.upload()
    for fname, content in uploaded.items():
        with open(target, "wb") as f:
            f.write(content)
        lines = content.decode().strip().split("\n")
        print(f"  ✓ {len(lines)} lines saved to {target}")

# ============================================================
# CELL 3: Check GPU (paste this in third cell)
# ============================================================
import torch
if torch.cuda.is_available():
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("❌ No GPU! Go to Runtime → Change runtime type → T4 GPU")

# ============================================================
# CELL 4: Train BGE-base (paste this in fourth cell)
# ============================================================
import json, time
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation
from torch.utils.data import DataLoader

MODEL = "BAAI/bge-base-en-v1.5"
BATCH = 64
EPOCHS = 1
LR = 2e-5
OUT = "models/bge-base-medical-v1"

print("Loading model...")
model = SentenceTransformer(MODEL)
print(f"✓ {sum(p.numel() for p in model.parameters())/1e6:.0f}M params")

print("Loading training data...")
examples = []
with open("data/training/train.jsonl") as f:
    for line in f:
        d = json.loads(line)
        examples.append(InputExample(texts=[d["query"], d["positive"]]))
print(f"✓ {len(examples)} training pairs")

loader = DataLoader(examples, shuffle=True, batch_size=BATCH)
base_loss = losses.MultipleNegativesRankingLoss(model)
loss = losses.MatryoshkaLoss(model, base_loss, matryoshka_dims=[768, 512, 256, 128])

# Build evaluator
corpus, queries, relevant = {}, {}, {}
with open("data/processed/chunks.jsonl") as f:
    for line in f:
        c = json.loads(line)
        cid = c.get("chunk_id", str(len(corpus)))
        corpus[cid] = c["text"]
with open("data/training/val.jsonl") as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        qid = f"q_{i}"
        queries[qid] = d["query"]
        for cid, txt in corpus.items():
            if txt == d["positive"]:
                relevant[qid] = {cid}
                break
        else:
            new_id = f"vc_{i}"
            corpus[new_id] = d["positive"]
            relevant[qid] = {new_id}

evaluator = evaluation.InformationRetrievalEvaluator(
    queries=queries, corpus=corpus, relevant_docs=relevant, name="val"
)
print(f"✓ Evaluator: {len(queries)} queries")

steps = len(loader) * EPOCHS
print(f"\n🚀 Training: {steps} steps, batch={BATCH}, lr={LR}")
start = time.time()
model.fit(
    train_objectives=[(loader, loss)],
    evaluator=evaluator,
    epochs=EPOCHS,
    warmup_steps=int(steps * 0.1),
    optimizer_params={"lr": LR},
    output_path=OUT,
    evaluation_steps=50,
    save_best_model=True,
    use_amp=True,
    show_progress_bar=True,
)
print(f"\n✅ Done in {(time.time()-start)/60:.1f} min → {OUT}")

# ============================================================
# CELL 5: Evaluate (paste this in fifth cell)
# ============================================================
import numpy as np, faiss

def bench(name_or_path, queries_list, corpus_texts, k=10):
    m = SentenceTransformer(name_or_path)
    c_emb = m.encode(corpus_texts, show_progress_bar=True, batch_size=256, normalize_embeddings=True)
    q_emb = m.encode(queries_list, show_progress_bar=True, batch_size=256, normalize_embeddings=True)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb.astype(np.float32))
    scores, _ = idx.search(q_emb.astype(np.float32), k)
    ndcg = []
    for s in scores:
        dcg = sum(v/np.log2(i+2) for i,v in enumerate(s[:k]))
        ideal = sorted(s[:k], reverse=True)
        idcg = sum(v/np.log2(i+2) for i,v in enumerate(ideal))
        ndcg.append(dcg/idcg if idcg > 0 else 0)
    return np.mean(ndcg)

chunks_t, human_q = [], []
with open("data/processed/chunks.jsonl") as f:
    for l in f: chunks_t.append(json.loads(l)["text"])
with open("data/evaluation/human_queries.jsonl") as f:
    for l in f: human_q.append(json.loads(l)["query"])

print(f"Corpus: {len(chunks_t)}, Queries: {len(human_q)}")
base_score = bench(MODEL, human_q, chunks_t)
ft_score = bench(OUT, human_q, chunks_t)

print(f"\n{'='*50}")
print(f"  Base BGE-base NDCG@10:       {base_score:.4f}")
print(f"  Fine-tuned NDCG@10:          {ft_score:.4f}")
print(f"  Delta:                       {ft_score - base_score:+.4f}")
print(f"  Improvement:                 {'✅ YES' if ft_score > base_score else '❌ NO'}")
print(f"{'='*50}")

# ============================================================
# CELL 6: Download model (paste this in sixth cell)
# ============================================================
import shutil
shutil.make_archive("bge-base-medical-v1", "zip", OUT)
files.download("bge-base-medical-v1.zip")
print("✅ Download the zip and extract to RAG/models/finetuned/")
