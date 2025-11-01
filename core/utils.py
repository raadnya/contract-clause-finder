# core/utils.py
import os
from dotenv import load_dotenv
load_dotenv()

# ---------- Models ----------
RETRIEVER_MODEL = os.getenv("RETRIEVER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
QA_MODEL        = os.getenv("QA_MODEL", "deepset/roberta-base-squad2")
#SUMMARIZER_MODEL= os.getenv("SUMMARIZER_MODEL", "google/flan-t5-small")  # for summarized answers

# Quietly show which QA model path was picked (useful for debugging)
try:
    print("QA model path:", QA_MODEL)
except Exception:
    pass

# ---------- Retrieval / QA knobs ----------
# Larger defaults so spans aren’t clipped; override via .env if needed
CHUNK_TOKENS    = int(os.getenv("CHUNK_TOKENS", "1000"))
CHUNK_STRIDE    = int(os.getenv("CHUNK_STRIDE", "250"))
RETRIEVAL_TOPK  = int(os.getenv("RETRIEVAL_TOPK", "12"))
LOW_CONF        = float(os.getenv("LOW_CONFIDENCE", "0.35"))

# QA windowing
QA_MAX_LEN      = int(os.getenv("QA_MAX_LEN", "448"))
QA_STRIDE       = int(os.getenv("QA_STRIDE", "160"))

# Answer fusion across multiple passages
ANSWER_TOPK         = int(os.getenv("ANSWER_TOPK", "3"))
FUSE_QA_THRESHOLD   = float(os.getenv("FUSE_QA_THRESHOLD", "0.80"))

# ---------- Hybrid retrieval (BM25 + embeddings) ----------
HYBRID_USE          = os.getenv("HYBRID_USE", "1") == "1"
HYBRID_EMB_WEIGHT   = float(os.getenv("HYBRID_EMB_WEIGHT", "0.6"))
HYBRID_BM25_WEIGHT  = float(os.getenv("HYBRID_BM25_WEIGHT", "0.4"))
HYBRID_BM25_TOPN    = int(os.getenv("HYBRID_BM25_TOPN", "200"))

# UI guardrails
SHORT_FALLBACK_SCORE       = float(os.getenv("SHORT_FALLBACK_SCORE", "0.35"))
SHOW_SENTENCE_WITH_SHORT   = float(os.getenv("SHOW_SENTENCE_WITH_SHORT", "0.45"))

# Persistence (unused in session/ephemeral mode; kept for compatibility)
FAISS_PATH = os.getenv("FAISS_PATH", "indices/faiss.index")
META_PATH  = os.getenv("META_PATH", "indices/meta.parquet")
