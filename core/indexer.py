# core/indexer.py
import faiss
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple
from .utils import FAISS_PATH, META_PATH

class Index:
    """Thin wrapper around a cosine-similarity FAISS index with a metadata table."""
    def __init__(self, dim: int):
        self.dim = dim
        # cosine on normalized vectors == inner product
        self.index = faiss.IndexFlatIP(dim)
        self.meta = pd.DataFrame()

    def add(self, vectors: np.ndarray, meta_rows):
        assert vectors.dtype == np.float32, "vectors must be float32"
        self.index.add(vectors)
        self.meta = pd.concat([self.meta, pd.DataFrame(meta_rows)], ignore_index=True)

    def save(self):
        """Persist to disk (NOT used in ephemeral mode)."""
        Path(FAISS_PATH).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, FAISS_PATH)
        self.meta.to_parquet(META_PATH, index=False)

def load() -> Tuple[faiss.Index, pd.DataFrame]:
    """Load FAISS index and metadata parquet (used only in persistent mode)."""
    index = faiss.read_index(FAISS_PATH)
    meta = pd.read_parquet(META_PATH)
    return index, meta

def search(index: faiss.Index, query_vec: np.ndarray, topk: int = 8):
    """
    query_vec: shape (1, dim) float32, already normalized
    returns (scores, ids) each 1-D arrays length topk
    """
    D, I = index.search(query_vec.astype(np.float32), topk)
    return D[0], I[0]
