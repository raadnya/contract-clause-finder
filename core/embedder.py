import numpy as np
from sentence_transformers import SentenceTransformer
from .utils import RETRIEVER_MODEL

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(RETRIEVER_MODEL, device="cpu")
    return _model

def encode_texts(texts):
    model = get_model()
    vecs = model.encode(texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")
