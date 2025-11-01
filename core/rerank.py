# core/rerank.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

_tok, _model = None, None

def _load():
    global _tok, _model
    if _tok is None:
        name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        _tok = AutoTokenizer.from_pretrained(name)
        _model = AutoModelForSequenceClassification.from_pretrained(name)
        _model.eval()
    return _tok, _model

@torch.no_grad()
def score_pairs(query: str, passages):
    tok, model = _load()
    batch = tok([query]*len(passages), passages, padding=True, truncation=True,
                return_tensors="pt", max_length=512)
    logits = model(**batch).logits.squeeze(-1)
    return logits.tolist()
