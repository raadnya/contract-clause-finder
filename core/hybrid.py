# core/hybrid.py
import math
import re
from collections import Counter, defaultdict
from typing import List, Dict

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")

def _tokenize(txt: str) -> List[str]:
    if not txt:
        return []
    return [w.lower() for w in _WORD_RE.findall(txt)]

class BM25Okapi:
    """
    Minimal, dependency-free BM25 (Okapi) for short legal chunks.
    Tokenization: alnum underscore, lowercased.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freq: Dict[str, int] = {}
        self.doc_lens: List[int] = []
        self.avgdl: float = 0.0
        self.N: int = 0
        self.vocab = set()
        self.corpus_tokens: List[List[str]] = []

    def fit(self, corpus_texts: List[str]):
        self.corpus_tokens = [_tokenize(t) for t in corpus_texts]
        self.N = len(self.corpus_tokens)
        self.doc_lens = [len(toks) for toks in self.corpus_tokens]
        self.avgdl = (sum(self.doc_lens) / self.N) if self.N else 0.0

        df = defaultdict(int)
        for toks in self.corpus_tokens:
            for t in set(toks):
                df[t] += 1
        self.doc_freq = dict(df)
        self.vocab = set(self.doc_freq.keys())

    def _idf(self, term: str) -> float:
        # BM25 idf with +0.5 smoothing
        n = self.doc_freq.get(term, 0)
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)

    def get_scores(self, query: str) -> List[float]:
        qtokens = _tokenize(query)
        if not self.N or not qtokens:
            return [0.0] * self.N

        idf_map = {t: self._idf(t) for t in set(qtokens)}
        scores = [0.0] * self.N
        for i, toks in enumerate(self.corpus_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            dl = self.doc_lens[i] or 1
            s = 0.0
            for t in qtokens:
                if t not in tf:
                    continue
                idf = idf_map.get(t, 0.0)
                denom = tf[t] + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += idf * (tf[t] * (self.k1 + 1)) / (denom or 1)
            scores[i] = s
        return scores

def topn(scores: List[float], n: int) -> List[int]:
    # returns indices of top-n scores (stable for equal scores)
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:max(0, n)]
