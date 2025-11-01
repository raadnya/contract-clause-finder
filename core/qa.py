# core/qa.py
import re
import difflib
import torch
from typing import List, Dict, Any, Tuple
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from .utils import (
    QA_MODEL, QA_MAX_LEN, QA_STRIDE,
    ANSWER_TOPK, FUSE_QA_THRESHOLD
)

print("QA model path:", QA_MODEL)

_tok, _model = None, None

# ------------------------ model loading ------------------------
def _reset_models():
    global _tok, _model
    _tok = AutoTokenizer.from_pretrained(QA_MODEL, use_fast=True)
    _model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL)
    _model.eval()

def _get():
    global _tok, _model
    if _tok is None or _model is None:
        _reset_models()
    return _tok, _model

# ------------------------ regex helpers ------------------------
_SENT_SPLIT = re.compile(r'(?<=[\.\!\?;:])\s+')

_AMOUNT_RE = re.compile(
    r'(?:(?:₹|Rs\.?|USD|US\$|\$|EUR|€|GBP|£)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:lakhs?|lakh|crore|million|billion|thousand))',
    re.I
)
_PERCENT_RE = re.compile(r'\b\d{1,3}(?:\.\d+)?\s?%\b')
_DATE_RE = re.compile(
    r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|'
    r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b',
    re.I,
)
_NEG_RE = re.compile(
    r'\b(no|not|shall\s+not|will\s+not|does\s+not|is\s+not|aren\'t|isn\'t|won\'t|cannot|can\'t|without)\b',
    re.I,
)

def _split_sentences(text: str) -> List[str]:
    sents = [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]
    return sents or [text or ""]

def _best_sentence_fallback(context: str, question: str) -> str:
    """Pick the sentence with the highest token overlap to the question."""
    sents = _split_sentences(context)
    q = set(re.findall(r'[a-z0-9]+', (question or "").lower()))
    best, best_score = "", -1
    for s in sents:
        w = set(re.findall(r'[a-z0-9]+', s.lower()))
        score = len(q & w)
        if score > best_score:
            best, best_score = s, score
    return best[:600].strip()

def _sim(a: str, b: str) -> float:
    """Dependency-free fuzzy similarity (0..1) using difflib."""
    return difflib.SequenceMatcher(None, a, b).ratio()

def _join_if_short(seed: str, ctx: str, limit: int = 320) -> str:
    """If the seed is short, append the most related neighboring sentence."""
    s1 = seed.strip()
    if len(s1) >= limit * 0.6:
        return s1[:limit]
    sents = _split_sentences(ctx)
    # pick sentence with best similarity to the seed
    cand = max(sents, key=lambda s: _sim(s.lower(), s1.lower())) if sents else ""
    joined = (s1 + " " + cand).strip()
    joined = re.sub(r"\s+", " ", joined)
    return joined[:limit]

# ------------------------ final text cleaner ------------------------
_CURRENCY = r'(?:USD|US\$|\$|INR|₹|Rs\.?|EUR|€|GBP|£)'
def _fix_commas(num: str) -> str:
    digits = re.sub(r'[^\d\.]', '', num)
    if not digits:
        return num
    if '.' in digits:
        whole, frac = digits.split('.', 1)
        frac = '.' + frac
    else:
        whole, frac = digits, ''
    parts = []
    while whole:
        parts.append(whole[-3:])
        whole = whole[:-3]
    return ','.join(reversed(parts)) + frac

def _normalize_money_tokens(text: str) -> str:
    def repl(m):
        tok = m.group(0)
        cur = re.match(_CURRENCY, tok, flags=re.I)
        cur = (cur.group(0) + ' ') if cur else ''
        digits = re.sub(rf'^{_CURRENCY}\s*', '', tok, flags=re.I)
        return f"{cur}{_fix_commas(digits)}"
    return _AMOUNT_RE.sub(repl, text)

def clean_qa_answer(span: str, context: str) -> str:
    """Generalized output cleaner for the final 'Answer' field."""
    txt = span or ""
    # unwrap hard line breaks & hyphenation
    txt = re.sub(r'-\s*\n\s*', '', txt)
    txt = re.sub(r'\s*\n+\s*', ' ', txt)
    txt = re.sub(r'\s{2,}', ' ', txt).strip()
    # normalize amounts & percents
    txt = _normalize_money_tokens(txt)
    txt = re.sub(r'\s?%\b', '%', txt)
    return txt[:600]

# ------------------------ core QA ------------------------
@torch.no_grad()
def answer_span_single(
    question: str,
    context: str,
    max_length: int = QA_MAX_LEN,
    doc_stride: int = QA_STRIDE,
) -> Dict[str, Any]:
    tok, model = _get()
    enc = tok(
        question,
        context,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        padding=False,
    )

    best_text, best_score = "", 0.0
    for i in range(len(enc["input_ids"])):
        inputs = {
            "input_ids": torch.tensor([enc["input_ids"][i]]),
            "attention_mask": torch.tensor([enc["attention_mask"][i]]),
        }
        out = model(**inputs)
        start_probs = out.start_logits.softmax(-1)[0]
        end_probs = out.end_logits.softmax(-1)[0]

        offsets = enc["offset_mapping"][i]
        sequence_ids = enc.sequence_ids(i)
        ctx_ids = [j for j, sid in enumerate(sequence_ids) if sid == 1]

        topk = min(12, len(ctx_ids))
        for s_idx in torch.topk(start_probs, k=topk).indices.tolist():
            if s_idx not in ctx_ids:
                continue
            e_end = min(s_idx + 36, len(end_probs))
            e_idx = max(range(s_idx, e_end), key=lambda j: float(end_probs[j]))
            if e_idx < s_idx:
                continue
            score = float(start_probs[s_idx] * end_probs[e_idx])
            s_char, _ = offsets[s_idx]
            _, e_char = offsets[e_idx]
            span_text = re.sub(r"\s+", " ", context[s_char:e_char].strip())
            if span_text and score > best_score:
                best_text, best_score = span_text, score

    if not best_text:
        fb = _best_sentence_fallback(context, question)
        return {"text": fb, "score": 0.0, "context": context}
    return {"text": best_text, "score": best_score, "context": context}

@torch.no_grad()
def answer_span_sentencewise(question: str, context: str) -> Dict[str, Any]:
    """QA on each sentence; best span returned. Helps with negation/boolean asks."""
    sents = _split_sentences(context)
    best = {"text": "", "score": 0.0, "context": context}
    for s in sents:
        out = answer_span_single(question, s, max_length=min(256, QA_MAX_LEN), doc_stride=64)
        if out["score"] > best["score"]:
            best = {"text": out["text"], "score": out["score"], "context": s}
    return best

# ------------------------ post-processing ------------------------
def _postprocess_short(question: str, span: str, full_context: str) -> Dict[str, str]:
    """
    Compact, generalized post-processor:
    - boolean Yes/No with reason (local negation aware)
    - extract amount/percent/date nuggets
    - otherwise: semantically expand short spans with a related sentence
    """
    q = (question or "").lower()
    out = {"style_short": None}

    sents = _split_sentences(full_context)
    local = span
    if len((local or "")) < 30 and sents:
        # sentence most similar to the question
        local = max(sents, key=lambda s: _sim(q, s.lower()))

    # ----- Boolean logic -----
    if any(k in q for k in ["allowed","permitted","apply","applies","prohibited",
                            "terminate","termination","assignable","transferable","exclusive"]):
        neg_near = bool(_NEG_RE.search(local or "") or _NEG_RE.search(span or ""))
        decision = "No" if neg_near else "Yes"
        reason = local or span or (sents[0] if sents else "")
        reason = re.sub(r"\s+", " ", reason).strip()
        out["style_short"] = f"{decision} — {reason[:420]}"

    # ----- Monetary / Percent / Date -----
    if out["style_short"] is None:
        m = _AMOUNT_RE.search(span or "") or _AMOUNT_RE.search(full_context or "")
        if m:
            out["style_short"] = _normalize_money_tokens(m.group(0))

    if out["style_short"] is None:
        m = _PERCENT_RE.search(span or "") or _PERCENT_RE.search(full_context or "")
        if m:
            out["style_short"] = m.group(0).replace(" %", "%")

    if out["style_short"] is None:
        m = _DATE_RE.search(span or "") or _DATE_RE.search(full_context or "")
        if m:
            out["style_short"] = m.group(0)

    # ----- Fallback: join/expand so it's not too short -----
    if out["style_short"] is None:
        base = (span or "").strip()
        if not base and sents:
            base = sents[0]
        out["style_short"] = _join_if_short(base, full_context, limit=480)

    return out

def _nearest_date_to_phrase(context: str, phrases: List[str]) -> Tuple[str, float]:
    if not context:
        return "", float("inf")
    positions = []
    cl = context.lower()
    for p in phrases:
        start = 0
        p_l = p.lower()
        while True:
            i = cl.find(p_l, start)
            if i == -1:
                break
            positions.append(i)
            start = i + len(p_l)
    if not positions:
        return "", float("inf")

    dates = [(m.group(0), m.start()) for m in _DATE_RE.finditer(context)]
    best, bestd = "", float("inf")
    for dtxt, dpos in dates:
        d = min(abs(dpos - pos) for pos in positions)
        if d < bestd:
            best, bestd = dtxt, d
    return best, float(bestd)

# ------------------------ public API ------------------------
def answer_best(
    question: str,
    contexts: List[str],
    intent_name: str = "general",
    threshold: float = FUSE_QA_THRESHOLD,
    max_k: int = ANSWER_TOPK,
) -> Dict[str, Any]:
    """
    Unified answerer:
      1) pick highest-scoring span across up to K contexts (early-stop if very high)
      2) low-score fallback: boolean/date refinements
      3) post-process into an informative short answer
    """
    if not contexts:
        return {"text": "", "short": None, "score": 0.0, "context": "", "tried": 0}

    tried = 0
    best = {"text": "", "score": 0.0, "context": ""}

    # Pass 1: pick best scoring answer with early stop
    for ctx in contexts[:max_k]:
        out = answer_span_single(question, ctx)
        tried += 1
        if out["score"] > best["score"]:
            best = out
        if best["score"] >= 0.90:  # very confident span
            break

    # Targeted refinement when score is low and intent is known
    if best["score"] < threshold and intent_name in {"boolean", "date"}:
        if intent_name == "date":
            phrases = ["effective date","start date","commencement date","effective as of","becomes effective"]
            for ctx in contexts:
                dtxt, _ = _nearest_date_to_phrase(ctx, phrases)
                if dtxt:
                    best = {"text": dtxt, "score": 0.85, "context": ctx}
                    break
        elif intent_name == "boolean":
            for ctx in contexts:
                out = answer_span_sentencewise(question, ctx)
                tried += 1
                if out["score"] > best["score"]:
                    best = out

    # Post-process + clean
    pp = _postprocess_short(question, best["text"], best["context"])
    pretty_text = clean_qa_answer(best["text"], best["context"])

    return {
        "text": pretty_text,
        "short": pp.get("style_short"),
        "score": float(best["score"]),
        "context": best["context"].strip(),
        "tried": tried,
    }

# Used by the UI’s lazy import
def answer_span(question: str, context: str) -> Dict[str, Any]:
    return answer_span_single(question, context)
