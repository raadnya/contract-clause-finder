# app/ui.py

# --- make 'core' importable when running via Streamlit ---
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import io
import re
import html
import streamlit as st
import pandas as pd
import numpy as np

# Core modules
from core.embedder import encode_texts, get_model
from core.chunker import split_into_clauses, sliding_windows
from core.indexer import Index
from core.redact import redact_basic, extract_nuggets
from core.textclean import normalize_pdf_text  # << cleaning to fix hyphen/linebreak artifacts
from core.utils import (
    RETRIEVAL_TOPK, LOW_CONF,
    CHUNK_TOKENS, CHUNK_STRIDE,
    HYBRID_USE, HYBRID_EMB_WEIGHT, HYBRID_BM25_WEIGHT, HYBRID_BM25_TOPN
)

# Optional cross-encoder reranker (safe if missing)
try:
    from core.rerank import score_pairs as rerank_score
    RERANK_AVAILABLE = True
except Exception:
    RERANK_AVAILABLE = False

# NEW: Hybrid retrieval helper
from core.hybrid import BM25Okapi, topn as bm25_topn


# ================== CSS (fix clipping & wrapping) ==================
st.set_page_config(page_title="Contract Clause Finder — Extractive", layout="wide")

st.markdown("""
<style>
/* make the central column roomier */
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }

/* Scrollable, non-clipping boxes for answer/context */
.ccf-box {
  border: 1px solid rgba(255,255,255,0.08);
  background: rgba(255,255,255,0.02);
  border-radius: 12px;
  padding: 14px 16px;
  line-height: 1.6;
  overflow: auto;
}

/* Context: prevent half-cut words, unwrap safely */
.ccf-context {
  white-space: pre-wrap;       /* respect paragraphs but allow wrapping */
  word-break: normal;          /* do NOT break letters arbitrarily */
  overflow-wrap: anywhere;     /* break on very long tokens if needed */
  max-height: 420px;           /* scroll instead of overflowing */
}

/* Answer: keep it compact but readable */
.ccf-answer {
  white-space: pre-wrap;
  word-break: normal;
  overflow-wrap: anywhere;
  max-height: 260px;
}

/* Small metadata row under Answer */
.ccf-meta {
  color: rgba(255,255,255,0.6);
  font-size: 0.92rem;
  margin-top: .35rem;
}

.ccf-badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  background: rgba(255,255,255,0.08);
  margin-right: 8px;
  font-size: 0.85rem;
}

/* candidate expander spacing */
div.streamlit-expanderHeader { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ================== helpers ==================
def _load_any_from_bytes(b: bytes, fname: str, mime: str):
    """PDF/DOCX loader from memory (no disk writes). Cleans text."""
    fname = (fname or "").lower()
    mime = (mime or "").lower()

    if fname.endswith(".pdf") or "pdf" in mime:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=b, filetype="pdf")
        out = []
        for i in range(len(doc)):
            raw = doc[i].get_text("text")
            out.append({"page": i + 1, "text": normalize_pdf_text(raw)})
        doc.close()
        return out

    if fname.endswith(".docx") or "word" in mime or "docx" in mime:
        from docx import Document
        d = Document(io.BytesIO(b))
        text = "\n".join(p.text for p in d.paragraphs)
        return [{"page": 1, "text": normalize_pdf_text(text)}]

    raise ValueError("Unsupported file (PDF/DOCX only).")


def _lazy_answer_span():
    """
    Import QA lazily; if unavailable, fall back to a lexical best-sentence picker.
    """
    try:
        from core.qa import answer_span  # provided in your core/qa.py
        return answer_span
    except Exception:
        def _best_sentence(question: str, context: str):
            sents = re.split(r'(?<=[\.\;\:])\s+', (context or "").strip())
            q = set(re.findall(r'[a-z0-9]+', (question or "").lower()))
            best, best_score = "", -1
            for s in sents:
                w = set(re.findall(r'[a-z0-9]+', s.lower()))
                score = len(q & w)
                if score > best_score:
                    best, best_score = s, score
            return {"text": best[:400].strip(), "score": 0.0}
        return _best_sentence


def _sentence_containing_span(context: str, span: str) -> str:
    """
    Return the sentence from context that contains the span (case-insensitive).
    If not found or span too short, return a strong sentence from context.
    """
    context = (context or "").strip()
    span = (span or "").strip()
    sents = re.split(r'(?<=[\.\;\:])\s+', context)
    if span and len(span) >= 5:
        pat = re.compile(re.escape(span), re.IGNORECASE)
        for s in sents:
            if pat.search(s):
                return s.strip()
    # fallback: choose the sentence with max token overlap to the span
    if span:
        span_tokens = set(re.findall(r'[a-z0-9]+', span.lower()))
        best, best_score = "", -1
        for s in sents:
            w = set(re.findall(r'[a-z0-9]+', s.lower()))
            sc = len(span_tokens & w)
            if sc > best_score:
                best, best_score = s, sc
        if best:
            return best.strip()
    # final fallback: longest reasonable sentence
    sents = [s.strip() for s in sents if s.strip()]
    return (max(sents, key=len) if sents else context)[:500].strip()


def _highlight_span_html(context: str, span: str) -> str:
    """HTML-safe highlighter using <mark> for the first match."""
    if not span or not context:
        return html.escape(context or "")
    # case-insensitive single replacement
    pattern = re.compile(re.escape(span), flags=re.IGNORECASE)
    def _sub_once(m):
        return f"<mark>{html.escape(m.group(0))}</mark>"
    replaced, n = pattern.subn(_sub_once, context, count=1)
    if n == 0:
        return html.escape(context)
    return replaced


def _answer_best(question: str, contexts: list[str], max_k: int = 3, threshold: float = 0.80):
    """
    Run extractive QA over up to max_k contexts; return best span + context.
    Early-stop if score crosses threshold.
    """
    qa = _lazy_answer_span()
    tried = 0
    best = {"text": "", "score": 0.0, "context": contexts[0] if contexts else ""}
    for ctx in contexts[:max_k]:
        tried += 1
        out = qa(question, ctx)
        sc = float(out.get("score", 0.0))
        if sc > best["score"]:
            best.update({"text": out.get("text", ""), "score": sc, "context": ctx})
        if sc >= threshold:
            break
    best["tried"] = tried
    return best


def _build_session_index_from_uploads(files):
    """
    Build FAISS index in-memory from Streamlit uploads (bytes). No disk writes.
    """
    if not files:
        raise ValueError("No files provided.")
    dim = get_model().get_sentence_embedding_dimension()
    idx = Index(dim)

    vecs_all, meta_rows = [], []
    for f in files:
        fname, ftype, fbytes = f["name"], f["type"], f["bytes"]
        pages = _load_any_from_bytes(fbytes, fname=fname, mime=ftype)
        clauses = split_into_clauses(pages)
        if not clauses:
            long_text = "\n".join(pg["text"] for pg in pages)
            for w in sliding_windows(long_text, CHUNK_TOKENS, CHUNK_STRIDE):
                clauses.append({"text": w, "page": None, "section": None})

        texts = [c["text"] for c in clauses if c.get("text")]
        if not texts:
            continue
        vecs = encode_texts(texts)
        vecs_all.append(vecs)
        for c in clauses:
            meta_rows.append({
                "doc": fname,
                "page": c.get("page"),
                "section": c.get("section"),
                "text": c["text"],
            })

    if not vecs_all:
        raise ValueError("No parsable text found in uploaded files.")

    import faiss as _faiss  # noqa
    big = np.vstack(vecs_all).astype("float32")
    idx.index.add(big)
    meta = pd.DataFrame(meta_rows)

    # --- BM25 for hybrid retrieval (aligned to meta row order) ---
    bm25 = BM25Okapi()
    bm25.fit(meta["text"].astype(str).tolist())
    st.session_state["bm25"] = bm25

    return idx.index, meta


def _get_index_from_session():
    if "faiss_index" in st.session_state and "meta" in st.session_state:
        return st.session_state["faiss_index"], st.session_state["meta"]
    st.info("Upload files in the sidebar, then click **Use these files** to build a session index.")
    st.stop()


# ================= UI =================

st.title("Contract Clause Finder — Extractive")

# ----- Sidebar: Uploads (session-only, not stored) -----
with st.sidebar:
    st.header("Upload (not stored)")
    uploads = st.file_uploader("PDF or DOCX", type=["pdf", "docx"], accept_multiple_files=True)

    if uploads:
        st.session_state["_pending_files"] = [{
            "name": uf.name,
            "type": uf.type,
            "bytes": uf.getbuffer(),
        } for uf in uploads]
        st.caption("Ready to build a fresh session index from selected files.")

    colb1, colb2 = st.columns(2)
    if colb1.button("Use these files"):
        pending = st.session_state.get("_pending_files")
        if not pending:
            st.warning("Please select files first.")
        else:
            try:
                faiss_index, meta = _build_session_index_from_uploads(pending)
                st.session_state["files"] = pending
                st.session_state["faiss_index"] = faiss_index
                st.session_state["meta"] = meta
                st.success(f"Indexed {len(meta)} chunks from {len(pending)} file(s).")
            except Exception as e:
                st.error(f"Index build failed: {e}")

    if colb2.button("Clear session"):
        for k in ["files", "faiss_index", "meta", "_pending_files", "do_search", "bm25"]:
            st.session_state.pop(k, None)
        st.success("Cleared.")

# ----- Get session index (or stop) -----
faiss_index, meta = _get_index_from_session()

# ----- Optional: document filter -----
doc_list = sorted(meta["doc"].dropna().unique().tolist())
doc_filter = st.multiselect("Limit to document(s) (optional)", doc_list, default=[])

# ----- Controls -----
c1, c2, c3 = st.columns([3, 1.2, 1.2])
with c1:
    def _trigger():
        st.session_state["do_search"] = True
    query = st.text_input("Ask a clause question", placeholder="e.g., What is the indemnity cap?", on_change=_trigger)
with c2:
    redact_toggle = st.checkbox("Redact PII", value=True)
with c3:
    pass

with st.expander("Advanced", expanded=False):
    # Context stitching: pull neighboring chunks around the best one
    stitch_radius = st.slider("Context stitch radius (chunks on each side)", 0, 6, 4, help="Join neighbouring chunks around the top hit for a fuller context window.")
    max_ctx_chars = st.slider("Max stitched context characters", 1500, 12000, 6500, 100, help="Truncate stitched context to this many characters.")
    use_rerank = st.checkbox("Use reranker", value=True if RERANK_AVAILABLE else False, disabled=not RERANK_AVAILABLE)
    show_candidates = st.checkbox("Show top candidates table", value=False)
    # NEW: hybrid retrieval toggle
    use_hybrid = st.checkbox("Use hybrid retrieval (BM25 + Embeddings)", value=HYBRID_USE)

# ----- Search flow -----
if st.session_state.get("do_search") and query:
    import faiss  # noqa
    qvec = encode_texts([query])
    D, I = faiss_index.search(qvec.astype("float32"), max(RETRIEVAL_TOPK, 12))
    emb_scores_all, ids_all = D[0], I[0]

    # Prepare an initial candidate set from embeddings
    cand_ids = set(int(h) for h in ids_all.tolist())

    # Min-max normalization helper
    def _norm(v, lo, hi):
        return 0.0 if hi <= lo else (float(v) - lo) / (hi - lo)

    fused_scores = {}
    emb_min = float(min(emb_scores_all)) if len(emb_scores_all) else 0.0
    emb_max = float(max(emb_scores_all)) if len(emb_scores_all) else 1.0

    # Optionally add BM25 candidates and fuse scores
    if use_hybrid and ("bm25" in st.session_state):
        bm25 = st.session_state["bm25"]
        bm25_scores = bm25.get_scores(query)
        # pick top-N BM25 candidates
        bm25_ids = bm25_topn(bm25_scores, HYBRID_BM25_TOPN)
        cand_ids.update(bm25_ids)

        # normalization for bm25 on candidate set
        bm25_vals = [bm25_scores[i] for i in cand_ids] if cand_ids else []
        bmin, bmax = (min(bm25_vals), max(bm25_vals)) if bm25_vals else (0.0, 1.0)

        for i in cand_ids:
            # embedding score if present in top-K; else 0
            e_raw = 0.0
            for j, hid in enumerate(ids_all):
                if int(hid) == i:
                    e_raw = float(emb_scores_all[j])
                    break
            e_n = _norm(e_raw, emb_min, emb_max)
            b_n = _norm(bm25_scores[i], bmin, bmax)
            fused_scores[i] = HYBRID_EMB_WEIGHT * e_n + HYBRID_BM25_WEIGHT * b_n
    else:
        # embeddings-only
        for i, s in zip(ids_all, emb_scores_all):
            fused_scores[int(i)] = _norm(float(s), emb_min, emb_max)

    # Turn fused scores into an ordered list of hits (apply optional doc filter below)
    ordered_ids = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)

    # Collect hits with optional doc filter
    hits = []
    rank = 0
    for hid in ordered_ids:
        row = meta.iloc[int(hid)]
        if doc_filter and row["doc"] not in doc_filter:
            continue
        rank += 1
        base_score = fused_scores[hid]
        hits.append({"rank": rank, "retrieval": float(base_score), "row": row})
        if len(hits) >= max(RETRIEVAL_TOPK, 12):
            break

    if not hits:
        st.warning("No results for that filter.")
        st.stop()

    # Optional rerank top-N (if available)
    if use_rerank and RERANK_AVAILABLE:
        take = min(10, len(hits))
        passages = [h["row"]["text"] for h in hits[:take]]
        try:
            rr = rerank_score(query, passages)
            for i, s in enumerate(rr):
                hits[i]["rerank"] = float(s)
            hits[:take] = sorted(hits[:take], key=lambda x: x.get("rerank", 0.0), reverse=True)
        except Exception:
            pass  # fail open

    # Prepare contexts for QA (precision on top few)
    base_contexts = [h["row"]["text"] for h in hits[:6]]

    # Run QA
    qa_out = _answer_best(query, base_contexts, max_k=3, threshold=0.80)
    best_context = qa_out["context"] or base_contexts[0]
    best_context = normalize_pdf_text(best_context)  # extra safety
    span = qa_out["text"]
    tried = qa_out.get("tried", 1)

    # Build stitched long context around the top winning row (retrieval winner)
    top_row = hits[0]["row"]
    top_idx = top_row.name

    lo = max(0, top_idx - stitch_radius)
    hi = min(len(meta) - 1, top_idx + stitch_radius)
    stitched_parts = [normalize_pdf_text(str(meta.iloc[i]["text"] or "")) for i in range(lo, hi + 1)]
    stitched_context = "\n\n".join([p for p in stitched_parts if p])
    if len(stitched_context) > max_ctx_chars:
        stitched_context = stitched_context[:max_ctx_chars] + " …"

    # Choose what to display as "Context": stitched if larger; else best_context
    display_ctx_raw = stitched_context if len(stitched_context) > len(best_context) else best_context

    # Compose final short answer (sentence containing span; if span empty, use strongest sentence)
    sentence_answer = _sentence_containing_span(best_context, span)

    # Redaction
    def _red(t: str) -> str:
        return redact_basic(t) if redact_toggle else t

    display_answer = _red(sentence_answer)
    display_ctx_raw = _red(display_ctx_raw)

    # HTML highlight (only in the short window, not across stitched text to avoid mismatched offsets)
    display_ctx_html = _highlight_span_html(display_ctx_raw, span)

    # ----- Render -----
    left, right = st.columns([3, 2])

    with left:
        st.subheader("Answer")
        st.markdown(f'<div class="ccf-box ccf-answer">{html.escape(display_answer)}</div>', unsafe_allow_html=True)

        # Traceback line (Doc/Section/Page)
        st.markdown(
            f'<div class="ccf-meta">'
            f'<span class="ccf-badge">Located in</span>'
            f'<b>{html.escape(str(top_row["doc"]))}</b> • '
            f'<span>Section: <b>{html.escape(str(top_row.get("section") or ""))}</b></span> • '
            f'<span>Page: <b>{html.escape(str(top_row.get("page") or ""))}</b></span>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.subheader("Context")
        st.markdown(f'<div class="ccf-box ccf-context">{display_ctx_html}</div>', unsafe_allow_html=True)

        # NEW: Facts (from displayed context)
        with st.expander("Facts (from displayed context)", expanded=False):
            try:
                nuggets = extract_nuggets(display_ctx_raw or "")
                # Show clause headings (labels) detected
                clause_labels = [c.get("label") for c in nuggets.get("clauses", []) if c.get("label")]
                if clause_labels:
                    st.write("**Detected clause families:**", ", ".join(sorted(set(clause_labels))))
                # Show facts dictionary as a compact table-like view
                facts = nuggets.get("facts", {})
                if facts:
                    rows = []
                    for k, vals in facts.items():
                        uniq = list(dict.fromkeys(vals)) if isinstance(vals, list) else [vals]
                        rows.append({"Fact": k, "Values": "; ".join(str(v)[:200] for v in uniq)})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
                else:
                    st.caption("No standardized facts detected in the visible context.")
            except Exception:
                st.caption("Could not extract facts here.")

    with right:
        st.subheader("Source")
        st.write(f"**Doc:** {top_row['doc']}")
        st.write(f"**Section:** {top_row['section']}")
        st.write(f"**Page:** {top_row['page']}")

        if show_candidates:
            table = []
            for h in hits[:min(10, len(hits))]:
                table.append({
                    "rank": h["rank"],
                    "score": h.get("rerank", h["retrieval"]),
                    "doc": h["row"]["doc"],
                    "page": h["row"]["page"],
                    "section": (h["row"]["section"] or "")[:120],
                })
            st.dataframe(pd.DataFrame(table), use_container_width=True)

        if float(qa_out.get("score", 0.0)) < LOW_CONF and len(hits) > 1:
            st.warning("Low confidence. Alternatives below.")
            for h in hits[1:6]:
                with st.expander(
                    f"Candidate {h['rank']} • "
                    f"{'rerank' if 'rerank' in h else 'retrieval'}={h.get('rerank', h['retrieval']):.3f}"
                ):
                    alt_ctx = normalize_pdf_text(str(h["row"]["text"] or ""))
                    # show a strong sentence from each alternative
                    alt_ans = _sentence_containing_span(alt_ctx, span="")
                    if redact_toggle:
                        alt_ans = redact_basic(alt_ans)
                    st.write(alt_ans)
