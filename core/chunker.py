import re
from typing import List, Dict

# simple heading/numbering patterns
HEADING_RE = re.compile(r"(?im)^(?:section\s+\d+|article\s+\d+|\d+(?:\.\d+)*)(?:\s+[-–.]?\s+)?")

def split_into_clauses(pages: List[Dict]):
    chunks = []
    for p in pages:
        text = p["text"]
        # split by headings; keep delimiters
        spans = [m.start() for m in HEADING_RE.finditer(text)]
        if not spans:
            chunks.append({"text": text, "page": p["page"], "section": None})
            continue
        spans.append(len(text))
        for i in range(len(spans)-1):
            start, end = spans[i], spans[i+1]
            ctext = text[start:end].strip()
            if ctext:
                # section title = first line
                first_line = ctext.splitlines()[0][:120]
                chunks.append({"text": ctext, "page": p["page"], "section": first_line})
    return chunks

def sliding_windows(long_text: str, tok_size=800, stride=200):
    # token-agnostic (approximate) char windows
    win = tok_size * 5  # rough char budget
    step = stride * 5
    out = []
    for i in range(0, max(len(long_text)-1, 1), step):
        out.append(long_text[i:i+win])
        if i+win >= len(long_text): break
    return out
