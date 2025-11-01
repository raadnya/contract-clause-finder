# core/textclean.py
"""
Lightweight cleaners for PDF/DOCX text so words don't get cut in half
and paragraphs render nicely in Streamlit.
"""

import re
from typing import Iterable

# Common Unicode/ligature fixes
_LIGATURES = {
    "\u00A0": " ",   # non-breaking space
    "\u00AD": "",    # soft hyphen
    "\u2010": "-",   # hyphen
    "\u2011": "-",   # non-breaking hyphen
    "\u2012": "-",   # figure dash
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u2015": "-",   # horizontal bar
    "\u2018": "'", "\u2019": "'",
    "\u201C": '"', "\u201D": '"',
    "\ufb01": "fi", "\ufb02": "fl",
}

# Merge words split by hyphen at end-of-line:
#   "inter-\n est" -> "interest"
_RE_END_HYPHEN = re.compile(r"(\w)-\s*\n\s*(\w)")
# Remove hard linebreaks inside a paragraph where the next line clearly continues text
# (preserve blank-line paragraph breaks)
_RE_SOFT_WRAP = re.compile(r"(?<!\n)\n(?!\n)")   # single \n not part of \n\n
# Collapse excessive spaces
_RE_SPACES = re.compile(r"[ \t]{2,}")
# Fix stray spaces before punctuation
_RE_SPACE_PUNCT = re.compile(r"\s+([,.;:!?])")
# Fix spaced-out tokens introduced by PDF extraction:
#   "d a t a" (≥3 single letters separated by spaces) -> keep as-is (rare); we avoid aggressive merges.

def _fix_ligatures(text: str) -> str:
    if not text:
        return text
    for bad, good in _LIGATURES.items():
        text = text.replace(bad, good)
    return text

def _unhyphenate(text: str) -> str:
    # merge hyphen + newline splits
    return _RE_END_HYPHEN.sub(r"\1\2", text)

def _unwrap_soft_lines(text: str) -> str:
    # replace single newlines that are likely soft wraps with spaces
    return _RE_SOFT_WRAP.sub(" ", text)

def _tidy_spaces(text: str) -> str:
    text = _RE_SPACE_PUNCT.sub(r"\1", text)
    text = _RE_SPACES.sub(" ", text)
    # normalize paragraph breaks to max two newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def normalize_pdf_text(text: str) -> str:
    """
    Normalize a block of extracted text:
      - normalize unicode/ligatures
      - join words broken across lines by hyphen
      - unwrap soft line breaks
      - tidy spacing/punctuation
    Safe for arbitrary legal PDFs (keeps paragraph breaks).
    """
    if not text:
        return ""
    text = _fix_ligatures(text)
    text = _unhyphenate(text)
    text = _unwrap_soft_lines(text)
    text = _tidy_spaces(text)
    return text

def normalize_many(blocks: Iterable[str]) -> list[str]:
    return [normalize_pdf_text(b) for b in blocks if b]
