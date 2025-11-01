# core/redact.py
"""
Compatibility shim for redaction & legal nuggets.

Your UI imports:
    from core.redact import redact_basic

Under the hood we delegate to the robust spaCy+regex implementation in
`core/legal_ner.py`. We also re-export helpers in case you need them later.
"""

from .legal_ner import (
    redact_spacy as redact_basic,
    detect_pii_spacy,
    extract_nuggets,
)

__all__ = ["redact_basic", "detect_pii_spacy", "extract_nuggets"]
