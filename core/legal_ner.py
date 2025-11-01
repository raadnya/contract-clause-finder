# core/legal_ner.py
# CUAD-aligned legal NER: Clause spans (Layer A) + Clause-internal facts (Layer B)
# Compatible with spaCy 3.7+ and en_core_web_sm (or fallback blank).

from __future__ import annotations
import re
from typing import List, Dict, Any, Tuple

import spacy
from spacy.language import Language
from spacy.matcher import Matcher
from spacy.tokens import Doc
from spacy.pipeline import EntityRuler

# ===============================================================
# Pipeline bootstrap
# ===============================================================
_NLP: Language | None = None
_RULER: EntityRuler | None = None
_MATCHER: Matcher | None = None


def _ensure_nlp() -> Language:
    """Load a lightweight English pipeline; fall back to blank with sentencizer."""
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm", disable=["lemmatizer", "textcat"])
        except Exception:
            _NLP = spacy.blank("en")
            if "sentencizer" not in _NLP.pipe_names:
                _NLP.add_pipe("sentencizer")
        # Make sure we have an NER pipe (named-entity) when model was blank
        if "ner" not in _NLP.pipe_names:
            try:
                _NLP.add_pipe("ner")
            except Exception:
                pass
    return _NLP


# ===============================================================
# CUAD Layer A — Clause headings (41 families + a few extras)
# ===============================================================
# CUAD 41 (grouped + practical extras):
CLAUSE_LABELS = [
    # Core CUAD families
    "CLAUSE_ASSIGNMENT",
    "CLAUSE_CHANGE_OF_CONTROL",
    "CLAUSE_CONFIDENTIALITY",
    "CLAUSE_DATA_PRIVACY",
    "CLAUSE_DATA_SECURITY",
    "CLAUSE_DISPUTE_RESOLUTION",
    "CLAUSE_EXPORT_CONTROL",
    "CLAUSE_EXCLUSIVITY",
    "CLAUSE_GOVERNING_LAW",
    "CLAUSE_AUDIT_RIGHTS",
    "CLAUSE_INDEMNIFICATION",
    "CLAUSE_LIMITATION_OF_LIABILITY",
    "CLAUSE_WARRANTIES",
    "CLAUSE_WARRANTY_DISCLAIMER",
    "CLAUSE_IP_OWNERSHIP",
    "CLAUSE_LICENSE_GRANT",
    "CLAUSE_LICENSE_RESTRICTIONS",
    "CLAUSE_OPEN_SOURCE",
    "CLAUSE_RESIDUALS",
    "CLAUSE_INSURANCE",
    "CLAUSE_FORCE_MAJEURE",
    "CLAUSE_NON_COMPETE",
    "CLAUSE_NON_SOLICIT",
    "CLAUSE_NO_HIRE_NO_POACH",
    "CLAUSE_PAYMENT_TERMS",
    "CLAUSE_PRICING_FEES",
    "CLAUSE_PRICE_RESTRICTIONS",
    "CLAUSE_TAXES",
    "CLAUSE_LATE_FEE",
    "CLAUSE_SLA_SERVICE_LEVELS",
    "CLAUSE_SUPPORT_RESPONSE",
    "CLAUSE_AVAILABILITY_UPTIME",
    "CLAUSE_SUBCONTRACTING",
    "CLAUSE_PUBLICITY",
    "CLAUSE_NOTICE",
    "CLAUSE_SEVERABILITY",
    "CLAUSE_ORDER_OF_PRECEDENCE",
    "CLAUSE_ENTIRE_AGREEMENT",
    "CLAUSE_AMENDMENT",
    "CLAUSE_WAIVER",
    "CLAUSE_COUNTERPARTS",
    "CLAUSE_TERMINATION",
    "CLAUSE_TERM_AND_RENEWAL",
    "CLAUSE_AUTO_RENEWAL",
    # Practical extras often seen in contracts
    "CLAUSE_DELIVERY_SHIPPING",
    "CLAUSE_ESCROW",
    "CLAUSE_MFN",  # Most Favored Nation
]

# Regex headings for each clause (case-insensitive). Add/extend as needed.
# Tips: Keep these headings conservative to avoid false positives; the block window below
# gives more content even when headings are short.
_HEADING_REGEX: List[Tuple[str, List[str]]] = [
    ("CLAUSE_ASSIGNMENT",
     [r"(?i)\bassignment\b", r"(?i)\bno\s+assignment\b"]),
    ("CLAUSE_CHANGE_OF_CONTROL",
     [r"(?i)\bchange\s+of\s+control\b"]),
    ("CLAUSE_CONFIDENTIALITY",
     [r"(?i)\bconfidential(?:ity| information)\b", r"(?i)\bnon[-\s]?disclosure\b"]),
    ("CLAUSE_DATA_PRIVACY",
     [r"(?i)\bdata\s+privacy\b", r"(?i)\bdata\s+protection\b", r"(?i)\bgdpr\b", r"(?i)\bhipaa\b"]),
    ("CLAUSE_DATA_SECURITY",
     [r"(?i)\bdata\s+security\b", r"(?i)\bsecurity\s+standards\b", r"(?i)\bsecurity\s+measures\b"]),
    ("CLAUSE_DISPUTE_RESOLUTION",
     [r"(?i)\bdispute\s+resolution\b", r"(?i)\barbitration\b", r"(?i)\bvenue\b", r"(?i)\bjurisdiction\b"]),
    ("CLAUSE_EXPORT_CONTROL",
     [r"(?i)\bexport\s+control\b", r"(?i)\btrade\s+compliance\b"]),
    ("CLAUSE_EXCLUSIVITY",
     [r"(?i)\bexclusiv(?:ity|e\s+dealing)\b"]),
    ("CLAUSE_GOVERNING_LAW",
     [r"(?i)\bgoverning\s+law\b", r"(?i)\bchoice\s+of\s+law\b"]),
    ("CLAUSE_AUDIT_RIGHTS",
     [r"(?i)\baudit\s+rights?\b", r"(?i)\brecords\s+and\s+audit\b"]),
    ("CLAUSE_INDEMNIFICATION",
     [r"(?i)\bindemnif(?:ication|y)\b", r"(?i)\bhold\s+harmless\b"]),
    ("CLAUSE_LIMITATION_OF_LIABILITY",
     [r"(?i)\blimitation\s+of\s+liability\b", r"(?i)\bliability\s+(?:cap|limit)\b"]),
    ("CLAUSE_WARRANTIES",
     [r"(?i)\bwarrant(?:y|ies)\b"]),
    ("CLAUSE_WARRANTY_DISCLAIMER",
     [r"(?i)\bdisclaimer\s+of\s+warrant(?:y|ies)\b"]),
    ("CLAUSE_IP_OWNERSHIP",
     [r"(?i)\bintellectual\s+property\b", r"(?i)\bip\s+ownership\b"]),
    ("CLAUSE_LICENSE_GRANT",
     [r"(?i)\blicen[cs]e\s+grant\b", r"(?i)\bgrant\s+of\s+licen[cs]e\b"]),
    ("CLAUSE_LICENSE_RESTRICTIONS",
     [r"(?i)\blicen[cs]e\s+restrictions?\b", r"(?i)\brestrictions?\s+on\s+use\b"]),
    ("CLAUSE_OPEN_SOURCE",
     [r"(?i)\bopen\s+source\b", r"(?i)\boss\b"]),
    ("CLAUSE_RESIDUALS",
     [r"(?i)\bresiduals?\b"]),
    ("CLAUSE_INSURANCE",
     [r"(?i)\binsurance\b", r"(?i)\binsurance\s+requirements\b"]),
    ("CLAUSE_FORCE_MAJEURE",
     [r"(?i)\bforce\s+majeure\b"]),
    ("CLAUSE_NON_COMPETE",
     [r"(?i)\bnon[-\s]?compete\b", r"(?i)\bno\s+competition\b"]),
    ("CLAUSE_NON_SOLICIT",
     [r"(?i)\bnon[-\s]?solicit(?:ation)?\b", r"(?i)\bno\s+solicitation\b"]),
    ("CLAUSE_NO_HIRE_NO_POACH",
     [r"(?i)\bno[-\s]?(?:hire|poach)\b"]),
    ("CLAUSE_PAYMENT_TERMS",
     [r"(?i)\bpayment\s+terms?\b", r"(?i)\bpayments?\b"]),
    ("CLAUSE_PRICING_FEES",
     [r"(?i)\bpricing\b", r"(?i)\bfees?\b", r"(?i)\bcharges?\b"]),
    ("CLAUSE_PRICE_RESTRICTIONS",
     [r"(?i)\bprice\s+restrictions?\b", r"(?i)\bmost\s+favou?red\s+customer\b"]),
    ("CLAUSE_TAXES",
     [r"(?i)\btaxes?\b", r"(?i)\bwithholding\s+tax\b"]),
    ("CLAUSE_LATE_FEE",
     [r"(?i)\blate\s+fee\b", r"(?i)\binsufficient\s+funds\s+fee\b", r"(?i)\blate\s+charge\b"]),
    ("CLAUSE_SLA_SERVICE_LEVELS",
     [r"(?i)\bservice\s+levels?\b", r"(?i)\bsla\b"]),
    ("CLAUSE_SUPPORT_RESPONSE",
     [r"(?i)\bsupport\b", r"(?i)\bresponse\s+times?\b"]),
    ("CLAUSE_AVAILABILITY_UPTIME",
     [r"(?i)\buptime\b", r"(?i)\bavailability\b"]),
    ("CLAUSE_SUBCONTRACTING",
     [r"(?i)\bsubcontract(?:ing|ors?)\b"]),
    ("CLAUSE_PUBLICITY",
     [r"(?i)\bpublicity\b", r"(?i)\bpress\s+release\b"]),
    ("CLAUSE_NOTICE",
     [r"(?i)\bnotices?\b", r"(?i)\bnotice\s+address\b"]),
    ("CLAUSE_SEVERABILITY",
     [r"(?i)\bseverab(?:le|ility)\b"]),
    ("CLAUSE_ORDER_OF_PRECEDENCE",
     [r"(?i)\border\s+of\s+precedence\b"]),
    ("CLAUSE_ENTIRE_AGREEMENT",
     [r"(?i)\bentire\s+agreement\b", r"(?i)\bintegration\b"]),
    ("CLAUSE_AMENDMENT",
     [r"(?i)\bamendments?\b", r"(?i)\bmodifications?\b"]),
    ("CLAUSE_WAIVER",
     [r"(?i)\bwaiver\b"]),
    ("CLAUSE_COUNTERPARTS",
     [r"(?i)\bcounterparts?\b"]),
    ("CLAUSE_TERMINATION",
     [r"(?i)\btermination\b", r"(?i)\btermination\s+for\s+cause\b", r"(?i)\btermination\s+for\s+convenience\b"]),
    ("CLAUSE_TERM_AND_RENEWAL",
     [r"(?i)\bterm\b", r"(?i)\brenewal\b"]),
    ("CLAUSE_AUTO_RENEWAL",
     [r"(?i)\bauto[-\s]?renew(?:al)?\b"]),
    # practical extras
    ("CLAUSE_DELIVERY_SHIPPING",
     [r"(?i)\bdelivery\b", r"(?i)\bshipping\b", r"(?i)\bshipment\b"]),
    ("CLAUSE_ESCROW",
     [r"(?i)\bescrow\b", r"(?i)\bsource\s+code\s+escrow\b"]),
    ("CLAUSE_MFN",
     [r"(?i)\bmost\s+favou?red\s+nation\b", r"(?i)\bmfn\b"]),
]

# ===============================================================
# Layer B — Clause-internal “facts” (reusable across clauses)
# ===============================================================
_CURRENCY = r"(?:USD|US\$|\$|INR|Rs\.?|EUR|€|GBP|£|CAD|AUD|SGD|JPY|CNY)"
_SCALE = r"(?:million|billion|thousand|crore|lakh|lakhs)"
RE_AMOUNT = re.compile(rf"{_CURRENCY}?\s?\d[\d,]*(?:\.\d+)?(?:\s?{_SCALE})?", re.I)
RE_PERCENT = re.compile(r"\b\d{1,3}(?:\.\d+)?\s?%\b")
RE_DATE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})\b",
    re.I,
)
RE_DAYS_WINDOW = re.compile(r"\b(\d{1,3})\s*(?:calendar|business)?\s*days?\b", re.I)
RE_NOTICE = re.compile(r"\b(?:notice\s*period|upon\s*notice|prior\s*notice)\b.*?\b(\d{1,3})\s*days?\b", re.I)
RE_GOV_LAW = re.compile(r"\bgoverned\s+by\s+the\s+laws?\s+of\s+([A-Za-z ,.&-]+)", re.I)
RE_VENUE = re.compile(r"\b(?:venue|jurisdiction)\s+(?:shall\s+be|is)\s+([A-Za-z ,.&-]+)", re.I)
RE_ARBITRATION = re.compile(r"\barbitration\b.*?\b(Rules?|AAA|JAMS|ICC)\b", re.I)
RE_EXCLUDED_DMG = re.compile(r"\b(consequential|incidental|special|punitive)\s+damages\b", re.I)
RE_CARVEOUTS = re.compile(r"\b(IP|confidentiality|gross\s+negligence|willful\s+misconduct|fraud)\b", re.I)
RE_LATE_TRIG = re.compile(r"\blate\s+fee\b.*?(?:due\s+date|payment|report|check)", re.I)

# PII regex (broad coverage; you can still swap in Presidio later)
PII_REGEX = {
    "EMAIL": re.compile(r"[\w\.-]+@[\w\.-]+\.\w+"),
    "PHONE": re.compile(r"(?:\+?\d{1,3}[-\s]?)?(?:\(?\d{2,4}\)?[-\s]?)?\d{3,4}[-\s]?\d{4}"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "GSTIN": re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]\d[Zz][A-Z0-9]\b"),
    "IFSC": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}

# ===============================================================
# Build components
# ===============================================================
def _build_ruler(nlp: Language) -> EntityRuler:
    """Create an EntityRuler with CUAD heading patterns (id = label)."""
    global _RULER
    if _RULER is not None:
        return _RULER
    ruler = nlp.add_pipe("entity_ruler", name="clause_ruler", config={"validate": True})
    patterns = []
    for label, regexes in _HEADING_REGEX:
        for rgx in regexes:
            patterns.append({"label": label, "pattern": rgx, "id": label, "regex": True})
    ruler.add_patterns(patterns)
    _RULER = ruler
    return ruler


def _build_matcher(nlp: Language) -> Matcher:
    """Role hints if base NER misses."""
    global _MATCHER
    if _MATCHER is not None:
        return _MATCHER
    matcher = Matcher(nlp.vocab)
    role_terms = [
        ("PARTY", ["party"]), ("AFFILIATE", ["affiliate"]), ("ASSIGNEE", ["assignee"]),
        ("LICENSOR", ["licensor"]), ("LICENSEE", ["licensee"]),
        ("SUPPLIER", ["supplier"]), ("CUSTOMER", ["customer", "client"]),
    ]
    for label, words in role_terms:
        for w in words:
            matcher.add(label, [[{"LOWER": w}]])
    _MATCHER = matcher
    return matcher


# ===============================================================
# Public — PII detection/redaction
# ===============================================================
def detect_pii_spacy(text: str) -> List[Dict[str, Any]]:
    """Return PII spans from regex + spaCy NER for PERSON (conservative)."""
    nlp = _ensure_nlp()
    doc = nlp(text)

    spans = []
    # regex pii
    for lbl, rx in PII_REGEX.items():
        for m in rx.finditer(text):
            spans.append({"label": lbl, "text": m.group(0), "start": m.start(), "end": m.end()})

    # names (PERSON) as likely PII (conservative)
    for ent in doc.ents:
        if ent.label_ in {"PERSON"}:
            spans.append({"label": ent.label_, "text": ent.text, "start": ent.start_char, "end": ent.end_char})

    # de-dup overlaps (prefer longer)
    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    dedup = []
    last_end = -1
    for s in spans:
        if s["start"] >= last_end:
            dedup.append(s)
            last_end = s["end"]
    return dedup


def redact_spacy(text: str) -> str:
    """Replace PII spans with [LABEL] tokens."""
    spans = detect_pii_spacy(text)
    if not spans:
        return text
    chars = list(text)
    for s in sorted(spans, key=lambda x: x["start"], reverse=True):
        chars[s["start"]:s["end"]] = f"[{s['label']}]"
    return "".join(chars)


# ===============================================================
# Layer A — find clause heading spans and blocks
# ===============================================================
def _line_index_for(pos: int, offsets: List[Tuple[int, int]]) -> int:
    lo, hi = 0, len(offsets) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s, e = offsets[mid]
        if s <= pos <= e:
            return mid
        if pos < s:
            hi = mid - 1
        else:
            lo = mid + 1
    return max(0, min(len(offsets) - 1, lo))


def _find_clause_blocks(doc: Doc, window_lines: int = 8) -> List[Dict[str, Any]]:
    """
    Return clause blocks:
      {label, heading_text, start_char, end_char, block_text}
    block_text = heading + up to `window_lines` lines after heading.
    """
    nlp = _ensure_nlp()
    _build_ruler(nlp)

    blocks = []
    text = doc.text
    lines = text.splitlines()
    # line offsets
    offsets = []
    pos = 0
    for ln in lines:
        offsets.append((pos, pos + len(ln)))
        pos += len(ln) + 1

    for ent in doc.ents:
        if ent.label_ in CLAUSE_LABELS:
            idx = _line_index_for(ent.start_char, offsets)
            end_idx = min(idx + window_lines, len(lines) - 1)
            block_start = offsets[idx][0]
            block_end = offsets[end_idx][1]
            blocks.append({
                "label": ent.label_,
                "heading_text": ent.text.strip(),
                "start_char": block_start,
                "end_char": block_end,
                "block_text": text[block_start:block_end].strip(),
            })

    # de-dup overlapping, prefer longer
    blocks.sort(key=lambda b: (b["start_char"], -(b["end_char"] - b["start_char"])))
    pruned = []
    last_e = -1
    for b in blocks:
        if b["start_char"] >= last_e:
            pruned.append(b)
            last_e = b["end_char"]
    return pruned


# ===============================================================
# Layer B — extract fact nuggets from a block
# ===============================================================
def _extract_facts_from_block(block_text: str) -> Dict[str, Any]:
    facts: Dict[str, Any] = {}

    # Monetary nuggets
    amts = [m.group(0) for m in RE_AMOUNT.finditer(block_text)]
    if amts:
        facts.setdefault("AMOUNT", []).extend(amts)
        lo = block_text.lower()
        if "late fee" in lo or "insufficient funds" in lo:
            facts["FEE_AMOUNT"] = list(set(amts))
        if "cap" in lo or "limitation of liability" in lo:
            facts["CAP_AMOUNT"] = list(set(amts))

    # Percents
    percs = [m.group(0) for m in RE_PERCENT.finditer(block_text)]
    if percs:
        facts.setdefault("PERCENT", []).extend(percs)
        lo = block_text.lower()
        if "uptime" in lo or "availability" in lo:
            facts["UPTIME_PERCENT"] = list(set(percs))
        if "interest" in lo or "late" in lo:
            facts["INTEREST_PERCENT"] = list(set(percs))

    # Dates / windows
    dates = [m.group(0) for m in RE_DATE.finditer(block_text)]
    if dates:
        facts.setdefault("DATE", []).extend(dates)
    days = [m.group(1) for m in RE_DAYS_WINDOW.finditer(block_text)]
    if days:
        facts["TERM_LENGTH_DAYS"] = facts.get("TERM_LENGTH_DAYS", []) + days

    # Governing law / venue / arbitration
    m = RE_GOV_LAW.search(block_text)
    if m:
        facts["GOVERNING_LAW"] = m.group(1).strip()
    m = RE_VENUE.search(block_text)
    if m:
        facts["DISPUTE_VENUE"] = m.group(1).strip()
    m = RE_ARBITRATION.search(block_text)
    if m:
        facts["ARBITRATION_RULES"] = m.group(1).strip()

    # Liability carveouts / excluded damages
    excl = [m.group(1) for m in RE_EXCLUDED_DMG.finditer(block_text)]
    if excl:
        facts["EXCLUDED_DAMAGES"] = sorted(set(excl))
    carv = [m.group(1) for m in RE_CARVEOUTS.finditer(block_text)]
    if carv:
        facts["CARVEOUTS"] = sorted(set(carv))

    # Late fee trigger
    if RE_LATE_TRIG.search(block_text):
        facts["FEE_TRIGGER"] = "Late payment/report"

    # Notice window
    n = RE_NOTICE.search(block_text)
    if n:
        facts["NOTICE_PERIOD_DAYS"] = n.group(1)

    return facts


# ===============================================================
# Public — structured extraction for a document
# ===============================================================
def extract_nuggets(text: str) -> Dict[str, Any]:
    """
    Returns:
      {
        "clauses": [
          {label, heading_text, start_char, end_char, block_text}, ...
        ],
        "facts": { label: [values...] }
      }
    """
    nlp = _ensure_nlp()
    _build_ruler(nlp)
    _build_matcher(nlp)

    doc = nlp(text)
    clauses = _find_clause_blocks(doc, window_lines=10)

    agg_facts: Dict[str, Any] = {}
    for blk in clauses:
        fx = _extract_facts_from_block(blk["block_text"])
        for k, v in fx.items():
            if isinstance(v, list):
                agg_facts.setdefault(k, []).extend(v)
            else:
                agg_facts.setdefault(k, [])
                if v not in agg_facts[k]:
                    agg_facts[k].append(v)

    # dedupe lists
    for k, v in list(agg_facts.items()):
        if isinstance(v, list):
            seen, out = set(), []
            for x in v:
                if x not in seen:
                    out.append(x); seen.add(x)
            agg_facts[k] = out

    return {"clauses": clauses, "facts": agg_facts}
