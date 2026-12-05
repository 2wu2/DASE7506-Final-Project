"""Validation-calibrated ORQA letter parser, before any official test run."""
import re
from .orqa import ROOT,dataset,conversation,summarize,parse_answer as strict_answer


def parse_answer(raw):
    strict=strict_answer(raw)
    if strict is not None:return strict
    # Explicit option label at the very start, e.g. 'B. Assignment problem'.
    # This does not search a rationale for letters or use target labels.
    match=re.fullmatch(r'\s*([ABCD])\.\s+(\S[\s\S]*)',raw,re.IGNORECASE)
    if match and not re.match(r'[ABCD]\.\s',match[2],re.IGNORECASE):return ord(match[1].upper())-ord('A')
    return None
