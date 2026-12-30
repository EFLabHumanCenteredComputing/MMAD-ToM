"""Parsing of model outputs. The answer itself always comes from the benchmark's extractor
(code/<benchmark>/answer_extraction.py), which reads only the answer slot the model declared."""

import json
import re
from typing import Dict, List, Optional

ROUND_SECTIONS = ["ANALYSIS", "CHECK", "SOLUTION"]
_NUM = r"(?<![A-Za-z_\d])-?\d[\d,]*(?:\.\d+)?"
_S0_FIELDS = re.compile(r"^\s*\**(Reasoning|Initial answer|Reflection|Final answer|Confidence)\**\s*:",
                        re.IGNORECASE | re.MULTILINE)


def normalize_number(s) -> Optional[str]:
    """Last number in s, without $ and commas, as a canonical string (18.0 -> 18)."""
    if s is None:
        return None
    m = re.findall(_NUM, str(s).replace("$", ""))
    if not m:
        return None
    try:
        v = float(m[-1].replace(",", ""))
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else f"{v:.6g}"


def parse_sections(text: str, labels: List[str]) -> Dict[str, str]:
    """Split `LABEL: ...` blocks; content runs until the next known label or FINAL."""
    alts = "|".join(map(re.escape, labels + ["FINAL"]))
    hits = list(re.finditer(rf"^\s*\**({alts})\**\s*:", text or "", re.MULTILINE))
    out = {}
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        if m.group(1) != "FINAL":
            out[m.group(1)] = text[m.end():end].strip()
    return out


def _finish(X, ext: Dict, finish_reason: Optional[str]) -> Dict:
    """Apply the truncation rule of the benchmark to an extraction result, if it has one."""
    # CS1QA only: an output cut off at max_tokens has no answer (as in the single-agent baseline)
    return X.apply_truncation(ext, finish_reason) if hasattr(X, "apply_truncation") else ext


def parse_single_agent(X, raw: str, finish_reason: Optional[str] = None) -> Dict:
    """single-agent output (Reasoning / Initial answer / Reflection / Final answer [/ Confidence]): the reviewers'
    S0 (Phase 0). "reasoning" (Reasoning + Reflection) is what later prompts show."""
    hits = list(_S0_FIELDS.finditer(raw or ""))
    fields = {}
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(raw)
        fields[m.group(1).lower()] = raw[m.end():end].strip()
    ext = _finish(X, X.extract_s0(raw or ""), finish_reason)
    reasoning = fields.get("reasoning", "")
    if fields.get("reflection"):
        reasoning = (reasoning + "\nReflection: " + fields["reflection"]).strip()
    return {"answer": ext["answer"], "confidence": ext["confidence"], "reasoning": reasoning or (raw or "").strip(),
            "sections": {k.upper().replace(" ", "_"): v for k, v in fields.items()},
            "parse_status": ext["status"], "extraction": ext, "raw": raw}


def parse_round(X, raw: str, finish_reason: Optional[str] = None) -> Dict:
    """R1-R5 output (ANALYSIS or CHECK, SOLUTION, FINAL). "reasoning" is the SOLUTION section."""
    sections = parse_sections(raw or "", ROUND_SECTIONS)
    ext = _finish(X, X.extract_round(raw or ""), finish_reason)
    return {"answer": ext["answer"], "confidence": ext["confidence"],
            "reasoning": sections.get("SOLUTION", (raw or "").strip()), "sections": sections,
            "parse_status": ext["status"], "extraction": ext, "raw": raw}


def parse_judge_audit(raw: str, letter: bool) -> Dict:
    """GSM8K / CommonsenseQA audit judge (JSON with extracted_answer and correct)."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        obj = {}
    ea = obj.get("extracted_answer")
    if ea is not None:
        if letter:
            found = re.findall(r"\b([A-J])\b", str(ea))
            ea = found[0] if len(found) == 1 else None
        else:
            ea = normalize_number(ea)
    return {"extracted_answer": ea, "correct": obj.get("correct") if isinstance(obj.get("correct"), bool) else None}


def parse_verdict(raw: str, finish_reason: Optional[str] = None) -> Optional[bool]:
    """CS1QA judge: INCORRECT is checked first ("CORRECT" is a substring of it); None = no label or truncated."""
    if finish_reason == "length":
        return None
    t = (raw or "").strip()
    if re.search(r"\bINCORRECT\b", t, re.I):
        return False
    if re.search(r"\bCORRECT\b", t, re.I):
        return True
    return None


def parse_equivalence(raw: str, finish_reason: Optional[str] = None) -> Optional[bool]:
    """EQUIVALENT -> True, DIFFERENT -> False (checked first), otherwise None."""
    if finish_reason == "length":
        return None
    t = (raw or "").strip()
    if re.search(r"\bDIFFERENT\b", t, re.I):
        return False
    if re.search(r"\bEQUIVALENT\b", t, re.I):
        return True
    return None


_REVIEWER_HEAD = re.compile(r"^\s*[#*]*\s*REVIEWER\s+([123])\b[^\n]*$", re.IGNORECASE | re.MULTILINE)
_TOM = re.compile(r"^\s*\**\s*THEORY\s+OF\s+MIND\s*\**\s*:", re.IGNORECASE | re.MULTILINE)
_GUIDANCE = re.compile(r"^\s*\**\s*GUIDANCE\s*\**\s*:", re.IGNORECASE | re.MULTILINE)


def parse_guidance(raw: str, finish_reason: Optional[str] = None) -> Dict[str, Dict[str, Optional[str]]]:
    """Area-chair guidance output: blocks "REVIEWER k" (k = 1-3), each with THEORY OF MIND: and GUIDANCE:.
    Returns {"1": {"tom": ..., "guidance": ...}, ...} for the blocks found; a block without a non-empty GUIDANCE has
    guidance None. In an output cut off at max_tokens, the last block is incomplete, so its guidance is None."""
    text = raw or ""
    heads = list(_REVIEWER_HEAD.finditer(text))
    out = {}
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        block = text[m.end():end]
        g, t = _GUIDANCE.search(block), _TOM.search(block)
        tom = block[t.end():g.start() if g and g.start() > t.end() else len(block)].strip() if t else None
        guidance = block[g.end():].strip() if g else None
        if finish_reason == "length" and i == len(heads) - 1:
            guidance = None
        if m.group(1) not in out:          # a repeated block is ignored: the first one counts
            out[m.group(1)] = {"tom": tom or None, "guidance": guidance or None}
    return out
