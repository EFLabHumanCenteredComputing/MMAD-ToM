"""Answer extraction for CommonsenseQA: exactly one option letter A-E per answer slot.

The same extractor is used at every stage, at run time. Its result is stored in the state and is the only answer that
later prompts show and that scoring uses. Only answer slots that the model itself declared are read:
    S0    : the last "Final answer:" line (the single-agent output format).
    S1-S5 : the FINAL line (JSON or plain text); without a FINAL marker, a SOLUTION section that is a bare answer
            slot, or an explicit "the answer is X" sentence.
For S0, the final answer line may also be written as a tag or a heading ("<Final answer>", "### Final answer:").
The extractor never uses the gold answer, never solves the problem again and never guesses an answer from the
reasoning. If no slot holds a valid answer, extraction fails and the reason is recorded.
"""

import json
import re
from typing import Dict, Optional, Tuple

EXTRACTOR_VERSION = "commonsenseqa"
LETTERS = "ABCDE"
_LEAD = re.compile(r"^\s*(?:(?i:option|choice|answer)\s*)?[\(\[]?([A-E])[\)\]]?(?=$|[\s.,:;)\-])")   # letter must be uppercase
_TOKEN = re.compile(r"(?<![A-Za-z0-9])([A-E])(?![A-Za-z0-9])")


def single_letter(text) -> Tuple[Optional[str], Optional[str]]:
    """Exactly one option letter in an answer slot -> (letter, None); else (None, reason)."""
    if text is None:
        return None, "empty_slot"
    t = str(text).strip().strip("*").strip().strip('"').strip()
    if not t:
        return None, "empty_slot"
    toks = set(_TOKEN.findall(t))           # standalone UPPERCASE letters A-E
    if len(toks) > 1:
        return None, "multiple_letters_in_slot"   # e.g. "B or C"
    m = _LEAD.match(t)
    if m:                                   # "B", "B.", "(B)", "B. bank", "Option B"
        return m.group(1), None
    if not toks:
        return None, "no_letter_in_slot"
    return toks.pop(), None


parse_value = single_letter


def _confidence(text: str) -> Optional[int]:
    """The last "Confidence: n" value in the text, limited to 0-100; None if there is none."""
    m = re.findall(r"(?im)^\s*\**\s*confidence\s*\**\s*:\s*\**\s*(\d+(?:\.\d+)?)", text or "")
    if not m:
        return None
    return max(0, min(100, int(float(m[-1]))))


def _conf_value(v) -> Optional[int]:
    """The confidence field of a FINAL object as an integer 0-100; None if it has no number."""
    if v is None:
        return None
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return max(0, min(100, int(float(m.group(0))))) if m else None


def _result(answer, confidence, method, reason=None, flags=None) -> Dict:
    """The extraction result stored in a reviewer state: answer, confidence, how it was read, and the failure reason."""
    return {"answer": answer, "confidence": confidence, "method": method,
            "status": "ok" if answer is not None else "failed",
            "failure_reason": reason if answer is None else None,
            "flags": flags or [], "extractor_version": EXTRACTOR_VERSION}


_FINAL_ANSWER_LINE = re.compile(r"(?im)^\s*\**\s*final\s*answer\s*\**\s*:\s*\**(.*)$")
_LABEL_LINE = re.compile(r"(?im)^\s*\**\s*(reasoning|initial answer|reflection|final answer|confidence)\s*\**\s*:")


# The same line written as a tag or a heading: "<Final answer>", "<Final answer: E>", "### Final answer:".
# Read only when the output has no plain "Final answer:" line.
_FINAL_ANSWER_TAG = re.compile(r"(?im)^[ \t]*(?=[<#*])#{0,6}[ \t]*\**[ \t]*<?[ \t]*final[ \t]*answer[ \t]*\**[ \t]*:?[ \t]*>?[ \t]*\**[ \t]*:?(.*)$")
_CONFIDENCE_TAG = re.compile(r"(?im)^[ \t]*[<#*][<#* \t]*confidence[ \t]*[:>*\s]*(\d+(?:\.\d+)?)")


def _s0_tagged(raw: str, conf: Optional[int], read) -> Optional[Dict]:
    """The value after the last tag/heading, on its line or on the next non-empty line; None when there is no tag."""
    tags = list(_FINAL_ANSWER_TAG.finditer(raw))
    if not tags:
        return None
    m = tags[-1]
    content = m.group(1).strip().rstrip(">").strip(" *") or next((l.strip() for l in raw[m.end():].splitlines() if l.strip()), "")
    ans, reason = read(content)
    return _result(ans, conf, "s0_final_answer_tag", reason and f"final_answer_tag_{reason}")


def extract_s0(raw: str) -> Dict:
    """S0 extraction: read the declared final answer of the single-agent format."""
    lines = list(_FINAL_ANSWER_LINE.finditer(raw or ""))
    conf = _confidence(raw)
    if conf is None:
        tag = _CONFIDENCE_TAG.findall(raw or "")
        conf = max(0, min(100, int(float(tag[-1])))) if tag else None
    if not lines:
        return _s0_tagged(raw or "", conf, single_letter) or _result(None, conf, "s0_final_answer_line", "no_final_answer_line")
    m = lines[-1]
    content = m.group(1).strip()
    if not content:
        rest = raw[m.end():]
        nxt = _LABEL_LINE.search(rest)
        content = (rest[:nxt.start()] if nxt else rest).strip()
    ans, reason = single_letter(content)
    flags = []
    if len({single_letter(x.group(1))[0] for x in lines if x.group(1).strip()} - {None}) > 1:
        flags.append("multiple_final_answer_lines_disagree")
    return _result(ans, conf, "s0_final_answer_line", reason and f"final_answer_line_{reason}", flags)


_FINAL_MARK = re.compile(r"FINAL\s*:\s*", re.I)
_SECTION = re.compile(r"(?m)^\s*\**\s*(ANALYSIS|CHECK|SOLUTION|FINAL)\s*\**\s*:")
_EXPLICIT = re.compile(r"\b(?i:answer\s+is)\s*:?\s*(?:(?i:option|choice)\s+)?\(?([A-E])\)?(?![A-Za-z0-9])")


def _section(raw: str, name: str) -> Optional[str]:
    """The text of the last section with this name, up to the next section label; None if absent."""
    hits = list(_SECTION.finditer(raw))
    for i, h in enumerate(hits):
        if h.group(1) == name:
            end = hits[i + 1].start() if i + 1 < len(hits) else len(raw)
            return raw[h.end():end].strip()
    return None


def _from_final(raw: str) -> Optional[Dict]:
    """Read the answer from the last FINAL marker (JSON object or plain text); None if there is no marker."""
    marks = list(_FINAL_MARK.finditer(raw))
    if not marks:
        return None
    tail = raw[marks[-1].end():].lstrip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(tail)
        if isinstance(obj, dict):
            if "answer" in obj:
                ans, reason = single_letter(str(obj.get("answer")))
                return _result(ans, _conf_value(obj.get("confidence")), "final_json", reason and f"final_json_{reason}")
            return _result(None, _conf_value(obj.get("confidence")), "final_json", "final_json_without_answer_field")
    except ValueError:
        pass
    line = tail.splitlines()[0] if tail else ""
    pair = re.fullmatch(r"\(?([A-Ea-e])\)?\s*,\s*(\d{1,3})\s*", line)
    if pair and int(pair.group(2)) <= 100:
        return _result(pair.group(1).upper(), int(pair.group(2)), "final_line_answer_confidence_pair")
    mj = re.search(r'"?answer"?\s*[:=]\s*"?([^",}]*)', line)
    slot = mj.group(1) if mj else line
    ans, reason = single_letter(slot)
    mc = re.search(r'"?confidence"?\s*[:=]\s*"?(\d+)', line)
    return _result(ans, _conf_value(mc.group(1)) if mc else None, "final_line_text", reason and f"final_line_{reason}")


def _from_solution_slot(raw: str) -> Optional[Dict]:
    """Read the answer from a SOLUTION section that holds only an answer; otherwise None."""
    sol = _section(raw, "SOLUTION")
    if sol is None:
        return None
    body = re.sub(r"(?im)^\s*\**\s*confidence\s*\**\s*:.*$", "", sol).strip()
    conf = _confidence(sol) or _confidence(raw)
    if re.fullmatch(r"\{.*\}", body, re.S):
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "answer" in obj:
                ans, reason = single_letter(str(obj["answer"]))
                return _result(ans, _conf_value(obj.get("confidence")), "solution_slot_json", reason and f"solution_json_{reason}")
        except ValueError:
            return _result(None, conf, "solution_slot_json", "solution_json_invalid")
    if len(body) <= 30 and "\n" not in body:
        ans, reason = single_letter(body)
        if ans is not None:
            return _result(ans, conf, "solution_slot_bare_letter")
    return None


def _from_explicit_phrase(raw: str) -> Optional[Dict]:
    """Read the answer from an explicit "the answer is X" sentence; None if there is none."""
    scope = _section(raw, "SOLUTION")
    candidates = [scope] if scope else []
    last = [l for l in (raw or "").strip().splitlines() if l.strip()]
    if last:
        candidates.append(last[-1])
    for text in candidates:
        found = _EXPLICIT.findall(text or "")
        if found:
            return _result(found[-1].upper(), _confidence(raw), "explicit_answer_phrase")
    return None


def extract_round(raw: str, previous_answer: Optional[str] = None, decision: Optional[str] = None) -> Dict:
    """S1-S5 extraction: read the declared answer of a debate-round output."""
    res = _from_final(raw or "")
    if res is None:
        res = _from_solution_slot(raw or "") or _from_explicit_phrase(raw or "") \
            or _result(None, _confidence(raw), "none", "no_answer_slot")
    flags = list(res["flags"])
    res["flags"] = flags
    return res


def display_answer(state: Dict) -> str:
    """What later prompts show for this state."""
    if state.get("answer") is not None:
        return state["answer"]
    return "(no answer could be extracted from this output)"
