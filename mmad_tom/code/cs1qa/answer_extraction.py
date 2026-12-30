"""Answer extraction for CS1QA: free-text answers.
Only answer slots that the model itself declared are read. The extracted text is what later prompts show and what the
judge scores.
    S0    : the last "Final answer" section (the text on that line and the following lines, up to the next label such
            as "Confidence:").
    S1-S5 : the FINAL line: JSON {"answer": "...", "confidence": n}; if the JSON is malformed, the "answer" string is
            recovered with a field pattern; otherwise the text after "FINAL:" on that line.
The reasoning text is never used instead: without a declared answer, extraction fails and the answer is scored
incorrect. An output cut off at max_tokens also has no answer (apply_truncation).
"""

import json
import re
from typing import Dict, Optional, Tuple

EXTRACTOR_VERSION = "cs1qa"
MAX_ANSWER_CHARS = 2000


def free_text(text) -> Tuple[Optional[str], Optional[str]]:
    """Clean a free-text answer slot -> (text, None), or (None, reason) when the slot is empty."""
    if text is None:
        return None, "empty_slot"
    t = str(text).strip()
    t = re.sub(r"^\*+|\*+$", "", t).strip()            # markdown bold around the slot
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    t = re.sub(r"\s+", " ", t).strip()                # one line: whitespace collapsed
    # only an empty slot or the unfilled placeholder counts as "no answer": "None", "null" or "N/A"
    # are possible answers about code and go to the judge
    if not t or t.lower().strip("<>") in ("concise and self-contained answer", "concise and self-contained answer after reflection",
                                          "concise, self-contained answer", "your concise, self-contained answer"):
        return None, "empty_slot"
    return t[:MAX_ANSWER_CHARS], None


parse_value = free_text


def _confidence(text: str) -> Optional[int]:
    """The last "Confidence: n" value in the text, limited to 0-100; None if there is none."""
    m = re.findall(r"(?im)^\s*[#*\s]*confidence\s*\**\s*:\s*\**\s*(\d+(?:\.\d+)?)", text or "")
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


# the marker must start a line; the section ends at the next label
# also accepts the prompt's own heading style "<Final Answer>"
_FINAL_ANSWER_LINE = re.compile(r"(?im)^\s*#{0,6}\s*\**\s*<?\s*final\s*answer\s*>?\s*\**\s*:?\s*\**(.*)$")
_LABEL_LINE = re.compile(r"(?im)^\s*#{0,6}\s*\**\s*<?\s*(reasoning|initial answer|reflection|final answer|confidence)\s*>?\s*\**\s*:?\s*$|"
                         r"^\s*#{0,6}\s*\**\s*<?\s*(reasoning|initial answer|reflection|final answer|confidence)\s*>?\s*\**\s*:")


def extract_s0(raw: str) -> Dict:
    """S0 extraction: read the declared final answer of the single-agent format."""
    raw = raw or ""
    lines = list(_FINAL_ANSWER_LINE.finditer(raw))
    conf = _confidence(raw)
    if not lines:
        return _result(None, conf, "s0_final_answer_section", "no_final_answer_section")
    m = lines[-1]
    rest = raw[m.end():]
    nxt = _LABEL_LINE.search(rest)
    content = (m.group(1) + "\n" + (rest[:nxt.start()] if nxt else rest)).strip()
    ans, reason = free_text(content)
    return _result(ans, conf, "s0_final_answer_section", reason and f"final_answer_{reason}")


_FINAL_MARK = re.compile(r"(?m)^\s*\**\s*FINAL\s*\**\s*:\s*")
_ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)
_ANSWER_FIELD_LOOSE = re.compile(r'"answer"\s*:\s*"(.*?)"\s*,\s*"confidence"', re.S)


def _from_final(raw: str) -> Optional[Dict]:
    """Read the answer from the last FINAL marker (JSON object or plain text); None if there is no marker."""
    marks = list(_FINAL_MARK.finditer(raw))
    if not marks:
        return None
    tail = raw[marks[-1].end():].strip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(tail)
        if isinstance(obj, dict):
            if "answer" in obj:
                ans, reason = free_text(obj.get("answer"))
                return _result(ans, _conf_value(obj.get("confidence")), "final_json", reason and f"final_json_{reason}")
            return _result(None, _conf_value(obj.get("confidence")), "final_json", "final_json_without_answer_field")
    except ValueError:
        pass
    mc = re.search(r'"?confidence"?\s*[:=]\s*"?(\d+)', tail)
    conf = _conf_value(mc.group(1)) if mc else None
    m = _ANSWER_FIELD_LOOSE.search(tail) or _ANSWER_FIELD.search(tail)   # loose first: tolerates unescaped quotes
    if m:                                  # malformed JSON: recover the answer string
        txt = m.group(1).replace('\\"', '"').replace("\\n", " ")
        ans, reason = free_text(txt)
        return _result(ans, conf, "final_json_field_regex", reason and f"final_field_{reason}")
    line = tail.splitlines()[0] if tail else ""
    ans, reason = free_text(re.sub(r",?\s*\"?confidence\"?\s*[:=].*$", "", line, flags=re.I))
    return _result(ans, conf, "final_line_text", reason and f"final_line_{reason}")


def extract_round(raw: str, previous_answer: Optional[str] = None, decision: Optional[str] = None) -> Dict:
    """S1-S5 extraction: read the declared answer of a debate-round output."""
    res = _from_final(raw or "") or _result(None, _confidence(raw), "none", "no_answer_slot")
    flags = list(res["flags"])
    res["flags"] = flags
    return res


def apply_truncation(res: Dict, finish_reason: Optional[str]) -> Dict:
    """An output cut off at max_tokens has no answer (scored incorrect), even if
    an answer slot appeared before the cut. The text that would have been read is kept for audit."""
    if finish_reason == "length":
        res = dict(res, truncated_answer=res.get("answer"), answer=None, status="failed",
                   failure_reason="truncated_at_max_tokens", flags=list(res.get("flags", [])) + ["truncated_at_max_tokens"])
    return res


def display_answer(state: Dict) -> str:
    """What later prompts show for this state."""
    if state.get("answer") is not None:
        return state["answer"]
    return "(no answer could be extracted from this output)"
