"""Answer extraction for GSM8K: exactly one number per answer slot.

The same extractor is used at every stage, at run time. Its result is stored in the state and is the only answer that
later prompts show and that scoring uses. Only answer slots that the model itself declared are read:
    S0    : the last "Final answer:" line (the single-agent output format).
    S1-S5 : the FINAL line (JSON or plain text); without a FINAL marker, a SOLUTION section that is a bare answer
            slot, or an explicit "the answer is X" sentence.
For S0, the final answer line may also be written as a tag or a heading ("<Final answer>", "### Final answer:").
An answer slot must contain exactly one standalone number after removing parenthetical remarks; a number attached to
letters ("6w", "22a") is an expression, not an answer.
The extractor never uses the gold answer, never solves the problem again and never guesses an answer from the
reasoning. If no slot holds a valid answer, extraction fails and the reason is recorded.
"""

import json
import re
from typing import Dict, List, Optional, Tuple

EXTRACTOR_VERSION = "gsm8k"

_NUM_TOKEN = re.compile(r"(?<![\w.])[-−]?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])[-−]?\$?\d+(?:\.\d+)?%?")


def _normalize(tok: str) -> Optional[str]:
    """A number token as a canonical string (1,200.0 -> 1200); None if it is not a number."""
    t = tok.replace("−", "-").replace("$", "").replace(",", "").rstrip("%")
    try:
        v = float(t)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else f"{v:.6g}"


_EQUATION = re.compile(r"^[\d\s.,+\-*/x\u00d7\u2212()$%]+=\s*(\$?[-\u2212]?\d[\d,]*(?:\.\d+)?%?)\s*$")


def single_number(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Exactly one standalone number in an answer slot -> (answer, None); else (None, reason).

    One structured exception: a pure arithmetic equation "a - b = c" declares its result c,
    which is read as written (the expression is never evaluated).
    """
    if text is None:
        return None, "empty_slot"
    t = re.sub(r"\([^)]*\)", " ", str(text))            # drop parenthetical remarks
    t = t.strip().strip("*").strip()
    if not t:
        return None, "empty_slot"
    eq = _EQUATION.match(t)
    if eq:
        return _normalize(eq.group(1)), None
    if re.search(r"\d[A-Za-z]", t):
        # a number glued to letters ("6w", "22a", "5km") is an expression, not a bare numeric answer
        return None, "number_attached_to_letters"
    toks = [m.group(0) for m in _NUM_TOKEN.finditer(t)]
    vals = [v for v in (_normalize(x) for x in toks) if v is not None]
    if not vals:
        return None, "no_number_in_slot"
    if len(set(vals)) > 1:
        return None, "multiple_numbers_in_slot"
    return vals[0], None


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


# --------------------------------------------------------------------------- S0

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
        return _s0_tagged(raw or "", conf, single_number) or _result(None, conf, "s0_final_answer_line", "no_final_answer_line")
    m = lines[-1]
    content = m.group(1).strip()
    if not content:  # value on the following line(s), up to the next label
        rest = raw[m.end():]
        nxt = _LABEL_LINE.search(rest)
        content = (rest[:nxt.start()] if nxt else rest).strip()
    ans, reason = single_number(content)
    flags = []
    if len({single_number(x.group(1))[0] for x in lines if x.group(1).strip()} - {None}) > 1:
        flags.append("multiple_final_answer_lines_disagree")
    return _result(ans, conf, "s0_final_answer_line", reason and f"final_answer_line_{reason}", flags)


# --------------------------------------------------------------------------- S1-S5

_FINAL_MARK = re.compile(r"FINAL\s*:\s*", re.I)
_SECTION = re.compile(r"(?m)^\s*\**\s*(ANALYSIS|CHECK|SOLUTION|FINAL)\s*\**\s*:")
# the number must come right after "answer is" (only "$" or ":" in between)
_EXPLICIT = re.compile(r"(?i)\banswer\s+is\s*:?\s*(\$?[-\u2212]?\d[\d,]*(?:\.\d+)?%?)(?![\w.]\d)")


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
    dec = json.JSONDecoder()
    m = marks[-1]
    tail = raw[m.end():].lstrip()
    try:
        obj, _ = dec.raw_decode(tail)
        if isinstance(obj, dict):  # only a JSON object counts as the JSON form of FINAL
            if "answer" in obj:
                ans, reason = single_number(str(obj.get("answer")))
                return _result(ans, _conf_value(obj.get("confidence")), "final_json", reason and f"final_json_{reason}")
            return _result(None, _conf_value(obj.get("confidence")), "final_json", "final_json_without_answer_field")
    except ValueError:
        pass
    line = tail.splitlines()[0] if tail else ""
    pair = re.fullmatch(r"\$?(-?[\d,]+(?:\.\d+)?)\s*,\s*(\d{1,3})\s*", line)
    if pair and int(pair.group(2)) <= 100:   # "FINAL: <answer>, <confidence>"
        ans, reason = single_number(pair.group(1))
        return _result(ans, int(pair.group(2)), "final_line_answer_confidence_pair", reason)
    mj = re.search(r'"?answer"?\s*[:=]\s*"?([^",}]*)', line)
    slot = mj.group(1) if mj else line
    ans, reason = single_number(slot)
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
                ans, reason = single_number(str(obj["answer"]))
                return _result(ans, _conf_value(obj.get("confidence")), "solution_slot_json", reason and f"solution_json_{reason}")
        except ValueError:
            return _result(None, conf, "solution_slot_json", "solution_json_invalid")
    pair = re.fullmatch(r"\$?(-?[\d,]+(?:\.\d+)?)\s*,\s*(\d{1,3})", body)
    if pair and int(pair.group(2)) <= 100:
        ans, reason = single_number(pair.group(1))
        return _result(ans, int(pair.group(2)), "solution_slot_answer_confidence_pair", reason)
    ans, reason = single_number(body)
    if ans is not None and len(body) <= 30 and "\n" not in body:
        return _result(ans, conf, "solution_slot_bare_number")
    return None  # SOLUTION is a worked solution, not an answer slot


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
            ans, reason = single_number(found[-1])
            return _result(ans, _confidence(raw), "explicit_answer_phrase", reason and f"explicit_phrase_{reason}")
    return None


def extract_round(raw: str, previous_answer: Optional[str] = None, decision: Optional[str] = None) -> Dict:
    """S1-S5 extraction. previous_answer/decision are used ONLY to set consistency flags."""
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
