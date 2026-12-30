"""Step 1 of iMAD: one structured self-critique reply per question (paper, Appendix A.1).

The reply is plain text with fixed headings. A reply that cannot be read (missing part, cut off) is asked again with a
new seed, at most ATTEMPTS times. If every attempt fails, the parts that could be read are kept; nothing is invented.
"""

import re

from common import (ANSWER_FORMAT, MODELS, REASONING_HINT, TASK, fill, is_correct, parse_answer, prompt_template,
                    request_seed, strip_marks)

ATTEMPTS = 5
HEADINGS = ["INITIAL REASONING", "INITIAL ANSWER", "INITIAL CONFIDENCE", "COUNTER REASONING", "ALTERNATIVE ANSWER",
            "ALTERNATIVE CONFIDENCE", "FINAL REFLECTION", "FINAL ANSWER", "FINAL CONFIDENCE"]


def render(item) -> str:
    """The self-critique prompt of one question."""
    return fill(prompt_template("self_critique"), TASK=TASK[item.bench], QUESTION_BLOCK=item.block(),
                REASONING_HINT=REASONING_HINT.get(item.bench, ""), ANSWER_FORMAT=ANSWER_FORMAT[item.bench])


def confidence(text):
    """0.85, .85, 85%, 8.5/10 -> a number in [0, 1]; anything else -> None."""
    m = re.search(r"(\d*\.?\d+)\s*(%|/\s*100?\b)?", text or "")
    if not m:
        return None
    v, unit = float(m.group(1)), (m.group(2) or "").replace(" ", "")
    v = v / 100 if unit in ("%", "/100") else v / 10 if unit == "/10" else v
    if 10 < v <= 100 and not unit:
        v /= 100
    return v if 0.0 <= v <= 1.0 else None


def sections(text: str) -> dict:
    """Split the reply at the headings (markdown marks and numbering in front of a heading are allowed)."""
    found, pos = [], 0
    for h in HEADINGS:
        m = re.compile(r"^[ \t#>*_\-\d.)]*" + h.replace(" ", r"[ \t]+") + r"[ \t*_]*:[ \t*_]*", re.I | re.M).search(text, pos)
        if m:
            found.append((h, m.start(), m.end()))
            pos = m.end()
    out = {}
    for k, (h, _s, e) in enumerate(found):
        end = found[k + 1][1] if k + 1 < len(found) else len(text)
        out[h] = text[e:end].strip()
    return out


def parse(item, reply) -> dict:
    """Read the sections of a self-critique reply."""
    s = sections(reply["text"])
    p = {"initial_reasoning": s.get("INITIAL REASONING") or None, "counter_reasoning": s.get("COUNTER REASONING") or None,
         "final_reflection": s.get("FINAL REFLECTION") or None,
         "initial_answer": parse_answer(item, s.get("INITIAL ANSWER")),
         "alternative_answer": strip_marks(s.get("ALTERNATIVE ANSWER", "")) or None,      # may be any text
         "final_answer": parse_answer(item, s.get("FINAL ANSWER")),
         "initial_confidence": confidence(s.get("INITIAL CONFIDENCE")),
         "alternative_confidence": confidence(s.get("ALTERNATIVE CONFIDENCE")),
         "final_confidence": confidence(s.get("FINAL CONFIDENCE"))}
    need = ["initial_reasoning", "counter_reasoning", "final_answer", "initial_confidence", "alternative_confidence",
            "final_confidence"]
    p["missing"] = [k for k in need if p[k] is None] + (["cut_off"] if reply["finish_reason"] == "length" else [])
    return p


def run(client, item, agent, run_seed) -> dict:
    """Self-critique of one question; an incomplete reply is re-sampled, and the most complete one is kept."""
    prompt = render(item)
    tries, best = [], None
    for attempt in range(ATTEMPTS):
        seed = request_seed(run_seed, item.qid, "selfcritique", 0, agent, attempt)
        reply = client.complete(MODELS[agent], prompt, seed)
        p = parse(item, reply)
        tries.append({"seed": seed, "missing": p["missing"], **reply})
        if best is None or score(p) > score(best[0]):
            best = (p, reply, attempt)
        if not p["missing"]:
            break
    p, reply, attempt = best
    return {"index": item.index, "qid": item.qid, "agent": agent, "run_seed": run_seed, "gold": item.gold,
            "format_ok": not p["missing"], "used_attempt": attempt, "parsed": p, "text": reply["text"],
            "answer": p["final_answer"], "correct": is_correct(item, p["final_answer"]), "attempts": tries}


def score(p):
    """Prefer a reply with a final answer, then the one with the fewest missing parts."""
    return (p["final_answer"] is not None, -len(p["missing"]))
