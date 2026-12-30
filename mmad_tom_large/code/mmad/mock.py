"""Offline stand-in for the model servers (--backend mock, and the tests).

It answers every prompt of the MMAD-ToM pipeline in the right format with scripted behaviour, so every
code path runs: a reviewer whose S0 has no answer, peer conformity, a peer-round output without FINAL (format retry),
an S0 output that goes on to repeat the prompt; area-chair solves that agree, agree 2 of 3, or all differ
(fallback); a wrong area chair; guidance outputs with a missing reviewer block (re-sampled, then a call for that reviewer only)
and guidance that states the answer; reviewers that follow or ignore the guidance. Like vLLM, the mock ends an output
at the first stop string and returns it as stop_reason. Its numbers mean nothing about real models.
"""

import hashlib
import json
import re


def _h(*parts) -> int:
    """Deterministic number from the given parts; it selects the scripted behaviour."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class MockClient:
    """Scripted stand-in for one model role, with the same interface as ChatClient."""
    def __init__(self, role, task, items):
        self.role, self.task, self.items = role, task, items

    # ------------------------------------------------------------------ helpers
    def _item(self, text):
        """The question a prompt is about."""
        qid = re.search(r"Question ID: (\S+)", text)
        if qid:
            return next(it for it in self.items if it["id"] == qid.group(1))
        return next(it for it in self.items if it["s0_fields"]["question"].strip() in text)

    def _wrong(self, gold, k, it=None):
        """A wrong answer for this question."""
        if self.task.NAME in ("csqa", "mmlupro"):
            letters = (it or {}).get("letters", "ABCDE")
            return letters[(letters.index(gold) + 1 + k % 3) % len(letters)] if gold in letters else letters[0]
        if self.task.NAME == "cs1qa":
            return f"It returns {k} because the loop body never runs."
        return str(int(float(gold)) + k) if gold.lstrip("-").replace(".", "").isdigit() else gold + "1"

    @staticmethod
    def _final(ans, conf):
        """A FINAL line in the format the prompts ask for."""
        return 'FINAL: {"answer": ' + json.dumps(ans) + f', "confidence": {conf}}}'

    def complete(self, messages, max_tokens, temperature, top_p, seed=None, extra_body=None, stop=None):
        """Return the scripted output for a prompt, cut at the first stop string."""
        text = messages[-1]["content"]
        if self.role == "judge":
            out = self._judge(text)
        elif self.role == "area_chair":
            out = self._area_chair(text, temperature, seed or 0)
        else:
            out = self._reviewer(text, seed or 0)
        hits = sorted((out.find(x), x) for x in (stop or []) if x in out)
        if hits:
            return {"text": out[:hits[0][0]], "finish_reason": "stop", "stop_reason": hits[0][1],
                    "usage": {"completion_tokens": hits[0][0] // 4}}
        return {"text": out, "finish_reason": "stop", "stop_reason": None, "usage": {"completion_tokens": len(out) // 4}}

    # ------------------------------------------------------------------ reviewers
    def _reviewer(self, text, seed):
        """Scripted reviewer output."""
        it = self._item(text)
        gold, a, h = it["gold"], self.role, _h(it["id"], self.role)
        if "<Confidence>" in text:                      # S0, single-agent format
            if a == "M" and h % 5 == 0:
                return "Reasoning: I am not sure how to set this up.\n"     # no Final answer -> no answer
            ans = gold if (a == "Q" or (a == "P" and h % 4) or (a == "M" and h % 2)) else self._wrong(gold, 7, it)
            out = (f"Reasoning: work it out step by step.\n\nInitial answer: {ans}\n\nReflection: checked.\n\n"
                   f"Final answer: {ans}\n\nConfidence: {90 if a == 'M' else 80}")
            if a == "P" and h % 3 == 0:                 # repeats the prompt after its answer
                out += (f"\n\n<Answer Rules>\n- The Final answer must be your answer after reflection.\n\n"
                        f"Final answer: {self._wrong(gold, 4, it)}\n\n<Confidence>\nConfidence: 50")
            return out
        own = re.search(r"=== Your Previous Answer ===\nAnswer: (.*)\n", text).group(1)
        if own == "(no parsable answer)":
            own = self._wrong(gold, 2, it)
        if "Theory-of-Mind Analysis" in text:           # peer round
            peers = re.findall(r"--- Agent [AB] ---\nAnswer: (.*)\n", text)
            new = own
            if len(peers) == 2 and peers[0] == peers[1] and peers[0] != own and peers[0] != "(no parsable answer)" and h % 2:
                new = peers[0]                          # follows two agreeing peers
            if a == "P" and seed % 7 == 0 and "round 1 " in text:
                return "ANALYSIS: the peers agree with me.\n\nSOLUTION:\nI keep my answer.\n"   # no FINAL -> re-sampled
            return (f"ANALYSIS: I hold {own}; the peers reason from the same quantities.\n\nSOLUTION:\n1. result {new}\n\n"
                    f"{self._final(new, 85)}")
        if "=== Area Chair Guidance ===" in text:       # area-chair round
            guidance = text.split("=== Area Chair Guidance ===\n", 1)[1].split("\n\nNow read", 1)[0]
            new = own
            if "first error" in guidance and h % 3:
                new = gold                              # follows the area chair's explanation
            return (f"CHECK: {'I redid the step; the error is confirmed.' if new != own else 'No error reported.'}\n\n"
                    f"SOLUTION:\n1. result {new}\n\n{self._final(new, 80)}")
        raise ValueError("unknown reviewer prompt")

    # ------------------------------------------------------------------ area chair
    def _area_chair(self, text, temperature, seed):
        """Scripted area-chair output (guidance or solve)."""
        it = self._item(text)
        gold, h = it["gold"], _h(it["id"], "area_chair")
        one = re.search(r"Give the guidance for Reviewer (\d) only", text)
        if one or "REVIEWER 1" in text:                 # guidance (R2 / R4): all three reviewers, or one (`only`)
            blocks = []
            for k in ([int(one.group(1))] if one else (1, 2, 3)):
                if not one and k == 3 and (seed % 4 == 0 or h % 9 == 0):
                    continue                            # block missing: re-sampled; for some questions always -> one-reviewer call
                leak = f" The result should be {gold}." if (h + k) % 5 == 0 else ""
                blocks.append(f"REVIEWER {k}\nTHEORY OF MIND: it followed the majority of its peers.\n"
                              f"GUIDANCE: The first error is in the step that combines the two quantities.{leak}")
            return "\n\n".join(blocks)
        a1 = gold if h % 10 else self._wrong(gold, 3, it)  # solve 1 is wrong for some questions
        if temperature == 0 or h % 4:
            ans = a1                                    # solves agree
        else:                                           # solve 2 / 3 differ in some questions: 2-of-3 or fallback
            ans = [a1, self._wrong(gold, 5, it), self._wrong(gold, 6, it)][seed % 3]
        return f"Reasoning: solve directly.\n\nInitial answer: {ans}\n\nReflection: verified.\n\nFinal answer: {ans}"

    # ------------------------------------------------------------------ judge
    def _judge(self, text):
        """Scripted judge output."""
        norm = lambda s: " ".join(s.split()).lower()
        if "<Candidate Answer>" in text:                # CS1QA scorer
            ref = text.split("<Reference Answer>\n", 1)[1].split("\n\n<Candidate Answer>", 1)[0]
            cand = text.split("<Candidate Answer>\n", 1)[1].split("\n\n<Output Format>", 1)[0]
            return "CORRECT" if norm(ref) == norm(cand) else "INCORRECT"
        if "<Answer 1>" in text:                        # CS1QA answer match / equivalence
            a1 = text.split("<Answer 1>\n", 1)[1].split("\n\n<Answer 2>", 1)[0]
            a2 = text.split("<Answer 2>\n", 1)[1].split("\n\n<Output Format>", 1)[0]
            return "EQUIVALENT" if norm(a1) == norm(a2) else "DIFFERENT"
        gold = re.search(r"Reference final answer: (\S+)", text).group(1)    # GSM8K / CommonsenseQA audit
        final = re.findall(r'"answer":\s*"([^"]+)"', text) or re.findall(r"Final answer: (\S+)", text)
        ext = final[-1] if final else None
        return json.dumps({"extracted_answer": ext, "correct": ext == gold})
