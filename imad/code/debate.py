"""Step 4 of iMAD: the debate (paper, Appendix A.1). One language model plays Affirmative, Negative and Judge.

- All agents see the same transcript: the first reasoning, the self-critique and every message of the earlier rounds.
- The debaters write free text that ends with an ANSWER line; the Judge writes JSON.
- The Judge stops the debate with Preference = Yes; after 5 rounds without it, a final Judge call picks from the
  answers proposed in the debate.
- A reply without a readable answer is asked again with a new seed. If it still fails, its text stays in the transcript
  and its answer is recorded as None. It is never replaced by the other side's answer.
"""

import json
import re

from common import (ANSWER_FORMAT, MAX_ROUNDS, MODELS, TooLong, fill, is_correct, parse_answer, prompt_template, request_seed,
                    strip_marks)

DEBATER_ATTEMPTS = 5
JUDGE_ATTEMPTS = 10                        # paper: ask again until the JSON is valid; a limit avoids an endless loop
ANSWER_RE = re.compile(r"\banswer\b[ \t*_]*(?:is)?[ \t*_]*:[ \t*_]*", re.IGNORECASE)
FIRST_TURN = "This is the first round. Restate your initial answer and justify it with supporting reasons."
LATER_TURN = ("Latest message of the Negative debater (round {PREV}):\n{NEG_MSG}\n\n"
              "Agree with or refuse the Negative debater's answer. Either keep your current answer and rebut their argument, "
              "or switch to a different answer{FROM_OPTIONS}. Justify your choice briefly.")


def message_answer(item, text):
    """The answer stated last in a debate message; None if it has none."""
    m = list(ANSWER_RE.finditer(text))
    return parse_answer(item, text[m[-1].end():]) if m else None


def json_object(text):
    """The reply as one JSON object; keys in lower case without spaces or underscores. None when malformed
    (paper: text outside the JSON object is malformed; a surrounding ``` code fence is accepted)."""
    text = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    text = m.group(1) if m else text
    try:
        value = json.loads(text, strict=False)
    except ValueError:                                           # LaTeX such as \( or \sqrt inside a string: keep the backslash
        try:
            value = json.loads(re.sub(r'\\(\\|["/bfnrt]|u[0-9a-fA-F]{4})|\\', lambda e: e.group(0) if e.group(1) else "\\\\", text),
                               strict=False)
        except ValueError:
            return None
    return {re.sub(r"[\s_]", "", k).lower(): v for k, v in value.items()} if isinstance(value, dict) else None


def judge_undecided(text):
    """A well-formed "No" without a tentative answer: the debate goes on, and no answer is recorded for this round."""
    j = json_object(text)
    if j is None or str(j.get("preference", "")).strip().lower() != "no":
        return None
    return {"answer": None, "reason": strip_marks(str(j.get("reason") or "")), "preference": "No", "side": ""}


def judge_fields(item, text, allowed=None, final=False):
    """Read the JSON reply of the debate judge; None if it is incomplete or its answer is not allowed."""
    j = json_object(text)
    if j is None or "reason" not in j or "debateanswer" not in j:
        return None
    answer = parse_answer(item, j["debateanswer"] if isinstance(j["debateanswer"], (str, int, float)) else None)
    if answer is None or (allowed is not None and answer not in allowed):
        return None
    out = {"answer": answer, "reason": strip_marks(str(j["reason"] or ""))}
    if final:
        return out
    pref, side = str(j.get("preference", "")).strip().lower(), str(j.get("supportedside") or "").strip().lower()
    if pref not in ("yes", "no") or "supportedside" not in j or (pref == "yes" and side not in ("affirmative", "negative")):
        return None
    return {**out, "preference": pref.capitalize(), "side": side.capitalize()}


class Debate:
    """The structured debate on one question; one model plays all the roles."""
    def __init__(self, client, item, critique, run_seed):
        self.client, self.item, self.sc, self.run_seed = client, item, critique, run_seed
        self.agent = critique["agent"]
        self.calls, self.options2 = [], [critique["answer"]]
        self.from_options = " strictly from the options" if item.options else ""
        self.transcript = ["[Initial single-agent response: initial reasoning, self-critique and final answer]\n"
                           + critique["text"].strip()]

    def ask(self, role, rnd, prompt, attempts, read):
        """Ask until the reply can be read. Returns (text, result or None)."""
        text = ""
        for attempt in range(attempts):
            seed = request_seed(self.run_seed, self.item.qid, "debate", rnd, self.agent, role, attempt)
            try:
                reply = self.client.complete(MODELS[self.agent], prompt, seed)
            except TooLong as e:                                     # a new seed cannot help; recorded and reported
                self.calls.append({"round": rnd, "role": role, "attempt": attempt, "seed": seed, "ok": False, "text": "",
                                   "finish_reason": "prompt_too_long", "usage": {}, "error": str(e)})
                break
            result = None if reply["finish_reason"] == "length" else read(reply["text"])
            self.calls.append({"round": rnd, "role": role, "attempt": attempt, "seed": seed, "ok": result is not None, **reply})
            text = reply["text"].strip()
            if result is not None:
                break
        return text, result

    def propose(self, answer):
        """Remember an answer that was proposed in the debate."""
        if answer is not None and answer not in self.options2:
            self.options2.append(answer)

    def common(self):
        """The placeholder values shared by all debate prompts."""
        return {"QUESTION_BLOCK": self.item.block(), "TRANSCRIPT": "\n\n".join(self.transcript),
                "ANSWER_FORMAT": ANSWER_FORMAT[self.item.bench]}

    def run(self) -> dict:
        """Run the debate rounds until the judge decides, and return the record."""
        item, read = self.item, lambda t: message_answer(self.item, t)
        stance, neg_msg, rounds, answer, how = self.sc["answer"], None, [], None, None
        for r in range(1, MAX_ROUNDS + 1):
            c = self.common()                                        # the same transcript for all three agents
            turn = FIRST_TURN if r == 1 else fill(LATER_TURN, PREV=r - 1, NEG_MSG=neg_msg, FROM_OPTIONS=self.from_options)
            aff_msg, aff = self.ask("affirmative", r, fill(prompt_template("affirmative"), AFF_ANS=stance,
                                                           TURN_INSTRUCTION=turn, **c), DEBATER_ATTEMPTS, read)
            self.propose(aff)
            neg_msg, neg = self.ask("negative", r, fill(prompt_template("negative"), ROUND=r, AFF_MSG=aff_msg,
                                                        FROM_OPTIONS=self.from_options, **c), DEBATER_ATTEMPTS, read)
            self.propose(neg)
            jtext, j = self.ask("judge", r, fill(prompt_template("judge_round"), ROUND=r, AFF_MSG=aff_msg, NEG_MSG=neg_msg, **c),
                                JUDGE_ATTEMPTS, lambda t: judge_fields(item, t))
            if j is None and self.calls[-1]["finish_reason"] not in ("length", "prompt_too_long"):
                j = judge_undecided(jtext)
            self.propose(j and j["answer"])
            rounds.append({"round": r, "affirmative": aff, "negative": neg, "judge": j})
            verdict = (f"Preference: {j['preference']}. Supported Side: {j['side'] or 'none'}. Reason: {j['reason']} "
                       f"Debate Answer: {j['answer'] or 'none given'}") if j else "(no valid decision)"
            self.transcript += [f"[Round {r}, Affirmative]\n{aff_msg}", f"[Round {r}, Negative]\n{neg_msg}",
                                f"[Round {r}, Judge]\n{verdict}"]
            if j and j["preference"] == "Yes":
                answer, how = j["answer"], "judge_yes"
                break
        if how is None:
            names = [f"{o}. {item.options[o]}" for o in self.options2] if item.options else [f"- {o}" for o in self.options2]
            _, j = self.ask("judge_final", MAX_ROUNDS, fill(prompt_template("judge_final"), OPTIONS2="\n".join(names), **self.common()),
                            JUDGE_ATTEMPTS, lambda t: judge_fields(item, t, None if item.bench == "cs1qa" else self.options2, True))
            if j:
                answer, how = j["answer"], "final_judge"
            else:                                                    # reported in CHECK.md; the last judge answer, if any
                last = [x["judge"]["answer"] for x in rounds if x["judge"] and x["judge"]["answer"]]
                answer, how = (last[-1] if last else None), "final_judge_failed"
        # system answer after each round that took place; round 5 = the final decision when there was no Yes
        by_round = {str(x["round"]): (x["judge"]["answer"] if x["judge"] else None) for x in rounds}
        by_round[str(len(rounds))] = answer
        return {"index": item.index, "qid": item.qid, "agent": self.agent, "run_seed": self.run_seed, "rounds": rounds,
                "ended_by": how, "n_rounds": len(rounds), "options2": self.options2, "answer": answer, "answer_by_round": by_round,
                "correct_by_round": {k: is_correct(item, v) for k, v in by_round.items()}, "calls": self.calls}
