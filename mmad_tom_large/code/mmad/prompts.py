"""MMAD-ToM with larger models: prompt files (prompts/) and the builders that fill them.

Every prompt text lives in a file; this module only fills placeholders. Shared templates (prompts/shared/*.txt)
use {name} placeholders filled with str.format; the task files (prompts/<task>/*.txt: single-agent, answer-match
and CS1QA judge prompts) use {{name}} placeholders filled by plain replacement.
Each builder returns (system, user); an empty system means one user message (to_messages).
"""

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
MAX_REASONING_CHARS = 2400
PEER_LABELS = ["A", "B"]
REVIEWER_LABELS = ["1", "2", "3"]          # how the area chair addresses the reviewers (one seeded order per question)
STATUS_FILES = {"agreed_2of2": "area_chair_status_agreed_2of2", "agreed_2of3": "area_chair_status_agreed_2of3",
                "fallback": "area_chair_status_fallback"}
# Mistral-7B-v0.3 has no system role: the system text is placed before the user text in one user message.
# The reviewers (Mistral-Small-24B-Instruct-2501, phi-4, Qwen2.5-32B) and area chair (Llama-3.3-70B) all have a system role, so
NO_SYSTEM_ROLE = {"mistralai/Mistral-7B-Instruct-v0.3"}

PeerView = List[Tuple[str, str, Dict]]     # [(label, reviewer key, that reviewer's previous state)]
# Section headers of a single-agent prompt that are not stop strings: they name parts of the answer itself, and a model
# may use them as headings in its answer.
ANSWER_PART_TAGS = ("<Reasoning>", "<Self-Reflection>")


def clip(text: Optional[str], n: int = MAX_REASONING_CHARS) -> str:
    """Shorten a long text to n characters and mark the cut."""
    text = (text or "").strip()
    return text if len(text) <= n else text[: n - 15].rstrip() + " ...[truncated]"


def fill(template: str, mapping: Dict[str, Optional[str]]) -> str:
    """{{name}} placeholders of the task files, replaced one after another."""
    for k, v in mapping.items():
        template = template.replace("{{" + k + "}}", v if v is not None else "")
    return template


def section_stops(template: str) -> List[str]:
    """Stop strings of a single-agent call: generation ends when the model starts a new line with one of the prompt's
    own section headers (e.g. "<Answer Rules>"), i.e. when it begins to repeat the prompt after its answer."""
    tags = [line.strip() for line in template.splitlines() if re.fullmatch(r"<[^<>]+>", line.strip())]
    return ["\n" + t for t in dict.fromkeys(tags) if t not in ANSWER_PART_TAGS]


def to_messages(model_id: str, system: str, user: str) -> List[Dict]:
    """Chat messages for a model; without a system role, the system text goes into the user message."""
    if not system:
        return [{"role": "user", "content": user}]
    if model_id in NO_SYSTEM_ROLE:
        return [{"role": "user", "content": f"{system}\n\n{user}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class Prompts:
    """All prompts of one benchmark. `task` is the benchmark module (code/<benchmark>/task.py).
    Reviewers: the Phase 0 prompt (R0), the ToM peer-round prompt (R1, R3, R5) and the area-chair-round prompt (R2, R4),
    with the reviewer system prompt. Area chair: the solve prompt and the guidance prompt
    (R2, R4). Judge (CS1QA only): answer match (area-chair solves) and scoring. prompts/README.md describes every prompt file."""

    def __init__(self, task):
        self.task = task
        self.fields = json.loads((PROMPTS_DIR / "tasks.json").read_text(encoding="utf-8"))[task.NAME]
        self.shared = {p.stem: p.read_text(encoding="utf-8") for p in (PROMPTS_DIR / "shared").glob("*.txt")}
        self.own = {p.stem: p.read_text(encoding="utf-8")
                    for p in (PROMPTS_DIR / self.fields["prompt_dir"]).glob("*.txt")}
        noun = self.fields["task_noun"]
        self.reviewer_system = self.shared["reviewer_system"].format(task_noun=noun)
        self.area_chair_system = self.shared["area_chair_system"].format(task_noun=noun)
        self.s0_stop = section_stops(self.own["s0_reviewer_user"])
        self.solve_stop = section_stops(self.own["area_chair_solve_user"])

    # ----------------------------------------------------------------- display of states in later prompts
    def show_answer(self, state: Dict) -> str:
        """Always the run-time extracted answer (never re-derived)."""
        if state.get("answer") is None:
            return "(no parsable answer)"
        n = self.task.ANSWER_DISPLAY_CHARS
        return clip(state["answer"], n) if n else state["answer"]

    @staticmethod
    def show_confidence(state: Dict) -> str:
        """The stated confidence, or "not stated"."""
        return f"{state['confidence']}%" if state.get("confidence") is not None else "not stated"

    def _render(self, template: str, item: Dict) -> str:
        """The single-agent prompts: the task's own rendering if it has one (MMLU-Pro), else plain substitution."""
        render = getattr(self.task, "render_template", None)
        return render(template, item) if render else fill(template, item["s0_fields"])

    def _common(self, item: Dict) -> Dict:
        """The placeholder values shared by the prompts of a question."""
        return dict(qid=item["id"], question=item["question"], task_noun=self.fields["task_noun"],
                    final_line=self.fields["final_line"], answer_rules=self.fields["answer_rules"])

    # ----------------------------------------------------------------- reviewers
    def s0(self, item: Dict) -> Tuple[str, str]:
        """R0 (Phase 0): the task's single-agent prompt with the Confidence section, one user message."""
        return "", self._render(self.own["s0_reviewer_user"], item)

    @staticmethod
    def peer_view(target: str, states: Dict[str, Dict], seed: int, qid: str, stage: str) -> PeerView:
        """The two other reviewers, anonymized as Agent A / Agent B in a seeded order per (seed, question, stage,
        reviewer). The order starts from the sorted keys, so it does not depend on the order states were saved."""
        others = sorted(k for k in states if k != target)
        random.Random(f"{seed}|{qid}|{stage}|{target}").shuffle(others)
        return [(PEER_LABELS[i], k, states[k]) for i, k in enumerate(others)]

    def peer_block(self, view: PeerView) -> str:
        """The two peers as shown in a peer-round prompt: answer, reasoning and confidence of each."""
        return "\n\n".join(self.shared["peer_entry"].format(
            label=label, answer=self.show_answer(st), reasoning=clip(st.get("reasoning")),
            confidence=self.show_confidence(st)) for label, _, st in view) + "\n"

    def peer_round(self, item: Dict, own: Dict, view: PeerView, round_num: int) -> Tuple[str, str]:
        """R1, R3, R5: the ToM peer-round prompt (own previous answer, reasoning and confidence; the peers' answers
        of the previous round). R3 and R5 follow an area-chair round and carry the after-area-chair note."""
        note = self.shared["after_area_chair_note"].strip() + "\n\n" if round_num in (3, 5) else ""
        user = self.shared["peer_round_user"].format(
            round_num=round_num, own_answer=self.show_answer(own), own_reasoning=clip(own.get("reasoning")),
            own_confidence=self.show_confidence(own), peer_block=self.peer_block(view), r3_note=note,
            **self._common(item))
        return self.reviewer_system, user

    def area_chair_round(self, item: Dict, own: Dict, guidance: str, round_num: int) -> Tuple[str, str]:
        """R2, R4: own previous answer, reasoning and confidence, and the area chair's guidance for this reviewer
        (no peers). The guidance is always written by the area chair."""
        user = self.shared["area_chair_round_user"].format(
            round_num=round_num, own_answer=self.show_answer(own), own_reasoning=clip(own.get("reasoning")),
            own_confidence=self.show_confidence(own), feedback=guidance.strip(),
            **self._common(item))
        return self.reviewer_system, user

    # ----------------------------------------------------------------- area chair
    def area_chair_solve(self, item: Dict) -> Tuple[str, str]:
        """The area chair's independent solves: the solve prompt (the task's single-agent prompt without
        the Confidence section), one user message."""
        return "", self._render(self.own["area_chair_solve_user"], item)

    @staticmethod
    def reviewer_order(seed: int, qid: str) -> List[str]:
        """The reviewers as the area chair sees them (Reviewer 1-3): one seeded order per question, the same in R2
        and R4, so that the R4 prompt can show the R2 guidance under the same labels."""
        keys = ["M", "P", "Q"]
        random.Random(f"{seed}|{qid}|area_chair").shuffle(keys)
        return keys

    def area_chair_guidance(self, item: Dict, solution: str, status: str, order: List[str], states: Dict[str, Dict],
                            round_num: int, previous: Optional[Dict[str, Optional[str]]] = None,
                            only: Optional[str] = None) -> Tuple[str, str]:
        """R2, R4: one call per question. The area chair's own solution (raw output of the adopted solve), its status
        (agreed 2/2, 2/3, or fallback), the three reviewers' previous states, and in R4 its R2 guidance.
        only="k": the same prompt, but the output format asks for Reviewer k's block only (used when that reviewer's
        guidance is still missing after the re-samples)."""
        block = "\n".join(self.shared["reviewer_entry"].format(
            label=REVIEWER_LABELS[i], answer=self.show_answer(states[k]), reasoning=clip(states[k].get("reasoning")),
            confidence=self.show_confidence(states[k])) for i, k in enumerate(order))
        prev = ""
        if previous is not None:
            entries = "\n".join(f"Reviewer {REVIEWER_LABELS[i]}: {(previous.get(k) or '(no guidance)').strip()}"
                                for i, k in enumerate(order))
            prev = self.shared["area_chair_previous_guidance"].format(entries=entries) + "\n"
        user = self.shared["area_chair_guidance_user"].format(
            round_num=round_num, task_noun=self.fields["task_noun"], question=item["question"],
            ac_solution=(solution or "").strip(), ac_status=self.shared[STATUS_FILES[status]].strip(),
            reviewer_block=block, previous_guidance=prev)
        if only is not None:
            head, sep, _ = user.rpartition("Return exactly this format:")
            assert sep, "guidance prompt without its output format"
            user = head + self.shared["area_chair_one_reviewer"].format(label=only)
        return self.area_chair_system, user

    def answer_match(self, item: Dict, answer_1: str, answer_2: str) -> Tuple[str, str]:
        """CS1QA: are two area-chair answers the same?"""
        return "", fill(self.own["answer_match_user"], dict(item["judge_fields"], answer_1=answer_1, answer_2=answer_2))

    # ----------------------------------------------------------------- judge (CS1QA scoring only)
    def judge_score(self, item: Dict, candidate: str) -> Tuple[str, str]:
        """CS1QA scorer: the single-agent CS1QA judge prompt."""
        return "", fill(self.own["judge_user"], dict(item["judge_fields"], reference_answer=item["gold"],
                                                     candidate_answer=candidate))
