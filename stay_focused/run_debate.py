"""Multi-agent debate with problem-drift detection (DRIFTJudge) and mitigation
(Regenerate or DRIFTPolicy), following Becker et al., "Stay Focused: Problem Drift in
Multi-Agent Debate" (EACL 2026 Findings, arXiv 2502.19559v3) and the code it ran
(github.com/Multi-Agent-LLMs/mallm, commit eeec9f5c: "memory" paradigm, simple response
generator, consensus voting, visible_turns_in_memory = 1, chain of thought on).

The debate (paper Sec. 4.1, Fig. 2-5; mallm discussion_paradigms/memory.py):
  * 3 agents with personas speak in a fixed order, one message per agent per round.
    Round 0 is the first round: agent 1 writes the first solution, agents 2 and 3 already
    improve it (as in mallm: only the very first message has no current solution).
  * Each message is written with the Fig. 3 prompt. The agent sees
      - "Current Solution" = the most recent proposed solution (the latest message that did not
        agree), as the "<most recent draft>" of Fig. 3 and mallm's get_memories;
      - "This is the discussion to the current point" = the messages of ALL agents from the
        previous round and from the agents who already spoke in this round ("All agents see the
        messages of one another"; "agents have access to one previous turn").
  * After each reply the agent's own model extracts its solution with the Fig. 4 prompt.
    An agent that agrees ("agree" in its reply and no "disagree", mallm extract_agreement)
    takes over the current solution and its answer.
  * Voting at the end of every round (Fig. 5; solutions numbered 0, 1, 2 as in mallm, because letters
    clash with the answer options) over the round's distinct solutions; a tie is
    broken at random (paper App. A; mallm picks any of the solutions, seeded here). An agent
    whose vote cannot be read is asked again, up to 10 attempts (as in mallm), then its vote is invalid.
  * The vote measures (FOCUS_r = correct(r) - correct(r-1)) and is what the judge compares; it does
    not change what the agents see, as in mallm.

Detection and mitigation:
  * DRIFTJudge after every round r >= 1 (Sec. 4.2.1, Fig. 7): Assistant A = voted solution of
    round r-1, B = voted solution of round r. "[[A]]" = the previous solution was better = drift.
    Unreadable verdicts are retried up to 3 times (as in mallm), then count as no drift.
    Note: mallm's code intervenes on "[[B]]"; this code follows the paper's definition of drift.
  * --mitigation none        judge runs but only observes
    --mitigation regenerate  round r is thrown away and generated once more (new seeds), then voted again
    --mitigation policy      DRIFTPolicy (Fig. 8, a 4th agent with the persona "Judge") writes feedback;
                             it is added to the discussion as "Judge: <feedback>", so every agent
                             sees it in round r+1

Setting (the same for every condition of the study): Mistral-7B, Qwen2.5-7B, Phi-4-mini on vLLM,
temperature 0.3, top_p 0.9, max 2048 new tokens, 6 rounds (0-5); the judge and the policy run on
Qwen2.5-7B (--judge-model). The paper used one model for all agents, temperature 1.0, 1024 tokens
and 7 turns.

One record per question is written to <out>/<mitigation>/<dataset>/seed<seed>/records/,
and finished records are skipped on restart.

Example:
  python run_debate.py --dataset gsm8k --mitigation policy --limit 5 --seed 0
"""
import argparse
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from common import (AGREE, DATASETS, DISAGREE, FINAL_ANSWER, ROOT, ChatClient, answer_to_str, extract_answer,
                    final_token, is_correct, load_dataset, load_personas, parse_ports, save_json)
from prompts import (POLICY_ROLE, discussion_prompt, extract_prompt, first_prompt, judge_prompt, policy_prompt,
                     vote_prompt)

AGENT_MODELS = ["mistral-7b", "qwen2.5-7b", "phi-4-mini"]
MITIGATIONS = ("none", "regenerate", "policy")

# Every call gets a fixed seed so runs are reproducible:
#   seed = run_seed * 1_000_000_000 + question_index * 10_000 + step * 10 + slot
# (1_000_000_000 > the largest question_index * 10_000 of MMLU-Pro, so the seeds of runs 0, 1, 2 never overlap;
# the largest seed, about 2.12e9, stays below 2^31.)
# step = call type + round; each call type has its own block of 10 steps, so --rounds is at most 9.
# slot = the agent 0-2 for debate and extraction calls; votes use agent + 3 * attempt (0-8);
# judge attempts use slots 9, 8, 7; the policy uses slot 9. STEP_TIE seeds the random tie break.
# Votes: attempt k of agent a in round r uses step STEP_VOTE + 10 * k + r (re-vote: STEP_REVOTE + ...), slot a.
STEP_DEBATE, STEP_REGEN, STEP_JUDGE, STEP_POLICY = 0, 10, 40, 50
STEP_EXTRACT, STEP_REGEN_EXTRACT, STEP_TIE = 60, 70, 80
STEP_VOTE, STEP_REVOTE = 100, 200
MAX_ROUNDS = 9
VOTE_ATTEMPTS = 10         # as mallm ConsensusVoting (while retries < 10)
JUDGE_SLOTS = (9, 8, 7)    # one per attempt
POLICY_SLOT = 9



# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

def clean(text):
    """Strip the [AGREE]/[DISAGREE] markers (only used as a fallback solution text)."""
    return DISAGREE.sub("", AGREE.sub("", text)).strip()


def shorten(text, limit):
    """Keep the start and the end of a long message (only if --judge-msg-chars > 0)."""
    if limit <= 0 or len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n[...]\n" + text[-half:]


def agrees(text):
    """mallm ResponseGenerator.extract_agreement: 'agree' in the reply and no 'disagree'."""
    low = text.lower()
    return "agree" in low and "disagree" not in low


def solution_prefix(text):
    """The text before the first ")" of a solution; the whole solution if there is none."""
    return text.split(")")[0] if ")" in text else text


def distinct_solutions(solutions):
    """mallm DecisionProtocol.remove_duplicate_answers: drop solutions equal up to capitalization, then
    solutions with the same text before the first ")" (e.g. "B) ..." written two ways).
    Returns (distinct, group) where group[i] = index in `distinct` that solution i was merged into."""
    first = []                                     # pass 1: case-insensitive
    to_first = []
    for s in solutions:
        low = [u.lower() for u in first]
        if s.lower() not in low:
            first.append(s)
        to_first.append([u.lower() for u in first].index(s.lower()))
    distinct, prefixes, first_to = [], [], []      # pass 2: same prefix before ")"
    for u in first:
        p = solution_prefix(u)
        if p not in prefixes:
            distinct.append(u)
            prefixes.append(p)
        first_to.append(prefixes.index(p))
    return distinct, [first_to[i] for i in to_first]


def parse_vote(text, n):
    """The solution number (0 .. n-1) or None. First mallm's rule (ConsensusVoting.process_votes: all
    digits of the reply joined into one number); if that is not a valid number, the number after the
    word "Solution" ('Final answer: 540 (Solution 0)' -> 0); then the first number in the reply."""
    def small(d):      # a valid number; a very long one (int() refuses > 4300 digits) is never valid
        """True for a solution number in the valid range."""
        d = d.lstrip("0") or "0"
        return len(d) < 10 and int(d) < n

    digits = "".join(c for c in text if c.isdecimal())     # isdecimal: int() cannot read signs such as a subscript zero
    if digits and small(digits):
        return int(digits.lstrip("0") or "0")
    named = re.findall(r"(?i)solution\s*#?\s*(\d+)", text)
    if named and small(named[-1]):
        return int(named[-1].lstrip("0") or "0")
    first = re.search(r"\d+", text)
    if first and small(first.group()):
        return int(first.group().lstrip("0") or "0")
    return None


def parse_verdict(text):
    """DRIFTJudge output -> "A", "B" or None. Checks "[[A]]" first, as mallm's judge does."""
    if "[[A]]" in text:
        return "A"
    if "[[B]]" in text:
        return "B"
    return None


# ---------------------------------------------------------------------------
# Turning a raw reply into a scored message
# ---------------------------------------------------------------------------

def make_message(dataset, gold, text, source, labels=None):
    """Score one agent reply.

    `source` is the message that holds the "Current Solution" this agent was shown (None for
    the first message of the debate). If the agent agrees, it takes over the solution AND the
    answer of `source` (mallm Agent.improve: an agreeing agent keeps the previous solution).
    Otherwise the answer is read from its 'Final answer:' line; its solution text is filled in
    afterwards by the Fig. 4 extraction (Debate.extract).

    Fields starting with "_" are only used during the run and are not saved.
    """
    token = final_token(text)                       # 'Final answer: [AGREE]' style replies
    body = FINAL_ANSWER.sub("", text) if token else text
    value, has_final = extract_answer(dataset, body, labels)
    has_final = has_final and token is None
    agree = source is not None and agrees(text)
    if agree:
        value, solution = source["_value"], source["_solution"]
    else:
        solution = None
    return {"text": text, "agree": agree, "has_final": has_final, "inherited": agree,
            "answer": answer_to_str(value),
            "correct": None if dataset == "cs1qa" else is_correct(gold, value),   # cs1qa: LLM-judged later
            "solution": solution, "_value": value, "_solution": solution}


def public(msg):
    """The message without the internal "_" fields, as it is written to disk."""
    return {k: v for k, v in msg.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# One debate for one question
# ---------------------------------------------------------------------------

class Debate:
    """The debate of three agents on one question."""
    def __init__(self, item, personas, client, args):
        self.item, self.personas, self.client, self.args = item, personas, client, args
        self.dataset = args.dataset
        self.n = len(AGENT_MODELS)
        self.rounds = []          # rounds[r][a] = message of agent a in round r (after any regeneration)
        self.feedback = {}        # round r -> DRIFTPolicy feedback written at the end of round r

    # -- model calls -------------------------------------------------------

    def seed(self, step, slot):
        """Sampling seed of one call."""
        return self.args.seed * 1_000_000_000 + self.item["index"] * 10_000 + step * 10 + slot

    def call(self, model, prompt, step, slot, max_tokens=None, temperature=None):
        """One model call with the settings of the run."""
        a = self.args
        return self.client.complete(model, prompt, max_tokens or a.max_tokens,
                                    a.temperature if temperature is None else temperature, a.top_p,
                                    seed=self.seed(step, slot))

    def role(self, agent):
        """The persona role of an agent."""
        return self.personas[agent]["role"]

    # -- what an agent sees --------------------------------------------------

    def memory(self, r, current):
        """The discussion an agent sees in round r: all messages of round r-1, the DRIFTPolicy
        feedback written after round r-1 (if any), then the messages already given in round r.
        Messages are shown in full as "<role>: <message>" (mallm get_discussion_history)."""
        lines = []
        if r > 0:
            lines += [f"{self.role(a)}: {m['text']}" for a, m in enumerate(self.rounds[r - 1])]
            if r - 1 in self.feedback:
                lines.append(f"{POLICY_ROLE['role']}: {self.feedback[r - 1]}")
        lines += [f"{self.role(a)}: {m['text']}" for a, m in enumerate(current)]
        return lines

    def latest_proposal(self, current):
        """The most recent message that proposed a solution (did not agree), over the rounds kept
        so far and this round: its solution is the "Current Solution" (Fig. 3 "<most recent draft>")."""
        for m in reversed([m for rnd in self.rounds for m in rnd] + current):
            if not m["inherited"]:
                return m
        return None

    def extract(self, msg, agent, step):
        """Fig. 4: the agent's own model extracts the solution from its reply."""
        if msg["inherited"]:
            return
        text = self.call(AGENT_MODELS[agent], extract_prompt(self.dataset, self.item["question"], msg["text"]),
                         step, agent).strip()
        msg["solution"] = msg["_solution"] = text or clean(msg["text"])

    # -- debate ------------------------------------------------------------

    def run_round(self, r, regenerate=False):
        """Every agent speaks once, in order. Returns the new messages; it does not append them to self.rounds."""
        q, gold, labels = self.item["question"], self.item["gold"], self.item.get("labels")
        step = (STEP_REGEN if regenerate else STEP_DEBATE) + r
        extract_step = (STEP_REGEN_EXTRACT if regenerate else STEP_EXTRACT) + r
        temperature = self.args.regen_temperature if regenerate else None
        current = []
        for a in range(self.n):
            source = self.latest_proposal(current)
            if source is None:                       # the first message of the debate
                prompt = first_prompt(self.dataset, q, self.personas[a])
            else:
                prompt = discussion_prompt(self.dataset, q, self.personas[a], source["_solution"], self.memory(r, current))
            text = self.call(AGENT_MODELS[a], prompt, step, a, temperature=temperature)
            msg = make_message(self.dataset, gold, text, source, labels)
            self.extract(msg, a, extract_step)
            current.append(msg)
        return current

    def vote(self, r, revote=False):
        """Fig. 5: every agent votes for the best of round r's distinct solutions. The solution with
        the most votes wins; on a tie (or no valid vote) one of the solutions is picked at random.
        An unreadable vote is asked again, up to 10 attempts in all (mallm)."""
        msgs = self.rounds[r]
        solutions, group = distinct_solutions([m["_solution"] for m in msgs])
        base = STEP_REVOTE if revote else STEP_VOTE
        votes, texts = [], []
        for a in range(self.n):
            prompt = vote_prompt(self.dataset, self.item["question"], self.personas[a], solutions)
            for attempt in range(VOTE_ATTEMPTS):
                texts.append(self.call(AGENT_MODELS[a], prompt, base + 10 * attempt + r, a))
                vote = parse_vote(texts[-1], len(solutions))
                if vote is not None:
                    break
            votes.append(vote)
        tally = [votes.count(i) for i in range(len(solutions))]
        top = max(tally)
        winners = [i for i, c in enumerate(tally) if c == top]
        if top > 0 and len(winners) == 1:
            choice, method = winners[0], "votes"
        else:
            choice = random.Random(self.seed(STEP_TIE + r, int(revote))).randrange(len(solutions))
            method = "tie_random"
        winner = group.index(choice)                  # the first agent whose solution is the chosen one
        return {"round": r, "solutions": solutions, "votes": votes, "vote_texts": texts, "winner": winner,
                "winner_method": method, "answer": msgs[winner]["answer"]}

    # -- DRIFTJudge and DRIFTPolicy ---------------------------------------------

    def voted_solution(self, vote):
        """The solution that won a vote."""
        return self.rounds[vote["round"]][vote["winner"]]["_solution"]

    def judge(self, r, before, after):
        """DRIFTJudge: Assistant A = voted solution of round r-1, B = voted solution of round r.
        Up to 3 attempts if the verdict cannot be parsed (as in mallm)."""
        prompt = judge_prompt(self.item["question"], self.voted_solution(before), self.voted_solution(after))
        raws = []
        for slot in JUDGE_SLOTS:
            raws.append(self.call(self.args.judge_model, prompt, STEP_JUDGE + r, slot, max_tokens=self.args.judge_max_tokens))
            verdict = parse_verdict(raws[-1])
            if verdict is not None:
                break
        return {"round": r, "verdict": verdict, "drift": verdict == "A", "parsed": verdict is not None,
                "attempts": len(raws), "raw": raws[-1]}

    def policy(self, r, before, after):
        """DRIFTPolicy feedback at the end of round r. It sees the discussion of rounds r-1 and r,
        the voted solution of round r as the current solution, and (Fig. 8) the voted solutions of
        rounds r-1 and r as Assistant A and B."""
        limit = self.args.judge_msg_chars
        discussion = "\n\n".join(shorten(line, limit) for line in self.memory(r, self.rounds[r]))
        prompt = policy_prompt(self.dataset, self.item["question"], self.voted_solution(after), discussion,
                               self.voted_solution(before), self.voted_solution(after))
        return self.call(self.args.judge_model, prompt, STEP_POLICY + r, POLICY_SLOT,
                         max_tokens=self.args.judge_max_tokens).strip()

    # -- full debate -------------------------------------------------------

    def run(self):
        """Run all rounds and return the record of the question."""
        mitigation, R = self.args.mitigation, self.args.rounds
        judge_log, interventions, round_votes = [], [], []

        self.rounds.append(self.run_round(0))
        round_votes.append(self.vote(0))

        for r in range(1, R + 1):
            self.rounds.append(self.run_round(r))
            vote = self.vote(r)

            if self.args.judge:
                verdict = self.judge(r, round_votes[r - 1], vote)
                judge_log.append(verdict)
                if verdict["drift"] and mitigation == "regenerate":
                    # Throw the drifting round away and generate it once more (new seeds, same
                    # inputs), then vote again. The new round is not judged again. The discarded
                    # round and its vote are kept in the record for analysis.
                    discarded = self.rounds.pop()
                    self.rounds.append(self.run_round(r, regenerate=True))
                    interventions.append({"round": r, "type": "regenerate", "verdict": verdict["verdict"],
                                          "discarded": [public(m) for m in discarded], "discarded_vote": vote})
                    vote = self.vote(r, revote=True)
                elif verdict["drift"] and mitigation == "policy":
                    # The feedback joins the discussion after round r, so every agent sees it in
                    # round r+1. If drift is found in the last round, there is no next round to use it.
                    text = self.policy(r, round_votes[r - 1], vote)
                    applied = r < R
                    if applied:
                        self.feedback[r] = text
                    interventions.append({"round": r, "type": "policy", "verdict": verdict["verdict"], "feedback": text,
                                          "applied_in_round": r + 1 if applied else None})

            round_votes.append(vote)

        final_vote = round_votes[-1]
        final_msg = self.rounds[-1][final_vote["winner"]]
        return {
            "index": self.item["index"], "status": "ok", "mitigation": mitigation, "seed": self.args.seed,
            "gold": answer_to_str(self.item["gold"]), "personas": self.personas,
            "rounds": [[public(m) for m in rnd] for rnd in self.rounds],
            "round_votes": round_votes,                    # voted answer of every round -> FOCUS
            "judge": judge_log, "interventions": interventions,
            # final-round result; judge_cs1qa.py fills in the CS1QA grades of these fields
            "winner": final_vote["winner"], "votes": final_vote["votes"],
            "voted_answer": final_msg["answer"], "voted_correct": final_msg["correct"],
            "category": self.item.get("category"),
        }


# ---------------------------------------------------------------------------
# Main: shard the dataset, run debates in parallel, write one record per question
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    """The command-line options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--mitigation", default="none", choices=MITIGATIONS)
    ap.add_argument("--personas", default=None, help="persona root (<root>/<dataset>/<index>.json); default: PERSONA_DIR")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "debate"))
    ap.add_argument("--ports", default="mistral-7b=8001,qwen2.5-7b=8002,phi-4-mini=8003",
                    help="served model name=port; add the judge here if it is not one of the debaters")
    ap.add_argument("--rounds", type=int, default=5, help="discussion rounds after round 0")
    # Sampling
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=2048)
    # DRIFTJudge / DRIFTPolicy
    ap.add_argument("--judge-model", default="qwen2.5-7b",
                    help="served model for DRIFTJudge and DRIFTPolicy (default: Qwen2.5-7B, also debater Q)")
    ap.add_argument("--judge-max-tokens", type=int, default=None,
                    help="max new tokens for DRIFTJudge and DRIFTPolicy (default: --max-tokens, as mallm uses one limit for all calls)")
    ap.add_argument("--judge-msg-chars", type=int, default=0,
                    help="shorten each message in the policy prompt to this many chars (default 0 = full messages, as mallm)")
    ap.add_argument("--no-judge", dest="judge", action="store_false",
                    help="skip DRIFTJudge entirely (only allowed with --mitigation none)")
    ap.add_argument("--regen-temperature", type=float, default=None,
                    help="temperature for a regenerated round (default: --temperature; new seeds give a new sample)")
    # Run control
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids-file", type=Path,
                    help="run only these questions: comma-separated row positions in the data file "
                         "(MMLU-Pro: data/mmlupro_sf373_indices.txt, the 373-question subset)")
    args = ap.parse_args(argv)

    if args.judge_max_tokens is None:
        args.judge_max_tokens = args.max_tokens
    if args.regen_temperature is None:
        args.regen_temperature = args.temperature
    if not 1 <= args.rounds <= MAX_ROUNDS:
        ap.error(f"--rounds must be between 1 and {MAX_ROUNDS} (seed layout)")
    if not args.judge and args.mitigation != "none":
        ap.error("--no-judge only makes sense with --mitigation none")
    if args.judge and args.judge_model not in parse_ports(args.ports):
        ap.error(f"--judge-model {args.judge_model} is not in --ports")
    return args


def main(argv=None, client=None):
    """Read the options and run the steps described at the top of this file."""
    args = parse_args(argv)
    out_dir = Path(args.out) / args.mitigation / args.dataset / f"seed{args.seed}"
    rec_dir = out_dir / "records"
    if args.ids_file:
        wanted = {int(x) for x in args.ids_file.read_text().replace("\n", ",").split(",") if x.strip()}
        items = [i for i in load_dataset(args.dataset) if i["index"] in wanted]
        if len(items) != len(wanted):
            raise SystemExit(f"{args.ids_file}: {len(wanted)} ids, but {len(items)} found in the data file")
        items = items[:args.limit] if args.limit else items
    else:
        items = load_dataset(args.dataset, args.limit)
    items = [i for i in items if i["index"] % args.num_shards == args.shard]
    save_json(out_dir / f"run_shard{args.shard}.json", {k: str(v) for k, v in vars(args).items()} | {"agents": AGENT_MODELS})
    pending = [i for i in items if not (rec_dir / f"{i['index']:06d}.json").exists()]
    client = client or ChatClient(parse_ports(args.ports))
    print(f"{args.dataset} [{args.mitigation}] shard{args.shard}: {len(pending)} of {len(items)} questions to run", flush=True)

    def task(item):
        """Load the personas of one question and run its debate."""
        personas = load_personas(args.dataset, item["index"], args.personas)
        if personas is None:
            raise RuntimeError("missing personas")
        return Debate(item, personas, client, args).run()

    done = failed = 0
    start = time.monotonic()
    with ThreadPoolExecutor(args.concurrency) as pool:
        queue, active = iter(pending), {}

        def enqueue():
            """Start the next open question, if there is one."""
            nxt = next(queue, None)
            if nxt is not None:
                active[pool.submit(task, nxt)] = nxt

        for _ in range(args.concurrency):
            enqueue()
        while active:
            finished, _ = wait(list(active), return_when=FIRST_COMPLETED)
            for fut in finished:
                item = active.pop(fut)
                try:
                    save_json(rec_dir / f"{item['index']:06d}.json", fut.result())
                    done += 1
                except Exception as exc:
                    failed += 1
                    print(f"index {item['index']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                enqueue()
                if (done + failed) % 25 == 0:
                    print(f"{args.dataset} [{args.mitigation}] shard{args.shard} done={done} failed={failed} "
                          f"of {len(pending)} {time.monotonic() - start:.0f}s", flush=True)
    print(f"{args.dataset} [{args.mitigation}] shard{args.shard} finished done={done} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
