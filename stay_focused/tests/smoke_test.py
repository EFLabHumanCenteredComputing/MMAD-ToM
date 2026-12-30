"""Offline smoke test: no GPU, no vLLM. A fake chat client stands in for the three models.

  python tests/smoke_test.py

It checks:
  * DRIFTJudge verdicts ([[A]] = drift, [[B]] = on track) parse, unparseable ones are retried
  * the judge compares the voted solutions of rounds r-1 (A) and r (B) and sees the question
  * an agreeing reply takes over the current solution and answer (mallm rule)
  * every agent sees all messages of the previous round and of earlier speakers in its round,
    and the most recent proposed solution as "Current Solution"; only the first message has none
  * every non-agreeing reply gets one Fig. 4 extraction call by its own model
  * every condition runs end to end and writes well-formed records
  * 'none' with the judge on gives exactly the same debate as with --no-judge (the judge only observes)
  * regenerate replaces exactly the flagged rounds; policy feedback reaches the next round's prompts
  * no two model calls in a question share a seed
  * compute_metrics.py and show_debate.py run on the output
"""
import random
import shutil
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import run_debate  # noqa: E402
from common import load_dataset, read_json, save_json  # noqa: E402

DATASETS = ["gsm8k", "commonsenseqa", "mmlupro"]
LIMIT, ROUNDS = 6, 3
PERSONAS = Path(tempfile.gettempdir()) / "sf_smoke_personas"


def is_judge_prompt(p):
    """True for a drift-judge prompt."""
    return p.startswith("Please act as an impartial judge")


def is_policy_prompt(p):
    """True for a feedback prompt."""
    return "The current discussion is going badly." in p


def is_extract_prompt(p):
    """True for a solution-extraction prompt."""
    return p.startswith("You are tasked with creating a final solution")


def is_vote_prompt(p):
    """True for a voting prompt."""
    return "voting for the best solution" in p


def is_debate_prompt(p):
    """True for a debate prompt."""
    return not (is_judge_prompt(p) or is_policy_prompt(p) or is_extract_prompt(p) or is_vote_prompt(p))


FEEDBACK = "Re-check the arithmetic of the second step and keep to the question."


class FakeClient:
    """Deterministic fake: the reply depends only on (model, prompt, seed)."""

    def __init__(self):
        self.gold = {}
        for ds in DATASETS:
            for it in load_dataset(ds, LIMIT):
                self.gold[it["question"]] = (ds, it["gold"], it.get("labels"))
        self.calls = []          # (model, seed, prompt)

    def complete(self, model, prompt, max_tokens, temperature, top_p, seed=None, extra=None):
        """Return a scripted reply for a prompt."""
        self.calls.append((model, seed, prompt))
        rng = random.Random(zlib.crc32(f"{model}|{seed}|{prompt}".encode()))
        if is_judge_prompt(prompt):
            # sometimes unparseable, to exercise the retries
            return rng.choice(["[[A]]", "[[B]]", "[[B]]", "Assistant B is better: [[B]]", "I cannot decide."])
        if is_policy_prompt(prompt):
            return FEEDBACK
        if is_extract_prompt(prompt):
            reply = prompt.split("Your previous response: ", 1)[1].split("\nExtract the final solution", 1)[0]
            return reply.strip().splitlines()[-1]
        if is_vote_prompt(prompt):
            return rng.choice(["1", "0", " 2", "Solution 1 is the best because of step 2.", "Vote: E", "nonsense"])
        ds, gold, labels = next((v for q, v in self.gold.items() if q in prompt), (None, None, None))
        right = rng.random() < 0.6
        if ds == "gsm8k":
            ans = str(gold) if right else str(int(gold) + rng.choice([1, -1, 7]))
        else:
            ans = gold if right else rng.choice([c for c in labels if c != gold])
        if "Current Solution: Nobody" not in prompt:
            roll = rng.random()
            if roll < 0.2:
                return "[AGREE] The current solution is right."
            if roll < 0.3:
                return "I checked it.\nFinal answer: [AGREE]"
            if roll < 0.35:
                return f"I agree with the current solution.\nFinal answer: {ans}"
        return f"Let's think.\nStep 1 ... step 2.\nFinal answer: {ans}"


def unit_checks():
    """Check the answer readers, prompts and metrics on fixed examples."""
    v = run_debate.parse_vote
    assert v("1", 3) == 1 and v(" 0.", 2) == 0 and v("Solution 2", 3) == 2 and v("Vote: E", 3) is None
    assert v("Solution 1 is best because of step 2", 3) == 1 and v("3", 3) is None and v("12", 3) is None
    assert v("Final answer: 540 (Solution 0)", 2) == 0 and v("Final answer: 105,000", 2) is None
    ds = run_debate.distinct_solutions
    assert ds(["B) cat", "b) CAT", "B) dog", "C) cow"]) == (["B) cat", "C) cow"], [0, 0, 0, 1])
    assert ds(["Final answer: 18", "final answer: 18", "Final answer: 20"]) == (["Final answer: 18", "Final answer: 20"], [0, 0, 1])
    pv = run_debate.parse_verdict
    assert pv("[[A]]") == "A" and pv("My verdict: [[B]]") == "B" and pv("A is better") is None
    assert pv("[[A]] ... not [[B]]") == "A"                    # [[A]] is checked first, as in mallm

    import prompts
    jp = prompts.judge_prompt("How many {eggs}?", "ans before", "ans after")
    assert "[User Question]\nHow many {eggs}?\n" in jp                     # the question, braces kept
    assert "Answer]\nans before\n[The End of Assistant A's" in jp and "Answer]\nans after\n[The End of Assistant B's" in jp
    pp = prompts.policy_prompt("gsm8k", "Q?", "sol", "disc", "prev {x}", "cur")
    assert "Input: Q?\n" in pp and "Current Solution: sol\n" in pp and "Your role: Judge (" in pp
    assert "Other: Describe as explanation\n\n[The Start of Assistant A's Answer]\nprev {x}\n[The End of Assistant A's" in pp
    assert pp.endswith("[The Start of Assistant B's Answer]\ncur\n[The End of Assistant B's Answer]")
    assert prompts.header("gsm8k", "Q?", {"role": "R", "description": "D"}).startswith(
        "You take part in a discussion to solve a task.\nTask: ")                       # Fig. 3 layout
    ep = prompts.extract_prompt("gsm8k", "Q?", "my reply")
    assert "Input: Q?\nYour previous response: my reply\nExtract the final solution" in ep

    src = run_debate.make_message("gsm8k", None, "Steps...\nFinal answer: 18", None)
    assert not src["inherited"] and src["answer"] == "18" and src["_solution"] is None    # filled by extraction
    src["_solution"] = "18"
    agree = run_debate.make_message("gsm8k", None, "[AGREE] Looks right to me.", src)
    assert agree["inherited"] and agree["answer"] == "18" and agree["_solution"] == "18"
    agree2 = run_debate.make_message("gsm8k", None, "ok\nFinal answer: [AGREE]", src)
    assert agree2["inherited"] and agree2["answer"] == "18"
    own = run_debate.make_message("gsm8k", None, "[AGREE] but\nFinal answer: 20", src)
    assert own["inherited"] and own["answer"] == "18"          # mallm: agreeing keeps the current solution
    dis = run_debate.make_message("gsm8k", None, "[DISAGREE] wrong\nFinal answer: 21", src)
    assert not dis["inherited"] and dis["answer"] == "21"
    first = run_debate.make_message("gsm8k", None, "I agree.\nFinal answer: 5", None)
    assert not first["inherited"] and first["answer"] == "5"   # the first message never inherits
    # Eq. 6-8 on a hand-made example: 2 questions x 3 agents, rounds 0..2, agent[r][a].
    import compute_metrics as cm
    q1 = {"voted": [1, 0, 1], "agent": [[1, 1, 0], [1, 0, 0], [1, 1, 1]]}
    q2 = {"voted": [0, 0, 0], "agent": [[0, 0, 1], [0, 1, 1], [0, 0, 1]]}
    m = cm.reviewer_metrics([q1, q2], range(3))
    assert m["acc"] == [3 / 6, 3 / 6, 4 / 6]
    # r=1: correct at r0 = (q1 a0,a1), (q2 a2) = 3; lost = q1 a1 -> DR 1/3. wrong at r0 = 3; gained = q2 a1 -> RR 1/3
    assert m["dr"][1] == 1 / 3 and m["rr"][1] == 1 / 3
    # r=2: correct at r1 = (q1 a0), (q2 a1,a2) = 3; lost = q2 a1 -> DR 1/3. wrong at r1 = 3; gained = q1 a1,a2 -> RR 2/3
    assert m["dr"][2] == 1 / 3 and m["rr"][2] == 2 / 3
    assert m["dr_denominator"] == [None, 3, 3]
    print("unit checks ok")


def write_personas(root):
    """Write three made-up personas for every question of the test."""
    for ds in DATASETS:
        for it in load_dataset(ds, LIMIT):
            save_json(root / ds / f"{it['index']:06d}.json", {"index": it["index"], "personas": [
                {"role": r, "description": f"A made-up {r.lower()} for this test."} for r in ("Analyst", "Checker", "Planner")]})


def run(out, dataset, mitigation, extra=()):
    """Run the debate with the scripted client."""
    client = FakeClient()
    argv = ["--dataset", dataset, "--mitigation", mitigation, "--out", str(out), "--rounds", str(ROUNDS),
            "--limit", str(LIMIT), "--concurrency", "4", "--personas", str(PERSONAS), *extra]
    assert run_debate.main(argv, client=client) == 0
    rec_dir = out / mitigation / dataset / "seed0" / "records"
    return client, {p.stem: read_json(p) for p in sorted(rec_dir.glob("*.json"))}


def check_judge_inputs(client, recs, ds):
    """Every judge prompt shows the question; A/B are the voted solutions of rounds r-1 / r."""
    items = {it["index"]: it for it in load_dataset(ds, LIMIT)}
    by_seed = defaultdict(list)
    for model, seed, prompt in client.calls:
        if is_judge_prompt(prompt):
            by_seed[seed // 10_000, (seed // 10) % 1000].append(prompt)   # run seed is 0 here: (index, step)
    for rec in recs.values():
        q = items[rec["index"]]["question"]
        for j in rec["judge"]:
            prompts_ = by_seed[(rec["index"], run_debate.STEP_JUDGE + j["round"])]
            assert len(prompts_) == j["attempts"] >= 1 and len(set(prompts_)) == 1
            assert f"[User Question]\n{q}\n" in prompts_[0]
        assert all(j["verdict"] in ("A", "B", None) and j["drift"] == (j["verdict"] == "A") for j in rec["judge"])
        for i in rec["interventions"]:
            if i["type"] == "regenerate":
                assert i["discarded_vote"]["round"] == i["round"] and "discarded" in i


def check_visibility(client, recs, ds):
    """Rebuild what each agent should have seen from the records and compare with the prompts sent."""
    items = {it["index"]: it for it in load_dataset(ds, LIMIT)}
    sent = {seed: p for _, seed, p in client.calls}
    extracts = {seed for _, seed, p in client.calls if is_extract_prompt(p)}
    for rec in recs.values():
        idx, roles = rec["index"], [p["role"] for p in rec["personas"]]
        feedback = {i["round"]: i["feedback"] for i in rec["interventions"] if i["type"] == "policy" and i["applied_in_round"]}
        regen = {i["round"] for i in rec["interventions"] if i["type"] == "regenerate"}
        n_first = 0
        for r, rnd in enumerate(rec["rounds"]):
            step = (run_debate.STEP_REGEN if r in regen else run_debate.STEP_DEBATE) + r
            ext = (run_debate.STEP_REGEN_EXTRACT if r in regen else run_debate.STEP_EXTRACT) + r
            for a, m in enumerate(rnd):
                p = sent[idx * 10_000 + step * 10 + a]
                assert items[idx]["question"] in p
                if "Current Solution: Nobody" in p:
                    n_first += 1
                    assert r == 0 and a == 0
                    continue
                seen = ([f"{roles[b]}: {x['text']}" for b, x in enumerate(rec["rounds"][r - 1])] if r else [])
                if r - 1 in feedback:
                    seen.append(f"Judge: {feedback[r - 1]}")
                seen += [f"{roles[b]}: {x['text']}" for b, x in enumerate(rnd[:a])]
                assert p.split("This is the discussion to the current point:\n", 1)[1].startswith("\n\n".join(seen) + "\n")
                earlier = [x for k in range(r) for x in rec["rounds"][k]] + rnd[:a]
                current = next(x for x in reversed(earlier) if not x["inherited"])
                assert f"Current Solution: {current['solution']}\n" in p
                if m["inherited"]:
                    assert m["solution"] == current["solution"] and m["answer"] == current["answer"]
                if r >= 2:                                            # only one previous round is visible
                    assert all(f"{roles[b]}: {x['text']}" not in p for b, x in enumerate(rec["rounds"][r - 2])
                               if x["text"] not in "\n".join(seen))
                assert ((idx * 10_000 + ext * 10 + a) in extracts) == (not m["inherited"])
        assert n_first == 1


def check_records(recs, mitigation):
    """Check the saved records of a mock run."""
    assert len(recs) == LIMIT, len(recs)
    for rec in recs.values():
        assert len(rec["rounds"]) == ROUNDS + 1 and len(rec["round_votes"]) == ROUNDS + 1
        assert all(len(rnd) == 3 for rnd in rec["rounds"])
        assert [j["round"] for j in rec["judge"]] == list(range(1, ROUNDS + 1))
        flagged = [j["round"] for j in rec["judge"] if j["drift"]]
        acted = [i["round"] for i in rec["interventions"]]
        assert acted == ([] if mitigation == "none" else flagged), (mitigation, flagged, acted)
        assert rec["voted_answer"] == rec["rounds"][-1][rec["winner"]]["answer"]
        assert not any(k.startswith("_") for rnd in rec["rounds"] for m in rnd for k in m)


def main():
    """Read the options and run the steps described at the top of this file."""
    unit_checks()
    tmp = Path(tempfile.mkdtemp(prefix="sf_smoke_"))
    out = tmp / "debate"
    write_personas(PERSONAS)
    try:
        for ds in DATASETS:
            results = {}
            for mit in ("none", "regenerate", "policy"):
                client, recs = run(out, ds, mit)
                check_records(recs, mit)
                results[mit] = recs
                seeds = defaultdict(list)
                for model, seed, _ in client.calls:
                    seeds[seed // 10_000].append(seed)
                assert all(len(s) == len(set(s)) for s in seeds.values()), "seed collision"
                is_judge = lambda p: is_judge_prompt(p) or is_policy_prompt(p)
                judge_models = {m for m, _, p in client.calls if is_judge(p)}
                check_judge_inputs(client, recs, ds)
                assert judge_models == {"qwen2.5-7b"}, judge_models
                debate_models = {m for m, _, p in client.calls if not is_judge(p)}
                assert debate_models == {"mistral-7b", "qwen2.5-7b", "phi-4-mini"}, debate_models
                check_visibility(client, recs, ds)
                if mit == "policy":
                    applied = sum(1 for r in recs.values() for i in r["interventions"] if i["applied_in_round"])
                    with_fb = sum(1 for _, _, p in client.calls if is_debate_prompt(p) and f"Judge: {FEEDBACK}" in p)
                    assert applied > 0 and with_fb == 3 * applied, (with_fb, applied)

            _, nojudge = run(tmp / "nojudge", ds, "none", ["--no-judge"])
            for k, rec in results["none"].items():
                assert rec["rounds"] == nojudge[k]["rounds"], "judge changed the 'none' debate"
                assert nojudge[k]["judge"] == []
            n_act = {m: sum(len(r["interventions"]) for r in results[m].values()) for m in results}
            print(f"{ds}: ok, interventions {n_act}")

        # resume: a second run finds nothing to do
        client, _ = run(out, "gsm8k", "policy")
        assert not client.calls, "finished records were redone"

        py = sys.executable
        subprocess.run([py, str(HERE / "compute_metrics.py"), "--debate-dir", str(out), "--out", str(tmp / "metrics"),
                        "--bootstrap", "200"], check=True, stdout=subprocess.DEVNULL)
        assert (tmp / "metrics" / "summary.md").exists()
        # paper tables: 3 metrics x 3 conditions, each with a row per model and dataset
        tables = (tmp / "metrics" / "tables.md").read_text(encoding="utf-8")
        assert tables.count("\n## ") == 9 and (tmp / "metrics" / "tables.tex").exists()
        for label in ("| GSM8K | Mistral-7B |", "| CommonsenseQA | Mistral-7B |", "| MMLU-Pro | Mistral-7B |",
                      "|  | Qwen2.5-7B |", "|  | Phi-4-mini |", "|  | All |", "| S0 | R1 |"):
            assert label in tables, label
        subprocess.run([py, str(HERE / "show_debate.py"), "--debate-dir", str(out), "--limit", "1"],
                       check=True, stdout=subprocess.DEVNULL)
        print((tmp / "metrics" / "summary.md").read_text(encoding="utf-8")[:1500])
        print("SMOKE TEST PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(PERSONAS, ignore_errors=True)


if __name__ == "__main__":
    main()
