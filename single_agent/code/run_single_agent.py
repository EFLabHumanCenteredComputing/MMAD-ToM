"""Single agent: chain of thought and self-reflection in round 0 and in 5 more rounds (R0-R5).

Round 0 sends the single-agent prompt (prompts/<benchmark>/round0.txt). Rounds 1-5 send the same prompt followed by one
block with the model's own Reasoning and Final answer of the previous round (prompts/shared/previous_answer.txt).
There are no peers, no area chair and no system message. Answer extraction and scoring are in code/sa_common.py; CS1QA
is graded after generation by the Qwen3.5-9B judge (--score).

One process = one model (--agent) on one benchmark; every question runs its 6 stages (R0-R5) in sequence, questions in
parallel. A record is saved after every round, so the same command resumes where it stopped.

    python3 code/run_single_agent.py --benchmark gsm8k --agent M --base-url http://127.0.0.1:8001/v1 --out-dir runs/full/gsm8k
    python3 code/run_single_agent.py --benchmark cs1qa --score --judge-base-url http://127.0.0.1:8005/v1 --out-dir runs/full/cs1qa
    python3 code/run_single_agent.py --benchmark gsm8k --agent M --dry-run            # print the prompts of question 0, no calls
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sa_common as sa  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROUNDS = 6   # R0 + rounds R1-R5
AGENTS = {   # the three models, each answering alone
    "M": ("mistralai/Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    "P": ("microsoft/Phi-4-mini-instruct", "Phi-4-mini"),
    "Q": ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
}
JUDGE_MODEL = "Qwen/Qwen3.5-9B"
BENCH = {    # data file, max_tokens
    "gsm8k": ("GSM8K_test_1319.json", 2048),
    "commonsenseqa": ("CommonsenseQA_validation_1221.json", 2048),
    "mmlupro": ("MMLUPro_test_12032_with_category.json", 2048),
    "cs1qa": ("CS1QA_cleaned_subset_1847.jsonl", 1024),
}
TEMPERATURE, TOP_P = 0.3, 0.9                      # sampling of the three models
JUDGE_MAX_TOKENS = 32                              # judge: temperature 0, top_p 1, thinking off
NO_ANSWER = "(no final answer given)"
REASONING_RE = re.compile(
    r"(?:^|\n)[ \t]*#{0,6}[ \t]*\**[ \t]*reasoning[ \t]*\**[ \t]*:?[ \t]*\**(.*?)"
    r"(?=\n[ \t]*#{0,6}[ \t]*\**[ \t]*initial[ \t]*answer)", re.IGNORECASE | re.DOTALL)


def sha(data) -> str:
    """sha256 of a text or of bytes."""
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def request_seed(*parts) -> int:
    """Fixed sampling seed of one call, from (run seed, question, round, agent)."""
    return int(sha("|".join(map(str, parts)))[:8], 16) % (2 ** 31)


def save_json(path: Path, value) -> None:
    """Write a JSON file in one step, so an interrupted job leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_text(path: Path) -> str:
    """Read a prompt file."""
    return path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


# ----------------------------------------------------------------------------- data and prompts

def load_rows(bench: str, data_dir: Path):
    """The questions of one benchmark and the path of its data file."""
    path = data_dir / BENCH[bench][0]
    if bench == "cs1qa":
        rows = sa.read_jsonl(path)
    elif bench == "mmlupro":
        rows = sa.load_mmlupro(path)
    else:
        rows = sa.read_json(path)
    return rows, path


def gold_of(bench: str, row):
    """The gold answer of a question."""
    if bench == "gsm8k":
        return sa.number(row["answer"].rsplit("####", 1)[-1].strip())        # Decimal
    return row["answerKey" if bench == "commonsenseqa" else "answer"]


def render_round0(bench: str, template: str, row):
    """Round-0 prompt of one question: (prompt, valid option letters or None)."""
    if bench == "cs1qa":
        return sa.fill(template, {"question": row["question"], "code": row.get("code") or ""}), None
    prompt, valid = sa.render_objective_prompt(bench, template, row)
    return prompt, valid


def previous_parts(prev_round: dict):
    """(reasoning, final answer) of the previous round as shown to the model; where the reasoning came from."""
    text = prev_round["response"]["text"]
    m = REASONING_RE.search(text)
    if m and m.group(1).strip():
        reasoning, source = m.group(1).strip(), "reasoning_field"
    else:                                   # no Reasoning field: show the whole previous response
        reasoning, source = text.strip(), "full_response"
    answer = prev_round.get("extracted_answer")
    return reasoning, (answer if answer not in (None, "") else NO_ANSWER), source


def render_round(round0_prompt: str, block: str, prev_round: dict):
    """Prompt of rounds R1-R5: the round-0 prompt followed by the model's own previous reasoning and answer."""
    reasoning, answer, source = previous_parts(prev_round)
    values = {"previous_reasoning": reasoning, "previous_final_answer": answer}
    # one pass, so text inside the model's reasoning (e.g. code with {{ }}) is never substituted again
    filled = re.sub(r"\{\{(previous_reasoning|previous_final_answer)\}\}", lambda m: values[m.group(1)], block)
    return round0_prompt + filled, source


# ----------------------------------------------------------------------------- model calls

class ChatClient:
    """OpenAI-compatible chat client with a fixed seed per request."""

    def __init__(self, base_url: str, timeout: float = 600, retries: int = 4):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout, self.retries = timeout, retries
        self.session = threading.local()

    def complete(self, model, prompt, max_tokens, temperature, top_p, seed=None, extra_body=None):
        """Send one chat request and return the reply; temporary failures are retried."""
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                   "temperature": temperature, "top_p": top_p, "stream": False}
        if seed is not None:
            payload["seed"] = seed
        if extra_body:
            payload.update(extra_body)
        last = None
        for attempt in range(self.retries + 1):
            try:
                r = requests.post(self.url, json=payload, timeout=(15, self.timeout))
                if r.status_code >= 400:
                    last = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code in (408, 429) or r.status_code >= 500:
                        time.sleep(min(2 ** attempt, 30))
                        continue
                    raise RuntimeError(last)
                data = r.json()
                choice = data["choices"][0]
                content = choice["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError("response content is not text")
                return {"text": content, "finish_reason": choice.get("finish_reason"), "usage": data.get("usage")}
            except (requests.Timeout, requests.ConnectionError) as e:
                last = f"{type(e).__name__}"
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"API retries exhausted ({last})")


def score_round(bench: str, rnd: dict, gold, valid):
    """Extract the answer; correctness for exact-match benchmarks, CS1QA left for the judge."""
    text, finish = rnd["response"]["text"], rnd["response"]["finish_reason"]
    rnd["format_ok"] = sa.format_ok(text)
    rnd["truncated"] = finish == "length"
    if bench == "cs1qa":
        if rnd["truncated"]:                 # a truncated CS1QA answer is not graded (= incorrect)
            ans, method = None, "truncated"
        else:
            try:
                ans, method = sa.extract_cs1qa_answer(text), "final_answer_section"
            except ValueError:
                ans, method = None, "no_final_answer"
        rnd["extracted_answer"], rnd["extraction_method"] = ans, method
        rnd["correct"] = False if ans is None else None          # None = waiting for the judge
        return
    if bench == "gsm8k":
        ans, method = sa.extract_gsm8k_answer(text)
        rnd["extracted_answer"] = str(ans) if ans is not None else None
    else:
        ans, method = sa.extract_choice_answer(text, valid)
        rnd["extracted_answer"] = ans
    rnd["extraction_method"] = method
    rnd["correct"] = ans is not None and ans == gold


# ----------------------------------------------------------------------------- generation

def run_question(a, ctx, index, row, path: Path):
    """Run the missing rounds of one question and save its record after each round."""
    rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    model, _ = AGENTS[a.agent]
    gold = gold_of(a.benchmark, row)
    prompt0, valid = render_round0(a.benchmark, ctx["template"], row)
    if rec is None:
        rec = {"index": index, "qid": f"{a.benchmark}:{index}", "benchmark": a.benchmark, "agent": a.agent,
               "model": model, "gold": str(gold), "seed": a.seed, "rounds": [], "complete": False}
    rec.pop("error", None)
    while len(rec["rounds"]) < a.rounds:
        r = len(rec["rounds"])
        if r == 0:
            prompt, source = prompt0, None
        else:
            prompt, source = render_round(prompt0, ctx["block"], rec["rounds"][-1])
        seed = request_seed(a.seed, rec["qid"], r, a.agent)
        try:
            resp = ctx["client"].complete(model, prompt, ctx["max_tokens"], TEMPERATURE, TOP_P, seed)
        except Exception as e:  # noqa: BLE001  (kept in the record; the next run resumes this round)
            rec["error"] = f"round {r}: {type(e).__name__}: {e}"
            save_json(path, rec)
            return rec
        rnd = {"round": r, "seed": seed, "prompt_sha256": sha(prompt), "previous_reasoning_source": source,
               "response": resp}
        if a.log_prompts:
            rnd["prompt"] = prompt
        score_round(a.benchmark, rnd, gold, valid)
        rec["rounds"].append(rnd)
        rec["complete"] = len(rec["rounds"]) == a.rounds
        save_json(path, rec)
    return rec


def selected(a, rows):
    """The question positions chosen by --ids or --limit."""
    idx = list(range(len(rows)))
    if a.ids:
        want = [int(x) for x in a.ids.split(",") if x.strip()]
        bad = [i for i in want if not 0 <= i < len(rows)]
        if bad:
            raise SystemExit(f"--ids out of range: {bad}")
        idx = want
    if a.limit:
        idx = idx[:a.limit]
    return idx


def check_config(out: Path, cfg: dict):
    """Stop if the output folder holds a run with other settings; otherwise save the settings."""
    p = out / "run_config.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        diff = {k for k in cfg if k != "code_sha256" and old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"{p}: settings differ from this run ({sorted(diff)}); use a new --out-dir")
        if old.get("code_sha256") != cfg["code_sha256"]:
            print("[warn] code/ changed since this run started (settings are the same)", file=sys.stderr)
    else:
        save_json(p, cfg)


def generate(a):
    """Generate all rounds of the selected questions with one model."""
    rows, data_path = load_rows(a.benchmark, a.data_dir)
    template = read_text(REPO / "prompts" / a.benchmark / "round0.txt")
    block = read_text(REPO / "prompts" / "shared" / "previous_answer.txt")
    ctx = {"template": template, "block": block, "max_tokens": a.max_tokens or BENCH[a.benchmark][1]}
    idx = selected(a, rows)
    if a.dry_run:
        prompt0, _ = render_round0(a.benchmark, template, rows[idx[0]])
        fake = {"response": {"text": "Reasoning: <reasoning of the previous round>\n\nInitial answer: X\n\n"
                                     "Reflection: <...>\n\nFinal answer: X"}, "extracted_answer": "X"}
        print("=" * 30, "round 0\n" + prompt0)
        print("=" * 30, "round 1-5 (previous round shown)\n" + render_round(prompt0, block, fake)[0])
        return 0
    cfg = {"experiment": "single agent, CoT + self-reflection, R0 + 5 rounds (R0-R5)", "benchmark": a.benchmark,
           "data_file": data_path.name, "data_sha256": sha(data_path.read_bytes()),
           "round0_prompt_sha256": sha(template), "previous_block_sha256": sha(block),
           "judge_prompt_sha256": sha(read_text(REPO / "prompts" / "cs1qa" / "judge.txt")) if a.benchmark == "cs1qa" else None,
           "rounds": a.rounds, "seed": a.seed, "temperature": TEMPERATURE, "top_p": TOP_P,
           "max_tokens": ctx["max_tokens"], "agents": {k: v[0] for k, v in AGENTS.items()},
           "judge_model": JUDGE_MODEL if a.benchmark == "cs1qa" else None,
           "code_sha256": sha(b"".join(p.read_bytes() for p in sorted((REPO / "code").glob("*.py"))))}
    check_config(a.out_dir, cfg)
    ctx["client"] = ChatClient(a.base_url)
    rdir = a.out_dir / "records" / a.agent
    todo = []
    for i in idx:
        p = rdir / f"{i:06d}.json"
        if p.exists() and json.loads(p.read_text(encoding="utf-8")).get("complete"):
            continue
        todo.append(i)
    print(f"[{a.benchmark} {a.agent}] {len(idx)} questions, {len(idx) - len(todo)} already complete, "
          f"{len(todo)} to run (concurrency {a.concurrency})", flush=True)
    t0, done, errors = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        futs = {pool.submit(run_question, a, ctx, i, rows[i], rdir / f"{i:06d}.json"): i for i in todo}
        for f in as_completed(futs):
            rec = f.result()
            done += 1
            if rec.get("error"):
                errors += 1
                print(f"  [error] {rec['qid']} {rec['error']}", file=sys.stderr, flush=True)
            if done % 100 == 0 or done == len(todo):
                print(f"  [{a.benchmark} {a.agent}] {done}/{len(todo)} errors={errors} ({time.time() - t0:.0f}s)",
                      flush=True)
    return 1 if errors else 0


# ----------------------------------------------------------------------------- CS1QA judge

def judge_all(a):
    """Score the CS1QA answers with the judge."""
    if a.benchmark != "cs1qa":
        print("[score] exact-match benchmark: already scored during generation")
        return 0
    rows, _ = load_rows("cs1qa", a.data_dir)
    jt = read_text(REPO / "prompts" / "cs1qa" / "judge.txt")
    client = ChatClient(a.judge_base_url)
    jobs = []
    for p in sorted((a.out_dir / "records").glob("*/*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        for rnd in rec["rounds"]:
            if rnd.get("correct") is None and rnd.get("extracted_answer") is not None:
                jobs.append((p, rnd["round"]))
    print(f"[score] {len(jobs)} CS1QA answers to grade with {JUDGE_MODEL}", flush=True)
    locks = {}

    def one(p, r):
        rec = json.loads(p.read_text(encoding="utf-8"))
        row = rows[rec["index"]]
        rnd = rec["rounds"][r]
        prompt = sa.fill(jt, {"question": row["question"], "code": row.get("code") or "",
                              "reference_answer": row["answer"], "candidate_answer": rnd["extracted_answer"]})
        resp = client.complete(JUDGE_MODEL, prompt, JUDGE_MAX_TOKENS, 0, 1.0,
                               extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        try:
            verdict = sa.extract_verdict(resp["text"]) if resp["finish_reason"] != "length" else None
        except ValueError:
            verdict = None                                   # stays ungraded; the next --score retries it
        with locks.setdefault(p, threading.Lock()):
            rec = json.loads(p.read_text(encoding="utf-8"))
            rec["rounds"][r]["judge_response"] = resp
            rec["rounds"][r]["correct"] = verdict
            save_json(p, rec)
        return verdict

    failed = 0
    by_file = {}
    for p, r in jobs:
        by_file.setdefault(p, []).append(r)
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        # the rounds of one record are graded one after the other (they write the same file)
        futs = [pool.submit(lambda p=p, rs=rs: [one(p, r) for r in rs]) for p, rs in by_file.items()]
        for f in as_completed(futs):
            try:
                failed += sum(v is None for v in f.result())
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"  [error] judge: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"[score] done, {failed} not graded")
    return 1 if failed else 0


def main(argv=None) -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=sorted(BENCH), required=True)
    ap.add_argument("--agent", choices=sorted(AGENTS))
    ap.add_argument("--base-url", help="model endpoint, e.g. http://127.0.0.1:8001/v1")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("E1_DATA_DIR", REPO / "data")))
    ap.add_argument("--ids", help="comma-separated question indices (pilot)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, help="default: 2048, CS1QA 1024")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--log-prompts", action="store_true", help="store every prompt as sent in the records")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score", action="store_true", help="CS1QA: grade the saved answers with the judge")
    ap.add_argument("--judge-base-url")
    a = ap.parse_args(argv)
    if a.score:
        if not (a.out_dir and a.judge_base_url):
            ap.error("--score needs --out-dir and --judge-base-url")
        return judge_all(a)
    if not a.agent:
        ap.error("--agent is required")
    if not a.dry_run and not (a.out_dir and a.base_url):
        ap.error("--out-dir and --base-url are required")
    return generate(a)


if __name__ == "__main__":
    sys.exit(main())
