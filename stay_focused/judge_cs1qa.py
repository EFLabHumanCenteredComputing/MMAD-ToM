"""Grade the CS1QA answers of finished debates with the Qwen3.5-9B judge (temperature 0), after the debates, and write the
grades into the records. Every answer of every round is graded.

  python judge_cs1qa.py --debate-dir outputs/debate/policy --ports judge=8000 --seed 0
"""
import argparse
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from common import ROOT, ChatClient, load_dataset, parse_ports, read_json, save_json

VERDICT = re.compile(r"\W*(INCORRECT|CORRECT)\b", re.IGNORECASE)
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


TEMPLATE = (ROOT / "templates" / "cs1qa_judge.txt").read_text(encoding="utf-8-sig")


def judge_prompt(item, answer):
    """The judge prompt for one candidate answer."""
    prompt = (TEMPLATE.replace("{{question}}", item["raw_question"]).replace("{{code}}", item["code"])
              .replace("{{reference_answer}}", item["gold"]))
    return prompt.replace("{{candidate_answer}}", answer)


def judge_record(rec, item, client, args):
    """Grade every answer of one record; equal answers are graded once."""
    cache = {}
    for rnd in rec["rounds"]:
        for m in rnd:
            if m["correct"] is not None:
                continue
            key = m["answer"] or ""
            if key not in cache:
                text = client.complete(args.model, judge_prompt(item, key), args.max_tokens, 0.0, 1.0, extra=NO_THINKING)
                match = VERDICT.match(text.strip())
                cache[key] = (bool(match) and match.group(1).upper() == "CORRECT", text.strip()[:40])
            m["correct"], m["judge"] = cache[key]
    final = rec["rounds"][-1][rec["winner"]]
    rec["voted_correct"] = final["correct"]
    return rec


def main():
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cs1qa")
    ap.add_argument("--debate-dir", default=str(ROOT / "outputs" / "debate"))
    ap.add_argument("--ports", default="judge=8004")
    ap.add_argument("--model", default="judge")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    items = {i["index"]: i for i in load_dataset(args.dataset)}
    rec_dir = Path(args.debate_dir) / args.dataset / f"seed{args.seed}" / "records"
    paths = sorted(rec_dir.glob("*.json"))
    pending = []
    for p in paths:
        rec = read_json(p)
        if rec.get("status") == "ok" and any(m["correct"] is None for rnd in rec["rounds"] for m in rnd):
            pending.append((p, rec))
    client = ChatClient(parse_ports(args.ports), timeout=300)
    done = failed = 0
    with ThreadPoolExecutor(args.concurrency) as pool:
        it = iter(pending)
        active = {}

        def enqueue():
            """Start the next open question, if there is one."""
            nxt = next(it, None)
            if nxt is not None:
                active[pool.submit(judge_record, nxt[1], items[nxt[1]["index"]], client, args)] = nxt[0]

        for _ in range(args.concurrency):
            enqueue()
        while active:
            finished, _ = wait(list(active), return_when=FIRST_COMPLETED)
            for fut in finished:
                path = active.pop(fut)
                try:
                    save_json(path, fut.result())
                    done += 1
                except Exception as exc:
                    failed += 1
                    print(f"{path.name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                enqueue()
                if (done + failed) % 50 == 0:
                    print(f"judged {done}/{len(pending)} failed={failed}", flush=True)
    print(f"judge finished judged={done} failed={failed} already_done={len(paths) - len(pending)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
