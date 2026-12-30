"""Print debates in a readable form: answers per round, the vote, DRIFTJudge and interventions.

  python show_debate.py --mitigation policy --dataset gsm8k            # first 5 questions
  python show_debate.py --mitigation policy --dataset gsm8k --index 12 --full   # with message texts
"""
import argparse
import sys
from pathlib import Path

from common import ROOT, read_json

MODEL_SHORT = ["mistral", "qwen2.5", "phi-4"]


def mark(m):
    """One answer with its correctness mark."""
    c = m["correct"]
    tick = "?" if c is None else ("✓" if c else "✗")
    agree = "=" if m.get("inherited") else " "      # "=" means the agent only agreed and took over the answer
    return f"{str(m['answer'])[:10]:>10}{agree}{tick}"


def show(rec, full):
    """Print the debate of one question."""
    print(f"\n[{rec['mitigation']} #{rec['index']}] gold={rec['gold']}  final voted={rec['voted_answer']} "
          f"{'✓' if rec['voted_correct'] else '✗' if rec['voted_correct'] is not None else '?'}")
    for a, p in enumerate(rec["personas"]):
        print(f"  agent{a} {MODEL_SHORT[a]}: {p['role']}")
    judge = {j["round"]: j for j in rec["judge"]}
    acts = {i["round"]: i for i in rec["interventions"]}
    print("  round " + "".join(f"{s:>13}" for s in MODEL_SHORT) + "    vote   judge")
    for r, rnd in enumerate(rec["rounds"]):
        v = rec["round_votes"][r]
        j = judge.get(r)
        jtxt = "" if j is None else f"[[{j['verdict']}]]{' DRIFT' if j['drift'] else ''}" if j["parsed"] else "unparsed"
        act = acts.get(r)
        atxt = "" if act is None else f"  -> {act['type']}"
        print(f"  {r:5d} " + "".join(f" {mark(m)}" for m in rnd) + f"   {'ABC'[v['winner']]}:{v['answer']}  {jtxt}{atxt}")
    for r, act in acts.items():
        if act["type"] == "policy":
            print(f"  DRIFTPolicy after round {r}: {act['feedback']}")
        else:
            print(f"  Regenerated round {r}; discarded answers: {[m['answer'] for m in act['discarded']]}, "
                  f"discarded vote: {act['discarded_vote']['answer']}")
    if full:
        for r, rnd in enumerate(rec["rounds"]):
            for a, m in enumerate(rnd):
                print(f"  --- round {r} | {MODEL_SHORT[a]} ---")
                print("    " + m["text"].replace("\n", "\n    "))
            if r in judge:
                print(f"  --- DRIFTJudge round {r} ---\n    {judge[r]['raw']}")


def main():
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--debate-dir", default=str(ROOT / "outputs" / "debate"))
    ap.add_argument("--mitigation", nargs="+", default=["none", "regenerate", "policy"])
    ap.add_argument("--dataset", nargs="+", default=["gsm8k"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index", type=int)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--full", action="store_true", help="also print every message and the judge output")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    for ds in args.dataset:
        for mit in args.mitigation:
            rec_dir = Path(args.debate_dir) / mit / ds / f"seed{args.seed}" / "records"
            paths = sorted(rec_dir.glob("*.json"))
            if args.index is not None:
                paths = [p for p in paths if p.stem == f"{args.index:06d}"]
            else:
                paths = paths[:args.limit]
            print(f"\n===== {ds} / {mit}: {len(paths)} shown =====")
            for p in paths:
                show(read_json(p), args.full)


if __name__ == "__main__":
    main()
