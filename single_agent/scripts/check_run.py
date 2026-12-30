"""Check a single-agent run folder after the job: every selected question has all 6 stages (R0-R5) for all three models, no API
errors, every CS1QA answer graded. Reports (does not fail on) answers without a Final answer, truncated answers and
the compliance with the answer format. Writes CHECK.md and CHECK_PASSED or CHECK_FAILED into the run folder.

    python3 scripts/check_run.py runs/pilot/gsm8k --benchmark gsm8k --ids 0,4,46,86,93
    python3 scripts/check_run.py runs/full/gsm8k --benchmark gsm8k --expect-n 1319
"""

import argparse
import json
from collections import Counter
from pathlib import Path

AGENTS = ["M", "P", "Q"]


def main() -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--ids")
    ap.add_argument("--expect-n", type=int)
    ap.add_argument("--rounds", type=int, default=6)
    a = ap.parse_args()
    want = [int(x) for x in a.ids.split(",")] if a.ids else list(range(a.expect_n or 0))
    fails, rep = [], {}
    for ag in AGENTS:
        recs = {}
        for p in (a.run_dir / "records" / ag).glob("*.json"):
            r = json.loads(p.read_text(encoding="utf-8"))
            recs[r["index"]] = r
        missing = [i for i in want if i not in recs]
        incomplete = [i for i, r in recs.items() if not r.get("complete")]
        errors = [f"{i}: {r['error']}" for i, r in recs.items() if r.get("error")]
        rounds = [x for r in recs.values() for x in r["rounds"]]
        ungraded = sum(x.get("correct") is None for x in rounds)
        per_round = lambda f: [sum(1 for r in recs.values() if len(r["rounds"]) > k and f(r["rounds"][k]))
                               for k in range(a.rounds)]
        rep[ag] = {"records": len(recs), "expected": len(want), "missing": missing[:20], "n_missing": len(missing),
                   "incomplete": incomplete[:20], "n_incomplete": len(incomplete), "errors": errors[:10],
                   "ungraded": ungraded,
                   "correct_per_round": per_round(lambda x: x.get("correct") is True),
                   "no_answer_per_round": per_round(lambda x: x.get("extracted_answer") is None),
                   "truncated_per_round": per_round(lambda x: x.get("truncated")),
                   "format_ok_per_round": per_round(lambda x: x.get("format_ok")),
                   "extraction_methods": dict(Counter(x.get("extraction_method") for x in rounds)),
                   "previous_reasoning_source": dict(Counter(x.get("previous_reasoning_source") for x in rounds
                                                             if x["round"] > 0))}
        for k, msg in (("n_missing", "missing records"), ("n_incomplete", "incomplete records"),
                       ("ungraded", "ungraded answers")):
            if rep[ag][k]:
                fails.append(f"{ag}: {rep[ag][k]} {msg}")
        if errors:
            fails.append(f"{ag}: {len(errors)} records with API errors")
    ok = not fails
    md = [f"# Check of {a.benchmark} (single agent)", "", f"Result: {'PASSED' if ok else 'FAILED'}", ""]
    md += [f"- {f}" for f in fails]
    md += ["", "```json", json.dumps(rep, indent=1), "```"]
    (a.run_dir / "CHECK.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for name in ("CHECK_PASSED", "CHECK_FAILED"):
        (a.run_dir / name).unlink(missing_ok=True)
    (a.run_dir / ("CHECK_PASSED" if ok else "CHECK_FAILED")).write_text("; ".join(fails) + "\n", encoding="utf-8")
    print(f"[check] {a.benchmark}: {'PASSED' if ok else 'FAILED ' + '; '.join(fails)}")
    for ag in AGENTS:
        print(f"  {ag}: correct per round {rep[ag]['correct_per_round']}  no answer {rep[ag]['no_answer_per_round']}"
              f"  truncated {rep[ag]['truncated_per_round']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
