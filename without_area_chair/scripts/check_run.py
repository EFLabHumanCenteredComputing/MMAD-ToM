"""Check an MMAD-ToM without the area chair run folder after a job: every selected question has a complete, scored
record (R0-R5 for all three reviewers) and no unresolved error. Reports (does not fail on) answers without a parsable
answer, truncated outputs and format retries per round, and how many questions have their Phase 0 copied from the MMAD-ToM run.
Writes CHECK.md and CHECK_PASSED or CHECK_FAILED into the run folder.

    python3 scripts/check_run.py runs/pilot/gsm8k --ids 0,4,46,86,93
    python3 scripts/check_run.py runs/full/gsm8k --expect-n 1319
"""

import argparse
import json
from pathlib import Path

AGENTS = ["M", "P", "Q"]
STAGES = ["S0", "S1", "S2", "S3", "S4", "S5"]
R = len(STAGES)


def main() -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--ids")
    ap.add_argument("--expect-n", type=int)
    a = ap.parse_args()
    want = [int(x) for x in a.ids.split(",")] if a.ids else list(range(a.expect_n or 0))
    recs = {}
    for p in (a.run_dir / "records").glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        recs[r["index"]] = r
    have = [recs[i] for i in want if i in recs]
    missing = [i for i in want if i not in recs]
    incomplete = [r["qid"] for r in have if not r.get("complete")]
    unscored = [r["qid"] for r in have if any(r["stages"][s].get(ag, {}).get("correct") is None
                                              for s in STAGES for ag in AGENTS)]
    errors = [f"{r['qid']}: {r['errors'][-1]['stage']} {r['errors'][-1]['error'][:150]}"
              for r in have if r.get("errors") and not r.get("complete")]
    per = {}
    for ag in AGENTS:
        st = [[r["stages"][s].get(ag, {}) for s in STAGES] for r in have]
        per[ag] = {"correct_per_round": [sum(row[k].get("correct") is True for row in st) for k in range(R)],
                   "no_answer_per_round": [sum(row[k].get("answer") is None for row in st) for k in range(R)],
                   "truncated_per_round": [sum(row[k].get("finish_reason") == "length" for row in st) for k in range(R)],
                   "format_retry_per_round": [sum(bool(row[k].get("format_retries")) for row in st) for k in range(R)]}
    s0_copied = sum(bool(r.get("s0_reused_from")) for r in have)
    fails = [f"{len(x)} {name}" for x, name in ((missing, "missing records"), (incomplete, "incomplete records"),
                                               (unscored, "records with unscored answers")) if x]
    ok = not fails
    rep = {"questions": len(want), "records": len(recs), "missing": missing[:20], "incomplete": incomplete[:20],
           "unscored": unscored[:20], "errors": errors[:20], "s0_copied_from_e4": s0_copied, "per_reviewer": per}
    md = [f"# Check of {a.run_dir.name} (MMAD-ToM without the area chair)", "", f"Result: {'PASSED' if ok else 'FAILED'}", ""]
    md += [f"- {f}" for f in fails] + ["", "```json", json.dumps(rep, indent=1), "```"]
    (a.run_dir / "CHECK.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for name in ("CHECK_PASSED", "CHECK_FAILED"):
        (a.run_dir / name).unlink(missing_ok=True)
    (a.run_dir / ("CHECK_PASSED" if ok else "CHECK_FAILED")).write_text("; ".join(fails) + "\n", encoding="utf-8")
    print(f"[check] {a.run_dir.name}: {'PASSED' if ok else 'FAILED ' + '; '.join(fails)} (Phase 0 copied from the MMAD-ToM run: {s0_copied}/{len(have)})")
    for ag in AGENTS:
        print(f"  {ag}: correct per round {per[ag]['correct_per_round']}  no answer {per[ag]['no_answer_per_round']}"
              f"  truncated {per[ag]['truncated_per_round']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
