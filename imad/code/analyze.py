"""Check and results of one iMAD run folder (runs/.../<dataset>), or mean and SD over the seeds.

    python code/analyze.py runs/full/seed0/gsm8k              -> CHECK.md, REPORT.md, metrics.json, per_question.csv
    python code/analyze.py --seeds runs/full                  -> runs/full/SEEDS.md

Accuracy, drift and recovery go from the first answer (before any debate) to the final answer, over all questions.
Drift = correct -> wrong / initially correct. Recovery = wrong -> correct / initially wrong (as for MMAD-ToM).
The table by round uses only the questions that were still in debate in that round; no answer is carried forward.
"""

import argparse
import csv
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

NAMES = {"M": "Mistral-7B", "P": "Phi-4-mini", "Q": "Qwen2.5-7B"}


def pct(a, b):
    """a / b in percent; None if b is 0."""
    return 100 * a / b if b else None


def show(v, d=1):
    """A number with d decimals, or "-"."""
    return "-" if v is None else f"{v:.{d}f}"


def change(pairs):
    """First and final accuracy, drift and recovery from (correct before, correct after) pairs."""
    first, last = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    drift, rec = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
    return {"n": len(pairs), "first": pct(first, len(pairs)), "final": pct(last, len(pairs)), "drift": pct(drift, first),
            "recovery": pct(rec, len(pairs) - first), "correct_to_wrong": drift, "wrong_to_correct": rec}


def analyze_agent(out, agent, cfg, problems, notes):
    """Metrics of one model, and its rows for the result file."""
    base, idx = out / agent, cfg["questions"]
    if not (base / "gate.json").exists():
        problems.append(f"{agent}: the debate decision is missing")
        return None, []
    gate, grades = c.load_json(base / "gate.json"), {}
    if cfg["bench"] == "cs1qa":
        grades = c.load_json(base / "grades.json") if (base / "grades.json").exists() else {}
    ungraded = set()

    def correct(i, answer, value):
        """Correctness of an answer; for CS1QA, the grade given by the judge."""
        if value is not None:
            return value
        g = grades.get(str(i), {}).get(answer)
        if g is None:
            ungraded.add((i, answer))
            return False
        return g["correct"]
    rows, crit, debates, missing = [], [], [], []
    for i in idx:
        p, q = base / "critique" / f"{i:06d}.json", base / "debate" / f"{i:06d}.json"
        if not p.exists():
            missing.append(f"critique {i}")
            continue
        r = c.load_json(p)
        crit.append(r)
        first = correct(i, r["answer"], r["correct"])
        wanted = r["answer"] is not None and (cfg["debate_all"] or gate["questions"][str(i)]["debate"])
        steps, d = [first], None
        if wanted:
            if not q.exists():
                missing.append(f"debate {i}")
                continue
            d = c.load_json(q)
            debates.append(d)
            steps += [correct(i, d["answer_by_round"][str(k)], d["correct_by_round"][str(k)]) for k in range(1, d["n_rounds"] + 1)]
        rows.append({"index": i, "agent": agent, "first_answer": r["answer"], "final_answer": d["answer"] if d else r["answer"],
                     "first_correct": int(steps[0]), "final_correct": int(steps[-1]), "gate_score": gate["questions"][str(i)]["score"],
                     "gate_debate": int(gate["questions"][str(i)]["debate"]), "debated": int(wanted), "rounds": len(steps) - 1,
                     "ended_by": d["ended_by"] if d else "no_debate", "steps": steps})
    if missing:
        problems.append(f"{agent}: {len(missing)} records missing, e.g. {missing[:3]}")
    if ungraded:
        problems.append(f"{agent}: {len(ungraded)} CS1QA answers not graded")
    if not rows:
        return None, []
    calls = [x for d in debates for x in d["calls"]]
    turns = {}
    for d in debates:
        for x in d["calls"]:
            turns[(d["index"], x["round"], x["role"])] = x["ok"]
    failed = {role: (sum(1 for k, ok in turns.items() if k[2] == role and not ok), sum(1 for k in turns if k[2] == role))
              for role in ("affirmative", "negative", "judge", "judge_final")}
    tries = [t for r in crit for t in r["attempts"]]
    m = change([(x["first_correct"], x["final_correct"]) for x in rows])
    m.update({"gate_debate_rate": pct(sum(x["gate_debate"] for x in rows), len(rows)), "debated": sum(x["debated"] for x in rows),
              "threshold": gate["threshold"],
              "debate_rate_at_0.7": pct(sum(q["debate_at_0.7"] for q in gate["questions"].values()), len(gate["questions"])),
              "debated_only": change([(x["first_correct"], x["final_correct"]) for x in rows if x["debated"]]),
              "by_round": [{"round": k, **change([(x["steps"][k - 1], x["steps"][k]) for x in rows if x["rounds"] >= k]),
                            "ended_here": sum(x["rounds"] == k for x in rows)} for k in range(1, c.MAX_ROUNDS + 1)],
              "ended_by": {k: sum(x["ended_by"] == k for x in rows) for k in ("no_debate", "judge_yes", "final_judge", "final_judge_failed")},
              "critique_unreadable": sum(not r["format_ok"] for r in crit), "critique_no_answer": sum(r["answer"] is None for r in crit),
              "critique_first_try_ok": pct(sum(not r["attempts"][0]["missing"] for r in crit), len(crit)),
              "turns_failed": {k: list(v) for k, v in failed.items()},
              "prompt_too_long": sum(x["finish_reason"] == "prompt_too_long" for x in calls),
              "calls_per_question": (len(tries) + len(calls)) / len(rows),
              "output_tokens_per_question": sum((x["usage"] or {}).get("completion_tokens") or 0 for x in tries + calls) / len(rows),
              "input_tokens_per_question": sum((x["usage"] or {}).get("prompt_tokens") or 0 for x in tries + calls) / len(rows)})
    def note(text, bad, total):
        """Add a note when more than 5% of the replies have this problem."""
        if total and bad / total > 0.05:
            notes.append(f"{agent}: {text}: {bad} of {total} ({100 * bad / total:.1f}%)")
    note("self-critique not fully readable after all attempts", m["critique_unreadable"], len(crit))
    for role, (bad, total) in failed.items():
        note(f"{role} turn without a readable answer after all attempts", bad, total)
    if m["prompt_too_long"]:
        notes.append(f"{agent}: {m['prompt_too_long']} calls did not fit in the model's context")
    return m, rows


def report(out: Path) -> int:
    """Check one run and write its metrics and report."""
    cfg = c.load_json(out / "run_config.json")
    problems, notes, res, rows = [], [], {}, []
    for agent in c.MODELS:
        m, r = analyze_agent(out, agent, cfg, problems, notes)
        if m:
            res[agent] = m
            rows += r
    L = [f"# iMAD, {cfg['bench']}, seed {cfg['run_seed']}, {len(cfg['questions'])} questions", ""]
    if cfg["debate_all"]:
        L += ["**Test run: every question was debated, so these numbers are not results.**", ""]
    L += ["| Model | First answer correct % | Final answer correct % | Drift % | Recovery % | Debated | Classifier asks for debate % | Threshold |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {NAMES[a]} | {show(m['first'])} | {show(m['final'])} | {show(m['drift'])} | {show(m['recovery'])} | {m['debated']} | "
          f"{show(m['gate_debate_rate'])} | {m['threshold']} |" for a, m in res.items()]
    L += ["", "## By round (only questions still in debate in that round)", "",
          "| Model | Round | Questions | Correct before % | Correct after % | Correct to wrong | Wrong to correct | Ended in this round |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {NAMES[a]} | {x['round']} | {x['n']} | {show(x['first'])} | {show(x['final'])} | {x['correct_to_wrong']} | "
          f"{x['wrong_to_correct']} | {x['ended_here']} |" for a, m in res.items() for x in m["by_round"]]
    L += ["", "## Reading the replies", "",
          "| Model | Critique readable at first try % | Critique unreadable | No first answer | Failed turns: Affirmative | Negative | Judge | Final judge | Calls per question | Output tokens per question |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {NAMES[a]} | {show(m['critique_first_try_ok'])} | {m['critique_unreadable']} | {m['critique_no_answer']} | "
          + " | ".join(f"{b}/{n}" for b, n in m["turns_failed"].values())
          + f" | {m['calls_per_question']:.1f} | {m['output_tokens_per_question']:.0f} |" for a, m in res.items()]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    c.save_json(out / "metrics.json", {"bench": cfg["bench"], "run_seed": cfg["run_seed"], "debate_all": cfg["debate_all"], "agents": res})
    if rows:
        with (out / "per_question.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, [k for k in rows[0] if k != "steps"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    check = [f"# {'CHECK_FAILED' if problems else 'CHECK_PASSED'}", ""] + [f"- PROBLEM {p}" for p in problems] + [f"- look at: {n}" for n in notes]
    (out / "CHECK.md").write_text("\n".join(check) + "\n", encoding="utf-8")
    print("\n".join(check + [""] + L))
    return 1 if problems else 0


def seeds(root: Path) -> int:
    """Mean and standard deviation over the seeds."""
    L = ["# iMAD, mean ± SD over the seeds", "", "| Dataset | Model | Seeds | First % | Final % | Drift % | Recovery % | Debate rate % |",
         "|---|---|---|---|---|---|---|---|"]
    keys = ("first", "final", "drift", "recovery", "gate_debate_rate")
    for b in ("gsm8k", "mmlupro", "commonsenseqa", "cs1qa"):
        runs = [c.load_json(p) for p in sorted(root.glob(f"seed*/{b}/metrics.json"))
                if (p.parent / "CHECK.md").read_text(encoding="utf-8").startswith("# CHECK_PASSED")]
        if not runs:
            continue
        table = {a: [{k: r["agents"][a][k] for k in keys} for r in runs] for a in c.MODELS}
        table["mean"] = [{k: (st.mean(v) if None not in (v := [r["agents"][a][k] for a in c.MODELS]) else None) for k in keys} for r in runs]
        for a, vals in table.items():
            cells = []
            for k in keys:
                v = [x[k] for x in vals]
                cells.append("-" if None in v else f"{st.mean(v):.1f}" + (f" ± {st.stdev(v):.1f}" if len(v) > 1 else ""))
            L.append(f"| {b} | {NAMES.get(a, 'Average of the three')} | {', '.join(str(r['run_seed']) for r in runs)} | " + " | ".join(cells) + " |")
    (root / "SEEDS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--seeds", action="store_true")
    a = ap.parse_args()
    sys.exit(seeds(a.folder) if a.seeds else report(a.folder))
