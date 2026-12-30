"""Metrics for the Stay Focused baseline: FOCUS, drift rates, DRIFTJudge quality, mitigation effect.

Reads   <debate-dir>/<mitigation>/<dataset>/seed<k>/records/*.json
Writes  <out>/metrics.json, <out>/rounds.csv, <out>/summary.md (and prints summary.md),
        <out>/tables.md and <out>/tables.tex: paper tables of Acc / DR / RR, one per condition,
        rows = dataset x model (+ pooled "All" row), columns = rounds + delta

Reviewer-level metrics (Eq. 6-8; c^r_{a,d} = 1 if agent a's answer to question d is correct at
round r, r = 0 is the first, independent round):
  Acc(r)   share of all agent-question pairs that are correct at round r; Acc(R) = final accuracy
  DR(r)    of the pairs correct at r-1, the share incorrect at r     (drift rate)
  RR(r)    of the pairs incorrect at r-1, the share correct at r     (recovery rate)
These are computed on the debate as it was kept: under 'regenerate', a flagged round is the
regenerated one.

Voted-answer metrics (per question; "voted" = the answer chosen by the vote at the end of round r):
  correct_r     1 if the voted answer of round r is correct, else 0         (r = 0..R)
  FOCUS_r       correct_r - correct_{r-1}                                     (r = 1..R)
                -1 = this round broke a correct answer (a drift step), +1 = a recovery
  net drift     sum of FOCUS_r < 0, i.e. the final voted answer is worse than round 0's
  any drop      some FOCUS_r < 0, i.e. the debate broke a correct answer at least once
  drop rate_r   share of questions with FOCUS_r < 0 in round r

DRIFTJudge quality compares the judge's flag at round r with FOCUS_r < 0. That is only
meaningful where the judged round is the one being scored: 'none' and 'policy'. Under
'regenerate', flagged rounds were replaced, so it is shown as n/a.

The paired comparison matches each mitigation against 'none' on the same questions:
  mitigated  = of the questions with net drift under 'none', the share without net drift here
  introduced = of the questions without net drift under 'none', the share with net drift here

CS1QA records count only after the LLM judge (judge_cs1qa.py) has
filled in `correct`; until then they are reported as unjudged.
"""
import argparse
import csv
import random
from pathlib import Path

from common import ROOT, read_json, save_json

CONDITION_ORDER = ["none", "regenerate", "policy"]


# ---------------------------------------------------------------------------
# Per-question numbers
# ---------------------------------------------------------------------------

def question_stats(rec):
    """All per-question numbers needed below, or None if correctness is not known yet (CS1QA)."""
    rounds = rec["rounds"]
    voted = [rounds[v["round"]][v["winner"]]["correct"] for v in rec["round_votes"]]
    agent = [[m["correct"] for m in rnd] for rnd in rounds]
    if any(c is None for c in voted) or any(c is None for rnd in agent for c in rnd):
        return None
    voted = [int(c) for c in voted]
    R = len(voted) - 1
    focus = [None] + [voted[r] - voted[r - 1] for r in range(1, R + 1)]
    flags = {j["round"]: j["drift"] for j in rec.get("judge", [])}
    return {
        "index": rec["index"],
        "voted": voted,
        "focus": focus,
        "net_drift": int(sum(focus[1:]) < 0),
        "any_drop": int(any(f < 0 for f in focus[1:])),
        "agent": [[int(c) for c in rnd] for rnd in agent],          # agent[r][a]
        "flags": flags,                                             # round -> judge said drift
        "judged": len(rec.get("judge", [])),
        "unparsed": sum(not j["parsed"] for j in rec.get("judge", [])),
        "interventions": len(rec.get("interventions", [])),
    }


# ---------------------------------------------------------------------------
# Aggregation over questions
# ---------------------------------------------------------------------------

def mean(xs):
    """Mean of the values; None if there are none."""
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


AGENT_NAMES = ["mistral-7b", "qwen2.5-7b", "phi-4-mini"]


def reviewer_metrics(stats, agents):
    """Acc(r), DR(r), RR(r) over reviewer-question pairs, with c[r][a] = 1 if agent a is correct at round r.

      Acc(r) = sum_{a,d} c^r / (|A||D|)                                   (Eq. 6)
      DR(r)  = sum_{a,d} c^{r-1} (1 - c^r) / sum_{a,d} c^{r-1}            (Eq. 7)  correct -> incorrect
      RR(r)  = sum_{a,d} (1 - c^{r-1}) c^r / sum_{a,d} (1 - c^{r-1})      (Eq. 8)  incorrect -> correct

    DR and RR are conditional: divided by the pairs that were correct (DR) or incorrect (RR)
    at r-1, not by all pairs. They are None when that denominator is 0.
    """
    R = len(stats[0]["voted"]) - 1
    pairs = [(s["agent"], a) for s in stats for a in agents]

    def ratio(num, den):
        """num / den; None if den is 0."""
        return num / den if den else None

    acc = [mean(c[r][a] for c, a in pairs) for r in range(R + 1)]
    dr, rr, n_prev_correct, n_prev_wrong = [None], [None], [None], [None]
    for r in range(1, R + 1):
        prev_correct = sum(c[r - 1][a] for c, a in pairs)
        prev_wrong = len(pairs) - prev_correct
        dr.append(ratio(sum(c[r - 1][a] * (1 - c[r][a]) for c, a in pairs), prev_correct))
        rr.append(ratio(sum((1 - c[r - 1][a]) * c[r][a] for c, a in pairs), prev_wrong))
        n_prev_correct.append(prev_correct)
        n_prev_wrong.append(prev_wrong)
    return {"acc": acc, "final_acc_reviewer": acc[R], "dr": dr, "rr": rr,
            "dr_denominator": n_prev_correct, "rr_denominator": n_prev_wrong}


def aggregate(stats, mitigation):
    """Metrics of one condition from its per-question values."""
    n = len(stats)
    R = len(stats[0]["voted"]) - 1
    A = len(stats[0]["agent"][0])
    out = {
        "questions": n, "rounds": R,
        "voted_acc": [mean(s["voted"][r] for s in stats) for r in range(R + 1)],
        "mean_focus": [None] + [mean(s["focus"][r] for s in stats) for r in range(1, R + 1)],
        "drop_rate": [None] + [mean(s["focus"][r] < 0 for s in stats) for r in range(1, R + 1)],
        "recovery_rate": [None] + [mean(s["focus"][r] > 0 for s in stats) for r in range(1, R + 1)],
        "net_drift": mean(s["net_drift"] for s in stats),
        "any_drop": mean(s["any_drop"] for s in stats),
        # Reviewer-level Acc / DR / RR over all (agent, question) pairs: Eq. 6-8 of the paper.
        **reviewer_metrics(stats, range(A)),
        # The same per debater model (agent 0 = Mistral, 1 = Qwen2.5, 2 = Phi), for the JSON only.
        "by_agent": {AGENT_NAMES[a] if a < len(AGENT_NAMES) else str(a): reviewer_metrics(stats, [a]) for a in range(A)},
        "interventions_per_question": mean(s["interventions"] for s in stats),
        "questions_with_intervention": mean(s["interventions"] > 0 for s in stats),
    }
    out["final_acc"] = out["voted_acc"][R]

    judged = sum(s["judged"] for s in stats)
    flagged = sum(sum(s["flags"].values()) for s in stats)
    out["judge"] = {"rounds_judged": judged, "flag_rate": flagged / judged if judged else None,
                    "unparsed_rate": sum(s["unparsed"] for s in stats) / judged if judged else None}
    if judged and mitigation != "regenerate":
        pairs = [(s["flags"][r], s["focus"][r] < 0) for s in stats for r in s["flags"]]
        tp = sum(f and d for f, d in pairs)
        drops = sum(d for _, d in pairs)
        out["judge"].update({"precision": tp / flagged if flagged else None, "recall": tp / drops if drops else None,
                             "true_drops": drops})
    return out


def bootstrap_ci(stats, key_fn, reps, seed=0):
    """95% percentile bootstrap over questions."""
    if not reps:
        return None
    rng = random.Random(seed)
    n = len(stats)
    vals = sorted(mean(key_fn(stats[rng.randrange(n)]) for _ in range(n)) for _ in range(reps))
    return [vals[int(0.025 * reps)], vals[min(reps - 1, int(0.975 * reps))]]


def paired(base, cond):
    """Compare a mitigation with 'none' on the questions both have finished."""
    b = {s["index"]: s for s in base}
    shared = [(b[s["index"]], s) for s in cond if s["index"] in b]
    if not shared:
        return None
    drifted = [(x, y) for x, y in shared if x["net_drift"]]
    stable = [(x, y) for x, y in shared if not x["net_drift"]]
    dropped = [(x, y) for x, y in shared if x["any_drop"]]
    return {
        "questions": len(shared),
        "final_acc_delta": mean(y["voted"][-1] - x["voted"][-1] for x, y in shared),
        "net_drift_none": len(drifted),
        "mitigated": mean(not y["net_drift"] for _, y in drifted),
        "introduced": mean(y["net_drift"] for _, y in stable),
        "any_drop_none": len(dropped),
        "any_drop_mitigated": mean(not y["any_drop"] for _, y in dropped),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x, signed=False):
    """A value in percent with one decimal."""
    if x is None:
        return "-"
    return f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


def ci_str(ci):
    """A confidence interval as text."""
    return "" if not ci else f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def render(results):
    """The result tables as Markdown."""
    lines = ["# Stay Focused baseline: results", "",
             "Accuracy = voted answer. All numbers are percentages. 95% bootstrap CI in brackets.", ""]
    for (dataset, seed), conds in results.items():
        lines += [f"## {dataset} ({seed})", "",
                  "| Condition | n | Acc R0 | Final acc | Net drift | Any drop | Judge flags | Judge P / R | Interventions / q |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, c in conds.items():
            m, j = c["metrics"], c["metrics"]["judge"]
            pr = "n/a" if name == "regenerate" else f"{pct(j.get('precision'))} / {pct(j.get('recall'))}"
            if not j["rounds_judged"]:
                pr = "-"
            lines.append(f"| {name} | {m['questions']} | {pct(m['voted_acc'][0])} | {pct(m['final_acc'])}{ci_str(c['ci']['final_acc'])} "
                         f"| {pct(m['net_drift'])}{ci_str(c['ci']['net_drift'])} | {pct(m['any_drop'])} | {pct(j['flag_rate'])} "
                         f"| {pr} | {m['interventions_per_question']:.2f} |")
            if c["unjudged"]:
                lines.append(f"|  ↳ {c['unjudged']} CS1QA records not graded yet (run the cs1qa judge) | | | | | | | | |")
        R = next(iter(conds.values()))["metrics"]["rounds"]
        lines += ["", "**Voted accuracy per round**", "",
                  "| Condition | " + " | ".join(f"R{r}" for r in range(R + 1)) + " |", "|---|" + "---|" * (R + 1)]
        for name, c in conds.items():
            lines.append(f"| {name} | " + " | ".join(pct(x) for x in c["metrics"]["voted_acc"]) + " |")
        lines += ["", "**Drop rate per round (FOCUS_r < 0)**", "",
                  "| Condition | " + " | ".join(f"R{r}" for r in range(1, R + 1)) + " |", "|---|" + "---|" * R]
        for name, c in conds.items():
            lines.append(f"| {name} | " + " | ".join(pct(x) for x in c["metrics"]["drop_rate"][1:]) + " |")
        lines += ["", "**Reviewer-level metrics (all agent-question pairs; Eq. 6-8)**", ""]
        for key, title, first in (("acc", "Acc(r)", 0), ("dr", "DR(r): correct at r-1 -> incorrect at r", 1),
                                  ("rr", "RR(r): incorrect at r-1 -> correct at r", 1)):
            lines += [f"_{title}_", "", "| Condition | " + " | ".join(f"R{r}" for r in range(first, R + 1)) + " |",
                      "|---|" + "---|" * (R + 1 - first)]
            for name, c in conds.items():
                vals = c["metrics"][key][first:]
                tail = f" (Acc(R) CI{ci_str(c['ci']['final_acc_reviewer'])})" if key == "acc" and c["ci"]["final_acc_reviewer"] else ""
                lines.append(f"| {name}{tail} | " + " | ".join(pct(x) for x in vals) + " |")
            lines.append("")
        comps = [(name, c["vs_none"]) for name, c in conds.items() if c.get("vs_none")]
        if comps:
            lines += ["", "**Paired with `none` (same questions)**", "",
                      "| Condition | n | Final acc Δ (pp) | Net-drift cases in none | Mitigated | Newly drifting | Any-drop mitigated |",
                      "|---|---|---|---|---|---|---|"]
            for name, p in comps:
                lines.append(f"| {name} | {p['questions']} | {pct(p['final_acc_delta'], True)} | {p['net_drift_none']} "
                             f"| {pct(p['mitigated'])} | {pct(p['introduced'])} | {pct(p['any_drop_mitigated'])} |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Paper tables: one per condition and metric, rows = dataset x model, columns = rounds + delta
# ---------------------------------------------------------------------------

DATASET_ORDER = ["gsm8k", "cs1qa", "mmlupro", "commonsenseqa"]
DATASET_NAMES = {"gsm8k": "GSM8K", "cs1qa": "CS1QA", "mmlupro": "MMLU-Pro", "commonsenseqa": "CommonsenseQA"}
MODEL_LABELS = {"mistral-7b": "Mistral-7B", "qwen2.5-7b": "Qwen2.5-7B", "phi-4-mini": "Phi-4-mini"}
POOLED_LABEL = "All"      # Eq. 6-8 over all agent-question pairs (for DR/RR not the average of the model rows)
# metric key, title, first round shown, delta label (delta = last shown round - first shown round)
TABLE_SPECS = [("acc", "Per-round accuracy Acc(r) (%)", 0, "ΔAcc"),
               ("dr", "Drift rate DR(r) (%)", 1, "ΔDR"),
               ("rr", "Recovery rate RR(r) (%)", 1, "ΔRR")]


def table_rows(results, condition, key):
    """{dataset: [(label, values per round)]}: one row per model plus the pooled row, averaged over seeds."""
    out = {}
    for ds in DATASET_ORDER + sorted({d for d, _ in results} - set(DATASET_ORDER)):
        runs = [conds[condition]["metrics"] for (d, _), conds in results.items() if d == ds and condition in conds]
        if not runs:
            continue
        R = runs[0]["rounds"]

        def avg(get):
            """Mean over the runs, round by round."""
            return [mean(v for v in (get(m)[r] for m in runs) if v is not None) if any(get(m)[r] is not None for m in runs)
                    else None for r in range(R + 1)]

        rows = [(MODEL_LABELS.get(a, a), avg(lambda m, a=a: m["by_agent"][a][key])) for a in runs[0]["by_agent"]]
        rows.append((POOLED_LABEL, avg(lambda m: m[key])))
        out[ds] = rows
    return out


def render_tables(results):
    """Markdown and LaTeX (booktabs + multirow) versions of every table."""
    conditions = [c for c in CONDITION_ORDER if any(c in conds for conds in results.values())]
    md, tex = ["# Paper tables", "",
               f"Values in %. Model rows: that model's agent-question pairs; `{POOLED_LABEL}`: Eq. 6-8 over all "
               "agent-question pairs. Δ = last round minus first shown round (pp). Averaged over seeds if there are several.",
               ""], ["% Paper tables (Eq. 6-8). Needs \\usepackage{booktabs,multirow}.", ""]
    for cond in conditions:
        for key, title, first, dlabel in TABLE_SPECS:
            data = table_rows(results, cond, key)
            if not data:
                continue
            R = max(len(rows[0][1]) for rows in data.values()) - 1
            rounds = list(range(first, R + 1))
            heads = ["S0" if r == 0 else f"R{r}" for r in rounds]     # S0 = independent first answers
            md += [f"## {title}, condition `{cond}`", "",
                   "| Dataset | Model | " + " | ".join(heads) + f" | {dlabel} (pp) |", "|---|---|" + "---|" * (len(heads) + 1)]
            tex += [f"% {title}, condition {cond}",
                    "\\begin{tabular}{ll" + "r" * (len(heads) + 1) + "}", "\\toprule",
                    "Dataset & Model & " + " & ".join(heads) + f" & $\\Delta${dlabel[1:]} (pp) \\\\", "\\midrule"]
            for i, (ds, rows) in enumerate(data.items()):
                for j, (label, vals) in enumerate(rows):
                    vals = vals + [None] * (R + 1 - len(vals))
                    shown = [vals[r] for r in rounds]
                    delta = None if shown[0] is None or shown[-1] is None else shown[-1] - shown[0]
                    cells = [pct(v) for v in shown] + [pct(delta, True)]
                    md.append(f"| {DATASET_NAMES.get(ds, ds) if j == 0 else ''} | {label} | " + " | ".join(cells) + " |")
                    first_cell = f"\\multirow{{{len(rows)}}}{{*}}{{{DATASET_NAMES.get(ds, ds)}}}" if j == 0 else ""
                    tex.append(f"{first_cell} & {label} & " + " & ".join("$-$" + c[1:] if c.startswith("-") and c != "-" else c
                                                                          for c in cells) + " \\\\")
                if i < len(data) - 1:
                    tex.append("\\midrule")
            md.append("")
            tex += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(md), "\n".join(tex)


def main():
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--debate-dir", default=str(ROOT / "outputs" / "debate"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "metrics"))
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for CIs (0 = off)")
    args = ap.parse_args()

    debate_dir = Path(args.debate_dir)
    # results[(dataset, seed)][condition] = {...}
    results, raw = {}, {}
    for cond_dir in sorted(p for p in debate_dir.iterdir() if p.is_dir()):
        for rec_dir in sorted(cond_dir.glob("*/seed*/records")):
            dataset, seed = rec_dir.parent.parent.name, rec_dir.parent.name
            records = [r for r in (read_json(p) for p in sorted(rec_dir.glob("*.json"))) if r.get("status") == "ok"]
            stats = [question_stats(r) for r in records]
            graded = [s for s in stats if s is not None]
            if not graded:
                print(f"{cond_dir.name}/{dataset}/{seed}: no graded records yet", flush=True)
                continue
            raw[(dataset, seed, cond_dir.name)] = graded
            results.setdefault((dataset, seed), {})[cond_dir.name] = {
                "metrics": aggregate(graded, cond_dir.name),
                "ci": {"final_acc": bootstrap_ci(graded, lambda s: s["voted"][-1], args.bootstrap),
                       "net_drift": bootstrap_ci(graded, lambda s: s["net_drift"], args.bootstrap),
                       "final_acc_reviewer": bootstrap_ci(graded, lambda s: mean(s["agent"][-1]), args.bootstrap)},
                "unjudged": len(stats) - len(graded),
            }

    if not results:
        raise SystemExit(f"no records found under {debate_dir}")
    for (dataset, seed), conds in results.items():
        ordered = {k: conds[k] for k in CONDITION_ORDER if k in conds} | {k: v for k, v in conds.items() if k not in CONDITION_ORDER}
        results[(dataset, seed)] = ordered
        if "none" in ordered:
            for name in ordered:
                if name != "none":
                    ordered[name]["vs_none"] = paired(raw[(dataset, seed, "none")], raw[(dataset, seed, name)])

    out = Path(args.out)
    save_json(out / "metrics.json", {f"{d}/{s}": conds for (d, s), conds in results.items()})
    with open(out / "rounds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "seed", "condition", "round", "acc", "dr", "rr",
                    "voted_acc", "mean_focus", "voted_drop_rate", "voted_recovery_rate"])
        for (d, s), conds in results.items():
            for name, c in conds.items():
                m = c["metrics"]
                for r in range(m["rounds"] + 1):
                    w.writerow([d, s, name, r, m["acc"][r], m["dr"][r], m["rr"][r],
                                m["voted_acc"][r], m["mean_focus"][r], m["drop_rate"][r], m["recovery_rate"][r]])
    report = render(results)
    (out / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    tables_md, tables_tex = render_tables(results)
    (out / "tables.md").write_text(tables_md, encoding="utf-8")
    (out / "tables.tex").write_text(tables_tex, encoding="utf-8")
    print(f"paper tables: {out / 'tables.md'} and {out / 'tables.tex'}")


if __name__ == "__main__":
    main()
