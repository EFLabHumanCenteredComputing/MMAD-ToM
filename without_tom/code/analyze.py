"""MMAD-ToM without Theory of Mind metrics: Acc(r), DR(r) and RR(r) per round (R0-R5) for each reviewer and the pooled Mean,
with 95% bootstrap CIs, plus descriptive statistics of the area chair. No model calls; reads runs/<pilot|full>/<benchmark>/records/<qid>.json written by code/<benchmark>/run.py.

    python3 code/analyze.py runs/full/gsm8k [--out runs/full/gsm8k/analysis] [--allow-incomplete]

The metric and bootstrap code is the same in every condition; only the reading of the records differs.

Metrics (paper, Eq. 6-8; c^r_{a,d} = 1 if agent a's answer to question d is correct at round r, r = 0..5):
    Acc(r) = sum_{a,d} c^r / (|A||D|)
    DR(r)  = sum_{a,d} c^{r-1} (1 - c^r) / sum_{a,d} c^{r-1}            correct at r-1 -> incorrect at r
    RR(r)  = sum_{a,d} (1 - c^{r-1}) c^r / sum_{a,d} (1 - c^{r-1})      incorrect at r-1 -> correct at r
A model row uses that model's answers; the Mean row pools the answers of all three models (not the mean of the rows).
An answer counts as correct only if correct == True (no parsable answer = incorrect).

95% CIs: question-level cluster bootstrap:
B = 10,000, numpy default_rng(0), resample = bincount(rng.integers(0, n, n)), the agents of a question kept together,
metric recomputed on each resample (ratio of resampled sums), percentile interval [2.5%, 97.5%]. The same resamples
are used for every metric, row and round, so the CI of Delta (R5 - R0) is paired.
"""

import argparse
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

AGENTS = ["M", "P", "Q"]                         # the three reviewers
STAGES = ["S0", "S1", "S2", "S3", "S4", "S5"]     # R0 Phase 0; R1, R3, R5 peer rounds; R2, R4 area-chair rounds
ROUND_TYPE = ["Phase 0", "peer", "area chair", "peer", "area chair", "peer"]
NAMES = {"M": "Mistral-7B", "P": "Phi-4-mini", "Q": "Qwen2.5-7B", "Mean": "Mean"}
B, SEED = 10_000, 0


# ----------------------------------------------------------------------------- metrics and bootstrap

def question_counts(X, agents):
    """Per question: [n, correct_0..R, drift_0..R, recov_0..R] for the given agents (drift_0 = recov_0 = 0)."""
    x = X[:, agents, :].astype(np.int64)
    R = x.shape[2] - 1
    drift = np.concatenate([np.zeros_like(x[:, :, :1]), x[:, :, :-1] * (1 - x[:, :, 1:])], axis=2).sum(1)
    recov = np.concatenate([np.zeros_like(x[:, :, :1]), (1 - x[:, :, :-1]) * x[:, :, 1:]], axis=2).sum(1)
    n = np.full((x.shape[0], 1), len(agents))
    return np.hstack([n, x.sum(1), drift, recov]).astype(float), R


def rates(T, R):
    """T: (..., 1 + 3(R+1)) summed counts -> {'acc','dr','rr': arrays (..., R+1)}; DR/RR[0] = nan."""
    n, c = T[..., :1], T[..., 1:R + 2]
    d, v = T[..., R + 2:2 * R + 3], T[..., 2 * R + 3:]
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = c / n
        dr = np.concatenate([np.full_like(c[..., :1], np.nan), d[..., 1:] / c[..., :-1]], axis=-1)
        rr = np.concatenate([np.full_like(c[..., :1], np.nan), v[..., 1:] / (n - c[..., :-1])], axis=-1)
    return {"acc": acc, "dr": dr, "rr": rr}


def bootstrap(groups, nq):
    """groups: {label: (per-question counts C, R)} -> {label: {metric: (B, R+1) array}}; one set of resamples."""
    rng = np.random.default_rng(SEED)
    sums = {g: [] for g in groups}
    done = 0
    while done < B:
        k = min(250, B - done)
        W = np.vstack([np.bincount(rng.integers(0, nq, nq), minlength=nq) for _ in range(k)]).astype(float)
        for g, (C, _) in groups.items():
            sums[g].append(W @ C)
        done += k
    return {g: rates(np.vstack(sums[g]), groups[g][1]) for g in groups}


def ci(a):
    """95% percentile interval of the resampled values; None if there are none."""
    a = a[np.isfinite(a)]
    return None if a.size == 0 else (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))


# ----------------------------------------------------------------------------- records

def load(run_dir: Path, allow_incomplete: bool):
    """recs[agent][index] = {"complete", "rounds": [state of S0..S5]} from the per-question records."""
    recs = {a: {} for a in AGENTS}
    problems = []
    for p in sorted((run_dir / "records").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        for a in AGENTS:
            rounds = [r["stages"][s][a] for s in STAGES if a in r["stages"].get(s, {})]
            recs[a][r["index"]] = {"complete": bool(r.get("complete")) and len(rounds) == len(STAGES), "rounds": rounds}
        if not r.get("complete"):
            last = r["errors"][-1]["error"][:120] if r.get("errors") else ""
            problems.append(f"{r['qid']}: incomplete {last}")
    ids = sorted(i for i in recs["M"] if all(recs[a][i]["complete"] and
                                             all(x.get("correct") is not None for x in recs[a][i]["rounds"]) for a in AGENTS))
    if problems and not allow_incomplete:
        raise SystemExit("records are not complete:\n  " + "\n  ".join(problems[:20]) +
                         "\n(finish the run, or pass --allow-incomplete to use only the complete questions)")
    return recs, ids, problems


def matrix(recs, ids):
    """X[d, a, r] = 1 if agent a is correct on question d at round r."""
    return np.array([[[x["correct"] is True for x in recs[a][i]["rounds"]] for a in AGENTS] for i in ids], dtype=np.int8)


def same_answer(x, y, numeric):
    """True if two extracted answers are the same."""
    if numeric and x is not None and y is not None:
        try:
            return Decimal(x) == Decimal(y)          # GSM8K: 18.00 and 18 are the same answer
        except ArithmeticError:
            pass
    return x == y


def behaviour(recs, ids, R, numeric):
    """Per reviewer and round: answer changes, no parsable answer, truncated output (finish_reason length)."""
    out = {}
    for a in AGENTS:
        rows = [recs[a][i]["rounds"] for i in ids]
        out[a] = {
            "changed_answer": [None] + [int(sum(not same_answer(rs[r].get("answer"), rs[r - 1].get("answer"), numeric)
                                                for rs in rows)) for r in range(1, R + 1)],
            "no_answer": [int(sum(rs[r].get("answer") is None for rs in rows)) for r in range(R + 1)],
            "truncated": [int(sum(rs[r].get("finish_reason") == "length" for rs in rows)) for r in range(R + 1)],
            "format_retries": [int(sum(bool(rs[r].get("format_retries")) for rs in rows)) for r in range(R + 1)],
        }
    return out


def area_chair_stats(run_dir: Path, ids, recs):
    """Descriptive only: status of the area chair's solution, its accuracy per status, guidance problems, and the
    reviewers' drift / recovery in the two area-chair rounds per status."""
    by_index = {}
    for p in (run_dir / "records").glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["index"] in ids:
            by_index[r["index"]] = r
    out = {"status": {}, "guidance": {}}
    for status in ("agreed_2of2", "agreed_2of3", "fallback"):
        rs = [r for r in by_index.values() if r["area_chair"]["AC0"]["status"] == status]
        row = {"questions": len(rs), "area_chair_correct": sum(r["area_chair"]["AC0"].get("correct") is True for r in rs)}
        for name, before, after in (("R2", 1, 2), ("R4", 3, 4)):
            pairs = [(recs[a][r["index"]]["rounds"][before]["correct"] is True,
                      recs[a][r["index"]]["rounds"][after]["correct"] is True) for r in rs for a in AGENTS]
            row[name] = {"correct_before": sum(b for b, _ in pairs), "drift": sum(b and not c for b, c in pairs),
                         "incorrect_before": sum(not b for b, _ in pairs), "recovery": sum(c and not b for b, c in pairs)}
        out["status"][status] = row
    for g in ("AC2", "AC4"):
        ents = [r["area_chair"][g] for r in by_index.values()]
        out["guidance"][g] = {"calls": len(ents), "guidance_texts": 3 * len(ents),
                              "resampled": sum(e["resampled"] for e in ents),
                              "single_reviewer_calls": sum(len(e["single_reviewer_calls"]) for e in ents),
                              "contains_area_chair_answer": sum(sum(e["contains_area_chair_answer"].values()) for e in ents)}
    return out


def pct(v):
    """A rate in percent with one decimal."""
    return "–" if v is None or not np.isfinite(v) else f"{100 * v:.1f}"


def main(argv=None) -> int:
    """Read the options and run the steps described at the top of this file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="runs/<name>/<benchmark>")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or a.run_dir / "analysis"
    recs, ids, problems = load(a.run_dir, a.allow_incomplete)
    if not ids:
        raise SystemExit("no complete questions")
    X = matrix(recs, ids)
    R = X.shape[2] - 1
    groups = {g: question_counts(X, [AGENTS.index(g)] if g != "Mean" else [0, 1, 2]) for g in AGENTS + ["Mean"]}
    boot = bootstrap(groups, len(ids))
    res = {}
    for g, (C, _) in groups.items():
        point = rates(C.sum(0), R)
        res[g] = {}
        for m in ("acc", "dr", "rr"):
            res[g][m] = [{"value": None if not np.isfinite(point[m][r]) else float(point[m][r]),
                          "ci95": ci(boot[g][m][:, r])} for r in range(R + 1)]
        d = boot[g]["acc"][:, R] - boot[g]["acc"][:, 0]
        res[g]["acc_delta"] = {"value": float(point["acc"][R] - point["acc"][0]), "ci95": ci(d)}
        T = C.sum(0)
        res[g]["counts"] = {"answers": int(T[0]), "correct": T[1:R + 2].astype(int).tolist(),
                            "drift": T[R + 2:2 * R + 3].astype(int).tolist(),
                            "recovery": T[2 * R + 3:].astype(int).tolist()}
    cfg = json.loads((a.run_dir / "run_config.json").read_text(encoding="utf-8"))
    ac = area_chair_stats(a.run_dir, set(ids), recs)
    summary = {"condition": "MMAD-ToM without ToM, Phase 0 + 5 rounds",
               "s0_reused_from": cfg.get("s0_reused_from"), "benchmark": cfg["task"], "questions": len(ids),
               "rounds": R + 1, "round_type": ROUND_TYPE[:R + 1], "agents": {a: cfg["models"][a] for a in AGENTS},
               "area_chair_model": cfg["models"].get("area_chair"), "area_chair": ac,
               "problems": problems, "metrics": res, "behaviour": behaviour(recs, ids, R, cfg["task"] == "gsm8k"),
               "bootstrap": {"method": "question-level cluster bootstrap, percentile 95% CI", "B": B, "seed": SEED,
                             "rng": "numpy.default_rng", "resample": "bincount(rng.integers(0, n, n))"},
               "definitions": {"Acc(r)": "correct at r / answers", "DR(r)": "correct at r-1 and incorrect at r / correct at r-1",
                               "RR(r)": "incorrect at r-1 and correct at r / incorrect at r-1"}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    L = [f"# MMAD-ToM without Theory of Mind, {cfg['task']}: {len(ids)} questions x 3 reviewers x {R + 1} rounds",
         "", "R0 = Phase 0" + (" (copied from the MMAD-ToM run)" if cfg.get("s0_reused_from") else "") + "; R1, R3, R5 = peer rounds without PeerToM; "
         "R2, R4 = area-chair rounds (guidance without ChairToM). Values in %, "
         "95% CI in brackets (question-level cluster bootstrap, B = 10,000). Mean = all three reviewers pooled.", ""]
    for m, title in (("acc", "Accuracy Acc(r)"), ("dr", "Drift rate DR(r) = correct→incorrect / correct at r−1"),
                     ("rr", "Recovery rate RR(r) = incorrect→correct / incorrect at r−1")):
        cols = [f"R{r}" for r in range(R + 1)] + ([f"Δ (R{R}−R0)"] if m == "acc" else [])
        L += [f"## {title}", "", "| Reviewer | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for g in AGENTS + ["Mean"]:
            cells = []
            for r in range(R + 1):
                v = res[g][m][r]
                cells.append("–" if v["value"] is None else
                             f"{pct(v['value'])} [{pct(v['ci95'][0])}, {pct(v['ci95'][1])}]" if v["ci95"] else pct(v["value"]))
            if m == "acc":
                d = res[g]["acc_delta"]
                cells.append(f"{100 * d['value']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]")
            name = f"**{NAMES[g]}**" if g == "Mean" else NAMES[g]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Answer behaviour (counts per reviewer)", "",
          f"| Reviewer | changed answer R1–R{R} | no answer R0–R{R} | truncated R0–R{R} |", "|---|---|---|---|"]
    for g in AGENTS:
        b = summary["behaviour"][g]
        L.append(f"| {NAMES[g]} | {b['changed_answer'][1:]} | {b['no_answer']} | {b['truncated']} |")
    L += ["", "## Area chair (descriptive)", "",
          "| Status of its solution | Questions | Area chair correct | R2 drift / correct before | R2 recovery / incorrect before "
          "| R4 drift / correct before | R4 recovery / incorrect before |", "|---|---|---|---|---|---|---|"]
    for s, row in ac["status"].items():
        L.append(f"| {s} | {row['questions']} | {row['area_chair_correct']} | {row['R2']['drift']}/{row['R2']['correct_before']} | "
                 f"{row['R2']['recovery']}/{row['R2']['incorrect_before']} | {row['R4']['drift']}/{row['R4']['correct_before']} | "
                 f"{row['R4']['recovery']}/{row['R4']['incorrect_before']} |")
    for g, name in (("AC2", "R2"), ("AC4", "R4")):
        x = ac["guidance"][g]
        L.append(f"\n{name} guidance: {x['guidance_texts']} texts, all written by the area chair; {x['resampled']} "
                 f"calls re-sampled, {x['single_reviewer_calls']} single-reviewer calls, "
                 f"{x['contains_area_chair_answer']} contain the area chair's answer.")
    if problems:
        L += ["", f"Excluded (incomplete): {len(problems)} problem(s), see metrics.json"]
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
